#include "tensor_inference_engine/dyadic_source.hpp"

#include <climits>
#include <stdexcept>
#include <string>

namespace tensor_inference_engine {
namespace {

__device__ int floor_log(unsigned value)
{
    return 31 - __clz(value);
}

__device__ unsigned range_class(unsigned maximum)
{
    if (!maximum)
        return 0;
    const unsigned field = maximum >> 7, fraction = maximum & 127;
    const int leading = field ? 7 : floor_log(fraction);
    const int exponent = field ? int(field) - 127 : leading - 133;
    const unsigned mantissa = field ? 128 + fraction : fraction << (7 - leading);
    const unsigned region = 7 - floor_log(256 - mantissa);
    return (unsigned(exponent + 134) << 3) | region;
}

struct Encoded {
    int code;
    bool continuation;
};

__device__ Encoded encode_word(unsigned raw, int exponent)
{
    const unsigned field = (raw >> 7) & 255, fraction = raw & 127;
    const unsigned mantissa = field ? 128 + fraction : fraction;
    const int source_exponent = field ? int(field) - 134 : -133;
    const int shift = exponent - source_exponent;
    unsigned magnitude, remainder = 0;
    bool increment = false;
    if (shift <= 0) {
        magnitude = mantissa << -shift;
    } else if (shift >= 9) {
        magnitude = 0;
        remainder = mantissa;
    } else {
        magnitude = mantissa >> shift;
        remainder = mantissa & ((1u << shift) - 1);
        const unsigned half = 1u << (shift - 1);
        increment = remainder > half || (remainder == half && (magnitude & 1));
        magnitude += increment;
    }
    const bool positive = (raw & 32768) == 0;
    const int code = positive ? int(magnitude) : -int(magnitude);
    const unsigned word = static_cast<unsigned>(code);
    const unsigned lowbit = word & (0u - word);
    const bool tie_up = (word & (lowbit << 1)) != 0;
    const bool above = remainder && (positive != increment);
    return {code, above || (!remainder && tie_up)};
}

__global__ void encode_cells(const std::uint16_t* values, std::int8_t* codes,
    std::uint8_t* continuation, std::uint16_t* headers, std::int64_t* invalid_count, int group)
{
    __shared__ unsigned warp_maxima[8];
    __shared__ int exponent;
    const auto index = std::int64_t(blockIdx.x) * group + threadIdx.x;
    unsigned raw = values[index];
    unsigned magnitude = raw & 32767;
    if (magnitude >= 32640) {
        atomicAdd(reinterpret_cast<unsigned long long*>(invalid_count), 1ull);
        raw = magnitude = 0;
    }
    const unsigned mask = __activemask();
    const int width = group < 32 ? group : 32;
    for (int offset = width / 2; offset; offset /= 2)
        magnitude = max(magnitude, __shfl_xor_sync(mask, magnitude, offset, width));
    if ((threadIdx.x & 31) == 0)
        warp_maxima[threadIdx.x / 32] = magnitude;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned maximum = 0;
        for (int warp = 0; warp < (group + 31) / 32; ++warp)
            maximum = max(maximum, warp_maxima[warp]);
        const unsigned header = range_class(maximum);
        headers[blockIdx.x] = static_cast<std::uint16_t>(header);
        exponent = header ? int(header >> 3) - 140 + int((header & 7) >= 7) : 0;
    }
    __syncthreads();
    const auto value = encode_word(raw, exponent);
    codes[index] = static_cast<std::int8_t>(value.code);
    const unsigned ballot = __ballot_sync(mask, value.continuation);
    if ((threadIdx.x & 7) == 0)
        continuation[index / 8] = static_cast<std::uint8_t>(ballot >> (threadIdx.x & 31));
}

__global__ void pack_headers(const std::uint16_t* input, std::uint8_t* output, std::int64_t cells)
{
    const auto pair = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (2 * pair >= cells)
        return;
    const unsigned first = input[2 * pair];
    const unsigned second = 2 * pair + 1 < cells ? input[2 * pair + 1] : 0;
    const unsigned word = first | (second << 12);
    output[3 * pair] = static_cast<std::uint8_t>(word);
    output[3 * pair + 1] = static_cast<std::uint8_t>(word >> 8);
    output[3 * pair + 2] = static_cast<std::uint8_t>(word >> 16);
}

void checked(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("dyadic source encoding: ") +
            cudaGetErrorString(status));
}

} // namespace

void encode_dyadic_source(const std::uint16_t* values, std::int8_t* codes,
    std::uint8_t* continuation, std::uint16_t* header_scratch, std::uint8_t* headers,
    std::int64_t* invalid_count, std::int64_t cells, int group, cudaStream_t stream)
{
    if (cells < 0 || cells > INT_MAX ||
        (group != 16 && group != 32 && group != 64 && group != 128 && group != 256))
        throw std::invalid_argument(
            "dyadic source needs a supported group and bounded nonnegative cell count"
        );
    if (!invalid_count ||
        (cells && (!values || !codes || !continuation || !header_scratch || !headers)))
        throw std::invalid_argument("dyadic source requires valid allocated input/output pointers");
    checked(cudaMemsetAsync(invalid_count, 0, sizeof(std::int64_t), stream));
    if (!cells)
        return;
    encode_cells<<<static_cast<unsigned>(cells), group, 0, stream>>>(values, codes, continuation,
        header_scratch, invalid_count, group);
    checked(cudaGetLastError());
    const auto pairs = (cells + 1) / 2;
    pack_headers<<<static_cast<unsigned>((pairs + 255) / 256), 256, 0, stream>>>(header_scratch,
        headers, cells);
    checked(cudaGetLastError());
}

} // namespace tensor_inference_engine
