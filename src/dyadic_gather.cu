#include "tensor_inference_engine/dyadic_gather.hpp"

#include <climits>
#include <stdexcept>
#include <string>

namespace tensor_inference_engine {
namespace {

__device__ unsigned read_header(const std::uint8_t* headers, std::int64_t cell)
{
    const auto offset = 3 * (cell / 2);
    const unsigned word = unsigned(headers[offset]) | (unsigned(headers[offset + 1]) << 8) |
        (unsigned(headers[offset + 2]) << 16);
    return (word >> (12 * (cell & 1))) & 4095;
}

__device__ int scale_exponent(unsigned header, int bits)
{
    return header ? int(header >> 3) - bits - 132 + int((header & 7) >= unsigned(bits - 1)) : 0;
}

__device__ void invalid(std::int64_t* count)
{
    atomicAdd(reinterpret_cast<unsigned long long*>(count), 1ull);
}

__global__ void gather_cells(const std::int8_t* source, const std::uint8_t* continuation,
    const std::uint8_t* headers, const std::int64_t* indices, std::int8_t* output,
    std::int32_t* exponents, std::int64_t* invalid_count, std::int64_t source_cells, int group,
    int block, int bits, int source_bits)
{
    __shared__ std::int64_t cells[16];
    __shared__ unsigned classes[16], warp_maxima[8];
    __shared__ int exponent;
    const int cell = threadIdx.x / group;
    const int within = threadIdx.x % group;
    if (!within) {
        auto index = indices[std::int64_t(blockIdx.x) * (block / group) + cell];
        unsigned header = 0;
        if (index < -1 || index >= source_cells) {
            invalid(invalid_count);
            index = -1;
        }
        if (index >= 0) {
            header = read_header(headers, index);
            if ((header && header < 8) || header > 2095 ||
                (source_bits && header && (header & 7) >= unsigned(source_bits - 1))) {
                invalid(invalid_count);
                index = -1;
                header = 0;
            }
        }
        cells[cell] = index;
        classes[cell] = header;
    }
    __syncthreads();
    const unsigned header = classes[cell];
    unsigned maximum = header;
    for (int offset = 16; offset; offset /= 2)
        maximum = max(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
    if ((threadIdx.x & 31) == 0)
        warp_maxima[threadIdx.x / 32] = maximum;
    __syncthreads();
    if (!threadIdx.x) {
        unsigned combined = 0;
        for (int warp = 0; warp < block / 32; ++warp)
            combined = max(combined, warp_maxima[warp]);
        exponent = scale_exponent(combined, bits);
        exponents[blockIdx.x] = exponent;
    }
    __syncthreads();
    int code = 0;
    bool side = false;
    if (cells[cell] >= 0) {
        const auto source_index = cells[cell] * group + within;
        if (source_bits) {
            const auto bit = source_index * source_bits;
            const auto byte = bit / 8;
            const int shift = bit & 7;
            const auto* packed = reinterpret_cast<const std::uint8_t*>(source);
            unsigned word = packed[byte];
            if (shift + source_bits > 8)
                word |= unsigned(packed[byte + 1]) << 8;
            const int value = (word >> shift) & ((1 << source_bits) - 1);
            code = ((value ^ (1 << (source_bits - 1))) - (1 << (source_bits - 1))) *
                (1 << (8 - source_bits));
            const int lowbit = code & (-code);
            side = (code & (lowbit << 1)) != 0;
        } else {
            code = source[source_index];
            side = (continuation[source_index / 8] >> (source_index & 7)) & 1;
        }
        if (code == -128 || (!header && code)) {
            invalid(invalid_count);
            code = 0;
        }
    }
    const int shift = header ? min(8, max(0, exponent - scale_exponent(header, 8))) : 0;
    const int base = code >> shift;
    const int remainder = code - base * (1 << shift);
    const int half = 1 << (max(1, shift) - 1);
    const bool increment = shift && (remainder > half || (remainder == half && side));
    int result = base + int(increment);
    // A valid header domain alone does not ensure that its declared range
    // contains the codes. Never emit a value outside the requested format.
    if (result < -((1 << (bits - 1)) - 1) || result > (1 << (bits - 1)) - 1) {
        invalid(invalid_count);
        result = 0;
    }
    output[std::int64_t(blockIdx.x) * block + threadIdx.x] = static_cast<std::int8_t>(result);
}

void checked(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("dyadic source gather: ") +
            cudaGetErrorString(status));
}

void gather_impl(const std::int8_t* source, const std::uint8_t* continuation,
    const std::uint8_t* headers, const std::int64_t* indices, std::int8_t* output,
    std::int32_t* exponents, std::int64_t* invalid_count, std::int64_t source_cells,
    std::int64_t rows, std::int64_t columns, int group, int block, int bits, int source_bits,
    cudaStream_t stream)
{
    const bool supported_group =
        group == 16 || group == 32 || group == 64 || group == 128 || group == 256;
    if (!supported_group || (block != 128 && block != 256) || block % group || bits < 6 ||
        bits > 8 || (source_bits && (source_bits < 2 || source_bits > 8)) || source_cells < 0 ||
        source_cells > INT64_MAX / (group * 8) || rows < 0 || columns < 1 || columns % block ||
        rows > INT_MAX / (columns / block))
        throw std::invalid_argument(
            "dyadic gather requires bounded rows, aligned physical K and INT6/7/8"
        );
    if (!invalid_count ||
        (source_cells && (!source || (!source_bits && !continuation) || !headers)) ||
        (rows && (!indices || !output || !exponents)))
        throw std::invalid_argument("dyadic gather requires valid allocated input/output pointers");
    checked(cudaMemsetAsync(invalid_count, 0, sizeof(std::int64_t), stream));
    if (!rows)
        return;
    const auto blocks = rows * (columns / block);
    gather_cells<<<static_cast<unsigned>(blocks), block, 0, stream>>>(source, continuation, headers,
        indices, output, exponents, invalid_count, source_cells, group, block, bits, source_bits);
    checked(cudaGetLastError());
}

} // namespace

void gather_dyadic_source(const std::int8_t* source, const std::uint8_t* continuation,
    const std::uint8_t* headers, const std::int64_t* indices, std::int8_t* output,
    std::int32_t* exponents, std::int64_t* invalid_count, std::int64_t source_cells,
    std::int64_t rows, std::int64_t columns, int group, int block, int bits, cudaStream_t stream)
{
    gather_impl(source, continuation, headers, indices, output, exponents, invalid_count,
        source_cells, rows, columns, group, block, bits, 0, stream);
}

void gather_dyadic_integer(const std::uint8_t* source, const std::uint8_t* headers,
    const std::int64_t* indices, std::int8_t* output, std::int32_t* exponents,
    std::int64_t* invalid_count, std::int64_t source_cells, std::int64_t rows, std::int64_t columns,
    int group, int block, int bits, int source_bits, cudaStream_t stream)
{
    if (source_bits < 2 || source_bits > 8)
        throw std::invalid_argument("packed dyadic integer source width must be2..8");
    gather_impl(reinterpret_cast<const std::int8_t*>(source), nullptr, headers, indices, output,
        exponents, invalid_count, source_cells, rows, columns, group, block, bits, source_bits,
        stream);
}

} // namespace tensor_inference_engine
