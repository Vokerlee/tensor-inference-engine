#include "tensor_inference_engine/pairwise_boxes_cuda.hpp"

namespace tensor_inference_engine::boxes {
namespace {

__device__ Minimum warp_min(Minimum best)
{
    for (int d = 16; d; d >>= 1) {
        const auto v = __shfl_down_sync(0xffffffffu, static_cast<long long>(best.value), d);
        const auto r = __shfl_down_sync(0xffffffffu, best.rank, d);
        const Minimum other{v, r};
        if (other.precedes(best))
            best = other;
    }
    return best;
}

__global__ void minimize(const Word* data, const Tile* tiles, Minimum* out)
{
    __shared__ Minimum partial[threads / 32];
    const unsigned i = threadIdx.x;
    const auto local = warp_min(lane(data, tiles[blockIdx.x], i));
    if (i % 32 == 0)
        partial[i / 32] = local;
    __syncthreads();
    if (i < 32) {
        auto best = warp_min(i < threads / 32 ? partial[i] : Minimum{INT64_MAX, UINT32_MAX});
        if (i == 0)
            out[blockIdx.x] = best;
    }
}

} // namespace

cudaError_t launch(const Word* data, const Tile* tiles, unsigned count, Minimum* results,
    cudaStream_t stream)
{
    if (!count)
        return cudaSuccess;
    if (!data || !tiles || !results || count > 2147483647u)
        return cudaErrorInvalidValue;
    minimize<<<count, threads, 0, stream>>>(data, tiles, results);
    return cudaGetLastError();
}

} // namespace tensor_inference_engine::boxes
