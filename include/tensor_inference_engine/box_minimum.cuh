#pragma once
#include "tensor_inference_engine/pairwise_boxes.hpp"
#include <cuda_runtime.h>

namespace tensor_inference_engine::boxes::detail {

__device__ inline Minimum warp_min(Minimum best)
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

// All 128 lanes participate, including lanes with no work.
__device__ inline void write_minimum(Minimum value, Minimum* out)
{
    __shared__ Minimum partial[threads / 32];
    const unsigned i = threadIdx.x;
    const auto local = warp_min(value);
    if (i % 32 == 0)
        partial[i / 32] = local;
    __syncthreads();
    if (i < 32) {
        auto best = warp_min(i < threads / 32 ? partial[i] : Minimum{INT64_MAX, UINT32_MAX});
        if (i == 0)
            out[blockIdx.x] = best;
    }
}

} // namespace tensor_inference_engine::boxes::detail
