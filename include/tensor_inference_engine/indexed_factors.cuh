#pragma once

#include "tensor_inference_engine/box_minimum.cuh"
#include "tensor_inference_engine/indexed_factors.hpp"

namespace tensor_inference_engine::boxes {
namespace indexed_detail {

template<unsigned Bits, unsigned K>
__global__ void kernel(IndexedSearch view, Minimum* out)
{
    detail::write_minimum(Factors<Bits, K>::search(view, blockIdx.x, threadIdx.x), out);
}

} // namespace indexed_detail

template<unsigned Bits, unsigned K>
cudaError_t launch_indexed(IndexedSearch view, unsigned count, Minimum* out,
    cudaStream_t stream = nullptr)
{
    if (!count)
        return cudaSuccess;
    if (!out || !view.ids || !view.packets || !view.slices || !view.costs || !view.tile ||
        count > 2147483647u)
        return cudaErrorInvalidValue;
    indexed_detail::kernel<Bits, K><<<count, threads, 0, stream>>>(view, out);
    return cudaGetLastError();
}

} // namespace tensor_inference_engine::boxes
