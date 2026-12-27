#include "tensor_inference_engine/box_minimum.cuh"
#include "tensor_inference_engine/pairwise_boxes_cuda.hpp"

namespace tensor_inference_engine::boxes {
namespace {

__global__ void minimize(const Word* data, const Tile* tiles, Minimum* out)
{
    detail::write_minimum(lane(data, tiles[blockIdx.x], threadIdx.x), out);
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
