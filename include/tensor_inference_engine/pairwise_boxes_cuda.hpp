#pragma once

#include "tensor_inference_engine/pairwise_boxes.hpp"
#include <cuda_runtime_api.h>

namespace tensor_inference_engine::boxes {

// Borrow validated, device-resident words and tile descriptors until the
// stream completes. Output holds one cost and local rank per descriptor.
// The caller merges tile winners by box, then maps ranks to original ids.
cudaError_t launch(const Word* data, const Tile* tiles, unsigned count, Minimum* results,
    cudaStream_t stream = nullptr);

} // namespace tensor_inference_engine::boxes
