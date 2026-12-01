#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace tensor_inference_engine {

// Gather whole encoded source cells into rows and reproduce direct RNE on
// each physical K128/K256 receiver group at INT6/7/8. Source codes are
// contiguous, continuation bits are packed globally, and range headers use
// the dyadic-source globally paired 12-bit layout. Each index names one
// source cell; -1 supplies an implicit zero cell. There are columns/group
// indices per output row. columns must be positive and divisible by block.
// Outputs hold rows*columns INT8 codes and rows*(columns/block) INT32 exponents.
// Invalid index/header/code occurrences are counted and replaced with zero;
// inspect invalid_count before accepting output. The count resets on stream.
void gather_dyadic_source(const std::int8_t* source, const std::uint8_t* continuation,
    const std::uint8_t* headers, const std::int64_t* indices, std::int8_t* output,
    std::int32_t* exponents, std::int64_t* invalid_count, std::int64_t source_cells,
    std::int64_t rows, std::int64_t columns, int group, int block, int bits,
    cudaStream_t stream = nullptr);

} // namespace tensor_inference_engine
