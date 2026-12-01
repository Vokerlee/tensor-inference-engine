#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace tensor_inference_engine {

// Encode contiguous BF16 cells into symmetric INT8 codes, one packed future-
// rounding bit/value, and globally paired 12-bit range headers (3 bytes/pair).
// Groups are16/32/64/128/256 values; callers allocate cells*group code bytes,
// cells*group/8 continuation bytes, cells uint16 scratch headers, and
// 3*ceil(cells/2) header bytes. Nonfinite values are counted and encoded as
// zero; the caller must inspect invalid_count before accepting the result.
// The count is reset on the supplied stream, including for empty input.
void encode_dyadic_source(const std::uint16_t* values, std::int8_t* codes,
    std::uint8_t* continuation, std::uint16_t* header_scratch, std::uint8_t* headers,
    std::int64_t* invalid_count, std::int64_t cells, int group, cudaStream_t stream = nullptr);

} // namespace tensor_inference_engine
