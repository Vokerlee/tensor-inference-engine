#include "tensor_inference_engine/dyadic_gather.hpp"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <climits>
#include <torch/library.h>

namespace {

void validate(const at::Tensor& codes, const at::Tensor& continuation, const at::Tensor& headers,
    const at::Tensor& indices, std::int64_t group, std::int64_t block, std::int64_t bits,
    std::int64_t source_bits = 0)
{
    const bool supported =
        group == 16 || group == 32 || group == 64 || group == 128 || group == 256;
    TORCH_CHECK(supported && (block == 128 || block == 256) && block % group == 0 && bits >= 6 &&
            bits <= 8,
        "dyadic gather requires group16/32/64/128/256, aligned K128/256 and INT6/7/8");
    const bool packed = source_bits != 0;
    TORCH_CHECK(!packed || (source_bits >= 2 && source_bits <= 8),
        "packed dyadic source width must be2..8");
    const auto bytes_per_cell = packed ? group * source_bits / 8 : group;
    TORCH_CHECK(codes.dim() == 1 && codes.scalar_type() == (packed ? at::kByte : at::kChar) &&
            codes.numel() % bytes_per_cell == 0 && codes.is_contiguous(),
        "dyadic gather requires contiguous whole-cell source codes of the declared format");
    const auto cells = codes.numel() / bytes_per_cell;
    TORCH_CHECK(cells <= INT64_MAX / (group * 8), "source cell extent is too large");
    if (!packed) {
        TORCH_CHECK(continuation.dim() == 1 && continuation.scalar_type() == at::kByte &&
                continuation.numel() == codes.numel() / 8 && continuation.is_contiguous(),
            "dyadic gather requires globally packed continuation bits");
        TORCH_CHECK(codes.device() == continuation.device(),
            "dyadic source and continuation must share one device");
    }
    TORCH_CHECK(headers.dim() == 1 && headers.scalar_type() == at::kByte &&
            headers.numel() == 3 * ((cells + 1) / 2) && headers.is_contiguous(),
        "dyadic gather requires globally paired12-bit range headers");
    TORCH_CHECK(indices.dim() == 2 && indices.scalar_type() == at::kLong && indices.size(1) > 0 &&
            indices.size(1) <= INT64_MAX / group && indices.size(1) % (block / group) == 0 &&
            indices.is_contiguous() && indices.numel() / (block / group) <= INT_MAX,
        "dyadic gather requires contiguous INT64 [rows,cells_per_row] aligned to physical K");
    TORCH_CHECK(codes.device() == headers.device() && codes.device() == indices.device(),
        "dyadic gather inputs must share one device");
}

using Result = std::tuple<at::Tensor, at::Tensor, at::Tensor>;

Result allocate(const at::Tensor& codes, const at::Tensor& indices, std::int64_t group,
    std::int64_t block)
{
    const auto rows = indices.size(0), columns = indices.size(1) * group;
    return {at::empty({rows, columns}, codes.options().dtype(at::kChar)),
        at::empty({rows, columns / block}, codes.options().dtype(at::kInt)),
        at::empty({1}, codes.options().dtype(at::kLong))};
}

Result gather_cuda(const at::Tensor& codes, const at::Tensor& continuation,
    const at::Tensor& headers, const at::Tensor& indices, std::int64_t group, std::int64_t block,
    std::int64_t bits, bool validate_input)
{
    validate(codes, continuation, headers, indices, group, block, bits);
    const c10::cuda::CUDAGuard guard(codes.device());
    auto result = allocate(codes, indices, group, block);
    auto& [output, exponents, counts] = result;
    tensor_inference_engine::gather_dyadic_source(codes.const_data_ptr<std::int8_t>(),
        continuation.const_data_ptr<std::uint8_t>(), headers.const_data_ptr<std::uint8_t>(),
        indices.const_data_ptr<std::int64_t>(), output.mutable_data_ptr<std::int8_t>(),
        exponents.mutable_data_ptr<std::int32_t>(), counts.mutable_data_ptr<std::int64_t>(),
        codes.numel() / group, indices.size(0), indices.size(1) * group, static_cast<int>(group),
        static_cast<int>(block), static_cast<int>(bits),
        c10::cuda::getCurrentCUDAStream(codes.get_device()).stream());
    TORCH_CHECK(!validate_input || counts.item<std::int64_t>() == 0,
        "dyadic gather encountered an invalid source index, range header or code");
    return result;
}

Result gather_meta(const at::Tensor& codes, const at::Tensor& continuation,
    const at::Tensor& headers, const at::Tensor& indices, std::int64_t group, std::int64_t block,
    std::int64_t bits, bool)
{
    validate(codes, continuation, headers, indices, group, block, bits);
    return allocate(codes, indices, group, block);
}

Result integer_cuda(const at::Tensor& codes, const at::Tensor& headers, const at::Tensor& indices,
    std::int64_t source_bits, std::int64_t group, std::int64_t block, std::int64_t bits,
    bool validate_input)
{
    validate(codes, at::Tensor(), headers, indices, group, block, bits, source_bits);
    const c10::cuda::CUDAGuard guard(codes.device());
    auto result = allocate(codes, indices, group, block);
    auto& [output, exponents, counts] = result;
    tensor_inference_engine::gather_dyadic_integer(codes.const_data_ptr<std::uint8_t>(),
        headers.const_data_ptr<std::uint8_t>(), indices.const_data_ptr<std::int64_t>(),
        output.mutable_data_ptr<std::int8_t>(), exponents.mutable_data_ptr<std::int32_t>(),
        counts.mutable_data_ptr<std::int64_t>(), codes.numel() / (group * source_bits / 8),
        indices.size(0), indices.size(1) * group, static_cast<int>(group), static_cast<int>(block),
        static_cast<int>(bits), static_cast<int>(source_bits),
        c10::cuda::getCurrentCUDAStream(codes.get_device()).stream());
    TORCH_CHECK(!validate_input || counts.item<std::int64_t>() == 0,
        "packed dyadic gather encountered an invalid source index, range header or code");
    return result;
}

Result integer_meta(const at::Tensor& codes, const at::Tensor& headers, const at::Tensor& indices,
    std::int64_t source_bits, std::int64_t group, std::int64_t block, std::int64_t bits, bool)
{
    validate(codes, at::Tensor(), headers, indices, group, block, bits, source_bits);
    return allocate(codes, indices, group, block);
}

} // namespace

TORCH_LIBRARY_FRAGMENT(tensor_inference_engine, module)
{
    module.def("dyadic_integer_gather(Tensor codes, Tensor headers, Tensor cell_indices, "
               "int source_bits, int group=32, int block=256, int bits=8, "
               "bool validate_input=True) -> (Tensor, Tensor, Tensor)");
    module.def("dyadic_source_gather(Tensor codes, Tensor continuation, Tensor headers, "
               "Tensor cell_indices, int group=32, int block=256, int bits=8, "
               "bool validate_input=True) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(tensor_inference_engine, CUDA, module)
{
    module.impl("dyadic_source_gather", gather_cuda);
    module.impl("dyadic_integer_gather", integer_cuda);
}

TORCH_LIBRARY_IMPL(tensor_inference_engine, Meta, module)
{
    module.impl("dyadic_source_gather", gather_meta);
    module.impl("dyadic_integer_gather", integer_meta);
}
