#include "tensor_inference_engine/dyadic_source.hpp"

#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <climits>
#include <torch/library.h>

namespace {

void validate(const at::Tensor& values, std::int64_t group)
{
    const bool supported =
        group == 16 || group == 32 || group == 64 || group == 128 || group == 256;
    TORCH_CHECK(supported && values.dim() == 2 && values.size(1) > 0 &&
            values.size(1) % group == 0 && values.is_contiguous() &&
            values.scalar_type() == at::kBFloat16,
        "dyadic source encoding requires contiguous BF16 [M,C], positive C aligned to "
        "group16/32/64/128/256");
    TORCH_CHECK(values.numel() / group <= INT_MAX,
        "dyadic source cell count exceeds CUDA grid capacity");
    TORCH_CHECK(!at::GradMode::is_enabled() || !values.requires_grad(),
        "dyadic source encoding is inference-only");
}

using Result = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>;

Result allocate(const at::Tensor& values, std::int64_t group)
{
    const auto cells = values.numel() / group;
    return {at::empty_like(values, values.options().dtype(at::kChar)),
        at::empty({values.numel() / 8}, values.options().dtype(at::kByte)),
        at::empty({3 * ((cells + 1) / 2)}, values.options().dtype(at::kByte)),
        at::empty({1}, values.options().dtype(at::kLong))};
}

Result encode_cuda(const at::Tensor& values, std::int64_t group, bool validate_values)
{
    validate(values, group);
    const c10::cuda::CUDAGuard guard(values.device());
    auto result = allocate(values, group);
    const auto cells = values.numel() / group;
    auto scratch = at::empty({cells}, values.options().dtype(at::kUInt16));
    auto& [codes, continuation, headers, counts] = result;
    tensor_inference_engine::encode_dyadic_source(
        reinterpret_cast<const std::uint16_t*>(values.const_data_ptr<at::BFloat16>()),
        codes.mutable_data_ptr<std::int8_t>(), continuation.mutable_data_ptr<std::uint8_t>(),
        scratch.mutable_data_ptr<std::uint16_t>(), headers.mutable_data_ptr<std::uint8_t>(),
        counts.mutable_data_ptr<std::int64_t>(), cells, static_cast<int>(group),
        c10::cuda::getCurrentCUDAStream(values.get_device()).stream()
    );
    TORCH_CHECK(!validate_values || counts.item<std::int64_t>() == 0,
        "dyadic source requires finite BF16 values");
    return result;
}

Result encode_meta(const at::Tensor& values, std::int64_t group, bool)
{
    validate(values, group);
    return allocate(values, group);
}

} // namespace

TORCH_LIBRARY_FRAGMENT(tensor_inference_engine, module)
{
    module.def("dyadic_source_encode(Tensor values, int group=32, bool validate_values=True) -> "
               "(Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(tensor_inference_engine, CUDA, module)
{
    module.impl("dyadic_source_encode", encode_cuda);
}

TORCH_LIBRARY_IMPL(tensor_inference_engine, Meta, module)
{
    module.impl("dyadic_source_encode", encode_meta);
}
