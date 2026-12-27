# Operator map

Choose the numerical contract first. The header defines the callable interface.
The implementation and tests identify the arithmetic and supported layouts.
A CUDA duration alone establishes no timing result for another device.

| Decision and contract | Entry point | Implementation | Checks |
|---|---|---|---|
| [BF16 matrix product](gemm.md) | [gemm](../include/tensor_inference_engine/gemm.hpp) | [CUDA](../src/gemm.cu) | [native](../tests/gemm_native.cu) |
| [FP32 accumulation order](ordered-gemm.md) | [ordered_gemm](../include/tensor_inference_engine/ordered_gemm.hpp) | [CUDA](../src/ordered_gemm.cu) | [orders](../tests/test_ordered_gemm_cuda.py) |
| [Directed error observations](observation.md) | [observation](../include/tensor_inference_engine/observation.hpp) | [CUDA](../src/observation.cu) | [bounds](../tests/test_observation_cuda.py) |
| [Masks, preparation and precision](selection-reference.md) | [selection](../include/tensor_inference_engine/selection.hpp) | [reference](../src/selection_reference.py), [selection](../src/selection.cu), [preparation](../src/preparation.cu), [precision](../src/precision.cu) | [reference](../tests/test_selection_reference.py), [masks](../tests/test_selection_cuda.py), [precision](../tests/test_precision_cuda.py) |
| [Bounded reduction segments](integer-segments.md) | [planner](../include/tensor_inference_engine/integer_segments.hpp), [CUDA interface](../include/tensor_inference_engine/integer_segments_cuda.hpp) | [CUDA](../src/integer_segments.cu) | [planner](../tests/integer_segments.cpp), [CUDA](../tests/integer_segments_cuda.cu) |
| [Plane rounding and shifts](plane-rounding.md) | [rounding](../include/tensor_inference_engine/plane_rounding.hpp) | [planes](../src/plane_rounding.cu), [shifts](../src/plane_shift_rounding.cu) | [native](../tests/plane_rounding_native.cu), [planes](../tests/test_plane_rounding_cuda.py), [shifts](../tests/test_plane_shift_rounding_cuda.py) |
| [Source encoding](dyadic-source.md) | [encode](../include/tensor_inference_engine/dyadic_source.hpp) | [CUDA](../src/dyadic_source.cu) | See the contract for supported grids |
| [Indexed reconstruction](dyadic-gather.md) | [gather](../include/tensor_inference_engine/dyadic_gather.hpp) | [CUDA](../src/dyadic_gather.cu) | Check receiver grid and cell alignment |
| [Row-local feedback](source-feedback.md) | [feedback](../include/tensor_inference_engine/source_feedback.hpp) | [CUDA](../src/source_feedback.cu) | [carry](../tests/test_source_feedback_cuda.py) |
| [Minimize three pairwise tables](triangle-search.md) | [TriangleSearch](../include/tensor_inference_engine/triangle_search.hpp) | C++20 host header | [enumeration](../tests/triangle_search.cpp) |
| [Minimum of signed choices](signed-pair.md) | [SignedPair](../include/tensor_inference_engine/signed_pair.hpp) | C++20 host header | [enumeration](../tests/signed_pair.cpp) |
| [Binary choices by capacity](binary-quadratic-block.md) | [BinaryQuadraticBlock](../include/tensor_inference_engine/binary_quadratic_block.hpp) | C++20 host header | [enumeration](../tests/binary_quadratic_block.cpp) |
| [Minimum over four integer coordinates](quartet-minimum.md) | [QuartetMinimum](../include/tensor_inference_engine/quartet_minimum.hpp) | C++20 host header | [enumeration](../tests/quartet_minimum.cpp) |
| [Scaled groups of 64](scaled-dot64.md) | [ScaledDot64](../include/tensor_inference_engine/scaled_dot64.hpp) | C++20 AVX2 and FMA | [reference](../tests/scaled_dot64.cpp) |
| [Minimize packed pair costs](pairwise-boxes.md) | [rank and lane](../include/tensor_inference_engine/pairwise_boxes.hpp), [launch](../include/tensor_inference_engine/pairwise_boxes_cuda.hpp) | [CUDA](../src/pairwise_boxes.cu) | [host and device](../tests/pairwise_boxes.cu) |
| [Indexed binary costs](indexed-factors.md) | [indexed factors](../include/tensor_inference_engine/indexed_factors.hpp) | [CUDA](../include/tensor_inference_engine/indexed_factors.cuh), [block minimum](../include/tensor_inference_engine/box_minimum.cuh) | [lane checks](../tests/indexed_factors.cu) |
| [Torch adapter](torch.md) | [registration](../src/torch.cpp) | Optional translation units in [src](../src/) | [Torch](../tests/test_torch.py), [toolchain](../tests/cuda_smoke.cu) |

## Maintaining the map

For a new primitive, specify inputs, validity and ownership, arithmetic,
output, fallback and what the implementation does not guarantee. Keep
the interface independent of individual models. Include a reference or
boundary test and add the contract, header, kernel and checks to one row.
Update an existing row if its contract changes. Stage new paths, then run
`python3 scripts/check_operator_map.py`. This checks navigation only.
Follow the linked test instructions for behavior changes.
