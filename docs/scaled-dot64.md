# Scaled integer dot products with groups of 64

[Operator map](README.md) · [AVX2 implementation](../include/tensor_inference_engine/scaled_dot64.hpp) · [Reference checks](../tests/scaled_dot64.cpp)

The AVX2 block has eight output rows. The AVX-512 VNNI block
`ScaledDot64Wide` has sixteen. Each row holds one signed integer
64-vector and FP32 scale for each of G reduction groups. For sample
i and row j, initialize the output to bias[j]. For g = 0 through G−1,
compute the exact integer sum

    d = sum over k of (input[offset[g] + 64*i + k] − zero) * w[g,j,k].

Multiply the input step by the weight scale in FP32, then use a fused
multiply-add with d and the running output. The order and rounding
are part of the interface. All samples share the step and zero point.

## Contract

- Compile for x86-64 with C++20, AVX2 and FMA. VNNI is selected at
  compile time if supported by the target. Dispatch only on a capable
  processor. There is no runtime feature check in this inner loop.
- Call `prepare` once per slice and row with 64 weights in [−7,7].
  The function copies them into caller-owned storage. Set every
  row before passing the block to `run`.
- Provide 1 to 8 samples (up to 12 in the wide variant) and at least 64 times that many readable
  unsigned bytes from each offset. The zero point is a byte. Use
  finite scales and biases. Provide one readable bias and one
  writable float per output row and sample at the given stride in floats,
  at least the block width. Output must not overlap any input. The caller
  validates all lengths, value ranges and address calculations.
- Intermediate two-product sums have magnitude at most 3,570. The
  saturating AVX2 instruction is exact under this bound. Both the
  full 64-term unsigned dot and its zero-point correction fit int32.
  All possible corrected sums are exactly representable in FP32.

The wide variant is only compiled when AVX-512 VNNI is enabled. Both
variants use the same per-lane arithmetic and different row packing.

The host test compares random and extremal inputs to scalar integer
arithmetic and ordered FP32 fused accumulation. It checks row strides,
unaligned inputs, three zero points, multiple sample counts and output
guards. The implementation owns no workspace after return.
