# Packed dyadic source cells

`encode_dyadic_source` is a generic allocation-free CUDA entry point for
contiguous BF16 cells. The optional Torch C++ adapter exposes
`tensor_inference_engine::dyadic_source_encode` for contiguous `[M,C]` tensors.
It returns INT8 codes, packed continuation bytes, globally packed range
headers and a one-element INT64 invalid-value counter. Python numerical
oracles and model experiments belong in the experiment repository.

Each cell contains16,32,64,128 or256 adjacent values. C must be positive
and divisible by that size; M may be zero. Codes use the smallest containing
power-of-two scale with symmetric limit127. A stored continuation bit retains
the rounding direction needed by ties-to-even rounding on a coarser dyadic
grid. This is rounding information, not lossless BF16 storage or a format
for arbitrary floating-point consumers. Receiving regroup/recode remains
a separate operation; this API implements source encoding only.

Headers classify finite BF16 maxima for containing symmetric power-of-two
scales with widths2 through8. Zero is class0; nonzero classes are integers
8 through2095, with some class values unused. For header h>0 and width b,
its scale exponent is `(h>>3)-134-(b-2)+((h&7)>=b-1)`. Taking the maximum
class over complete cells preserves that declared family of range decisions.
This does not recover the original maximum or arbitrary linear scales.

Two headers occupy three bytes globally, with the first in the low12 bits.
An odd final header is paired with zero. Continuation values occupy one bit
each, least-significant bit first within each byte. There is no padding per
pixel row in the header stream. The C++ caller supplies a uint16 scratch
entry per cell, separate from the final packed representation. Scratch is
not counted as persistent payload and still has an allocation/traffic cost.

All value operations use integer BF16 fields, comparisons, shifts and
round-to-even rules. Subnormal inputs therefore do not depend on floating
point flush-to-zero, approximate division or logarithms. A reduction finds
the maximum encoded magnitude; a second small kernel packs header pairs.
Nonfinite words increment the invalid counter and deterministically encode
as zero. The counter resets on the caller's current stream for every call.

The Torch adapter validates shape, dtype and inference-only use. Its default
value validation reads the counter and synchronizes; nonfinite values raise
an error. Setting `validate_values=False` defers that check to the caller
and supports CUDA Graph capture. Deferred outputs must not be accepted
without checking the counter. Meta dispatch allocates the same shapes.

Validation compares complete code/side/header bytes with an independent
CPU FP64 oracle, including every finite BF16 word as a cell maximum, mixed
scales/signs, exact ties, global odd header packing, strict/deferred invalid
handling, streams, graphs and empty/meta shapes. These are implementation
correctness checks, not hardware-cycle, memory-energy or neural-quality
measurements. The implementation uses two kernels and transient header
storage; a banked hardware pipeline requires its own cost analysis.
