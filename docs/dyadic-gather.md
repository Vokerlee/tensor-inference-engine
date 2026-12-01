# Indexed dyadic-source gathering

`gather_dyadic_source` gathers complete encoded source cells and returns the
same symmetric INT6/7/8 codes as direct nearest-even rounding of the original
BF16 values on the declared receiver grid. It uses the packed format from
[dyadic source encoding](dyadic-source.md): INT8 source codes, one continuation
bit per value and globally paired 12-bit range classes. It does not reconstruct
the original values for arbitrary arithmetic.

The generic C++ interface is independent of models and tensor operators.
`indices` contains `columns/group` cell IDs per row. Each ID selects a complete
contiguous source cell; `-1` supplies an implicit zero cell. Receiver columns
are a positive multiple of K128 or K256; the source group must divide K.
Groups16/32/64/128/256 and target widths6/7/8 are supported. Output contains
`rows*columns` INT8 codes and `rows*(columns/K)` INT32 binary exponents.

Each CUDA block handles one receiver row/K group. Cell headers determine a
common containing exponent; integer shifts and the stored continuation bit
reproduce direct rounding without double-rounding ambiguity. The routine uses
no matrix multiplication and no floating-point value arithmetic. Logical work
includes index/header reads, a range reduction and code/continuation gathering;
these are implementation costs, not free hardware operations.

The optional Torch C++ adapter registers:

```text
dyadic_source_gather(codes, continuation, headers, cell_indices,
                    group=32, block=256, bits=8, validate_input=True)
    -> (receiver_codes, receiver_exponents, invalid_count)
```

Source arrays are flat contiguous CUDA tensors with INT8/UINT8/UINT8 dtypes;
`cell_indices` is contiguous INT64 `[rows,cells_per_row]` on the same device.
Each INT64 index occupies eight bytes in this research interface. A later
structured address generator cannot be assumed to have that same traffic.
The Meta implementation returns matching shapes; zero output rows and empty
sources with exclusively zero-sentinel indices are supported.

Invalid referenced indices, range classes and disallowed codes are counted
and replaced with zero. Strict validation checks the count and synchronizes;
deferred validation supports CUDA Graphs and requires inspecting the returned
count before accepting output. The count resets on the current stream on each
call. Format coherence is an encoder precondition: this routine does not prove
that arbitrary supplied codes/headers describe a real BF16 source cell.

The implementation is a reusable numerical backend. It does not implement a
convolution address generator, persistent cache policy, bank schedule, physical
array mode or target timing/energy model. Tests and complete-model integration
belong to consumers of this low-level interface.
