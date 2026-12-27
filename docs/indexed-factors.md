# Indexed binary costs

Use shared cost tables when legal choices have one partition of the bits
and evaluating the objective benefits from a different partition. This
path uses the same [block minimum](pairwise-boxes.md) as explicit boxes.
It assumes a finite unary and pairwise objective on binary indicators.
For an arbitrary cost table over entire masks, such a factorization may
not exist.

## Interface

The four fields concatenate option IDs from least to most significant,
using 1…16 bits each and at most 32 bits total. A packet holds a start
and count in the shared ID array per field, a caller-defined tag and
the product of the counts. Ranks advance field zero first. A slice gives
a packet index and a starting rank. Each slice must cover up to the
specified tile size or the end of the packet, whichever comes first.

Choose K dividing the total width, with 1 ≤ K ≤ 8. Slice the bit string
into C chunks of K bits, least significant first. Pack C vectors of
length 2^K with within-chunk costs followed by C(C−1)/2 row-major
tables of size 2^K by 2^K. Visit pairs in increasing first, then second,
chunk order. Only cross-chunk costs enter those pair tables. Every
term must lie between minus and plus the limit in the template. Each
binary unary or pair term belongs to one table, preserving the sum.
The selected chunk width trades reads per assignment against table size.

Use the host validator on untrusted inputs. It checks shapes, ranges,
slice starts and arithmetic limits. It leaves coverage to the scheduler.
The device view borrows validated arrays until stream completion.
Launch one block of 128 threads per slice. The returned Minimum.rank is
a tie key packing field zero at the **most** significant end, independent
of the rank order inside a packet. Compare (value,key) across all slices
of one tag. Results are partial if the input slices omit any required
assignments. The caller owns transfers, synchronization and final merging.

The [tests](../tests/indexed_factors.cu) check signed terms, all-tied
inputs, reordered IDs, strided lane evaluation and tail slices against
independent loops. The hosted check runs on CPU and compiles CUDA.
It does not establish performance or correctness of device execution.
