# Tiled search on four finite domains

Choose one option in each of four sets, minimizing four unary costs and
all six pair costs. This primitive assumes finite signed integer costs.
It returns minima for contiguous intervals of the Cartesian product.
It does not choose how to group options or which intervals to schedule.

## Packing

Concatenate boxes, each a sequence of signed 64-bit words.

1. Four positive sizes, an opaque tag and a word count including this
   header. Each size fits 16 bits and the product fits 32 bits.
2. One list per domain, in order. Interleave original option id and cost.
   IDs strictly increase within a domain. Only the host needs the IDs.
3. Six adjacent row-major tables for pairs 01, 02, 03, 12, 13 and 23.
   The second index varies fastest. Absolute costs must not exceed
   `INT64_MAX / 11`. A constant offset can be applied by the caller.

Use `partition` on immutable host data. A nonzero tile length limits
the number of assignments per block. Invalid sizes, lengths, order or
costs raise exceptions. The result is a list of nonoverlapping descriptors
with word offsets and box-local rank intervals. An empty input is legal.

## Execution

Transfer the validated words and descriptors to the device and allocate
one result per tile. The launch function accepts borrowed device buffers
on the selected stream. It returns launch status and does not synchronize.
Keep inputs unchanged and outputs alive through completion. Each block
has 128 threads. Lanes evaluate strided ranks, with the last domain
varying fastest, and compare (cost, rank) lexicographically. Warp shuffles
and four shared minima produce one winner per tile. IDs preserve the same
tie order. The caller must merge tile winners by box. For comparisons
across boxes first recover original IDs and any constant offsets.
The memory requirement is linear in packed words and tile descriptors.
Account separately for construction, transfers in both directions,
launches, synchronization and the final reduction.

The host test compares rank decoding and lane evaluation against explicit
nested loops. Build it with assertions enabled. The CUDA test also runs
the reduction and checks the copied answers when launched on a CUDA host.
A successful compile provides no runtime verification.

```sh
g++ -std=c++20 -O3 -Iinclude -x c++ tests/pairwise_boxes.cu -o box-test
nvcc -std=c++20 -O3 -arch=sm_89 -Iinclude src/pairwise_boxes.cu tests/pairwise_boxes.cu -o box-cuda
```
