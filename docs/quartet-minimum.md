# Minimizing a quadratic over four integer coordinates

[Operator map](README.md) · [Header](../include/tensor_inference_engine/quartet_minimum.hpp) · [Independent enumeration](../tests/quartet_minimum.cpp)

For a fixed symmetric matrix Q and field b, select a code z minimizing
zᵀQz + 2bᵀz. The caller supplies four coordinates, the lower triangle
of Q and b. The result is a code and its cost, with lexicographically
smallest code breaking equal-cost ties.

- `dense<L,H>()` admits every integer vector in [L,H]⁴.
- `sparse<K>()` stores exactly two positions with integer values in
  [−K,K]. Zero is representable, so at most two values are nonzero.
- For a union of these domains take the less costly result, provided
  both scores use common units and include the same constant.

Fix all but the last free coordinate u. Its remaining cost is
q u² + 2 h u plus a constant. For q > 0 round −h/q to the nearest
integer, breaking a tie downwards, and clip to the allowed range.
For q = 0 choose the better endpoint. This leaves 343 trials instead
of 2,401 for [−3,3]⁴ and 90 instead of 1,350 for two positions
in [−7,7]. This reduction is exact in real arithmetic for a fixed
field. Coupling several quartets requires updating their fields, and
repeated local minimization can stop at a nonglobal solution.

## Host contract

Use C++20. Call `check()` after setting coefficients. It rejects
negative diagonal entries, infinities and NaNs among the used inputs.
Bounds must be integers in [−127,127]. Use finite scales that keep
intermediates in range. Binary64 arithmetic is subject to roundoff
near ties. No storage is retained and independent calls can execute
concurrently. The host test checks all candidates on 513 instances
with exact small integral scores, including zero diagonals, ties and
indefinite matrices.

```sh
g++ -std=c++20 -O3 -Iinclude tests/quartet_minimum.cpp -o check
./check
```
