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

## Upper triangular factors

Use `TriangularQuartet::minimum<Dense, Wide>()` if the cost already
has the form ‖xᵀU − t‖² with U upper triangular and positive diagonal.
The feasible codes are the union of [−Dense,Dense]⁴ and vectors in
[−Wide,Wide]⁴ with at most two nonzero entries. The search visits a
shared prefix only once. After two nonzeros the next coefficient must
stay in the dense range if the prefix is dense, and must vanish otherwise.

Coordinate i fixes residual i permanently. Its square and all preceding
squares lower-bound every extension. Start at the nearest allowed integer
and explore both directions until the partial cost strictly exceeds the
best full cost. On either side further steps cannot improve this bound.
Keep ties for lexicographic comparison. Worst-case search can visit the
whole feasible set. The optional third template parameter counts attempted
prefixes and fully evaluated leaves that survive the bound.

Check the input first. The upper triangle and target must be finite.
Use ordinary nearest rounding and magnitudes that keep intermediates
finite. Tests compare against all 3,393 distinct vectors for (3,7) on
257 integral problems including ties and ill-conditioned factors.
This search certifies one four-coordinate minimization only.

### Magnitude budget

The optional fourth template argument limits the sum of absolute
coordinate values. With a spent sum S and budget B, intersect the
next range with [−(B−S),B−S]. Every such prefix has a feasible
zero extension. The default B = 4 × Wide leaves the original set
unchanged. For example, `minimum<8,8,false,8>()` searches the 3,649
integer points in the closed four-dimensional unit ball of the
one-norm scaled by eight. Setting Dense to zero removes all vectors
with more than two nonzero entries. The tests also enumerate these
two domains independently.
