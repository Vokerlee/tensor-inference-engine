# Binary quadratic choices under an upper bound

[Header](../include/tensor_inference_engine/binary_quadratic_block.hpp) ·
[Exhaustive comparison](../tests/binary_quadratic_block.cpp)

For 1 to 16 Boolean variables, supply signed 64-bit unary costs and
the upper triangle of a pair matrix. A set pays its selected unary
costs and every selected pair once. Bit i denotes variable i.
The caller owns both arrays. The const search uses its own stack.
The sum of absolute input costs must fit in a signed 64-bit integer.
A conservative overflow check rejects larger inputs before search.
The diagonal and lower triangle are ignored.

For each capacity k, return the cheapest set of **at most** k variables.
Break ties by fewer variables and then the smaller unsigned mask.
The empty set costs zero. An exact-cardinality problem, a lower bound
on usage or a shared constraint outside this block requires a separate
argument. For independent blocks with a common upper bound, combine
the returned costs by splitting capacity between blocks.

## Safe exclusions

The marginal cost of retaining i in a set is its unary cost plus
the interactions with the other selected variables. An optimal set
under the stated tie rule has a strictly negative marginal for every
member. Otherwise dropping a member improves cost or uses fewer slots.

- The unary cost plus all negative incident interactions bounds the
  marginal from below. A nonnegative bound excludes the variable.
- If j must also be selected, add the positive part of the i,j cost to
  the bound. A nonnegative bound at either endpoint excludes that pair.
- During increasing-index enumeration the lower indices are fixed.
  Combine their exact contribution with all negative interactions to
  higher indices. A nonnegative result excludes the entire continuation
  containing that variable.

The exclusions retain the preferred optimum for every upper bound.
The visit counter includes the empty set. All 2^N sets remain possible,
for example when every unary cost is negative and pair costs vanish.
The method supplies no guarantee for rounded versions of real costs
unless the caller also bounds the rounding error.
