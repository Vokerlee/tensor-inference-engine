# Minimum of a pair of signed choices

[Operator map](README.md) · [Host interface](../include/tensor_inference_engine/signed_pair.hpp) · [Enumeration test](../tests/signed_pair.cpp)

Each endpoint chooses one of N directions and a sign. Labels 0 through
N−1 denote positive signs. The complementary label is 2N−1 minus the
original label. This representation applies when two choices are
reflections about a common center and their interaction is bilinear
after centering. A general pair table need not have this structure.

For directions i, j and signs s, t in {−1, +1}, the objective is

    baseA[i] + baseB[j] + s fieldA[i] + t fieldB[j] + s t edge[i][j].

At fixed sign product p = s t, substitute t = p s. Minimizing over s
replaces the two field terms by −|fieldA[i] + p fieldB[j]|. Check both
products. A zero combined field permits both signs. The positive left
sign wins this tie, since it has the smaller label. The overall result
uses lexicographic order on cost, left label and right label.

There are N² edge coefficients instead of 4N² explicit entries. The
unary bases and fields hold 2N entries per endpoint. There is no saving
in the unary representation. This operation optimizes one pair with
all external contributions already incorporated in its fields. It
provides no global guarantee for a graph of such pairs.

## Contract

Use C++20 with 1 ≤ N ≤ 256. Inputs are caller-owned fixed-size arrays.
The function reads them synchronously and returns an owned result.
All coefficients are signed 64-bit integers in [−limit, limit], with
limit equal to the positive maximum divided by eight. The checked
entry point throws `std::out_of_range` outside that interval. Each sum
has magnitude at most five times the limit. The caller must enforce
this same bound before using `minimumCostUnchecked`, which returns
only a cost and omits the validation pass. Use an expanded table for
arbitrary costs, or a wider arithmetic implementation if the bound
cannot be established.

[Host checks](../.github/workflows/signed-pair.yml) compare both entry
points with all label pairs under GCC and Clang, including zero costs,
ties, large signed values and rejection at the range boundary.
