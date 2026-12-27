# Exact minimum of three pairwise cost tables

Select one triple of indices that minimizes
`P[x] + L[x,y] + R[x,z] + D[y,z]`. All four terms are signed 64-bit
integers with absolute value at most `INT64_MAX / 8`. Inputs are borrowed
contiguous row-major arrays and must remain unchanged for the lifetime
of the search. Extents must be positive. Invalid shapes or intervals and
out-of-range costs raise exceptions. There is no infinity sentinel.

Let `c[z] = min_y D[y,z]` and `r[y] = min_z (D[y,z] - c[z])`.
Then `D[y,z] >= r[y] + c[z]` entry by entry. For a fixed prefix x, a
single minimum over `R[x,z] + c[z]` bounds every remaining row after
adding its left cost, prefix and row offset. A row is skipped only if
it cannot improve the current result. The inner minimum over z still
uses the original entries. Negative terms are allowed.

Results use the lexicographically smallest (x,y,z) on a tie. Search
disjoint nonempty half-open x intervals in parallel and reduce their
answers by `key()`. Independent incumbents may increase work. Each
worker can supply its own optional count of rows scanned in full.
A full scan is possible. Preparation takes O(XY + XZ + YZ) work and
O(Y + Z) owned storage. The worst-case search takes O(XYZ) work.
This certifies the supplied integer cost only. Any real-to-integer
conversion or relationship to a downstream error is caller-owned.

Run the host checks with assertions enabled in a C++20 checkout.

```sh
c++ -std=c++20 -O3 -Iinclude tests/triangle_search.cpp -o /tmp/triangle-search
/tmp/triangle-search
```
