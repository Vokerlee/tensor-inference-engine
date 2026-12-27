#include "tensor_inference_engine/triangle_search.hpp"

#include <cassert>
#include <random>

using namespace tensor_inference_engine;

static void verify(TriangleCosts t)
{
    TriangleSearch search(t);
    TriangleMinimum expected;
    for (std::size_t x = 0; x < t.prefix.size(); x++)
        for (std::size_t y = 0; y < t.rows; y++)
            for (std::size_t z = 0; z < t.columns; z++) {
                const auto value = t.prefix[x] + t.left[x * t.rows + y] +
                    t.right[x * t.columns + z] + t.link[y * t.columns + z];
                TriangleMinimum candidate{value, x, y, z};
                if (candidate.key() < expected.key())
                    expected = candidate;
            }
    std::size_t count = 0;
    const auto full = search.solve(0, t.prefix.size(), &count);
    assert(count > 0 && count <= t.prefix.size() * t.rows);
    assert(full.key() == expected.key());
    TriangleMinimum by_parts;
    for (std::size_t i = t.prefix.size(); i-- > 0;) {
        const auto candidate = search.solve(i, i + 1);
        if (candidate.key() < by_parts.key())
            by_parts = candidate;
    }
    assert(by_parts.key() == expected.key());
}

int main()
{
    using Cost = TriangleCosts::Cost;
    std::mt19937 rng(375);
    for (unsigned i = 0; i < 300; i++) {
        const auto n = 1 + rng() % 11, m = 1 + rng() % 13, k = 1 + rng() % 17;
        auto fill = [&](auto size) {
            std::vector<Cost> table(size);
            for (auto& v : table)
                v = static_cast<Cost>(rng() % 11) - 5;
            return table;
        };
        const auto p = fill(n), l = fill(n * m), r = fill(n * k), t = fill(m * k);
        verify({p, l, r, t, m, k});
    }
    const Cost cap = TriangleSearch::limit;
    std::vector<Cost> data(4, cap);
    verify({data, data, data, std::span(data).first(1), 1, 1});
    data[2] = -cap;
    verify({data, data, data, std::span(data).first(1), 1, 1});
    try {
        verify({data, data, data, data, 1, 1});
        return 1;
    } catch (const std::invalid_argument&) {
    }
    data[1] = -cap - 1;
    try {
        verify({data, data, data, std::span(data).first(1), 1, 1});
        return 1;
    } catch (const std::out_of_range&) {
    }
}
