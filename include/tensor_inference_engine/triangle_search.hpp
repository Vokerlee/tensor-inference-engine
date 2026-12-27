#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace tensor_inference_engine {

// Sum of a prefix term and three pairwise tables. Last index varies fastest.
struct TriangleCosts {
    using Cost = std::int64_t;
    std::span<const Cost> prefix;
    std::span<const Cost> left;
    std::span<const Cost> right;
    std::span<const Cost> link;
    std::size_t rows;
    std::size_t columns;
};

struct TriangleMinimum {
    TriangleCosts::Cost cost = std::numeric_limits<TriangleCosts::Cost>::max();
    std::size_t x = 0, y = 0, z = 0;

    auto key() const { return std::tie(cost, x, y, z); }
};

struct TriangleSearch {
    using Cost = TriangleCosts::Cost;
    // Signed integer costs only. Every intermediate uses at most eight input
    // magnitudes, even when both sets of offsets have opposite signs.
    static constexpr Cost limit = std::numeric_limits<Cost>::max() / 8;

    explicit TriangleSearch(TriangleCosts t)
        : terms(t)
    {
        auto check = [](auto data, std::size_t rows, std::size_t columns) {
            if (!rows || !columns || data.size() / rows != columns || data.size() % rows)
                throw std::invalid_argument("Invalid cost table shape");
            for (auto v : data)
                if (v < -limit || v > limit)
                    throw std::out_of_range("Cost outside the exact summation range");
        };
        check(t.prefix, 1, t.prefix.size());
        check(t.left, t.prefix.size(), t.rows);
        check(t.right, t.prefix.size(), t.columns);
        check(t.link, t.rows, t.columns);

        column_offset.assign(t.columns, limit);
        row_offset.assign(t.rows, 2 * limit);
        for (std::size_t i = 0; i < t.link.size(); i++) {
            auto& base = column_offset[i % t.columns];
            base = std::min(base, t.link[i]);
        }
        for (std::size_t y = 0; y < t.rows; y++)
            for (std::size_t z = 0; z < t.columns; z++)
                row_offset[y] =
                    std::min(row_offset[y], t.link[y * t.columns + z] - column_offset[z]);
    }

    // Prefix ranges are independent. Reduce by key(), not by arrival order.
    TriangleMinimum solve(std::size_t first, std::size_t end,
        std::size_t* scanned_rows = nullptr) const
    {
        if (first >= end || end > terms.prefix.size())
            throw std::out_of_range("Invalid prefix interval");
        TriangleMinimum best;
        std::size_t scanned = 0;
        for (auto x = first; x < end; x++) {
            const Cost* right = terms.right.data() + x * terms.columns;
            Cost lower = 2 * limit;
            for (std::size_t z = 0; z < terms.columns; z++)
                lower = std::min(lower, right[z] + column_offset[z]);

            for (std::size_t y = 0; y < terms.rows; y++) {
                const auto base = terms.prefix[x] + terms.left[x * terms.rows + y];
                // Traversal in key order makes a tie with an earlier row safe to prune.
                if (base + row_offset[y] + lower >= best.cost)
                    continue;
                ++scanned;
                const Cost* link = terms.link.data() + y * terms.columns;
                Cost value = 2 * limit;
                for (std::size_t z = 0; z < terms.columns; z++)
                    value = std::min(value, right[z] + link[z]);
                if (base + value < best.cost) {
                    std::size_t z = 0;
                    while (right[z] + link[z] != value)
                        ++z;
                    best = {base + value, x, y, z};
                }
            }
        }
        if (scanned_rows)
            *scanned_rows = scanned;
        return best;
    }

private:
    TriangleCosts terms;
    std::vector<Cost> row_offset;
    std::vector<Cost> column_offset;
};

} // namespace tensor_inference_engine
