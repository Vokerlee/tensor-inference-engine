#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tensor_inference_engine {

// Conditional minimization of z^T Q z + 2 b^T z, using the lower triangle.
struct QuartetMinimum {
    using Vector = std::array<double, 4>;
    using Matrix = std::array<Vector, 4>;
    using Code = std::array<int, 4>;

    struct Result {
        Code code{};
        double cost = std::numeric_limits<double>::infinity();

        void consider(const Code& x, double score) noexcept
        {
            if (score < cost || (score == cost && x < code)) {
                cost = score;
                code = x;
            }
        }
    };

    Matrix q;
    Vector b;

    // Check once per quartet. The caller must bound all intermediate products.
    void check() const
    {
        for (int i = 0; i < 4; ++i) {
            if (!(q[i][i] >= 0) || !std::isfinite(b[i]))
                throw std::invalid_argument("invalid quartet field or negative curvature");
            for (int j = 0; j <= i; ++j)
                if (!std::isfinite(q[i][j]))
                    throw std::invalid_argument("nonfinite quartet coefficient");
        }
    }

    // Minimize the last univariate quadratic on a bounded integer interval.
    // In a tie the smaller code wins. A zero diagonal gives a linear cost.
    static int last(double curvature, double field, int low, int high) noexcept
    {
        if (curvature == 0)
            return field >= 0 ? low : high;
        if (field >= -curvature * low)
            return low;
        if (field <= -curvature * high)
            return high;
        return static_cast<int>(std::ceil(-field / curvature - .5));
    }

    template<int Low, int High>
    Result dense() const noexcept
    {
        static_assert(-127 <= Low && Low <= High && High <= 127);
        Result best;
        for (int a = Low; a <= High; ++a) {
            double ca = a * (a * q[0][0] + 2 * b[0]);
            for (int d = Low; d <= High; ++d) {
                double cd = ca + d * (d * q[1][1] + 2 * (b[1] + a * q[1][0]));
                double l2 = b[2] + a * q[2][0] + d * q[2][1];
                double l3 = b[3] + a * q[3][0] + d * q[3][1];
                for (int e = Low; e <= High; ++e) {
                    double ce = cd + e * (e * q[2][2] + 2 * l2);
                    double field = l3 + e * q[3][2];
                    int f = last(q[3][3], field, Low, High);
                    best.consider({a, d, e, f}, ce + f * (f * q[3][3] + 2 * field));
                }
            }
        }
        return best;
    }

    // Two stored positions, possibly with zero-valued codes.
    template<int Limit>
    Result sparse() const noexcept
    {
        static_assert(0 < Limit && Limit <= 127);
        Result best;
        for (int i = 0; i < 3; ++i)
            for (int j = i + 1; j < 4; ++j)
                for (int a = -Limit; a <= Limit; ++a) {
                    double field = b[j] + a * q[j][i];
                    int d = last(q[j][j], field, -Limit, Limit);
                    double score = a * (a * q[i][i] + 2 * b[i]) + d * (d * q[j][j] + 2 * field);
                    Code x{};
                    x[i] = a;
                    x[j] = d;
                    best.consider(x, score);
                }
        return best;
    }
};

// Minimize ||x^T U - target||^2 for an upper triangular factor, over
// the union of a dense box and a wider box with at most two nonzeros.
struct TriangularQuartet {
    using Code = QuartetMinimum::Code;
    using Result = QuartetMinimum::Result;
    QuartetMinimum::Matrix upper{};
    QuartetMinimum::Vector target{};

    void check() const
    {
        for (int i = 0; i < 4; ++i) {
            if (!(upper[i][i] > 0) || !std::isfinite(target[i]))
                throw std::invalid_argument("invalid triangular diagonal or target");
            for (int j = i; j < 4; ++j)
                if (!std::isfinite(upper[i][j]))
                    throw std::invalid_argument("nonfinite triangular coefficient");
        }
    }

    struct Search {
        Result best;
        unsigned prefixes = 0;
        unsigned leaves = 0;
    };

    template<int Dense, int Wide, bool Count = false, int Budget = 4 * Wide>
    Search minimum() const noexcept
    {
        static_assert(0 <= Dense && Dense <= Wide && Wide <= 127 && Budget >= 0);
        Code x{};
        Search search;
        extend<0, Dense, Wide, Count, Budget>(x, 0, false, 0, 0., search);
        return search;
    }

private:
    template<int I, int Dense, int Wide, bool Count, int Budget>
    void extend(Code& x, int nonzero, bool outside, int used, double prefix,
        Search& search) const noexcept
    {
        // A wide entry commits the final vector to at most two nonzeros.
        // Once two slots are occupied, only dense entries or zero remain.
        const int box = nonzero < 2 ? Wide : (outside ? 0 : Dense);
        // Every prefix within the magnitude budget can be completed by zeros.
        const int radius = Budget >= 4 * Wide ? box : std::min(box, Budget - used);
        double value = target[I];
        for (int j = 0; j < I; ++j)
            value -= upper[j][I] * x[j];
        const double diagonal = upper[I][I];
        const int center = static_cast<int>(std::nearbyint(std::clamp(value / diagonal,
            -double(radius), double(radius))));

        auto visit = [&](int v) {
            if constexpr (Count)
                ++search.prefixes;
            const double residual = value - v * diagonal;
            const double cost = prefix + residual * residual;
            if (cost > search.best.cost)
                return false;
            x[I] = v;
            if constexpr (I == 3) {
                if constexpr (Count)
                    ++search.leaves;
                search.best.consider(x, cost);
            } else {
                extend<I + 1, Dense, Wide, Count, Budget>(x, nonzero + (v != 0),
                    outside || std::abs(v) > Dense, used + std::abs(v), cost, search);
            }
            return true;
        };
        // Outward steps on each side have nondecreasing residual magnitude.
        // Keep equality so a tied, lexicographically smaller code can win.
        visit(center);
        for (int v = center - 1; v >= -radius && visit(v); --v) { }
        for (int v = center + 1; v <= radius && visit(v); ++v) { }
    }
};

} // namespace tensor_inference_engine
