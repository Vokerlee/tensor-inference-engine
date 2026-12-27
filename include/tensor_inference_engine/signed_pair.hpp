#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace tensor_inference_engine {

// Labels 0..N-1 select positive directions. The complement of label a
// is 2*N-1-a. Direction costs are invariant under sign reversal.
template<std::size_t N>
struct SignedPair {
    static_assert(N > 0 && N <= 256);
    using Cost = std::int64_t;
    using Axis = std::array<Cost, N>;
    using Edge = std::array<Axis, N>;
    static constexpr Cost limit = std::numeric_limits<Cost>::max() / 8;

    struct Unary {
        Axis base{};
        Axis field{};
    };

    struct Result {
        Cost cost = std::numeric_limits<Cost>::max();
        std::size_t left = 0;
        std::size_t right = 0;

        bool operator==(const Result&) const = default;
    };

    static constexpr std::size_t complement(std::size_t label) noexcept
    {
        return 2 * N - 1 - label;
    }

    static constexpr std::size_t axis(std::size_t label) noexcept
    {
        return label < N ? label : complement(label);
    }

    static constexpr Cost sign(std::size_t label) noexcept { return label < N ? 1 : -1; }

    // For repeated calls the caller can validate the coefficient bounds
    // once for a whole collection. Every intermediate fits for |c| <= limit.
    static Cost minimumCostUnchecked(const Unary& a, const Unary& b, const Edge& edge) noexcept
    {
        Cost best = std::numeric_limits<Cost>::max();
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = 0; j < N; ++j) {
                const auto aligned = edge[i][j] - magnitude(a.field[i] + b.field[j]);
                const auto opposed = -edge[i][j] - magnitude(a.field[i] - b.field[j]);
                const auto cost = a.base[i] + b.base[j] + (aligned < opposed ? aligned : opposed);
                if (cost < best)
                    best = cost;
            }
        return best;
    }

    static Result minimize(const Unary& a, const Unary& b, const Edge& edge)
    {
        for (const auto* row : {&a.base, &a.field, &b.base, &b.field})
            validate(*row);
        for (const auto& row : edge)
            validate(row);

        Result best;
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = 0; j < N; ++j)
                for (Cost product : {Cost{1}, Cost{-1}}) {
                    const auto field = a.field[i] + product * b.field[j];
                    const Cost s = field > 0 ? -1 : 1;
                    const auto left = s > 0 ? i : complement(i);
                    const auto right = s * product > 0 ? j : complement(j);
                    const auto cost =
                        a.base[i] + b.base[j] + product * edge[i][j] - magnitude(field);
                    if (std::tie(cost, left, right) < std::tie(best.cost, best.left, best.right))
                        best = {cost, left, right};
                }
        return best;
    }

private:
    static constexpr Cost magnitude(Cost value) noexcept { return value < 0 ? -value : value; }

    static void validate(const Axis& row)
    {
        for (auto v : row)
            if (v < -limit || v > limit)
                throw std::out_of_range("signed pair cost exceeds bound");
    }
};

} // namespace tensor_inference_engine
