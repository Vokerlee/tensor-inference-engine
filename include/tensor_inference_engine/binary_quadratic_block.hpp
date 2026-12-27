#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace tensor_inference_engine {

// Compute the minimum binary quadratic value for each upper bound on
// the number of selected coordinates. Only the strict upper triangle
// stores interactions. Every edge contributes once.
template<unsigned N>
struct BinaryQuadraticBlock {
    static_assert(1 <= N && N <= 16);
    using Cost = std::int64_t;
    using Mask = std::uint32_t;
    using Vector = std::array<Cost, N>;

    struct Choice {
        Cost cost{};
        Mask mask{};

        bool better(const Choice& other) const noexcept
        {
            if (cost != other.cost)
                return cost < other.cost;
            if (std::popcount(mask) != std::popcount(other.mask))
                return std::popcount(mask) < std::popcount(other.mask);
            return mask < other.mask;
        }
    };

    struct Result {
        std::array<Choice, N + 1> best{};
        unsigned visited{};
    };

    Vector unary{};
    std::array<Vector, N> pair{};

    Result minimize() const
    {
        checkRange();
        Vector floor = unary;
        Vector tail{};
        Mask active = 0;
        std::array<Mask, N> conflict{};
        for (unsigned i = 0; i < N; ++i) {
            for (unsigned j = i + 1; j < N; ++j) {
                const Cost saving = std::min<Cost>(0, pair[i][j]);
                tail[i] += saving;
                floor[j] += saving;
            }
            floor[i] += tail[i];
            if (floor[i] < 0)
                active |= Mask{1} << i;
        }
        // If both i and j are set, the marginal floor of either
        // includes the entire positive part of their pair cost.
        for (unsigned i = 0; i < N; ++i) {
            for (unsigned j = i + 1; j < N; ++j) {
                if (std::max(floor[i], floor[j]) + std::max<Cost>(0, pair[i][j]) >= 0)
                    conflict[i] |= Mask{1} << j;
            }
        }
        Result result{};
        visit(result, tail, conflict, {}, 0, active);
        // Smaller sets are feasible for every larger capacity.
        for (unsigned k = 1; k <= N; ++k)
            if (result.best[k - 1].better(result.best[k]))
                result.best[k] = result.best[k - 1];
        return result;
    }

private:
    void checkRange() const
    {
        Cost room = std::numeric_limits<Cost>::max();
        auto charge = [&room](Cost x) {
            if (x > room || x < -room)
                throw std::overflow_error("binary quadratic objective outside signed range");
            room -= x < 0 ? -x : x;
        };
        for (unsigned i = 0; i < N; ++i) {
            charge(unary[i]);
            for (unsigned j = i + 1; j < N; ++j)
                charge(pair[i][j]);
        }
    }

    void visit(Result& result, const Vector& tail, const std::array<Mask, N>& conflict,
        Choice chosen, unsigned count, Mask available) const noexcept
    {
        ++result.visited;
        if (chosen.better(result.best[count]))
            result.best[count] = chosen;
        while (available) {
            const unsigned next = std::countr_zero(available);
            available &= available - 1;
            Cost change = unary[next];
            for (Mask prior = chosen.mask; prior; prior &= prior - 1)
                change += pair[std::countr_zero(prior)][next];
            // All future indices are larger. Even taking every
            // negative outgoing interaction cannot rescue this bit.
            if (change + tail[next] >= 0)
                continue;
            const Mask extended = chosen.mask | (Mask{1} << next);
            visit(result, tail, conflict, {chosen.cost + change, extended}, count + 1,
                available & ~conflict[next]);
        }
    }
};

} // namespace tensor_inference_engine
