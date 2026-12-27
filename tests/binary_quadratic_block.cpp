#include <tensor_inference_engine/binary_quadratic_block.hpp>

#include <bit>
#include <cassert>
#include <iostream>
#include <limits>
#include <random>

using namespace tensor_inference_engine;

template<unsigned N>
void check(const BinaryQuadraticBlock<N>& b)
{
    using Choice = typename BinaryQuadraticBlock<N>::Choice;
    std::array<Choice, N + 1> expected{};
    for (unsigned bits = 0; bits < (1u << N); ++bits) {
        Choice current{0, bits};
        for (unsigned i = 0; i < N; ++i) {
            if (!(bits & (1u << i)))
                continue;
            current.cost += b.unary[i];
            for (unsigned j = i + 1; j < N; ++j)
                if (bits & (1u << j))
                    current.cost += b.pair[i][j];
        }
        for (unsigned k = std::popcount(bits); k <= N; ++k)
            if (current.better(expected[k]))
                expected[k] = current;
    }
    const auto result = b.minimize();
    for (unsigned k = 0; k <= N; ++k) {
        assert(result.best[k].mask == expected[k].mask);
        assert(result.best[k].cost == expected[k].cost);
    }
    assert(result.visited >= 1 && result.visited <= (1u << N));
}

int main()
{
    using Block = BinaryQuadraticBlock<9>;
    Block b{};
    assert(b.minimize().visited == 1);
    check(b);
    b.unary.fill(-3);
    check(b);
    assert(b.minimize().best[4].mask == 15);
    b.pair[0][1] = 4;
    check(b);
    b.unary.fill(2);
    b.pair[0][1] = -6;
    assert(b.minimize().best[2].mask == 3);
    assert(b.minimize().best[1].mask == 0);
    check(b);

    // Probe zero marginals, positive exclusions, negative synergies and ties.
    std::mt19937 engine(5429);
    for (int round = 0; round < 1024; ++round) {
        for (auto& u : b.unary)
            u = static_cast<int>(engine() % 13) - 6;
        for (auto& row : b.pair)
            for (auto& x : row)
                x = static_cast<int>(engine() % 9) - 4;
        check(b);
    }
    check(BinaryQuadraticBlock<1>{{-2}, {}});
    BinaryQuadraticBlock<16> full{};
    full.unary.fill(-1);
    check(full);
    b = {};
    b.unary[3] = -std::numeric_limits<Block::Cost>::max();
    check(b);
    b.unary[4] = -1;
    for (int attempt = 0; attempt < 2; ++attempt) {
        bool rejected = false;
        try {
            (void)b.minimize();
        } catch (const std::overflow_error&) {
            rejected = true;
        }
        assert(rejected);
        b = {};
        b.unary[0] = std::numeric_limits<Block::Cost>::min();
    }
    std::cout << "All block capacities agree with enumeration.\n";
}
