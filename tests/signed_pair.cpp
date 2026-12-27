#include <tensor_inference_engine/signed_pair.hpp>

#include <cassert>
#include <random>

using tensor_inference_engine::SignedPair;

template<std::size_t N>
void check()
{
    using Model = SignedPair<N>;
    using Cost = typename Model::Cost;
    std::mt19937_64 rng(20271227);
    typename Model::Unary a{}, b{};
    typename Model::Edge edge{};
    for (unsigned round = 0; round < 5000; ++round) {
        const auto limit = round == 0 ? 0 : round % 2 == 0 ? Model::limit : 2;
        std::uniform_int_distribution<Cost> draw(-limit, limit);
        for (auto* row : {&a.base, &a.field, &b.base, &b.field})
            for (auto& v : *row)
                v = draw(rng);
        for (auto& row : edge)
            for (auto& v : row)
                v = draw(rng);
        typename Model::Result expected;
        for (std::size_t x = 0; x < 2 * N; ++x)
            for (std::size_t y = 0; y < 2 * N; ++y) {
                const auto i = x < N ? x : 2 * N - 1 - x;
                const auto j = y < N ? y : 2 * N - 1 - y;
                const int s = x < N ? 1 : -1;
                const int t = y < N ? 1 : -1;
                const auto cost =
                    a.base[i] + s * a.field[i] + b.base[j] + t * b.field[j] + s * t * edge[i][j];
                if (cost < expected.cost)
                    expected = {cost, x, y};
            }
        assert(expected == Model::minimize(a, b, edge));
        assert(expected.cost == Model::minimumCostUnchecked(a, b, edge));
    }
    for (Cost value : {Model::limit + 1, -Model::limit - 1, std::numeric_limits<Cost>::min()}) {
        edge[N - 1][N - 1] = value;
        bool rejected = false;
        try {
            (void)Model::minimize(a, b, edge);
        } catch (const std::out_of_range&) {
            rejected = true;
        }
        assert(rejected);
    }
}

int main()
{
    check<1>();
    check<2>();
    check<3>();
    check<5>();
}
