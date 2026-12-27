#ifdef NDEBUG
#undef NDEBUG
#endif
#include "tensor_inference_engine/indexed_factors.hpp"
#ifdef __CUDACC__
#include "tensor_inference_engine/indexed_factors.cuh"
#endif
#include <cassert>
#include <random>

using namespace tensor_inference_engine::boxes;

template<unsigned K>
static void check(std::mt19937& rng)
{
    using F = Factors<12, K>;
    const Fields fields{
        {3, 4, 2, 3}
    };
    const std::uint16_t ids[] = {7, 0, 1, 3, 6, 12, 8, 2, 0, 1, 3, 5, 0, 6, 4};
    const Packet packets[] = {
        {{0, 3, 8, 11}, {3, 5, 3, 4}, 1, 180}
    };
    const Slice work[] = {
        {0, 0  },
        {0, 129}
    };
    std::vector<Word> table(F::words);
    for (int trial = 0; trial < 20; trial++) {
        for (auto& cost : table)
            cost = trial ? Word(rng() % 9) - 4 : 0;
        validate<12, K>(ids, packets, work, table, fields, 129);
        IndexedSearch view{ids, packets, work, table.data(), fields, 129};
        Minimum exact[2] = {
            {INT64_MAX, 0},
            {INT64_MAX, 0}
        };
        unsigned rank = 0;
        for (unsigned l = 11; l < 15; l++)
            for (unsigned k = 8; k < 11; k++)
                for (unsigned j = 3; j < 8; j++)
                    for (unsigned i = 0; i < 3; i++) {
                        const unsigned bits = ids[i] + 8 * ids[j] + 128 * ids[k] + 512 * ids[l];
                        const unsigned key = 512 * ids[i] + 32 * ids[j] + 8 * ids[k] + ids[l];
                        Word value = 0;
                        unsigned index = 0;
                        for (unsigned a = 0; a < F::chunks; a++) {
                            value += table[index + ((bits >> (a * K)) % F::size)];
                            index += F::size;
                        }
                        for (unsigned a = 0; a < F::chunks; a++)
                            for (unsigned b = a + 1; b < F::chunks; b++) {
                                const auto x = (bits >> (K * a)) % F::size;
                                const auto y = (bits >> (K * b)) % F::size;
                                value += table[index + x * F::size + y];
                                index += F::size * F::size;
                            }
                        const Minimum candidate{value, key};
                        auto& best = exact[rank++ / 129];
                        if (candidate.precedes(best))
                            best = candidate;
                    }
        for (unsigned i = 0; i < 2; i++) {
            Minimum result{INT64_MAX, UINT32_MAX};
            for (unsigned lane = 0; lane < threads; lane++) {
                const auto x = F::search(view, i, lane);
                if (x.precedes(result))
                    result = x;
            }
            assert(result.value == exact[i].value && result.rank == exact[i].rank);
        }
    }
    try {
        validate<12, K>(ids, packets, work, table, fields, 0);
        std::abort();
    } catch (const std::invalid_argument&) {
    }
}

#ifdef __CUDACC__
template cudaError_t tensor_inference_engine::boxes::launch_indexed<30, 3>(IndexedSearch, unsigned,
    Minimum*, cudaStream_t);
template cudaError_t tensor_inference_engine::boxes::launch_indexed<30, 5>(IndexedSearch, unsigned,
    Minimum*, cudaStream_t);
template cudaError_t tensor_inference_engine::boxes::launch_indexed<30, 6>(IndexedSearch, unsigned,
    Minimum*, cudaStream_t);
#endif

int main()
{
    std::mt19937 rng(114);
    check<2>(rng);
    check<3>(rng);
    check<4>(rng);
    check<6>(rng);
}
