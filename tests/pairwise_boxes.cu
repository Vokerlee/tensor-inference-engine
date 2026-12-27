#ifdef NDEBUG
#undef NDEBUG
#endif
#include "tensor_inference_engine/pairwise_boxes.hpp"
#ifdef __CUDACC__
#include "tensor_inference_engine/pairwise_boxes_cuda.hpp"
#endif
#include <cassert>
#include <random>

using namespace tensor_inference_engine::boxes;

static void append(std::vector<Word>& data, std::array<unsigned, 4> lengths,
    std::vector<Word>& truth, std::mt19937& rng, int choices)
{
    auto pick = [&]() {
        return Word(rng() % choices) - choices / 2;
    };
    const auto offset = data.size();
    data.insert(data.end(), lengths.begin(), lengths.end());
    data.insert(data.end(), {0, 0});
    std::array<std::vector<Word>, 4> u;
    std::array<std::vector<Word>, 6> m;
    for (unsigned i = 0; i < 4; i++)
        for (unsigned j = 0; j < lengths[i]; j++) {
            u[i].push_back(pick());
            data.insert(data.end(), {Word(2 * j + 5), u[i].back()});
        }
    unsigned pair = 0;
    for (unsigned i = 0; i < 4; i++)
        for (unsigned j = i + 1; j < 4; j++) {
            for (unsigned k = 0; k < lengths[i] * lengths[j]; k++) {
                m[pair].push_back(pick());
                data.push_back(m[pair].back());
            }
            ++pair;
        }
    data[offset + 5] = data.size() - offset;
    auto [a, b, c, d] = lengths;
    for (unsigned i = 0; i < a; i++)
        for (unsigned j = 0; j < b; j++)
            for (unsigned k = 0; k < c; k++)
                for (unsigned l = 0; l < d; l++) {
                    const auto v = u[0][i] + u[1][j] + u[2][k] + u[3][l] + m[0][i * b + j] +
                        m[1][i * c + k] + m[2][i * d + l] + m[3][j * c + k] + m[4][j * d + l] +
                        m[5][k * d + l];
                    const auto rank = ((i * b + j) * c + k) * d + l;
                    assert(score(data.data() + offset, rank) == v);
                    truth.push_back(v);
                }
}

#ifdef __CUDACC__
static void check(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

template<class T>
T* upload(const std::vector<T>& data)
{
    T* p = nullptr;
    check(cudaMalloc(&p, data.size() * sizeof(T)));
    check(cudaMemcpy(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
#endif

int main()
{
    std::mt19937 rng(823);
    std::vector<Word> words, reference;
    append(words, {1, 1, 1, 1}, reference, rng, 1);
    append(words, {17, 2, 5, 4}, reference, rng, 19);
    append(words, {8, 9, 7, 5}, reference, rng, 1);
    append(words, {3, 13, 9, 4}, reference, rng, 7);
    for (auto count : {1u, 127u, 128u, 129u, 1024u, 8192u}) {
        auto tiles = partition(words, count);
        std::vector<Minimum> expected;
        unsigned index = 0;
        for (auto tile : tiles) {
            Minimum exact{INT64_MAX, UINT32_MAX};
            for (unsigned j = 0; j < tile.count; j++) {
                const Minimum item{reference[index++], tile.first + j};
                if (item.precedes(exact))
                    exact = item;
            }
            Minimum found{INT64_MAX, UINT32_MAX};
            for (unsigned i = 0; i < threads; i++) {
                auto result = lane(words.data(), tile, i);
                if (result.precedes(found))
                    found = result;
            }
            assert(found.value == exact.value && found.rank == exact.rank);
            expected.push_back(exact);
        }
        assert(index == reference.size());
#ifdef __CUDACC__
        int devices = 0;
        const auto status = cudaGetDeviceCount(&devices);
        if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
            (status == cudaSuccess && !devices))
            return 77;
        check(status);
        auto* input = upload(words);
        auto* work = upload(tiles);
        std::vector<Minimum> got(tiles.size());
        auto* dest = upload(got);
        check(launch(input, work, static_cast<unsigned>(tiles.size()), dest));
        check(cudaMemcpy(got.data(), dest, got.size() * sizeof(Minimum), cudaMemcpyDeviceToHost));
        for (unsigned i = 0; i < got.size(); i++)
            assert(got[i].value == expected[i].value && got[i].rank == expected[i].rank);
        check(cudaFree(dest));
        check(cudaFree(work));
        check(cudaFree(input));
#endif
    }
    for (unsigned i : {0u, 5u}) {
        auto bad = words;
        bad[i] = 0;
        try {
            partition(bad, 32);
            return 1;
        } catch (const std::invalid_argument&) {
        }
    }
    words.back() = max_term + 1;
    try {
        partition(words, 32);
        return 1;
    } catch (const std::out_of_range&) {
    }
}
