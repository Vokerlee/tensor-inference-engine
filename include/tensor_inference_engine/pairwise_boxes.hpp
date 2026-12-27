#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#if defined(__CUDACC__)
#define TIE_BOX_INLINE __host__ __device__ inline
#else
#define TIE_BOX_INLINE inline
#endif

namespace tensor_inference_engine::boxes {

using Word = std::int64_t;
constexpr unsigned threads = 128;
constexpr unsigned header = 6;
constexpr Word max_term = std::numeric_limits<Word>::max() / 11;

// The packed word array is the sole source of dimensions. Offsets and
// ranks are validated on the host. A tile never straddles a box.
struct Tile {
    std::uint64_t offset;
    std::uint32_t first;
    std::uint32_t count;
};

struct Minimum {
    Word value;
    std::uint32_t rank;

    TIE_BOX_INLINE bool precedes(const Minimum& right) const
    {
        return value < right.value || (value == right.value && rank < right.rank);
    }
};

TIE_BOX_INLINE Word score(const Word* p, std::uint32_t rank)
{
    unsigned digit[4];
    for (int i = 3; i >= 0; --i) {
        const auto n = static_cast<unsigned>(p[i]);
        digit[i] = rank % n;
        rank /= n;
    }
    const auto* values = p + header;
    Word total = 0;
    for (unsigned i = 0; i < 4; i++) {
        total += values[2 * digit[i] + 1];
        values += 2 * p[i];
    }
    for (unsigned i = 0; i < 4; i++)
        for (unsigned j = i + 1; j < 4; j++) {
            total += values[digit[i] * p[j] + digit[j]];
            values += p[i] * p[j];
        }
    return total;
}

TIE_BOX_INLINE Minimum lane(const Word* data, Tile tile, unsigned index)
{
    Minimum best{INT64_MAX, UINT32_MAX};
    for (std::uint64_t i = index; i < tile.count; i += threads) {
        const auto rank = static_cast<std::uint32_t>(tile.first + i);
        const Minimum candidate{score(data + tile.offset, rank), rank};
        if (candidate.precedes(best))
            best = candidate;
    }
    return best;
}

inline std::vector<Tile> partition(std::span<const Word> data, unsigned ranks_per_tile)
{
    if (!ranks_per_tile)
        throw std::invalid_argument("empty tile");
    std::vector<Tile> tiles;
    for (std::size_t offset = 0; offset < data.size();) {
        auto box = data.subspan(offset);
        if (box.size() < header)
            throw std::invalid_argument("missing header");
        std::uint64_t count = 1, words = header;
        for (unsigned i = 0; i < 4; i++) {
            if (box[i] <= 0 || box[i] > 65535 ||
                count > UINT32_MAX / static_cast<std::uint64_t>(box[i]))
                throw std::invalid_argument("invalid box extent");
            count *= box[i];
            words += 2 * box[i];
            for (unsigned j = 0; j < i; j++)
                words += box[i] * box[j];
        }
        if (words > box.size() || box[5] != static_cast<Word>(words))
            throw std::invalid_argument("invalid box length");
        const auto* current = box.data() + header;
        for (unsigned i = 0; i < 4; i++) {
            for (Word j = 0; j < box[i]; ++j, current += 2) {
                if (j && current[-2] >= current[0])
                    throw std::invalid_argument("option ids must be strictly increasing");
                if (current[1] < -max_term || current[1] > max_term)
                    throw std::out_of_range("unary cost");
            }
        }
        for (; current != box.data() + words; ++current)
            if (*current < -max_term || *current > max_term)
                throw std::out_of_range("pair cost");
        for (std::uint64_t first = 0; first < count; first += ranks_per_tile) {
            const auto remain = static_cast<std::uint32_t>(count - first);
            tiles.push_back({offset, static_cast<std::uint32_t>(first),
                remain < ranks_per_tile ? remain : ranks_per_tile});
        }
        offset += words;
    }
    return tiles;
}

} // namespace tensor_inference_engine::boxes

#undef TIE_BOX_INLINE
