#pragma once

#include "tensor_inference_engine/pairwise_boxes.hpp"

#if defined(__CUDACC__)
#define TIE_FACTOR_INLINE __host__ __device__ inline
#else
#define TIE_FACTOR_INLINE inline
#endif

namespace tensor_inference_engine::boxes {

struct Packet {
    std::uint16_t begin[4];
    std::uint16_t extent[4];
    std::uint32_t tag;
    std::uint32_t states;
};

struct Slice {
    std::uint32_t packet;
    std::uint32_t first;
};

struct Fields {
    unsigned width[4];
};

struct IndexedSearch {
    const std::uint16_t* ids;
    const Packet* packets;
    const Slice* slices;
    const Word* costs;
    Fields fields;
    unsigned tile;
};

// Pack original bits from the least significant end. Reverse field order
// only in the comparison key, so ties use lexicographic option IDs.
struct Encoded {
    std::uint32_t bits;
    std::uint32_t key;
};

TIE_FACTOR_INLINE Encoded select(const std::uint16_t* ids, Fields layout, const Packet& p,
    std::uint32_t rank)
{
    Encoded value{0, 0};
    unsigned shift = 0;
    for (unsigned i = 0; i < 4; i++) {
        const auto choice = static_cast<unsigned>(ids[p.begin[i] + rank % p.extent[i]]);
        rank /= p.extent[i];
        value.bits |= choice << shift;
        value.key = (value.key << layout.width[i]) | choice;
        shift += layout.width[i];
    }
    return value;
}

template<unsigned Bits, unsigned K>
struct Factors {
    static_assert(Bits > 0 && Bits <= 32 && K > 0 && K <= 8 && Bits % K == 0);
    static constexpr unsigned chunks = Bits / K;
    static constexpr unsigned size = 1u << K;
    static constexpr unsigned words = chunks * size + chunks * (chunks - 1) / 2 * size * size;
    static constexpr Word limit = INT64_MAX / (1 + chunks * (chunks + 1) / 2);

    TIE_FACTOR_INLINE static Word eval(const Word* p, unsigned bits)
    {
        unsigned code[chunks];
        for (unsigned i = 0; i < chunks; i++)
            code[i] = (bits >> (i * K)) & (size - 1);
        Word value = 0;
        for (unsigned i = 0; i < chunks; i++, p += size)
            value += p[code[i]];
        for (unsigned i = 0; i < chunks; i++)
            for (unsigned j = i + 1; j < chunks; j++, p += size * size)
                value += p[code[i] * size + code[j]];
        return value;
    }

    TIE_FACTOR_INLINE static Minimum search(const IndexedSearch& view, unsigned block,
        unsigned thread)
    {
        const auto work = view.slices[block];
        const auto p = view.packets[work.packet];
        auto count = p.states - work.first;
        if (count > view.tile)
            count = view.tile;
        Minimum best{INT64_MAX, UINT32_MAX};
        for (std::uint64_t i = thread; i < count; i += threads) {
            const auto code =
                select(view.ids, view.fields, p, work.first + static_cast<unsigned>(i));
            const Minimum item{eval(view.costs, code.bits), code.key};
            if (item.precedes(best))
                best = item;
        }
        return best;
    }
};

// Optional boundary check for untrusted host input. Slices may be a
// subset of the work. The scheduler owns uniqueness and full coverage.
template<unsigned Bits, unsigned K>
void validate(std::span<const std::uint16_t> ids, std::span<const Packet> packets,
    std::span<const Slice> work, std::span<const Word> data, Fields fields, unsigned tile)
{
    using F = Factors<Bits, K>;
    unsigned length = 0;
    for (auto w : fields.width) {
        if (w == 0 || w > 16)
            throw std::invalid_argument("invalid field size");
        length += w;
    }
    if (!tile || length != Bits || data.size() != F::words)
        throw std::invalid_argument("inconsistent table layout");
    for (auto term : data)
        if (term < -F::limit || term > F::limit)
            throw std::out_of_range("invalid pair term");
    for (const auto& p : packets) {
        std::uint64_t count = 1;
        for (unsigned i = 0; i < 4; i++) {
            const auto a = p.begin[i], n = p.extent[i];
            if (!n || static_cast<unsigned>(a) + n > ids.size())
                throw std::invalid_argument("invalid option list");
            for (auto id : ids.subspan(a, n))
                if (id >= (1u << fields.width[i]))
                    throw std::out_of_range("id outside field");
            count *= n;
        }
        if (count != p.states)
            throw std::invalid_argument("inconsistent assignment count");
    }
    for (const auto& s : work)
        if (s.packet >= packets.size() || s.first >= packets[s.packet].states)
            throw std::out_of_range("invalid slice");
}

} // namespace tensor_inference_engine::boxes

#undef TIE_FACTOR_INLINE
