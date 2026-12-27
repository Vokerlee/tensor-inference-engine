#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#if !defined(__AVX2__) || !defined(__FMA__)
#error "The grouped integer kernel requires AVX2 and FMA"
#endif

namespace tensor_inference_engine {

// Compute adjacent spatial samples for a block of output rows. One reduction
// group has its own output scales and shares an activation zero point.
template<std::size_t Groups, std::size_t Width>
struct DotSlices64 {
    static_assert(Width == 8 || Width == 16);
    static constexpr std::size_t lanes = Width;
    static_assert(Groups > 0);
    using Offsets = std::array<std::size_t, Groups>;

    struct Slice {
        std::int8_t weights[16][Width][4];
        std::int32_t sum[Width];
        float scale[Width];
    };

    using Block = std::array<Slice, Groups>;

    static void prepare(Slice& dst, std::size_t row, const std::int8_t* src, float scale) noexcept
    {
        int sum = 0;
        for (int i = 0; i < 64; ++i) {
            dst.weights[i / 4][row][i % 4] = src[i];
            sum += src[i];
        }
        dst.scale[row] = scale;
        dst.sum[row] = sum;
    }
};

template<std::size_t Groups>
struct ScaledDot64 : DotSlices64<Groups, 8> {
    using typename DotSlices64<Groups, 8>::Offsets;
    using typename DotSlices64<Groups, 8>::Block;

    // Pair sums have magnitude <= 2 * 255 * 7. The AVX2 path therefore
    // cannot saturate before widening. Each full dot fits in int32.
    static __m256i accumulate(__m256i sum, __m256i x, __m256i w) noexcept
    {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
        return _mm256_dpbusd_epi32(sum, x, w);
#elif defined(__AVXVNNI__)
        return _mm256_dpbusd_avx_epi32(sum, x, w);
#else
        auto pairs = _mm256_maddubs_epi16(x, w);
        return _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
#endif
    }

    template<std::size_t Samples>
    static void run(const std::uint8_t* input, const Offsets& offsets, const Block& filter,
        const float* bias, float step, std::uint8_t zero, float* output,
        std::size_t stride) noexcept
    {
        static_assert(Samples >= 1 && Samples <= 8);
        __m256 total[Samples];
        for (auto& v : total)
            v = _mm256_loadu_ps(bias);
        const auto z = _mm256_set1_epi32(zero);
        for (std::size_t g = 0; g < Groups; ++g) {
            const auto& slice = filter[g];
            auto sums = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(slice.sum));
            auto correction = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_mullo_epi32(z, sums));
            __m256i partial[Samples];
            for (auto& v : partial)
                v = correction;
            for (int k = 0; k < 16; ++k) {
                auto w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(slice.weights[k]));
                for (std::size_t i = 0; i < Samples; ++i) {
                    int word;
                    std::memcpy(&word, input + offsets[g] + 64 * i + 4 * k, sizeof(word));
                    partial[i] = accumulate(partial[i], _mm256_set1_epi32(word), w);
                }
            }
            auto scales = _mm256_mul_ps(_mm256_set1_ps(step), _mm256_loadu_ps(slice.scale));
            for (std::size_t i = 0; i < Samples; ++i)
                total[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(partial[i]), scales, total[i]);
        }
        for (std::size_t i = 0; i < Samples; ++i)
            _mm256_storeu_ps(output + i * stride, total[i]);
    }
};

#if defined(__AVX512VNNI__)
template<std::size_t Groups>
struct ScaledDot64Wide : DotSlices64<Groups, 16> {
    using typename DotSlices64<Groups, 16>::Offsets;
    using typename DotSlices64<Groups, 16>::Block;

    template<std::size_t Samples>
    static void run(const std::uint8_t* input, const Offsets& offsets, const Block& filter,
        const float* bias, float step, std::uint8_t zero, float* output,
        std::size_t stride) noexcept
    {
        static_assert(Samples >= 1 && Samples <= 12);
        __m512 total[Samples];
        for (auto& v : total)
            v = _mm512_loadu_ps(bias);
        const auto z = _mm512_set1_epi32(zero);
        for (std::size_t g = 0; g < Groups; ++g) {
            const auto& slice = filter[g];
            auto sums = _mm512_loadu_si512(slice.sum);
            auto correction = _mm512_sub_epi32(_mm512_setzero_si512(), _mm512_mullo_epi32(z, sums));
            __m512i partial[Samples];
            for (auto& v : partial)
                v = correction;
            for (int k = 0; k < 16; ++k) {
                auto w = _mm512_loadu_si512(slice.weights[k]);
                for (std::size_t i = 0; i < Samples; ++i) {
                    int word;
                    std::memcpy(&word, input + offsets[g] + 64 * i + 4 * k, sizeof(word));
                    partial[i] = _mm512_dpbusd_epi32(partial[i], _mm512_set1_epi32(word), w);
                }
            }
            auto scales = _mm512_mul_ps(_mm512_set1_ps(step), _mm512_loadu_ps(slice.scale));
            for (std::size_t i = 0; i < Samples; ++i)
                total[i] =
                    _mm512_fmadd_ps(_mm512_maskz_cvtepi32_ps(0xffff, partial[i]), scales, total[i]);
        }
        for (std::size_t i = 0; i < Samples; ++i)
            _mm512_storeu_ps(output + i * stride, total[i]);
    }
};
#endif

} // namespace tensor_inference_engine
