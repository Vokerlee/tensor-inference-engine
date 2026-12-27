#include <tensor_inference_engine/scaled_dot64.hpp>

#include <cassert>
#include <cmath>
#include <random>
#include <vector>

template<typename Dot, std::size_t Samples>
void check(int zero, int pattern)
{
    std::mt19937 rng(31537 + pattern);
    typename Dot::Block filter;
    constexpr int width = Dot::lanes;
    typename Dot::Offsets offsets{};
    std::array<float, width> bias{};
    std::vector<std::uint8_t> data(9 * (Samples * 64 + 3));
    std::int8_t weights[9][width][64];
    for (auto& v : data)
        v = pattern == 0 ? rng() % 256 : (pattern == 3 ? 0 : 255);
    for (int j = 0; j < width; ++j)
        bias[j] = (j - 4) * 0.1f;
    for (int i = 0; i < 9; ++i) {
        offsets[i] = i * (Samples * 64 + 3) + 1;
        for (int j = 0; j < width; ++j) {
            for (auto& v : weights[i][j])
                v = pattern == 0 ? int(rng() % 15) - 7 : (pattern == 1 ? 7 : -7);
            Dot::prepare(filter[i], j, weights[i][j], .0125f * (i + j + 1));
        }
    }
    constexpr int stride = width + 5;
    std::vector<float> result(stride * Samples, 77);
    float step = .0023f;
    Dot::template run<Samples>(data.data(), offsets, filter, bias.data(), step, zero, result.data(),
        stride);
    for (std::size_t i = 0; i < Samples; ++i) {
        for (int j = 0; j < width; ++j) {
            float ref = bias[j];
            for (int g = 0; g < 9; ++g) {
                int s = 0;
                for (int k = 0; k < 64; ++k)
                    s += (int(data[offsets[g] + 64 * i + k]) - zero) * weights[g][j][k];
                ref = std::fma(float(s), filter[g].scale[j] * step, ref);
            }
            assert(ref == result[stride * i + j]);
        }
        for (int j = width; j < stride; ++j)
            assert(result[stride * i + j] == 77);
    }
}

template<typename Dot>
void verify()
{
    for (int zero : {0, 128, 255})
        for (int p = 0; p < 4; ++p) {
            check<Dot, 1>(zero, p);
            check<Dot, 4>(zero, p);
            check<Dot, 6>(zero, p);
            check<Dot, 8>(zero, p);
        }
}

int main()
{
    verify<tensor_inference_engine::ScaledDot64<9>>();
#if defined(__AVX512VNNI__)
    verify<tensor_inference_engine::ScaledDot64Wide<9>>();
#endif
}
