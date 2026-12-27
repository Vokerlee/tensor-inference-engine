#include <tensor_inference_engine/scaled_dot64.hpp>

#include <cassert>
#include <cmath>
#include <random>
#include <vector>

using Dot = tensor_inference_engine::ScaledDot64<9>;

template<std::size_t Samples>
void check(int zero, int pattern)
{
    std::mt19937 rng(31537 + pattern);
    Dot::Block filter;
    Dot::Offsets offsets{};
    std::array<float, 8> bias{};
    std::vector<std::uint8_t> data(9 * (Samples * 64 + 3));
    std::int8_t weights[9][8][64];
    for (auto& v : data)
        v = pattern == 0 ? rng() % 256 : (pattern == 3 ? 0 : 255);
    for (int j = 0; j < 8; ++j)
        bias[j] = (j - 4) * 0.1f;
    for (int i = 0; i < 9; ++i) {
        offsets[i] = i * (Samples * 64 + 3) + 1;
        for (int j = 0; j < 8; ++j) {
            for (auto& v : weights[i][j])
                v = pattern == 0 ? int(rng() % 15) - 7 : (pattern == 1 ? 7 : -7);
            Dot::prepare(filter[i], j, weights[i][j], .0125f * (i + j + 1));
        }
    }
    constexpr int stride = 13;
    std::vector<float> result(stride * Samples, 77);
    float step = .0023f;
    Dot::run<Samples>(data.data(), offsets, filter, bias.data(), step, zero, result.data(), stride);
    for (std::size_t i = 0; i < Samples; ++i) {
        for (int j = 0; j < 8; ++j) {
            float ref = bias[j];
            for (int g = 0; g < 9; ++g) {
                int s = 0;
                for (int k = 0; k < 64; ++k)
                    s += (int(data[offsets[g] + 64 * i + k]) - zero) * weights[g][j][k];
                ref = std::fma(float(s), filter[g].scale[j] * step, ref);
            }
            assert(ref == result[stride * i + j]);
        }
        for (int j = 8; j < stride; ++j)
            assert(result[stride * i + j] == 77);
    }
}

int main()
{
    for (int zero : {0, 128, 255})
        for (int p = 0; p < 4; ++p) {
            check<1>(zero, p);
            check<4>(zero, p);
            check<6>(zero, p);
            check<8>(zero, p);
        }
}
