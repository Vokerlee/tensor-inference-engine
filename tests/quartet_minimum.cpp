#include <tensor_inference_engine/quartet_minimum.hpp>

#include <cassert>
#include <limits>
#include <random>

using Op = tensor_inference_engine::QuartetMinimum;

static double evaluate(const Op& op, const Op::Code& x)
{
    double v = 0;
    for (int i = 0; i < 4; ++i) {
        v += 2 * x[i] * op.b[i];
        for (int j = 0; j < 4; ++j)
            v += x[i] * x[j] * op.q[std::max(i, j)][std::min(i, j)];
    }
    return v;
}

static void test(const Op& op)
{
    op.check();
    Op::Result dense, sparse;
    for (int a = -3; a <= 3; ++a)
        for (int b = -3; b <= 3; ++b)
            for (int c = -3; c <= 3; ++c)
                for (int d = -3; d <= 3; ++d) {
                    Op::Code x{a, b, c, d};
                    dense.consider(x, evaluate(op, x));
                }
    for (int i = 0; i < 3; ++i)
        for (int j = i + 1; j < 4; ++j)
            for (int a = -7; a <= 7; ++a)
                for (int b = -7; b <= 7; ++b) {
                    Op::Code x{};
                    x[i] = a;
                    x[j] = b;
                    sparse.consider(x, evaluate(op, x));
                }
    const auto p = op.dense<-3, 3>();
    const auto s = op.sparse<7>();
    assert(dense.code == p.code && dense.cost == p.cost);
    assert(sparse.code == s.code && sparse.cost == s.cost);
}

using Factor = tensor_inference_engine::TriangularQuartet;

static void checkFactor(const Factor& f)
{
    f.check();
    Op::Result ref;
    Op::Result ball, sparse;
    unsigned allowed = 0, inside = 0;
    for (int a = -8; a <= 8; ++a)
        for (int b = -8; b <= 8; ++b)
            for (int c = -8; c <= 8; ++c)
                for (int d = -8; d <= 8; ++d) {
                    Op::Code v{a, b, c, d};
                    double loss = 0;
                    for (int i = 0; i < 4; ++i) {
                        double e = f.target[i];
                        for (int j = 0; j <= i; ++j)
                            e -= v[j] * f.upper[j][i];
                        loss += e * e;
                    }
                    const bool two = std::count(v.begin(), v.end(), 0) >= 2;
                    if (two)
                        sparse.consider(v, loss);
                    if (std::abs(a) + std::abs(b) + std::abs(c) + std::abs(d) <= 8) {
                        ++inside;
                        ball.consider(v, loss);
                    }
                    const int peak = std::max({std::abs(a), std::abs(b), std::abs(c), std::abs(d)});
                    if (peak <= 3 || (two && peak <= 7)) {
                        ++allowed;
                        ref.consider(v, loss);
                    }
                }
    assert(allowed == 3393 && inside == 3649);
    const auto hull = f.minimum<8, 8, false, 8>();
    const auto pair = f.minimum<0, 8>();
    assert(hull.best.code == ball.code && hull.best.cost == ball.cost);
    assert(pair.best.code == sparse.code && pair.best.cost == sparse.cost);
    const auto stats = f.minimum<3, 7, true>();
    const auto opt = f.minimum<3, 7>();
    assert(ref.cost == stats.best.cost && ref.code == stats.best.code);
    assert(opt.best.code == stats.best.code && opt.best.cost == ref.cost);
    assert(stats.leaves > 0 && stats.leaves <= allowed && stats.prefixes >= stats.leaves);
    assert(opt.leaves == 0 && opt.prefixes == 0);
}

static void testFactors()
{
    Factor f;
    for (int i = 0; i < 4; ++i)
        f.upper[i][i] = 2;
    f.target = {1, -1, 7, -7};
    checkFactor(f);
    std::mt19937 g(337);
    std::uniform_int_distribution<int> coeff(-12, 12);
    for (int t = 0; t < 256; ++t) {
        for (int i = 0; i < 4; ++i) {
            f.target[i] = 4 * coeff(g);
            f.upper[i][i] = 1 + std::abs(coeff(g));
            for (int j = i + 1; j < 4; ++j)
                f.upper[i][j] = coeff(g);
        }
        checkFactor(f);
    }
    for (double bad : {0., -1., std::numeric_limits<double>::infinity()}) {
        f.upper[0][0] = bad;
        try {
            f.check();
            assert(false);
        } catch (const std::invalid_argument&) {
        }
    }
}

int main()
{
    testFactors();
    Op op{};
    test(op);
    assert(Op::last(2, 1, -3, 3) == -1);
    assert(Op::last(2, -1, -3, 3) == 0);
    std::mt19937 gen(781);
    std::uniform_int_distribution<int> cost(-10, 10);
    for (int trial = 0; trial < 512; ++trial) {
        for (int i = 0; i < 4; ++i) {
            op.b[i] = cost(gen);
            for (int j = 0; j < i; ++j)
                op.q[i][j] = cost(gen);
            op.q[i][i] = std::abs(cost(gen));
        }
        test(op);
    }
    for (double invalid : {-1., std::numeric_limits<double>::quiet_NaN()}) {
        op.q[1][1] = invalid;
        try {
            op.check();
            assert(false);
        } catch (const std::invalid_argument&) {
        }
    }
}
