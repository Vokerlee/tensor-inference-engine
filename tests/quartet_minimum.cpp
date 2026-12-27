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

int main()
{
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
