#include "kernel_operator.h"
using namespace AscendC;

// Sixteen tokens per vector tile. Keep all BF16 rounding points from
// the vendor RMSNorm and the original Split Horizon rotation. Produce
// BSH buffers directly, including the overlap in the 512+64 layout.
namespace pack {
constexpr int D = 256, B = 16, R = B * 4, N = R * 64, P = R * 16;
using Vec = LocalTensor<float>;
using Low = LocalTensor<bfloat16_t>;
using GM = GlobalTensor<bfloat16_t>;

__aicore__ inline void bf(Vec x, Low scratch, int n) {
    PipeBarrier<PIPE_V>();
    Cast(scratch, x, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_V>();
    Cast(x, scratch, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
}
__aicore__ inline void rotate(Vec x, Vec c, Vec s, Vec tmp, Low scratch, bool reverse) {
    auto u = tmp, v = u[P], ac = v[P], bs = ac[P], as = bs[P], bc = as[P];
    Adds(u, x[32], 0.f, 16, R, {1, 1, 2, 8});
    Adds(v, x[48], 0.f, 16, R, {1, 1, 2, 8});
    PipeBarrier<PIPE_V>();
    Mul(ac, u, c, P);
    Mul(bs, v, s, P);
    Mul(as, u, s, P);
    Mul(bc, v, c, P);
    bf(ac, scratch, 4 * P);
    if (reverse) {
        Add(u, ac, bs, P);
        Sub(v, bc, as, P);
    } else {
        Sub(u, ac, bs, P);
        Add(v, bc, as, P);
    }
    bf(u, scratch, 2 * P);
    Adds(x[32], u, 0.f, 16, R, {1, 1, 8, 2});
    Adds(x[48], v, 0.f, 16, R, {1, 1, 8, 2});
    PipeBarrier<PIPE_V>();
}
__aicore__ inline void scale(Vec dst, Vec x, Vec mul, Vec tmp, bool key) {
    Brcb(tmp, mul, R / 8, {1, 8});
    if (!key)
        Brcb(tmp[8 * R], mul[R], R / 8, {1, 8});
    PipeBarrier<PIPE_V>();
    if (!key)
        Mul(dst, x, tmp[8 * R], 32, R, {1, 1, 0, 8, 8, 1});
    else
        Adds(dst, x, 0.f, 32, R, {1, 1, 8, 8});
    Mul(dst[32], x[32], tmp, 32, R, {1, 1, 0, 8, 8, 1});
    PipeBarrier<PIPE_V>();
}

template <bool Back>
__aicore__ inline void run(GM_ADDR x, GM_ADDR gamma, GM_ADDR cs, GM_ADDR coeff, GM_ADDR q,
                           GM_ADDR k, GM_ADDR v, GM_ADDR dx, uint32_t spec) {
    // Values larger than two specify the length of an unscaled replay projection.
    const int T = spec <= 2 ? 8192 : spec;
    const int kind = spec <= 2 ? spec : 0;
    // kind 0: reader, 1: window, 2: full-length attention.
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 46080 * 4);
    auto a = buf.Get<float>(), z = a[N], grad = z[N], alt = grad[N], tmp = alt[N], c = tmp[6 * P],
         s = c[P];
    auto w = s[P], sum = w[128], b = sum[R], one = b[R * 8], mul = one[R];
    auto in = mul[4 * R].ReinterpretCast<bfloat16_t>(), sc = in[N], lo = sc[N], aux = lo[N],
         stage = aux[N];
    GM X, W, C, M, Q, K, V, Y;
    X.SetGlobalBuffer((__gm__ bfloat16_t *)x);
    W.SetGlobalBuffer((__gm__ bfloat16_t *)gamma);
    C.SetGlobalBuffer((__gm__ bfloat16_t *)cs);
    M.SetGlobalBuffer((__gm__ bfloat16_t *)coeff);
    Q.SetGlobalBuffer((__gm__ bfloat16_t *)q);
    K.SetGlobalBuffer((__gm__ bfloat16_t *)k);
    V.SetGlobalBuffer((__gm__ bfloat16_t *)v);
    Y.SetGlobalBuffer((__gm__ bfloat16_t *)dx);
    GlobalTensor<float> DW;
    DW.SetGlobalBuffer((__gm__ float *)dx + (T * D * 3) / 2);
    DataCopy(in, W, 128);
    PipeBarrier<PIPE_ALL>();
    Cast(w, in, RoundMode::CAST_NONE, 128);
    Duplicate(one, 1.f, R);
    PipeBarrier<PIPE_ALL>();
    for (int job = GetBlockIdx(); job < 2 * T / B; job += GetBlockNum()) {
        const bool key = job >= T / B;
        const int i = (job % (T / B)) * B;
        const int tile = i / 512;
        const bool window = kind == 1 && key;
        const int j = window && tile ? i + (tile + 1) * 64 : i;
        const bool twice = window && (i % 512) >= 448 && tile < T / 512 - 1;
        const int other = (tile + 1) * 576 + (i % 512) - 448;
        const int off = (i * 3 + (key ? 1 : 0)) * D;
        // The first 512-query tile pads at the end. Every subsequent
        // tile has 64 extra keys on the left. Only border keys occur twice.
        auto gain = w[key ? 64 : 0];
        DataCopy(in, X[off], {B, 16, 32, 0});
        DataCopy(stage, C[i * 64], P);
        DataCopy(stage[P], C[(i + T) * 64], P);
        if (kind) {
            if (key) {
                DataCopy(stage[2 * P], M[(2 * T + j) * 4], R);
                if (twice)
                    DataCopy(stage[2 * P + R], M[(2 * T + other) * 4], R);
            } else {
                DataCopy(stage[2 * P], M[i * 4], R);
                DataCopy(stage[2 * P + R], M[(i + T) * 4], R);
            }
        }
        if (Back) {
            if (key) {
                DataCopy(lo, K[j * D], N);
                if (twice)
                    DataCopy(aux, K[other * D], N);
            } else
                DataCopy(lo, Q[i * D], N);
        }
        PipeBarrier<PIPE_ALL>();
        Cast(a, in, RoundMode::CAST_NONE, N);
        Cast(c, stage, RoundMode::CAST_NONE, 2 * P);
        if (kind)
            Cast(mul, stage[2 * P], RoundMode::CAST_NONE, key && !twice ? R : 2 * R);
        if (Back) {
            Cast(grad, lo, RoundMode::CAST_NONE, N);
            if (twice)
                Cast(alt, aux, RoundMode::CAST_NONE, N);
        }
        PipeBarrier<PIPE_V>();
        Mul(z, a, a, N);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(sum, z, 64, R, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Muls(sum, sum, 1.f / 64, R);
        PipeBarrier<PIPE_V>();
        Adds(sum, sum, 1.e-6f, R);
        PipeBarrier<PIPE_V>();
        Sqrt(sum, sum, R);
        PipeBarrier<PIPE_V>();
        Div(sum, one, sum, R);
        PipeBarrier<PIPE_V>();
        Brcb(b, sum, R / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        Mul(z, a, b, 64, R, {1, 1, 0, 8, 8, 1});
        PipeBarrier<PIPE_V>();
        if (!Back) {
            bf(z, sc, N);
            Mul(z, z, gain, 64, R, {1, 1, 1, 8, 8, 0});
            bf(z, sc, N);
            rotate(z, c, s, tmp, sc, false);
            if (twice) {
                scale(alt, z, mul[R], tmp, true);
                Cast(aux, alt, RoundMode::CAST_RINT, N);
            }
            if (kind)
                scale(z, z, mul, tmp, key);
            Cast(lo, z, RoundMode::CAST_RINT, N);
            PipeBarrier<PIPE_ALL>();
            if (key) {
                DataCopy(K[j * D], lo, N);
                if (twice)
                    DataCopy(K[other * D], aux, N);
                DataCopy(in, X[off + D], {B, 16, 32, 0});
                PipeBarrier<PIPE_ALL>();
                DataCopy(V[j * D], in, N);
                if (twice)
                    DataCopy(V[other * D], in, N);
                if (window && i < 64) {
                    Duplicate(tmp, 0.f, N / 2);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(K[(i + 512) * D], tmp.ReinterpretCast<bfloat16_t>(), N);
                    DataCopy(V[(i + 512) * D], tmp.ReinterpretCast<bfloat16_t>(), N);
                }
            } else
                DataCopy(Q[i * D], lo, N);
        } else {
            if (kind) {
                scale(grad, grad, mul, tmp, key);
                bf(grad, sc, N);
                if (twice) {
                    scale(alt, alt, mul[R], tmp, true);
                    bf(alt, sc, N);
                    Add(grad, grad, alt, N);
                    bf(grad, sc, N);
                }
            }
            rotate(grad, c, s, tmp, sc, true);
            Adds(alt, z, 0.f, N);
            bf(alt, sc, N);
            Mul(alt, grad, alt, N);
            bf(alt, sc, N);
            Mul(grad, grad, gain, 64, R, {1, 1, 1, 8, 8, 0});
            bf(grad, sc, N);
            PipeBarrier<PIPE_V>();
            for (int n = N / 2; n >= 64; n /= 2) {
                Add(alt, alt, alt[n], n);
                PipeBarrier<PIPE_V>();
            }
            Mul(tmp, grad, z, N);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(tmp[N], tmp, 64, R, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Muls(tmp[N], tmp[N], 1.f / 64, R);
            PipeBarrier<PIPE_V>();
            Brcb(tmp, tmp[N], R / 8, {1, 8});
            PipeBarrier<PIPE_V>();
            Mul(a, z, tmp, 64, R, {1, 1, 0, 8, 8, 1});
            PipeBarrier<PIPE_V>();
            Sub(grad, grad, a, N);
            PipeBarrier<PIPE_V>();
            Mul(grad, grad, b, 64, R, {1, 1, 0, 8, 8, 1});
            PipeBarrier<PIPE_V>();
            Cast(lo, grad, RoundMode::CAST_RINT, N);
            PipeBarrier<PIPE_ALL>();
            DataCopy(Y[off], lo, {B, 16, 0, 32});
            DataCopy(DW[job * 64], alt, 64);
            if (key) {
                DataCopy(in, V[j * D], N);
                if (twice)
                    DataCopy(aux, V[other * D], N);
                PipeBarrier<PIPE_ALL>();
                if (twice) {
                    Cast(a, in, RoundMode::CAST_NONE, N);
                    Cast(z, aux, RoundMode::CAST_NONE, N);
                    PipeBarrier<PIPE_V>();
                    Add(a, a, z, N);
                    PipeBarrier<PIPE_V>();
                    Cast(in, a, RoundMode::CAST_RINT, N);
                    PipeBarrier<PIPE_ALL>();
                }
                DataCopy(Y[off + D], in, {B, 16, 0, 32});
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace pack
extern "C" __global__ __aicore__ void pack_folio(GM_ADDR x, GM_ADDR gamma, GM_ADDR cs,
                                                 GM_ADDR coeff, GM_ADDR q, GM_ADDR k, GM_ADDR v,
                                                 GM_ADDR dx, uint32_t kind, uint32_t back) {
    if (back)
        pack::run<true>(x, gamma, cs, coeff, q, k, v, dx, kind);
    else
        pack::run<false>(x, gamma, cs, coeff, q, k, v, dx, kind);
}
