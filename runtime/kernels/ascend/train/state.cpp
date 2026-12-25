#include "kernel_operator.h"
using namespace AscendC;
namespace state {
constexpr int T = 8192, D = 96, N = 64, R = 128;
using U = LocalTensor<float>;
using G = GlobalTensor<float>;
__aicore__ inline G gm(GM_ADDR p) {
    G t;
    t.SetGlobalBuffer((__gm__ float *)p);
    return t;
}
// Compute 6 local and 7 strided doubling stages. The 64-row halo
// retains the exact segment order, even when the whole row is one token.
template <bool Back, bool Across, int Length = 8192, int Group = 64, bool Carry = false>
__aicore__ inline void scan(G x, G w, G ok, G y, int h, G extra) {
    constexpr int T = Length, N = Group, R = 2 * N;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 31000 * 4);
    auto b = buf.Get<float>(), prev = b[R * D], a = prev[R * D], pa = a[R * 8], g = pa[R * 8],
         p = g[R], u = p[R];
    int rows = T * h;
    int stride = Across ? N * h : h;
    int count = Across ? N * h : rows / N;
    uint16_t s = stride - 1;
    if (!Across && h == 4) {
        DataCopy(g, w, 8);
        PipeBarrier<PIPE_ALL>();
    }
    for (int j = GetBlockIdx(); j < count; j += GetBlockNum()) {
        int head = j % h;
        int pos = j / h * N;
        int offset = Across ? j : pos * h + head;
        int start = Across ? 0 : (Back ? pos : (pos > 0 ? pos - N : 0));
        uint16_t n = Across || (Back ? pos < T - N : pos > 0) ? R : N;
        if (Across) {
            DataCopy(a, x[offset * 8], {n, 1, s, 0});
            DataCopy(b, x[rows * 8 + offset * D], {n, 12, (uint16_t)(s * 12), 0});
            PipeBarrier<PIPE_ALL>();
        } else {
            if constexpr (Carry)
                DataCopy(prev, extra[(start * h + head) * D], {n, 12, (uint16_t)(12 * s), 0});
            DataCopy(p, ok[start], n);
            if (h == 1)
                DataCopy(g, w[start], n);
            if (Back)
                DataCopy(b, x[(start * h + head) * D], {n, 12, (uint16_t)(12 * s), 0});
            else
                DataCopy(b, x[start * D], n * D);
            PipeBarrier<PIPE_ALL>();
            if (h == 1) {
                Muls(u, g, -1.f, n);
                PipeBarrier<PIPE_V>();
                Adds(u, u, 1.f, n);
                PipeBarrier<PIPE_V>();
                Mul(u, u, p, n);
            } else
                Muls(u, p, 1.f - g.GetValue(head), n);
            if (Back || h == 1) {
                Brcb(pa, Back ? p : g, n / 8, {1, 8});
                PipeBarrier<PIPE_V>();
                Mul(b, b, pa, 64, n, {1, 1, 0, 12, 12, 1});
                Mul(b[64], b[64], pa, 32, n, {1, 1, 0, 12, 12, 1});
            } else
                Muls(b, b, g.GetValue(head), n * D);
            PipeBarrier<PIPE_V>();
            // Initial values are zero except at the first occurrence of a type.
            // The reverse scan receives gradients from all later tiles at extra.
            if constexpr (Carry) {
                auto factor = Back ? u : u[R];
                if (!Back) {
                    if (h == 1) {
                        Muls(factor, g, -1.f, n);
                        PipeBarrier<PIPE_V>();
                        Adds(factor, factor, 1.f, n);
                    } else
                        Duplicate(factor, 1.f - g.GetValue(head), n);
                    PipeBarrier<PIPE_V>();
                }
                Brcb(pa, factor, n / 8, {1, 8});
                PipeBarrier<PIPE_V>();
                Mul(prev, prev, pa, 64, n, {1, 1, 0, 12, 12, 1});
                Mul(prev[64], prev[64], pa, 32, n, {1, 1, 0, 12, 12, 1});
                PipeBarrier<PIPE_V>();
                Add(b, b, prev, n * D);
                PipeBarrier<PIPE_V>();
            }
            Brcb(a, u, n / 8, {1, 8});
            PipeBarrier<PIPE_V>();
        }
        for (int gap = 1; gap < (Across ? R : N); gap *= 2) {
            int k = n - gap, from = Back ? gap : 0, to = Back ? 0 : gap;
            Adds(prev, b[from * D], 0.f, k * D);
            Adds(pa, a[from * 8], 0.f, k * 8);
            PipeBarrier<PIPE_V>();
            MulAddDst(b[to * D], prev, a[to * 8], 64, k, {1, 1, 0, 12, 12, 1});
            MulAddDst(b[to * D + 64], prev[64], a[to * 8], 32, k, {1, 1, 0, 12, 12, 1});
            PipeBarrier<PIPE_V>();
            Mul(a[to * 8], a[to * 8], pa, k * 8);
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_ALL>();
        if (Across)
            DataCopy(y[offset * D], b, {R, 12, 0, (uint16_t)(s * 12)});
        else {
            int skip = Back ? 0 : n - N;
            DataCopy(y[offset * 8], a[skip * 8], {N, 1, 0, s});
            DataCopy(y[rows * 8 + offset * D], b[skip * D], {N, 12, 0, (uint16_t)(s * 12)});
        }
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace state
extern "C" __global__ __aicore__ void state_scan(GM_ADDR x, GM_ADDR w, GM_ADDR ok, GM_ADDR out,
                                                 GM_ADDR p, GM_ADDR q, GM_ADDR r, GM_ADDR s,
                                                 uint32_t heads, uint32_t flags) {
    using namespace state;
    auto X = gm(x), W = gm(w), M = gm(ok), Y = gm(out);
    if (flags == 0)
        scan<false, false>(X, W, M, Y, heads, X);
    if (flags == 1)
        scan<false, true>(X, W, M, Y, heads, X);
    if (flags == 2)
        scan<true, false>(X, W, M, Y, heads, X);
    if (flags == 3)
        scan<true, true>(X, W, M, Y, heads, X);
}
namespace state {
// Finish the derivative of the exclusive state. Each tile owns all
// time scales of its input, so dV needs no atomics.
template <int H, int T = 8192, bool Carry = false>
__aicore__ inline void finish(G dy, G x, G m, G weight, G dv, G dw, G future, G direct) {
    constexpr int C = 64, K = C * D;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 36000 * 4);
    auto z = buf.Get<float>(), g = z[K], a = g[K], v = a[K], u = v[K], rate = u[K], w = rate[C],
         dwbuf = w[C * 8];
    if (H == 4) {
        DataCopy(rate, weight, 8);
        PipeBarrier<PIPE_ALL>();
    }
    for (int i = GetBlockIdx() * C; i < T; i += C * GetBlockNum()) {
        DataCopy(z, x[i * D], K);
        if (H == 1)
            DataCopy(rate, weight[i], C);
        Duplicate(u, 0.f, K);
        PipeBarrier<PIPE_ALL>();
        for (int h = 0; h < H; h++) {
            uint16_t n = (i + C < T) ? C : C - 1;
            DataCopy(g, dy[((i + 1) * H + h) * D], {n, 12, (H - 1) * 12, 0});
            DataCopy(a, m[(i * H + h) * D], {C, 12, (H - 1) * 12, 0});
            if (n < C)
                Duplicate(g[(C - 1) * D], 0.f, D);
            if (H == 1)
                Brcb(w, rate, C / 8, {1, 8});
            PipeBarrier<PIPE_ALL>();
            if constexpr (Carry) {
                DataCopy(v, future[(i * H + h) * D], {C, 12, (H - 1) * 12, 0});
                PipeBarrier<PIPE_ALL>();
                Add(g, g, v, K);
                PipeBarrier<PIPE_V>();
            }
            Sub(a, z, a, K);
            if (H == 4)
                Muls(v, g, rate.GetValue(h), K);
            else {
                Mul(v, g, w, 64, C, {1, 1, 0, 12, 12, 1});
                Mul(v[64], g[64], w, 32, C, {1, 1, 0, 12, 12, 1});
            }
            PipeBarrier<PIPE_V>();
            Mul(a, a, g, K);
            Add(u, u, v, K);
            PipeBarrier<PIPE_V>();
            Add(a, a, a[64], 32, C, {1, 1, 1, 12, 12, 12});
            PipeBarrier<PIPE_V>();
            WholeReduceSum(dwbuf[h * C], a, 64, C, 1, 1, 12);
            if constexpr (Carry) {
                PipeBarrier<PIPE_ALL>();
                DataCopy(a, direct[(i * H + h) * D], {C, 12, (H - 1) * 12, 0});
                PipeBarrier<PIPE_ALL>();
                if (H == 4)
                    Muls(v, g, 1.f - rate.GetValue(h), K);
                else {
                    Muls(w, w, -1.f, C * 8);
                    PipeBarrier<PIPE_V>();
                    Adds(w, w, 1.f, C * 8);
                    PipeBarrier<PIPE_V>();
                    Mul(v, g, w, 64, C, {1, 1, 0, 12, 12, 1});
                    Mul(v[64], g[64], w, 32, C, {1, 1, 0, 12, 12, 1});
                }
                PipeBarrier<PIPE_V>();
                Add(a, a, v, K);
                PipeBarrier<PIPE_ALL>();
                DataCopy(dw[T * H + (i * H + h) * D], a, {C, 12, 0, (H - 1) * 12});
            }
            PipeBarrier<PIPE_ALL>();
        }
        DataCopy(dv[i * D], u, K);
        DataCopy(dw[i * H], dwbuf, C * H);
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace state
extern "C" __global__ __aicore__ void state_grad(GM_ADDR dy, GM_ADDR x, GM_ADDR m, GM_ADDR w,
                                                 GM_ADDR dv, GM_ADDR dw, GM_ADDR q, GM_ADDR s,
                                                 uint32_t heads, uint32_t flags) {
    using namespace state;
    if (flags && heads == 1)
        finish<1, 32768>(gm(dy), gm(x), gm(m), gm(w), gm(dv), gm(dw), gm(q), gm(s));
    else if (flags)
        finish<4, 32768>(gm(dy), gm(x), gm(m), gm(w), gm(dv), gm(dw), gm(q), gm(s));
    else if (heads == 1)
        finish<1>(gm(dy), gm(x), gm(m), gm(w), gm(dv), gm(dw), gm(q), gm(s));
    else
        finish<4>(gm(dy), gm(x), gm(m), gm(w), gm(dv), gm(dw), gm(q), gm(s));
}

// The 32768-row affine scan factors as 32 x 32 x 32. Each launch
// composes five doublings in UB. Reload the preceding group to keep the
// same floating-point tree even across boundaries. Input and output share
// the layout of scan35_stage; reversing the rows gives the adjoint.
namespace state {
template <bool Back, bool Compact>
__aicore__ inline void compose(G X, G Y, uint32_t heads, uint32_t stage) {
    constexpr int G = 32, D = 96, R = 2 * G;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 2 * R * (D + 8) * 4);
    auto b = buf.Get<float>(), prev = b[R * D], a = prev[R * D], pa = a[R * 8];
    int rows = 32768 * heads;
    int stride = heads << (stage * 5);
    uint16_t sa = stride - 1, sb = (stride - 1) * 12;
    for (int j = GetBlockIdx(); j < rows / G; j += GetBlockNum()) {
        int at = j / stride * G * stride + j % stride;
        int halo = (Back ? at + stride * G < rows : j >= stride) ? G : 0;
        int start = Back ? at : at - halo * stride;
        uint16_t n = G + halo;
        DataCopy(a, X[start * 8], {n, 1, sa, 0});
        DataCopy(b, X[rows * 8 + start * D], {n, 12, sb, 0});
        PipeBarrier<PIPE_ALL>();
        for (int gap = 1; gap < G; gap *= 2) {
            int k = n - gap;
            int from = Back ? gap : 0, to = Back ? 0 : gap;
            Adds(prev, b[from * D], 0.f, k * D);
            Adds(pa, a[from * 8], 0.f, k * 8);
            PipeBarrier<PIPE_V>();
            MulAddDst(b[to * D], prev, a[to * 8], 64, k, {1, 1, 0, 12, 12, 1});
            MulAddDst(b[to * D + 64], prev[64], a[to * 8], 32, k, {1, 1, 0, 12, 12, 1});
            PipeBarrier<PIPE_V>();
            Mul(a[to * 8], a[to * 8], pa, k * 8);
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_ALL>();
        int skip = Back ? 0 : halo;
        if (stage < 2)
            DataCopy(Y[at * 8], a[skip * 8], {G, 1, 0, sa});
        int base = Compact && stage == 2 ? 0 : rows * 8;
        DataCopy(Y[base + at * D], b[skip * D], {G, 12, 0, sb});
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace state
extern "C" __global__ __aicore__ void stream_scan(GM_ADDR x, GM_ADDR y, GM_ADDR c, GM_ADDR d,
                                                  GM_ADDR e, GM_ADDR f, GM_ADDR g, GM_ADDR h,
                                                  uint32_t heads, uint32_t stage) {
    state::compose<false, false>(state::gm(x), state::gm(y), heads, stage);
}

// The initial 32k sequence has no incoming state. Fuse the weights and
// reset flags into the first stage, then scan backwards in place order
// for the adjoint. Stage 2 returns only the 96 value channels.
extern "C" __global__ __aicore__ void initial_scan(GM_ADDR x, GM_ADDR w, GM_ADDR ok, GM_ADDR out,
                                                   GM_ADDR p, GM_ADDR q, GM_ADDR r, GM_ADDR s,
                                                   uint32_t heads, uint32_t flags) {
    using namespace state;
    auto X = gm(x), W = gm(w), M = gm(ok), Y = gm(out);
    if (flags == 0)
        scan<false, false, 32768, 32>(X, W, M, Y, heads, X);
    else if (flags == 3)
        scan<true, false, 32768, 32>(X, W, M, Y, heads, X);
    else if (flags < 3)
        compose<false, true>(X, Y, heads, flags);
    else
        compose<true, true>(X, Y, heads, flags - 3);
}

// For each token type m_i is the incoming state and y_i the new state.
// z_i = same_i * (dm_i + (1-w_i) * (dy_i + z_{i+1})).
extern "C" __global__ __aicore__ void carry_scan(GM_ADDR x, GM_ADDR w, GM_ADDR ok, GM_ADDR out,
                                                 GM_ADDR extra, GM_ADDR p, GM_ADDR q, GM_ADDR s,
                                                 uint32_t heads, uint32_t flags) {
    using namespace state;
    if (flags)
        scan<true, false, 32768, 32, true>(gm(x), gm(w), gm(ok), gm(out), heads, gm(extra));
    else
        scan<false, false, 32768, 32, true>(gm(x), gm(w), gm(ok), gm(out), heads, gm(extra));
}

// The first T*H elements of dw hold rate gradients, followed by d(initial).
extern "C" __global__ __aicore__ void carry_grad(GM_ADDR dy, GM_ADDR x, GM_ADDR m, GM_ADDR w,
                                                 GM_ADDR dv, GM_ADDR dw, GM_ADDR q, GM_ADDR s,
                                                 uint32_t heads, uint32_t flags) {
    using namespace state;
    if (heads == 1)
        finish<1, 32768, true>(gm(dy), gm(x), gm(m), gm(w), gm(dv), gm(dw), gm(q), gm(s));
    else
        finish<4, 32768, true>(gm(dy), gm(x), gm(m), gm(w), gm(dv), gm(dw), gm(q), gm(s));
}
