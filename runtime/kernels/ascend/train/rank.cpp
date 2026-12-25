#include "kernel_operator.h"
using namespace AscendC;
// Candidate-major similarities stay in four planes of 64 entries.
// Per tile save three mixture planes, location, probability and sigmoid.
// The page choice is discrete. The log-normalizer sees all valid slots.
namespace routing {
constexpr int B = 16, N = B * 64;
using GM = GlobalTensor<float>;
using Vec = LocalTensor<float>;
__aicore__ inline GM tensor(GM_ADDR p) {
    GM g;
    g.SetGlobalBuffer((__gm__ float *)p);
    return g;
}
__aicore__ inline void best4(Vec ids, Vec score, Vec out) {
    int picks[4] = {-1, -1, -1, -1};
    float best[4] = {-1.e4f, -1.e4f, -1.e4f, -1.e4f};
    int page[4] = {-1, -1, -1, -1};
    for (int i = 0; i < 64; i++) {
        int at = (int)ids.GetValue(i);
        if (at < 0)
            continue;
        float val = score.GetValue(i);
        if (val <= best[3])
            continue;
        int pg = (at + 1) >> 2, old = 3;
        for (int z = 0; z < 4; z++)
            if (page[z] == pg)
                old = z;
        if (val <= best[old])
            continue;
        while (old > 0 && val > best[old - 1]) {
            best[old] = best[old - 1];
            page[old] = page[old - 1];
            picks[old] = picks[old - 1];
            --old;
        }
        best[old] = val;
        page[old] = pg;
        picks[old] = i;
    }
    for (int k = 0; k < 4; k++) {
        out.SetValue(k, picks[k] < 0 ? -1.f : ids.GetValue(picks[k]));
        out.SetValue(8 + k, (float)picks[k]);
    }
}
template <int N> __aicore__ inline void dot3(Vec dst, Vec x, Vec tmp, float a, float b, float c) {
    Muls(dst, x, a, N);
    Muls(tmp, x[N], b, N);
    Muls(tmp[N], x[2 * N], c, N);
    PipeBarrier<PIPE_V>();
    Add(dst, dst, tmp, N);
    PipeBarrier<PIPE_V>();
    Add(dst, dst, tmp[N], N);
    PipeBarrier<PIPE_V>();
}
// Wide exploration normalizes over a whole row. Reduce full 64-float
// vector lanes and the final partial lane with the same row stride.
template <int Width, int B> __aicore__ inline void row_sum(Vec dst, Vec src, Vec tmp) {
    WholeReduceSum(dst, src, 64, B, 1, 1, Width / 8);
    for (int at = 64; at < Width; at += 64) {
        int lanes = Width - at < 64 ? Width - at : 64;
        WholeReduceSum(tmp, src[at], lanes, B, 1, 1, Width / 8);
        PipeBarrier<PIPE_V>();
        Add(dst, dst, tmp, B);
        PipeBarrier<PIPE_V>();
    }
}
template <bool Back, int Width = 64>
__aicore__ inline void run(GM_ADDR dots, GM_ADDR prior, GM_ADDR params, GM_ADDR ids, GM_ADDR result,
                           GM_ADDR tape, GM_ADDR dg, GM_ADDR dp, uint32_t t) {
    constexpr int B = Width == 64 ? 16 : 8, N = Width * B;
    static_assert(Width == 64 || (Back && (Width == 112 || Width == 160)), "invalid rank width");
    auto X = tensor(dots), P = tensor(prior), W = tensor(params), I = tensor(ids),
         O = tensor(result), S = tensor(tape), G = tensor(dg), D = tensor(dp);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 36000 * 4);
    auto x = buf.Get<float>(), mix = x[4 * N], loc = mix[3 * N], prob = loc[N], sig = prob[N],
         id = sig[N];
    auto a = id[N], b = a[N], c = b[N], u = c[N], e = u[N], f = e[N], tmp = f[N], dx = tmp[2 * N],
         dgate = dx[4 * N];
    auto wide = dgate[3 * N], out = wide[24 * B], pr = out[16 * B], w = pr[3 * B], small = w[16],
         r = small[B * 16], dy = r[4 * B];
    DataCopy(w, W, 16);
    PipeBarrier<PIPE_ALL>();
    float weight[9];
    for (int i = 0; i < 9; i++)
        weight[i] = w.GetValue(i);
    float thr = w.GetValue(9);
    for (int j = GetBlockIdx(); j < int(t / B); j += GetBlockNum()) {
        for (int i = 0; i < 4; i++)
            DataCopy(x[i * N], X[j * N * 4 + i * Width], {B, Width / 8, 3 * Width / 8, 0});
        DataCopy(id, I[j * N], N);
        if (!Back)
            DataCopy(pr, P[j * 3 * B], 3 * B);
        else {
            DataCopy(mix, S[j * 6 * N], 6 * N);
            DataCopy(out, O[j * B * 16], B * 16);
            DataCopy(dy, G[j * B * 4], B * 4);
        }
        PipeBarrier<PIPE_ALL>();
        Muls(x[N], x[N], 4.f, 2 * N);
        PipeBarrier<PIPE_V>();
        if (!Back) {
            Brcb(wide, pr, 3 * B / 8, {1, 8});
            Duplicate(out, 0.f, B * 16);
            for (int i = 0; i < 3; i++) {
                dot3<N>(mix[i * N], x, tmp, weight[i * 3], weight[i * 3 + 1], weight[i * 3 + 2]);
                Add(mix[i * N], mix[i * N], wide[i * 8], 64, B, {1, 1, 0, 8, 8, 3});
            }
            PipeBarrier<PIPE_V>();
            Max(a, mix, mix[N], N);
            PipeBarrier<PIPE_V>();
            Max(a, a, mix[2 * N], N);
            PipeBarrier<PIPE_V>();
            for (int i = 0; i < 3; i++)
                Sub(mix[i * N], mix[i * N], a, N);
            PipeBarrier<PIPE_V>();
            Exp(mix, mix, 3 * N);
            PipeBarrier<PIPE_V>();
            Add(a, mix, mix[N], N);
            PipeBarrier<PIPE_V>();
            Add(a, a, mix[2 * N], N);
            PipeBarrier<PIPE_V>();
            for (int i = 0; i < 3; i++)
                Div(mix[i * N], mix[i * N], a, N);
            PipeBarrier<PIPE_V>();
            Mul(a, mix, x, 3 * N);
            PipeBarrier<PIPE_V>();
            Add(loc, a, b, N);
            PipeBarrier<PIPE_V>();
            Add(loc, loc, c, N);
            Adds(b, x[3 * N], -thr, N);
            PipeBarrier<PIPE_V>();
            Muls(f, loc, 4.f, N);
            Muls(a, b, 18.f, N);
            PipeBarrier<PIPE_V>();
            Add(f, f, x[3 * N], N);
            Abs(b, a, N);
            Maxs(c, a, 0.f, N);
            PipeBarrier<PIPE_V>();
            Muls(b, b, -1.f, N);
            Muls(sig, a, -1.f, N);
            PipeBarrier<PIPE_V>();
            Exp(b, b, N);
            Exp(sig, sig, N);
            PipeBarrier<PIPE_V>();
            Adds(b, b, 1.f, N);
            Adds(sig, sig, 1.f, N);
            Duplicate(tmp, 1.f, N);
            PipeBarrier<PIPE_V>();
            Ln(b, b, N);
            Div(sig, tmp, sig, N);
            Muls(u, loc, 48.f, N);
            PipeBarrier<PIPE_V>();
            Add(b, b, c, N);
            Mins(e, id, 0.f, N);
            PipeBarrier<PIPE_V>();
            Add(u, u, b, N);
            Adds(a, e, 1.f, N);
            Muls(e, e, 1.e4f, N);
            PipeBarrier<PIPE_V>();
            Mul(u, u, a, N);
            PipeBarrier<PIPE_V>();
            Add(u, u, e, N);
            PipeBarrier<PIPE_V>();
            WholeReduceMax(r, u, 64, B, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
            Brcb(wide, r, B / 8, {1, 8});
            PipeBarrier<PIPE_V>();
            Sub(u, u, wide, 64, B, {1, 1, 0, 8, 8, 1});
            PipeBarrier<PIPE_V>();
            Exp(prob, u, N);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(r, prob, 64, B, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Brcb(wide, r, B / 8, {1, 8});
            PipeBarrier<PIPE_V>();
            Div(prob, prob, wide, 64, B, {1, 1, 0, 8, 8, 1});
            Ln(r, r, B);
            PipeBarrier<PIPE_V>();
            Brcb(wide, r, B / 8, {1, 8});
            Adds(e, loc, -1.f, N);
            PipeBarrier<PIPE_V>();
            Sub(u, u, wide, 64, B, {1, 1, 0, 8, 8, 1});
            Muls(e, e, 24.f, N);
            PipeBarrier<PIPE_V>();
            Add(u, u, e, N);
            PipeBarrier<PIPE_ALL>();
            DataCopy(S[j * 6 * N], mix, 6 * N);
            for (int i = 0; i < B; i++) {
                best4(id[i * 64], f[i * 64], out[i * 16]);
                for (int k = 0; k < 4; k++) {
                    int ix = (int)out.GetValue(i * 16 + 8 + k);
                    out.SetValue(i * 16 + 4 + k, u.GetValue(i * 64 + (ix < 0 ? 0 : ix)));
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(O[j * B * 16], out, B * 16);
        } else {
            Duplicate(a, 0.f, N);
            PipeBarrier<PIPE_ALL>();
            for (int i = 0; i < B; i++) {
                float total = 0.f;
                for (int k = 0; k < 4; k++) {
                    int ix = (int)out.GetValue(i * 16 + 8 + k);
                    if (ix < 0)
                        continue;
                    float grad = dy.GetValue(i * 4 + k);
                    total += grad;
                    if (ix < Width)
                        a.SetValue(i * Width + ix, grad);
                }
                r.SetValue(i, total);
            }
            PipeBarrier<PIPE_ALL>();
            Brcb(wide, r, B / 8, {1, 8});
            Mins(c, id, 0.f, N);
            PipeBarrier<PIPE_V>();
            for (int at = 0; at < Width; at += 64)
                Mul(b[at], prob[at], wide, Width - at < 64 ? Width - at : 64, B,
                    {1, 1, 0, Width / 8, Width / 8, 1});
            Adds(c, c, 1.f, N);
            PipeBarrier<PIPE_V>();
            Sub(b, a, b, N);
            PipeBarrier<PIPE_V>();
            Mul(b, b, c, N);
            Muls(a, a, 24.f, N);
            PipeBarrier<PIPE_V>();
            Muls(c, b, 48.f, N);
            Mul(dx[3 * N], b, sig, N);
            PipeBarrier<PIPE_V>();
            Add(c, c, a, N);
            Muls(dx[3 * N], dx[3 * N], 18.f, N);
            PipeBarrier<PIPE_V>();
            for (int i = 0; i < 3; i++) {
                Sub(dgate[i * N], x[i * N], loc, N);
                Mul(dx[i * N], mix[i * N], c, N);
            }
            PipeBarrier<PIPE_V>();
            Mul(dgate, dgate, dx, 3 * N);
            PipeBarrier<PIPE_V>();
            row_sum<Width, B>(small[12 * B], dx[3 * N], r);
            for (int i = 0; i < 3; i++) {
                dot3<N>(a, dgate, tmp, weight[i], weight[i + 3], weight[i + 6]);
                Add(dx[i * N], dx[i * N], a, N);
                row_sum<Width, B>(small[i * B], dgate[i * N], r);
                for (int k = 0; k < 3; k++) {
                    Mul(b, dgate[i * N], x[k * N], N);
                    PipeBarrier<PIPE_V>();
                    row_sum<Width, B>(small[(3 + 3 * i + k) * B], b, r);
                    PipeBarrier<PIPE_V>();
                }
            }
            Muls(dx[N], dx[N], 4.f, 2 * N);
            PipeBarrier<PIPE_ALL>();
            for (int i = 0; i < 4; i++)
                DataCopy(P[j * N * 4 + i * Width], dx[i * N], {B, Width / 8, 0, 3 * Width / 8});
            DataCopy(D[j * 13 * B], small, 13 * B);
        }
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace routing
extern "C" __global__ __aicore__ void rank64(GM_ADDR dots, GM_ADDR prior, GM_ADDR params,
                                             GM_ADDR ids, GM_ADDR result, GM_ADDR tape, GM_ADDR dg,
                                             GM_ADDR dp, uint32_t t, uint32_t back) {
    if (back == 112)
        routing::run<true, 112>(dots, prior, params, ids, result, tape, dg, dp, t);
    else if (back == 160)
        routing::run<true, 160>(dots, prior, params, ids, result, tape, dg, dp, t);
    else if (back)
        routing::run<true>(dots, prior, params, ids, result, tape, dg, dp, t);
    else
        routing::run<false>(dots, prior, params, ids, result, tape, dg, dp, t);
}

// The first block keeps the framework's exact 3-way projection and
// log-softmax order. Select four distinct pages and fetch their confidence
// here so no general scatter or gather is needed for these four slots.
extern "C" __global__ __aicore__ void choose64(GM_ADDR dots, GM_ADDR ids, GM_ADDR loc, GM_ADDR lh,
                                               GM_ADDR result, GM_ADDR a, GM_ADDR b, GM_ADDR c,
                                               uint32_t t, uint32_t flags) {
    using namespace routing;
    auto X = tensor(dots), I = tensor(ids), L = tensor(loc), H = tensor(lh), Y = tensor(result);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 8 * N * 4);
    auto sim = buf.Get<float>(), pos = sim[N], z = pos[N], logp = z[N], score = logp[N],
         bias = score[N], out = bias[N];
    for (int i = GetBlockIdx() * B; i < int(t); i += GetBlockNum() * B) {
        DataCopy(sim, X[i * 256 + 192], {B, 8, 24, 0});
        DataCopy(pos, I[i * 64], N);
        DataCopy(z, L[i * 64], N);
        DataCopy(logp, H[i * 64], N);
        if (flags)
            DataCopy(out, Y[i * 16], B * 16);
        else
            Duplicate(out, 0.f, B * 16);
        PipeBarrier<PIPE_ALL>();
        Muls(score, z, 4.f, N);
        Adds(bias, z, -1.f, N);
        PipeBarrier<PIPE_V>();
        Add(score, score, sim, N);
        Muls(bias, bias, 24.f, N);
        PipeBarrier<PIPE_V>();
        Add(logp, logp, bias, N);
        PipeBarrier<PIPE_ALL>();
        for (int j = 0; j < B; j++) {
            if (!flags)
                best4(pos[j * 64], score[j * 64], out[j * 16]);
            for (int k = 0; k < 4; k++) {
                int q = (int)out.GetValue(j * 16 + 8 + k);
                if (flags)
                    out.SetValue(j * 16 + k, q < 0 ? -1.f : pos.GetValue(j * 64 + q));
                out.SetValue(j * 16 + 4 + k, logp.GetValue(j * 64 + (q < 0 ? 0 : q)));
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(Y[i * 16], out, B * 16);
        PipeBarrier<PIPE_ALL>();
    }
}
