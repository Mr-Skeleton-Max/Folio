#include "kernel_operator.h"
using namespace AscendC;
// One vector worker per (query, head). Slots 0..64 are local,
// 65..71 are alignment padding, 72..87 are the four selected pages.
// The direct output head contributes a second gradient to the remote
// values and through their scores to the entire attention distribution.
namespace sparse {
using BF = bfloat16_t;
using V = LocalTensor<float>;
constexpr int N = 88, T = 8192, D = N * 64;
template <class A> __aicore__ inline GlobalTensor<A> gm(GM_ADDR p) {
    GlobalTensor<A> g;
    g.SetGlobalBuffer((__gm__ A *)p);
    return g;
}
template <int Count> __aicore__ inline void reduce(V x) {
    for (int n = Count / 2; n; n >>= 1) {
        Add(x, x, x[n * 64], n * 64);
        PipeBarrier<PIPE_V>();
    }
}
__aicore__ inline void pool(V x) {
    reduce<64>(x);
    reduce<16>(x[72 * 64]);
    Add(x, x, x[64 * 64], 64);
    PipeBarrier<PIPE_V>();
}
template <bool Back>
__aicore__ inline void run(GM_ADDR query, GM_ADDR keys, GM_ADDR values, GM_ADDR meta,
                           GM_ADDR params, GM_ADDR y, GM_ADDR rem, GM_ADDR w, uint32_t width) {
    auto Q = gm<BF>(query), K = gm<BF>(keys), A = gm<BF>(values), Y = gm<BF>(y);
    auto G = gm<float>(y), O = gm<float>(rem), M = gm<float>(meta), P = gm<float>(params),
         W = gm<float>(w);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 46000 * 4);
    auto k = buf.Get<float>(), v = k[D], p = v[D], dk = p[D], dv = dk[D], q = dv[D], g = q[64],
         cold = g[64];
    auto a = cold[64], b = a[128], z = b[128], weight = z[128], bias = weight[128], d = bias[128],
         bt = d[128];
    auto br = bt[128], bp = br[1024], rec = bp[1024], cfg = rec[8], tab = cfg[16], res = tab[32],
         u = res[8];
    auto kb = u[128].ReinterpretCast<BF>(), vb = kb[D], qb = vb[D];
    const int h = GetBlockIdx() % 4, base = 16 + h * T;
    DataCopy(cfg, P, 16);
    DataCopy(d, P[base + T - 65], 72);
    PipeBarrier<PIPE_ALL>();
    float scale = cfg.GetValue(4 + h), baseBias = cfg.GetValue(h), focus = cfg.GetValue(8 + h);
    for (int task = GetBlockIdx(); task < 4 * T; task += GetBlockNum()) {
        int i = task >> 2, skip = i < 64 ? 64 - i : 0;
        int start = (i + skip - 64) * 256 + h * 64;
        uint16_t count = 65 - skip;
        DataCopy(qb, Q[task * 64], 64);
        DataCopy(rec, M[i * 8], 8);
        DataCopy(kb[skip * 64], K[start], {count, 4, 12, 0});
        DataCopy(vb[skip * 64], A[start], {count, 4, 12, 0});
        Duplicate(bias, 0.f, 128);
        Duplicate(a, 0.f, 128);
        Duplicate(b, 0.f, 128);
        if (Back) {
            DataCopy(g, G[i * 320 + h * 64], 64);
            if (h == 0)
                DataCopy(cold, G[i * 320 + 256], 64);
            if (width == 88)
                DataCopy(weight, W[task * 88], 88);
            else {
                DataCopy(weight, W[task * 144 + (i & 63)], 72);
                DataCopy(weight[72], W[task * 144 + 128], 16);
            }
        }
        PipeBarrier<PIPE_ALL>();
        int pages[4], mark[4];
        for (int l = 0; l < 4; l++) {
            int picked = (int)rec.GetValue(l);
            int lo = (picked + 1) & ~3;
            mark[l] = (picked + 1) & 3;
            int pos = picked >= 0 && lo < i - 64 && lo >= 0 ? lo : -1;
            pages[l] = pos;
            if (pos >= 0) {
                DataCopy(kb[(72 + 4 * l) * 64], K[pos * 256 + h * 64], {4, 4, 12, 0});
                DataCopy(vb[(72 + 4 * l) * 64], A[pos * 256 + h * 64], {4, 4, 12, 0});
                DataCopy(tab[l * 8], P[base + T - 1 - i + pos], 8);
            }
        }
        Cast(q, qb, RoundMode::CAST_NONE, 64);
        Cast(k[skip * 64], kb[skip * 64], RoundMode::CAST_NONE, count * 64);
        Cast(v[skip * 64], vb[skip * 64], RoundMode::CAST_NONE, count * 64);
        if (skip) {
            Duplicate(k, 0.f, skip * 64);
            Duplicate(v, 0.f, skip * 64);
        }
        Duplicate(k[65 * 64], 0.f, 7 * 64);
        Duplicate(v[65 * 64], 0.f, 7 * 64);
        PipeBarrier<PIPE_ALL>();
        for (int l = 0; l < 4; l++) {
            int row = 72 + l * 4;
            if (pages[l] < 0) {
                Duplicate(k[row * 64], 0.f, 256);
                Duplicate(v[row * 64], 0.f, 256);
            } else {
                Cast(k[row * 64], kb[row * 64], RoundMode::CAST_NONE, 256);
                Cast(v[row * 64], vb[row * 64], RoundMode::CAST_NONE, 256);
            }
            float prior = baseBias + scale * rec.GetValue(4 + l);
            for (int j = 0; j < 4; j++) {
                bool ok = pages[l] >= 0 && pages[l] + j < i - 64;
                d.SetValue(row + j, ok ? tab.GetValue(8 * l + j) : 0.f);
                if (!Back)
                    bias.SetValue(row + j, ok ? prior + (j == mark[l] ? focus : 0.f) : -1.e4f);
            }
        }
        if (Back) {
            if (width != 88)
                for (int j = 65; j < 72; j++)
                    weight.SetValue(j, 0.f);
            if (h == 0)
                Add(cold, cold, g, 64);
            else
                Adds(cold, g, 0.f, 64);
        } else {
            for (int j = 0; j < skip; j++)
                bias.SetValue(j, -1.e4f);
            for (int j = 65; j < 72; j++)
                bias.SetValue(j, -1.e4f);
        }
        PipeBarrier<PIPE_ALL>();
        if (!Back) {
            Mul(p, k, q, 64, N, {1, 1, 1, 8, 8, 0});
            PipeBarrier<PIPE_V>();
            WholeReduceSum(a, p, 32, N, 1, 1, 8);
            WholeReduceSum(b, p[32], 32, N, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Mul(b, b, d, N);
            PipeBarrier<PIPE_V>();
            Add(z, a, b, N);
            PipeBarrier<PIPE_V>();
            Muls(z, z, .125f, N);
            PipeBarrier<PIPE_V>();
            Add(z, z, bias, N);
            PipeBarrier<PIPE_V>();
            Duplicate(z[N], -1.e20f, 128 - N);
            PipeBarrier<PIPE_V>();
            Max(u, z, z[64], 64);
            PipeBarrier<PIPE_V>();
            WholeReduceMax(u[64], u, 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_ALL>();
            Adds(z, z, -u.GetValue(64), 128);
            PipeBarrier<PIPE_V>();
            Exp(z, z, 128);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(u, z, 64, 2, 1, 1, 8);
            PipeBarrier<PIPE_ALL>();
            Muls(weight, z, 1.f / (u.GetValue(0) + u.GetValue(1)), 128);
            PipeBarrier<PIPE_V>();
            Brcb(br, weight, 11, {1, 8});
            PipeBarrier<PIPE_V>();
            Mul(p, v, br, 64, N, {1, 1, 0, 8, 8, 1});
            PipeBarrier<PIPE_V>();
            pool(p);
            Add(p, p, p[72 * 64], 64);
            PipeBarrier<PIPE_V>();
            Cast(qb, p, RoundMode::CAST_RINT, 64);
            PipeBarrier<PIPE_ALL>();
            DataCopy(W[task * N], weight, N);
            DataCopy(Y[task * 64], qb, 64);
            if (h == 0)
                DataCopy(O[i * 64], p[72 * 64], 64);
        } else {
            Mul(p, v, g, 64, 65, {1, 1, 1, 8, 8, 0});
            Mul(p[72 * 64], v[72 * 64], cold, 64, 16, {1, 1, 1, 8, 8, 0});
            Duplicate(p[65 * 64], 0.f, 7 * 64);
            Brcb(br, weight, 11, {1, 8});
            PipeBarrier<PIPE_V>();
            WholeReduceSum(a, p, 64, N, 1, 1, 8);
            Mul(dv, g, br, 64, 65, {1, 1, 0, 8, 0, 1});
            Mul(dv[72 * 64], cold, br[72 * 8], 64, 16, {1, 1, 0, 8, 0, 1});
            PipeBarrier<PIPE_V>();
            Mul(b, a, weight, N);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(u, b, 64, 2, 1, 1, 8);
            PipeBarrier<PIPE_ALL>();
            Adds(a, a, -(u.GetValue(0) + u.GetValue(1)), N);
            PipeBarrier<PIPE_V>();
            Mul(a, a, weight, N);
            PipeBarrier<PIPE_V>();
            Muls(z, a, .125f, N);
            PipeBarrier<PIPE_V>();
            Mul(bt, z, d, N);
            Brcb(br, z, 11, {1, 8});
            PipeBarrier<PIPE_V>();
            Brcb(bp, bt, 11, {1, 8});
            Mul(p, k, br, 32, N, {1, 1, 0, 8, 8, 1});
            Mul(dk, q, br, 32, N, {1, 1, 0, 8, 0, 1});
            PipeBarrier<PIPE_V>();
            Mul(p[32], k[32], bp, 32, N, {1, 1, 0, 8, 8, 1});
            Mul(dk[32], q[32], bp, 32, N, {1, 1, 0, 8, 0, 1});
            PipeBarrier<PIPE_V>();
            pool(p);
            Add(p, p, p[72 * 64], 64);
            PipeBarrier<PIPE_ALL>();
            float db = 0.f, df = 0.f;
            for (int l = 0; l < 4; l++) {
                int at = 72 + l * 4;
                float tot =
                    a.GetValue(at) + a.GetValue(at + 1) + a.GetValue(at + 2) + a.GetValue(at + 3);
                db += tot;
                df += a.GetValue(at + mark[l]);
                res.SetValue(l, tot * scale);
            }
            res.SetValue(4, db);
            res.SetValue(5, df);
            res.SetValue(6, 0.f);
            res.SetValue(7, 0.f);
            PipeBarrier<PIPE_ALL>();
            DataCopy(O[task * 64], p, 64);
            DataCopy(O[3 * T * 256 + task * 8], res, 8);
            PipeBarrier<PIPE_ALL>();
            SetAtomicAdd<float>();
            DataCopy(O[T * 256 + start], dk[skip * 64], {count, 8, 0, 24});
            DataCopy(O[2 * T * 256 + start], dv[skip * 64], {count, 8, 0, 24});
            for (int l = 0; l < 4; l++)
                if (pages[l] >= 0) {
                    int offset = pages[l] * 256 + h * 64;
                    DataCopy(O[T * 256 + offset], dk[(72 + 4 * l) * 64], {4, 8, 0, 24});
                    DataCopy(O[2 * T * 256 + offset], dv[(72 + 4 * l) * 64], {4, 8, 0, 24});
                }
            PipeBarrier<PIPE_ALL>();
            SetAtomicNone();
        }
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace sparse
extern "C" __global__ __aicore__ void sparse_read(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR meta,
                                                  GM_ADDR params, GM_ADDR y, GM_ADDR rem, GM_ADDR w,
                                                  uint32_t width, uint32_t back) {
    if (back)
        sparse::run<true>(q, k, v, meta, params, y, rem, w, width);
    else
        sparse::run<false>(q, k, v, meta, params, y, rem, w, width);
}
