#include "kernel_operator.h"
using namespace AscendC;
namespace hot {
constexpr int T = 8192, D = 64, S = 64 * D, H = 4, R = 128, N = T * H * D;
using BF = bfloat16_t;
template <class V> __aicore__ inline GlobalTensor<V> tensor(GM_ADDR p) {
    GlobalTensor<V> g;
    g.SetGlobalBuffer((__gm__ V *)p);
    return g;
}
// One 64-token query tile per head. Put each KV tile in its own
// group and the halo of the following group for the matrix engine.
__aicore__ inline void run(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR p, GM_ADDR r, GM_ADDR s) {
    auto Q = tensor<BF>(a), K = tensor<BF>(b), V = tensor<BF>(c);
    auto X = tensor<float>(p), Y = tensor<float>(r), Z = tensor<float>(s);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 8 * S * 4);
    auto q = buf.Get<float>(), k = q[S], v = k[S], k2 = v[S], v2 = k2[S];
    auto qb = v2[S].ReinterpretCast<BF>(), kb = qb[S], vb = kb[S];
    for (int j = GetBlockIdx(); j < T / 64 * H; j += GetBlockNum()) {
        const int off = (j / 4) * 64 * 256 + (j % 4) * 64;
        const bool next = j + 4 < T / 64 * 4;
        {
            DataCopy(qb, Q[off], {64, 2, 14, 0});
            DataCopy(qb[S / 2], Q[off + 32], {64, 2, 14, 0});
            DataCopy(kb, K[off], {64, 2, 14, 0});
            DataCopy(kb[S / 2], K[off + 32], {64, 2, 14, 0});
            DataCopy(vb, V[off], {64, 4, 12, 0});
            PipeBarrier<PIPE_ALL>();
            Cast(q, qb, RoundMode::CAST_NONE, 3 * S);
            PipeBarrier<PIPE_ALL>();
            DataCopy(X[j * S], q, S);
            DataCopy(Y[j * 2 * S + S / 2], k, {2, S / 16, 0, S / 16});
            DataCopy(Z[j * 2 * S + S], v, S);
            if (next) {
                DataCopy(Y[(j + 4) * 2 * S], k, {2, S / 16, 0, S / 16});
                DataCopy(Z[(j + 4) * 2 * S], v, S);
            }
            if (j < 4) {
                Duplicate(k2, 0.f, S);
                PipeBarrier<PIPE_ALL>();
                DataCopy(Y[j * 2 * S], k2, {2, S / 16, 0, S / 16});
                DataCopy(Z[j * 2 * S], k2, S);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace hot
extern "C" __global__ __aicore__ void hot_pack(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR p,
                                               GM_ADDR r, GM_ADDR s, GM_ADDR u, GM_ADDR w,
                                               uint32_t n, uint32_t back) {
    hot::run(a, b, c, p, r, s);
}
extern "C" __global__ __aicore__ void hot_score(GM_ADDR x, GM_ADDR consts, GM_ADDR y, GM_ADDR u,
                                                GM_ADDR v, GM_ADDR w, GM_ADDR r, GM_ADDR s,
                                                uint32_t n, uint32_t flags) {
    auto X = hot::tensor<float>(x), C = hot::tensor<float>(consts), Y = hot::tensor<float>(y);
    constexpr int S = 64 * 128;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 5 * S * 4);
    auto f = buf.Get<float>(), mask = f[S], both = mask[S], pos = both[S], out = pos[S];
    int h = GetBlockIdx() % 4;
    DataCopy(f, C[h * S], S);
    DataCopy(mask, C[(GetBlockIdx() < 4 ? 5 : 4) * S], S);
    for (int j = GetBlockIdx(); j < int(n); j += GetBlockNum()) {
        if (j == int(GetBlockNum()) + h)
            DataCopy(mask, C[4 * S], S);
        {
            DataCopy(both, X[j * 2 * S], 2 * S);
            PipeBarrier<PIPE_ALL>();
            Mul(pos, pos, f, S);
            PipeBarrier<PIPE_V>();
            Add(both, both, pos, S);
            PipeBarrier<PIPE_V>();
            Muls(both, both, 0.125f, S);
            PipeBarrier<PIPE_V>();
            Add(out, both, mask, S);
            PipeBarrier<PIPE_ALL>();
            DataCopy(Y[j * S], out, S);
        }
        PipeBarrier<PIPE_ALL>();
    }
}

namespace pages {
constexpr int D = 256, N = 16 * D;
using BF = bfloat16_t;
template <class V> __aicore__ inline GlobalTensor<V> gm(GM_ADDR p) {
    GlobalTensor<V> g;
    g.SetGlobalBuffer((__gm__ V *)p);
    return g;
}

__aicore__ inline void run(GM_ADDR q, GM_ADDR k, GM_ADDR route, GM_ADDR par, GM_ADDR table,
                           GM_ADDR idx, GM_ADDR score, GM_ADDR aux, uint32_t t) {

    auto Q = gm<BF>(q), K = gm<BF>(k);
    auto F = gm<float>(route), P = gm<float>(par), A = gm<float>(table);
    auto I = gm<float>(idx), S = gm<float>(score);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 16384 * 4);
    auto x = buf.Get<float>(), prod = x[N], query = prod[N];
    auto pos = query[D], fade = pos[16], bias = fade[64], f = bias[64], p = f[8], mask = p[16],
         r = mask[64], tmp = r[64], temp = tmp[64], re = temp[64];
    auto kb = re[64].ReinterpretCast<BF>(), qb = kb[N];
    DataCopy(p, P, 16);
    PipeBarrier<PIPE_ALL>();
    for (int j = GetBlockIdx(); j < int(t); j += GetBlockNum()) {
        DataCopy(qb, Q[j * D], D);

        DataCopy(f, F[j * 8], 8);
        Duplicate(fade, 0.f, 64);
        Duplicate(x, 0.f, N);
        PipeBarrier<PIPE_ALL>();
        Cast(query, qb, RoundMode::CAST_NONE, D);
        auto scale = re[64 + N / 2 + 128], prior = scale[64], offset = prior[64], cf = offset[64],
             extra = cf[64];
        for (int a = 0; a < 4; a++) {
            int picked = (int)f.GetValue(a);
            int lo = ((picked + 1) / 4) * 4;
            float conf = f.GetValue(a + 4);
            for (int b = 0; b < 4; b++) {
                int off = a * 4 + b;
                bool valid = picked >= 0 && lo + b < j - 64;
                pos.SetValue(off, valid ? float(lo + b) : -1.f);
                for (int h = 0; h < 4; h++) {
                    int i = off * 4 + h;
                    prior.SetValue(i, p.GetValue(h));
                    scale.SetValue(i, p.GetValue(4 + h));
                    offset.SetValue(i, p.GetValue(8 + h));
                    cf.SetValue(i, conf);
                    mask.SetValue(i, ((picked + 1) & 3) == b ? 1.f : 0.f);
                }
            }
            if (picked >= 0 && lo < j - 64) {
                DataCopy(fade[a * 16], A[(t - 1 - j + lo) * 4], 16);
                DataCopy(kb[a * 4 * D], K[lo * D], 4 * D);
            }
        }
        PipeBarrier<PIPE_ALL>();
        // Keep confidence scaling separate from bias addition. Rounding
        // changes here can move the next block to a different hash bucket.
        Mul(extra, scale, cf, 64);
        Mul(tmp, offset, mask, 64);
        for (int a = 0; a < 4; a++)
            if (pos.GetValue(a * 4) >= 0)
                Cast(x[a * 4 * D], kb[a * 4 * D], RoundMode::CAST_NONE, 4 * D);
        PipeBarrier<PIPE_V>();
        Add(prior, prior, extra, 64);
        PipeBarrier<PIPE_V>();
        Add(bias, prior, tmp, 64);
        PipeBarrier<PIPE_V>();
        for (int i = 0; i < 4; i++)
            Mul(prod[i * 64], x[i * 64], query[i * 64], 64, 16, {1, 1, 1, 32, 32, 0});
        PipeBarrier<PIPE_V>();
        WholeReduceSum(tmp, prod, 32, 64, 1, 1, 8);
        WholeReduceSum(temp, prod[32], 32, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Mul(temp, temp, fade, 64);
        PipeBarrier<PIPE_V>();
        Add(tmp, tmp, temp, 64);
        PipeBarrier<PIPE_V>();
        Muls(tmp, tmp, .125f, 64);
        PipeBarrier<PIPE_V>();
        Add(r, tmp, bias, 64);
        PipeBarrier<PIPE_ALL>();
        DataCopy(I[j * 16], pos, 16);

        for (int i = 0; i < 16; i++)
            if (pos.GetValue(i) < 0)
                for (int h = 0; h < 4; h++)
                    r.SetValue(4 * i + h, -1.e4f);
        PipeBarrier<PIPE_ALL>();
        DataCopy(S[j * 64], r, 64);
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace pages
extern "C" __global__ __aicore__ void pages_exact(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d,
                                                  GM_ADDR e, GM_ADDR f, GM_ADDR g, GM_ADDR h,
                                                  uint32_t n, uint32_t flags) {
    pages::run(a, b, c, d, e, f, g, h, n);
}
