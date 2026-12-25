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
__aicore__ inline void run(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR p, GM_ADDR r, GM_ADDR s,
                           int tile) {
    auto Q = tensor<BF>(a), K = tensor<BF>(b), V = tensor<BF>(c);
    auto X = tensor<float>(p), Y = tensor<float>(r), Z = tensor<float>(s);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 8 * S * 4);
    auto q = buf.Get<float>(), k = q[S], v = k[S], k2 = v[S], v2 = k2[S];
    auto qb = v2[S].ReinterpretCast<BF>(), kb = qb[S], vb = kb[S];
    for (int j = GetBlockIdx(); j < T / 64 * H; j += GetBlockNum()) {
        const int off = (j / 4) * 64 * 256 + (j % 4) * 64;
        const int base = tile ? ((tile - 1) * T + 64) * 256 : 0;
        const bool next = j + 4 < T / 64 * 4;
        {
            DataCopy(qb, Q[off], {64, 2, 14, 0});
            DataCopy(qb[S / 2], Q[off + 32], {64, 2, 14, 0});
            DataCopy(kb, K[base + off], {64, 2, 14, 0});
            DataCopy(kb[S / 2], K[base + off + 32], {64, 2, 14, 0});
            DataCopy(vb, V[base + off], {64, 4, 12, 0});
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
                if (tile) {
                    int prev = base + off - 64 * 256;
                    DataCopy(kb, K[prev], {64, 2, 14, 0});
                    DataCopy(kb[S / 2], K[prev + 32], {64, 2, 14, 0});
                    DataCopy(vb, V[prev], {64, 4, 12, 0});
                    PipeBarrier<PIPE_ALL>();
                    Cast(k2, kb, RoundMode::CAST_NONE, 2 * S);
                } else {
                    Duplicate(k2, 0.f, S);
                    Duplicate(v2, 0.f, S);
                }
                PipeBarrier<PIPE_ALL>();
                DataCopy(Y[j * 2 * S], k2, {2, S / 16, 0, S / 16});
                DataCopy(Z[j * 2 * S], v2, S);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace hot
extern "C" __global__ __aicore__ void read_pack(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR p,
                                                GM_ADDR r, GM_ADDR s, GM_ADDR u, GM_ADDR w,
                                                uint32_t n, uint32_t back) {
    hot::run(a, b, c, p, r, s, back);
}
extern "C" __global__ __aicore__ void read_score(GM_ADDR x, GM_ADDR consts, GM_ADDR y, GM_ADDR u,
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
            DataCopy(Y[j * 64 * 144], out, {64, 16, 0, 2});
        }
        PipeBarrier<PIPE_ALL>();
    }
}

// The tile-major local logits and the four page logits share one softmax.
// Each 144-float row has disjoint writers for columns 0..127 and 128..143.
namespace farread {
constexpr int D = 256, N = 16 * D, T = 8192;
using BF = bfloat16_t;
template <class V> __aicore__ inline GlobalTensor<V> gm(GM_ADDR p) {
    GlobalTensor<V> g;
    g.SetGlobalBuffer((__gm__ V *)p);
    return g;
}
} // namespace farread
using namespace farread;
extern "C" __global__ __aicore__ void read_qk(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d, GM_ADDR e,
                                              GM_ADDR f, GM_ADDR h, GM_ADDR i, uint32_t n,
                                              uint32_t flags) {
    auto Q = gm<BF>(a), K = gm<BF>(b);
    auto M = gm<float>(c), P = gm<float>(d), Y = gm<float>(e);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 16384 * 4);
    auto k = buf.Get<float>(), prod = k[N], q = prod[N], rec = q[D], p = rec[16], fade = p[16],
         s = fade[64], r = s[64], prior = r[64], scale = prior[64], focus = scale[64],
         cf = focus[64], bias = cf[64], tmp = bias[64], tab = tmp[64];
    auto kb = tab[64].ReinterpretCast<BF>(), qb = kb[N];
    auto offsets = qb[D].ReinterpretCast<uint32_t>();
    DataCopy(p, P, 16);
    PipeBarrier<PIPE_ALL>();
    for (int l = 0; l < 64; l++) {
        offsets.SetValue(l, 4 * ((l % 16) * 4 + l / 16));
        prior.SetValue(l, p.GetValue(l % 4));
        scale.SetValue(l, p.GetValue(l % 4 + 4));
        tab.SetValue(l, (l / 16 == l % 16 / 4) ? p.GetValue(l % 4 + 8) : 0.f);
    }
    PipeBarrier<PIPE_ALL>();
    for (int j = GetBlockIdx(); j < T; j += GetBlockNum()) {
        DataCopy(qb, Q[j * D], D);
        DataCopy(rec, M[j * (flags ? 16 : 8)], flags ? 16 : 8);
        Duplicate(fade, 0.f, 64);
        PipeBarrier<PIPE_ALL>();
        Cast(q, qb, RoundMode::CAST_NONE, D);
        int valid[4];
        for (int l = 0; l < 4; l++) {
            int picked = (int)rec.GetValue(l), pos = (picked + 1) & ~3;
            // In stream mode the record carries both compact row IDs and
            // absolute distances. The latter govern causality and decay.
            int distance = flags ? (int)rec.GetValue(12 + l) : j - pos;
            if (flags)
                pos = (int)rec.GetValue(8 + l);
            int count = (picked >= 0 && pos >= 0 && distance > 64) ? distance - 64 : 0;
            valid[l] = count < 4 ? count : 4;
            if (count) {
                DataCopy(kb[l * 4 * D], K[pos * D], 4 * D);
                int span = flags ? 81920 : T;
                if (distance < span)
                    DataCopy(fade[l * 16], P[16 + (span - 1 - distance) * 4], 16);
            } else
                Duplicate(k[l * 4 * D], 0.f, 4 * D);
            Duplicate(cf[l * 16], rec.GetValue(4 + l), 16);
            Adds(focus[l * 16], tab[((picked + 1) & 3) * 16], 0.f, 16);
        }
        PipeBarrier<PIPE_ALL>();
        Mul(tmp, scale, cf, 64);
        for (int l = 0; l < 4; l++)
            if (valid[l])
                Cast(k[l * 4 * D], kb[l * 4 * D], RoundMode::CAST_NONE, 4 * D);
        PipeBarrier<PIPE_V>();
        Add(tmp, prior, tmp, 64);
        for (int l = 0; l < 4; l++)
            Mul(prod[l * 64], k[l * 64], q[l * 64], 64, 16, {1, 1, 1, 32, 32, 0});
        PipeBarrier<PIPE_V>();
        Add(bias, tmp, focus, 64);
        WholeReduceSum(s, prod, 32, 64, 1, 1, 8);
        WholeReduceSum(r, prod[32], 32, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Mul(r, r, fade, 64);
        PipeBarrier<PIPE_V>();
        Add(s, s, r, 64);
        PipeBarrier<PIPE_V>();
        Muls(s, s, .125f, 64);
        PipeBarrier<PIPE_V>();
        Add(s, s, bias, 64);
        PipeBarrier<PIPE_V>();
        for (int l = 0; l < 4; l++)
            if (valid[l] < 4) {
                uint64_t mask[2] = {0xffffULL & (0xffffULL << (4 * valid[l])), 0};
                Duplicate(s[l * 16], -1.e4f, mask, 1, 1, 8);
            }
        PipeBarrier<PIPE_V>();
        Gather(r, s, offsets, 0, 64);
        PipeBarrier<PIPE_ALL>();
        DataCopy(Y[(j / 64 * 256 + (j % 64)) * 144 + 128], r, {4, 2, 0, 1150});
        PipeBarrier<PIPE_ALL>();
    }
}
extern "C" __global__ __aicore__ void read_pool(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d,
                                                GM_ADDR e, GM_ADDR f, GM_ADDR h, GM_ADDR i,
                                                uint32_t n, uint32_t flags) {
    auto V = gm<BF>(a), O = gm<BF>(h);
    auto M = gm<float>(b), W = gm<float>(c), X = gm<float>(d), Y = gm<float>(e), H = gm<float>(f);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 16384 * 4);
    auto v = buf.Get<float>(), prod = v[N], rec = prod[N], w = rec[16], br = w[64], local = br[512];
    auto vb = local[D].ReinterpretCast<BF>(), out = vb[N];
    auto offsets = out[D].ReinterpretCast<uint32_t>();
    auto WC = gm<float>(i);
    for (int l = 0; l < 64; l++)
        offsets.SetValue(l, 4 * ((l % 4) * 16 + l / 4));
    PipeBarrier<PIPE_ALL>();
    for (int j = GetBlockIdx(); j < T; j += GetBlockNum()) {
        DataCopy(rec, M[j * (flags ? 16 : 8)], flags ? 16 : 8);
        DataCopy(w, W[(j / 64 * 256 + j % 64) * 144 + 128], {4, 2, 1150, 0});
        DataCopy(local, X[j / 64 * 4 * 4096 + (j % 64) * 64], {4, 8, 504, 0});
        PipeBarrier<PIPE_ALL>();
        int pages[4];
        for (int l = 0; l < 4; l++) {
            int picked = (int)rec.GetValue(l), pos = (picked + 1) & ~3;
            pages[l] =
                flags ? (int)rec.GetValue(8 + l) : ((picked >= 0 && pos < j - 64) ? pos : -1);
            if (pages[l] >= 0)
                DataCopy(vb[l * 4 * D], V[pages[l] * D], 4 * D);
            else
                Duplicate(v[l * 4 * D], 0.f, 4 * D);
        }
        Gather(prod, w, offsets, 0, 64);
        PipeBarrier<PIPE_V>();
        Brcb(br, prod, 8, {1, 8});
        PipeBarrier<PIPE_ALL>();
        DataCopy(WC[j * 64], prod, 64);
        PipeBarrier<PIPE_ALL>();
        for (int l = 0; l < 4; l++)
            if (pages[l] >= 0)
                Cast(v[l * 4 * D], vb[l * 4 * D], RoundMode::CAST_NONE, 4 * D);
        PipeBarrier<PIPE_V>();
        Mul(prod, v, br, 64, 64, {1, 1, 0, 8, 8, 1});
        PipeBarrier<PIPE_V>();
        for (int l = 8; l > 0; l /= 2) {
            Add(prod, prod, prod[l * D], l * D);
            PipeBarrier<PIPE_V>();
        }
        Add(local, local, prod, D);
        PipeBarrier<PIPE_V>();
        Cast(out, local, RoundMode::CAST_RINT, D);
        PipeBarrier<PIPE_ALL>();
        DataCopy(H[j * 64], prod, 64);
        DataCopy(Y[j * D], local, D);
        DataCopy(O[j * D], out, D);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void read_split(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d,
                                                 GM_ADDR e, GM_ADDR f, GM_ADDR h, GM_ADDR i,
                                                 uint32_t n, uint32_t flags) {
    auto W = gm<float>(a), X = gm<float>(b);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 8192 * 4);
    auto w = buf.Get<float>();
    for (int j = GetBlockIdx(); j < 512; j += GetBlockNum()) {
        DataCopy(w, W[j * 64 * 144], {64, 16, 2, 0});
        PipeBarrier<PIPE_ALL>();
        DataCopy(X[j * 8192], w, 8192);
        PipeBarrier<PIPE_ALL>();
    }
}
