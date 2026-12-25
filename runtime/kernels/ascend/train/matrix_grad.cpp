#include "kernel_operator.h"
using namespace AscendC;
// The local gradient has two contributions per KV tile. Fold the current
// and next tiles before casting to BF16. Only remote pages use atomic adds.
namespace folgrad {
constexpr int D = 256, N = 16 * D, T = 8192, S = 64 * 64;
using BF = bfloat16_t;
template <class V> __aicore__ inline GlobalTensor<V> gm(GM_ADDR p) {
    GlobalTensor<V> g;
    g.SetGlobalBuffer((__gm__ V *)p);
    return g;
}
} // namespace folgrad
using namespace folgrad;
// Save the dot product with the unrounded output for the joint softmax derivative.
extern "C" __global__ __aicore__ void read_prep(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d,
                                                GM_ADDR e, GM_ADDR f, GM_ADDR h, GM_ADDR i,
                                                uint32_t n, uint32_t flags) {
    auto DY = gm<BF>(a);
    auto DH = gm<float>(b), Y = gm<float>(c), H = gm<float>(d), G = gm<float>(e), J = gm<float>(f),
         U = gm<float>(h);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 9 * S * 4);
    auto g = buf.Get<float>(), y = g[S], dh = y[S], head = dh[S], ds = head[S], t = ds[64],
         db = t[64];
    auto dy = db[64].ReinterpretCast<BF>();
    for (int j = GetBlockIdx(); j < 512; j += GetBlockNum()) {
        int off = j / 4 * 64 * D + (j % 4) * 64;
        DataCopy(dy, DY[off], {64, 4, 12, 0});
        DataCopy(y, Y[off], {64, 8, 24, 0});
        if (j % 4 == 0) {
            DataCopy(dh, DH[j / 4 * S], S);
            DataCopy(head, H[j / 4 * S], S);
        }
        PipeBarrier<PIPE_ALL>();
        Cast(g, dy, RoundMode::CAST_NONE, S);
        if (j % 4 == 0)
            Mul(head, head, dh, S);
        PipeBarrier<PIPE_V>();
        Mul(y, y, g, S);
        if (j % 4 == 0)
            WholeReduceSum(t, head, 64, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(ds, y, 64, 64, 1, 1, 8);
        PipeBarrier<PIPE_ALL>();
        DataCopy(G[j * S], g, S);
        PipeBarrier<PIPE_ALL>();
        if (j % 4 == 0) {
            Add(ds, ds, t, 64);
            Add(g, g, dh, S);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(J[off], g, {64, 8, 0, 24});
        DataCopy(U[j * 64], ds, 64);
        PipeBarrier<PIPE_ALL>();
    }
}
extern "C" __global__ __aicore__ void read_ds(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d, GM_ADDR e,
                                              GM_ADDR f, GM_ADDR h, GM_ADDR i, uint32_t n,
                                              uint32_t flags) {
    auto W = gm<float>(a), DW = gm<float>(b), U = gm<float>(c), F = gm<float>(d), Z = gm<float>(e);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 10 * S * 4);
    auto w = buf.Get<float>(), dw = w[2 * S], pos = dw[2 * S], scale = pos[2 * S], u = scale[2 * S],
         br = u[64];
    DataCopy(scale, F[(GetBlockIdx() % 4) * 2 * S], 2 * S);
    for (int j = GetBlockIdx(); j < 512; j += GetBlockNum()) {
        DataCopy(u, U[j * 64], 64);
        DataCopy(w, W[j * 2 * S], 2 * S);
        DataCopy(dw, DW[j * 2 * S], 2 * S);
        PipeBarrier<PIPE_ALL>();
        Brcb(br, u, 8, {1, 8});
        PipeBarrier<PIPE_V>();
        Sub(dw, dw, br, 64, 64, {1, 1, 0, 16, 16, 1});
        Sub(dw[64], dw[64], br, 64, 64, {1, 1, 0, 16, 16, 1});
        PipeBarrier<PIPE_V>();
        Mul(dw, dw, w, 2 * S);
        PipeBarrier<PIPE_V>();
        Muls(dw, dw, .125f, 2 * S);
        PipeBarrier<PIPE_V>();
        Mul(pos, dw, scale, 2 * S);
        PipeBarrier<PIPE_ALL>();
        DataCopy(Z[j * 4 * S], dw, 4 * S);
        PipeBarrier<PIPE_ALL>();
    }
}
extern "C" __global__ __aicore__ void read_merge(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d,
                                                 GM_ADDR e, GM_ADDR f, GM_ADDR h, GM_ADDR i,
                                                 uint32_t n, uint32_t flags) {
    auto X = gm<float>(a), Y = gm<float>(b), Z = gm<float>(c), G = gm<float>(d);
    auto O = gm<BF>(e);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 10 * S * 4);
    auto q = buf.Get<float>(), k = q[S], v = k[S], k2 = v[S], v2 = k2[S], g = v2[S];
    auto qb = g[3 * S].ReinterpretCast<BF>(), kb = qb[S], vb = kb[S];
    for (int j = GetBlockIdx(); j < 512; j += GetBlockNum()) {
        int off = j / 4 * 64 * D + j % 4 * 64;
        DataCopy(q, X[j * S], S);
        DataCopy(k, Y[j * 2 * S + S / 2], {2, S / 16, S / 16, 0});
        DataCopy(v, Z[j * 2 * S + S], S);
        if (j + 4 < 512) {
            DataCopy(k2, Y[(j + 4) * 2 * S], {2, S / 16, S / 16, 0});
            DataCopy(v2, Z[(j + 4) * 2 * S], S);
        }
        for (int l = 0; l < (flags ? 1 : 2); l++) {
            DataCopy(g[l * S], G[l * T * D + off], {64, 4, 28, 0});
            DataCopy(g[l * S + S / 2], G[l * T * D + off + 32], {64, 4, 28, 0});
        }
        if (!flags)
            DataCopy(g[2 * S], G[2 * T * D + off], {64, 8, 24, 0});
        PipeBarrier<PIPE_ALL>();
        if (j + 4 < 512) {
            Add(k, k, k2, 2 * S);
            PipeBarrier<PIPE_V>();
        }
        Add(q, q, g, flags ? S : 3 * S);
        PipeBarrier<PIPE_V>();
        Cast(qb, q, RoundMode::CAST_RINT, flags ? S : 3 * S);
        PipeBarrier<PIPE_ALL>();
        DataCopy(O[off], qb, {64, 2, 0, 14});
        DataCopy(O[off + 32], qb[S / 2], {64, 2, 0, 14});
        if (flags) {
            // One shared FP32 bank across all four query tiles. The 64
            // preceding rows receive both the halo and remote contributions.
            int address =
                T * (D + 4 * 16) + ((flags - 1) * T + 64 + (j / 4) * 64) * 2 * D + (j % 4) * 64;
            if (j < 4) {
                DataCopy(k2, Y[j * 2 * S], {2, S / 16, S / 16, 0});
                DataCopy(v2, Z[j * 2 * S], S);
                PipeBarrier<PIPE_ALL>();
            }
            SetAtomicAdd<float>();
            DataCopy(G[address], k, {64, 4, 0, 60});
            DataCopy(G[address + 32], k[S / 2], {64, 4, 0, 60});
            DataCopy(G[address + D], v, {64, 8, 0, 56});
            if (j < 4) {
                address -= 64 * 2 * D;
                DataCopy(G[address], k2, {64, 4, 0, 60});
                DataCopy(G[address + 32], k2[S / 2], {64, 4, 0, 60});
                DataCopy(G[address + D], v2, {64, 8, 0, 56});
            }
            PipeBarrier<PIPE_ALL>();
            SetAtomicNone();
        } else {
            DataCopy(O[T * D + off], kb, {64, 2, 0, 14});
            DataCopy(O[T * D + off + 32], kb[S / 2], {64, 2, 0, 14});
            DataCopy(O[2 * T * D + off], vb, {64, 4, 0, 12});
        }
        PipeBarrier<PIPE_ALL>();
    }
}
extern "C" __global__ __aicore__ void read_far(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d,
                                               GM_ADDR e, GM_ADDR f, GM_ADDR h, GM_ADDR i,
                                               uint32_t n, uint32_t flags) {
    auto Q = gm<BF>(a), K = gm<BF>(b), V = gm<BF>(c);
    auto M = gm<float>(d), P = gm<float>(e), W = gm<float>(f), G = gm<float>(h), O = gm<float>(i);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 40000 * 4);
    auto k = buf.Get<float>(), v = k[N], dk = v[N], dv = dk[N], prod = dv[N], q = prod[N], g = q[D],
         w = g[D], rec = w[64], p = rec[16], fade = p[16], u = fade[64], ds = u[64], delta = ds[64],
         z = delta[64], bt = z[64], br = bt[64], r = br[1024], sc = r[64], tmp = sc[64],
         mask = tmp[64];
    auto kb = mask[64].ReinterpretCast<BF>(), vb = kb[N], qb = vb[N];
    auto trans = qb[D].ReinterpretCast<uint32_t>(), ix = trans[64];
    auto table = ix[64].ReinterpretCast<float>();
    DataCopy(p, P, 16);
    PipeBarrier<PIPE_ALL>();
    // The launch uses 40 vector cores, so j modulo 8 is invariant.
    for (int l = 0; l < 64; l++) {
        sc.SetValue(l, p.GetValue(4 + l % 4));
        ix.SetValue(l, 4 * ((l % 4) * 8 + (GetBlockIdx() & 7)));
        trans.SetValue(l, 4 * ((l % 16) * 4 + l / 16));
        table.SetValue(l, (l / 16 == l % 16 / 4) ? 1.f : 0.f);
    }
    PipeBarrier<PIPE_ALL>();
    for (int j = GetBlockIdx(); j < T; j += GetBlockNum()) {
        DataCopy(qb, Q[j * D], D);
        DataCopy(rec, M[j * (flags ? 16 : 8)], flags ? 16 : 8);
        DataCopy(w, W[j * 64], 64);
        DataCopy(g, G[j * D], D);
        DataCopy(u, G[T * D + j / 64 * 256 + (j & 56)], {4, 1, 7, 0});
        Duplicate(fade, 0.f, 64);
        PipeBarrier<PIPE_ALL>();
        Cast(q, qb, RoundMode::CAST_NONE, D);
        int pages[4];
        for (int l = 0; l < 4; l++) {
            int picked = (int)rec.GetValue(l);
            int pos = (picked + 1) & ~3;
            pages[l] =
                flags ? (int)rec.GetValue(8 + l) : ((picked >= 0 && pos < j - 64) ? pos : -1);
            if (pages[l] >= 0) {
                DataCopy(kb[l * 4 * D], K[pages[l] * D], 4 * D);
                DataCopy(vb[l * 4 * D], V[pages[l] * D], 4 * D);
                int distance = flags ? (int)rec.GetValue(12 + l) : j - pos;
                int span = flags ? 81920 : T;
                if (distance < span)
                    DataCopy(fade[l * 16], P[16 + (span - 1 - distance) * 4], 16);
            } else {
                Duplicate(k[l * 4 * D], 0.f, 4 * D);
                Duplicate(v[l * 4 * D], 0.f, 4 * D);
            }
        }
        Gather(delta, u, ix, 0, 64);
        for (int l = 0; l < 4; l++) {
            int index = ((int)rec.GetValue(l) + 1) & 3;
            Adds(mask[l * 16], table[index * 16], 0.f, 16);
        }
        Brcb(br, w, 8, {1, 8});
        PipeBarrier<PIPE_ALL>();
        for (int l = 0; l < 4; l++) {
            if (pages[l] >= 0) {
                Cast(k[l * 4 * D], kb[l * 4 * D], RoundMode::CAST_NONE, 4 * D);
                Cast(v[l * 4 * D], vb[l * 4 * D], RoundMode::CAST_NONE, 4 * D);
            }
            Mul(dv[l * 64], g[l * 64], br[l * 8], 64, 16, {1, 1, 0, 32, 0, 4});
        }
        PipeBarrier<PIPE_V>();
        for (int l = 0; l < 4; l++)
            Mul(prod[l * 64], v[l * 64], g[l * 64], 64, 16, {1, 1, 1, 32, 32, 0});
        PipeBarrier<PIPE_V>();
        WholeReduceSum(ds, prod, 64, 64, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        Sub(ds, ds, delta, 64);
        PipeBarrier<PIPE_V>();
        Mul(ds, ds, w, 64);
        PipeBarrier<PIPE_V>();
        Muls(z, ds, .125f, 64);
        Mul(tmp, ds, sc, 64);
        PipeBarrier<PIPE_V>();
        Mul(bt, z, fade, 64);
        WholeReduceSum(r, tmp, 16, 4, 1, 1, 2);
        PipeBarrier<PIPE_V>();
        Brcb(br, z, 16, {1, 8});
        PipeBarrier<PIPE_V>();
        Mul(prod, k, br, 32, 64, {1, 1, 0, 8, 8, 1});
        Mul(prod[32], k[32], br[512], 32, 64, {1, 1, 0, 8, 8, 1});
        for (int l = 0; l < 8; l++)
            Mul(dk[l * 32], q[l * 32], br[(l % 2) * 512 + (l / 2) * 8], 32, 16,
                {1, 1, 0, 32, 0, 4});
        PipeBarrier<PIPE_V>();
        for (int l = 8; l > 0; l /= 2) {
            Add(prod, prod, prod[l * D], l * D);
            PipeBarrier<PIPE_V>();
        }
        Mul(tmp, ds, mask, 64);
        Gather(z, ds, trans, 0, 64);
        PipeBarrier<PIPE_V>();
        Gather(bt, tmp, trans, 0, 64);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(r[8], z, 16, 8, 1, 1, 2);
        PipeBarrier<PIPE_ALL>();
        for (int k0 = 0; k0 < 8; k0++)
            r.SetValue(4 + k0, r.GetValue(8 + k0));
        PipeBarrier<PIPE_ALL>();
        DataCopy(O[j * D], prod, D);
        DataCopy(O[(flags ? 1 : 3) * T * D + j * 16 + (flags ? (flags - 1) * T * 16 : 0)], r, 16);
        PipeBarrier<PIPE_ALL>();
        SetAtomicAdd<float>();
        for (int l = 0; l < 4; l++)
            if (pages[l] >= 0) {
                if (flags) {
                    const int off = T * (D + 4 * 16) + pages[l] * 2 * D;
                    DataCopy(O[off], dk[l * 4 * D], {4, 32, 0, 32});
                    DataCopy(O[off + D], dv[l * 4 * D], {4, 32, 0, 32});
                } else {
                    DataCopy(O[T * D + pages[l] * D], dk[l * 4 * D], 4 * D);
                    DataCopy(O[2 * T * D + pages[l] * D], dv[l * 4 * D], 4 * D);
                }
            }
        PipeBarrier<PIPE_ALL>();
        SetAtomicNone();
    }
}
