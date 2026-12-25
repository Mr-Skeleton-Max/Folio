#include "kernel_operator.h"
using namespace AscendC;
namespace st4 {
template <class V> __aicore__ inline GlobalTensor<V> global(GM_ADDR p) {
    GlobalTensor<V> g;
    g.SetGlobalBuffer((__gm__ V *)p);
    return g;
}
constexpr int L = 8192, D = 96;
} // namespace st4
using namespace st4;
extern "C" __global__ __aicore__ void state_link(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d,
                                                 GM_ADDR e, GM_ADDR f, GM_ADDR h, GM_ADDR i,
                                                 uint32_t heads, uint32_t flags) {
    auto X = global<float>(a), M = global<float>(b), Y = global<float>(c);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 30000 * 4);
    auto x = buf.Get<float>(), y = x[12288], m = y[12288], br = m[128];
    for (int j = GetBlockIdx(); j < int(heads) * 64; j += GetBlockNum()) {
        int offset = j / heads * 128 * heads * D + j % heads * D;
        uint16_t stride = (heads - 1) * 12;
        if (j < int(heads)) {
            Duplicate(x, 0.f, D);
            DataCopy(x[D], X[offset], {127, 12, stride, 0});
        } else
            DataCopy(x, X[offset - heads * D], {128, 12, stride, 0});
        DataCopy(m, M[j / heads * 128], 128);
        PipeBarrier<PIPE_ALL>();
        Brcb(br, m, 16, {1, 8});
        PipeBarrier<PIPE_V>();
        Mul(y, x, br, 64, 128, {1, 1, 0, 12, 12, 1});
        Mul(y[64], x[64], br, 32, 128, {1, 1, 0, 12, 12, 1});
        PipeBarrier<PIPE_ALL>();
        DataCopy(Y[offset], y, {128, 12, 0, stride});
        PipeBarrier<PIPE_ALL>();
    }
}
// Pack two four-component statistics and a 4x4 Gram matrix per row.
extern "C" __global__ __aicore__ void state_features(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d,
                                                     GM_ADDR e, GM_ADDR f, GM_ADDR h, GM_ADDR i,
                                                     uint32_t n, uint32_t back) {
    auto A = global<float>(a), B = global<float>(b), Z = global<float>(c), P = global<float>(d),
         U = global<float>(e);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 16000 * 4);
    constexpr int R = 128, S = R * 24;
    auto x = buf.Get<float>(), y = x[S];
    auto idx = y[S].ReinterpretCast<uint32_t>();
    auto m = y[2 * S], p = m[R], u = p[8], t = u[R], br = t[R];
    for (int r = 0; r < 16; r++) {
        for (int j = 0; j < 24; j++) {
            int pos = (j < 8) ? r * 4 + (j / 4) * 64 + j % 4 : R * 8 + r * 16 + j - 8;
            if (back)
                idx.SetValue(pos, 4 * (r * 24 + j));
            else
                idx.SetValue(r * 24 + j, 4 * pos);
        }
    }
    PipeBarrier<PIPE_ALL>();
    for (int tile = 1; tile < 8; tile++) {
        if (back) {
            Adds(idx[tile * 128].ReinterpretCast<int32_t>(), idx.ReinterpretCast<int32_t>(),
                 tile * 384 * 4, 128);
            Adds(idx[1024 + tile * 256].ReinterpretCast<int32_t>(),
                 idx[1024].ReinterpretCast<int32_t>(), tile * 384 * 4, 256);
        } else {
            Adds(idx[tile * 384].ReinterpretCast<int32_t>(), idx.ReinterpretCast<int32_t>(),
                 tile * 128 * 4, 384);
        }
    }
    if (back)
        DataCopy(p, P, 8);
    PipeBarrier<PIPE_ALL>();
    // Each subsequent Gram block starts 256 floats later, not 128.
    if (!back) {
        for (int tile = 1; tile < 8; tile++)
            Adds(idx[tile * 384 + 8].ReinterpretCast<int32_t>(),
                 idx[tile * 384 + 8].ReinterpretCast<int32_t>(), tile * 128 * 4, 16, 16,
                 {1, 1, 3, 3});
    }
    PipeBarrier<PIPE_ALL>();
    for (int j = GetBlockIdx(); j < 64; j += GetBlockNum()) {
        if (!back) {
            DataCopy(x, A[j * R * 8], R * 8);
            DataCopy(x[R * 8], B[j * R * 16], R * 16);
            PipeBarrier<PIPE_ALL>();
            Gather(y, x, idx, 0, S);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(m, y, 4, R, 1, 1, 3);
            PipeBarrier<PIPE_V>();
            Muls(m, m, 0.25f, R);
            PipeBarrier<PIPE_ALL>();
            DataCopy(Z[j * S], y, S);
            DataCopy(P[j * R], m, R);
        } else {
            DataCopy(x, Z[j * S], S);
            DataCopy(u, U[j * R], R);
            PipeBarrier<PIPE_ALL>();
            Muls(t, u, p.GetValue(1) * .25f, R);
            PipeBarrier<PIPE_V>();
            Brcb(br, t, 16, {1, 8});
            PipeBarrier<PIPE_V>();
            Add(x, x, br, 4, R, {1, 1, 1, 3, 3, 1});
            PipeBarrier<PIPE_V>();
            Gather(y, x, idx, 0, S);
            PipeBarrier<PIPE_ALL>();
            DataCopy(A[j * R * 8], y, R * 8);
            DataCopy(B[j * R * 16], y[R * 8], R * 16);
        }
        PipeBarrier<PIPE_ALL>();
    }
}
extern "C" __global__ __aicore__ void state_logit(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d,
                                                  GM_ADDR e, GM_ADDR f, GM_ADDR h, GM_ADDR i,
                                                  uint32_t n, uint32_t flags) {
    auto A = global<float>(a), B = global<float>(b), P = global<float>(c), Y = global<float>(d);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 4096 * 4);
    auto x = buf.Get<float>(), y = x[512], p = y[512], z = p[8];
    DataCopy(p, P, 8);
    int j = GetBlockIdx() * 256;
    if (j >= 8192)
        return;
    DataCopy(x, A[j], 256);
    DataCopy(y, B[j], 256);
    PipeBarrier<PIPE_ALL>();
    Muls(z, x, p.GetValue(1), 256);
    PipeBarrier<PIPE_V>();
    Adds(z, z, p.GetValue(0), 256);
    PipeBarrier<PIPE_V>();
    Add(z, z, y, 256);
    PipeBarrier<PIPE_ALL>();
    DataCopy(Y[j], z, 256);
    PipeBarrier<PIPE_ALL>();
}

// d(U U^T)/dU combines the two symmetric paths. Load each four-row group once.
extern "C" __global__ __aicore__ void gram_grad(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d,
                                                GM_ADDR e, GM_ADDR f, GM_ADDR h, GM_ADDR i,
                                                uint32_t n, uint32_t flags) {
    constexpr int R = 16, D = 96, S = 4 * R * D;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 36000 * 4);
    auto x = buf.Get<float>(), tmp = x[S], mat = tmp[4 * S], tr = mat[R * 16], br = tr[R * 16];
    auto idx = br[R * 16 * 8].ReinterpretCast<uint32_t>();
    GlobalTensor<float> X, G, Y;
    X.SetGlobalBuffer((__gm__ float *)a);
    G.SetGlobalBuffer((__gm__ float *)b);
    Y.SetGlobalBuffer((__gm__ float *)c);
    for (int l = 0; l < 16 * R; l++)
        idx.SetValue(l, 4 * (l / 16 * 16 + (l % 4) * 4 + l % 16 / 4));
    PipeBarrier<PIPE_ALL>();
    for (int t = GetBlockIdx(); t < 8192 / R; t += GetBlockNum()) {
        DataCopy(x, X[t * S], S);
        DataCopy(mat, G[t * 16 * R], 16 * R);
        PipeBarrier<PIPE_ALL>();
        Gather(tr, mat, idx, 0, 16 * R);
        PipeBarrier<PIPE_V>();
        Add(mat, mat, tr, 16 * R);
        PipeBarrier<PIPE_V>();
        Brcb(br, mat, 2 * R, {1, 8});
        PipeBarrier<PIPE_V>();
        for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 4; k++) {
                for (int r = 0; r < 96; r += 64)
                    Mul(tmp[k * S + j * D + r], x[k * D + r], br[(j * 4 + k) * 8], r ? 32 : 64, R,
                        {1, 1, 0, 48, 48, 16});
            }
        }
        PipeBarrier<PIPE_V>();
        Add(tmp, tmp, tmp[2 * S], 2 * S);
        PipeBarrier<PIPE_V>();
        Add(tmp, tmp, tmp[S], S);
        PipeBarrier<PIPE_ALL>();
        DataCopy(Y[t * S], tmp, S);
        PipeBarrier<PIPE_ALL>();
    }
}

namespace align_mix {
constexpr int R = 32, D = 96, N = R * D, T = 8192;
__aicore__ inline GlobalTensor<float> gm(GM_ADDR p) {
    GlobalTensor<float> g;
    g.SetGlobalBuffer((__gm__ float *)p);
    return g;
}
template <bool Back>
__aicore__ inline void run(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d, GM_ADDR e, GM_ADDR f,
                           GM_ADDR h, GM_ADDR i) {
    auto X = gm(a), Q = gm(b), M = gm(c), G = gm(d), Z = gm(e), GX = gm(f), GQ = gm(h), GG = gm(i);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 33000 * 4);
    auto v = buf.Get<float>(), q = v[2 * N], gate = q[N], br = gate[R * 2], y = br[2 * R * 8],
         z = y[2 * N], s = z[2 * N], gs = s[2 * N];
    if (!Back && GetBlockIdx() == 0) {
        Duplicate(v, 0.f, 23 * 192);
        PipeBarrier<PIPE_ALL>();
        DataCopy(Z, v, 23 * 192);
        PipeBarrier<PIPE_ALL>();
    }
    for (int j = GetBlockIdx() * R; j < T; j += GetBlockNum() * R) {
        DataCopy(v, X[j * D], {R, 12, 0, 12});
        DataCopy(v[D], M[j * D], {R, 12, 0, 12});
        DataCopy(q, Q[j * D], N);
        DataCopy(gate, G[j * 2], R * 2);
        if (Back)
            DataCopy(z, Z[j * 192], 2 * N);
        PipeBarrier<PIPE_ALL>();
        Muls(q, q, .12f, N);
        Brcb(br, gate, R * 2 / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        Add(v[D], v[D], q, 64, R, {1, 1, 1, 24, 24, 12});
        Add(v[D + 64], v[D + 64], q[64], 32, R, {1, 1, 1, 24, 24, 12});
        PipeBarrier<PIPE_V>();
        if (Back) {
            Mul(s, v, z, 2 * N);
            PipeBarrier<PIPE_V>();
            Add(s, s, s[64], 32, R * 2, {1, 1, 1, 12, 12, 12});
            PipeBarrier<PIPE_V>();
            WholeReduceSum(gs, s, 64, R * 2, 1, 1, 12);
            PipeBarrier<PIPE_V>();
            Mul(gs, gs, gate, 2 * R);
        }
        auto data = Back ? z : v;
        Mul(y, data, br, 64, 2 * R, {1, 1, 0, 12, 12, 1});
        Mul(y[64], data[64], br, 32, 2 * R, {1, 1, 0, 12, 12, 1});
        PipeBarrier<PIPE_ALL>();
        if (Back) {
            DataCopy(GX[j * D], y, {R, 12, 12, 0});
            DataCopy(GQ[j * D], y[D], {R, 12, 12, 0});
            DataCopy(GG[j * 2], gs, 2 * R);
        } else
            DataCopy(Z[(j + 23) * 192], y, 2 * N);
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace align_mix
extern "C" __global__ __aicore__ void state_align(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d,
                                                  GM_ADDR e, GM_ADDR f, GM_ADDR h, GM_ADDR i,
                                                  uint32_t n, uint32_t flags) {
    if (flags)
        align_mix::run<true>(a, b, c, d, e, f, h, i);
    else
        align_mix::run<false>(a, b, c, d, e, f, h, i);
}
