#include "kernel_operator.h"
using namespace AscendC;
namespace tiny {
__aicore__ inline GlobalTensor<float> gm(GM_ADDR p) {
    GlobalTensor<float> g;
    g.SetGlobalBuffer((__gm__ float *)p);
    return g;
}
constexpr int R = 16, S = 64 * R;
} // namespace tiny
using namespace tiny;
// Pack three similarities twice. Keep FP32 accumulation in the narrow
// projection, padding the reduction dimension for aligned Cube loads.
extern "C" __global__ __aicore__ void score_prepare(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d,
                                                    GM_ADDR e, GM_ADDR f, GM_ADDR h, GM_ADDR i,
                                                    uint32_t n, uint32_t flags) {
    auto X = gm(a), P = gm(b), Y = gm(c), U = gm(d), W = gm(e), A = gm(f);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 38000 * 4);
    auto x = buf.Get<float>(), y = x[4 * S + 8], z = y[3 * S], arg = z[8 * S], p = arg[S],
         w = p[16];
    auto ix = w[24].ReinterpretCast<int32_t>(), ip = ix[S * 3];
    DataCopy(p, P, 16);
    Duplicate(x[4 * S], 0.f, 8);
    Duplicate(w, 0.f, 24);
    for (int t = 0; t < 64; t++) {
        for (int j = 0; j < 3; j++)
            ix.SetValue(3 * t + j, 4 * (t + 64 * j));
    }
    PipeBarrier<PIPE_ALL>();
    for (int j = 0; j < 9; j++)
        w.SetValue(j / 3 * 8 + j % 3, p.GetValue(j));
    for (int t = 0; t < 64; t++)
        for (int j = 0; j < 8; j++)
            ip.SetValue(t * 8 + j, 4 * (j < 3 ? t + j * 64 : 192));
    PipeBarrier<PIPE_ALL>();
    if (GetBlockIdx() == 0)
        DataCopy(W, w, 24);
    for (int k = 1; k < R; k++) {
        Adds(ix[192 * k], ix, k * 256 * 4, 192);
        Adds(ip[512 * k], ip, k * 256 * 4, 512);
    }
    float thr = p.GetValue(9);
    PipeBarrier<PIPE_ALL>();
    for (int j = GetBlockIdx(); j < 512; j += GetBlockNum()) {
        DataCopy(x, X[j * 4 * S], 4 * S);
        PipeBarrier<PIPE_ALL>();
        Muls(x[64], x[64], 4.f, 64, R, {1, 1, 32, 32});
        Muls(x[128], x[128], 4.f, 64, R, {1, 1, 32, 32});
        Adds(arg, x[192], -thr, 64, R, {1, 1, 8, 32});
        PipeBarrier<PIPE_V>();
        Muls(arg, arg, 18.f, S);
        Duplicate(x[192], 0.f, 64, R, 1, 32);
        PipeBarrier<PIPE_V>();
        Gather(y, x, ix.ReinterpretCast<uint32_t>(), 0, S * 3);
        Gather(z, x, ip.ReinterpretCast<uint32_t>(), 0, S * 8);
        PipeBarrier<PIPE_ALL>();
        DataCopy(Y[j * 3 * S], y, 3 * S);
        DataCopy(U[j * 8 * S], z, 8 * S);
        DataCopy(A[j * S], arg, S);
        PipeBarrier<PIPE_ALL>();
    }
}
extern "C" __global__ __aicore__ void score_mask(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d,
                                                 GM_ADDR e, GM_ADDR f, GM_ADDR h, GM_ADDR i,
                                                 uint32_t n, uint32_t flags) {
    auto I = gm(a), L = gm(b), F = gm(c), Y = gm(d);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 18000 * 4);
    auto x = buf.Get<float>(), y = x[4096], z = y[4096], out = z[4096];
    auto mask = out[4096].ReinterpretCast<uint8_t>();
    for (int j = GetBlockIdx() * 4096; j < 8192 * 64; j += GetBlockNum() * 4096) {
        DataCopy(x, I[j], 4096);
        DataCopy(y, L[j], 4096);
        DataCopy(z, F[j], 4096);
        PipeBarrier<PIPE_ALL>();
        CompareScalar(mask, x, 0.f, CMPMODE::GE, 4096);
        Muls(y, y, 48.f, 4096);
        PipeBarrier<PIPE_V>();
        Add(y, y, z, 4096);
        PipeBarrier<PIPE_V>();
        Select(out, mask, y, -1.e4f, SELMODE::VSEL_TENSOR_SCALAR_MODE, 4096);
        PipeBarrier<PIPE_ALL>();
        DataCopy(Y[j], out, 4096);
        PipeBarrier<PIPE_ALL>();
    }
}
extern "C" __global__ __aicore__ void score_tape(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d,
                                                 GM_ADDR e, GM_ADDR f, GM_ADDR h, GM_ADDR i,
                                                 uint32_t n, uint32_t flags) {
    auto M = gm(a), L = gm(b), P = gm(c), A = gm(d), O = gm(e);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 14000 * 4);
    auto x = buf.Get<float>(), y = x[3 * S];
    auto ix = y[6 * S].ReinterpretCast<int32_t>();
    for (int j = 0; j < 64; j++)
        ix.SetValue(j, 12 * j);
    PipeBarrier<PIPE_ALL>();
    for (int k = 1; k < 16; k++)
        Adds(ix[k * 64], ix, k * 64 * 12, 64);
    PipeBarrier<PIPE_V>();
    Adds(ix[S], ix, 4, S);
    Adds(ix[2 * S], ix, 8, S);
    for (int j = GetBlockIdx(); j < 512; j += GetBlockNum()) {
        DataCopy(x, M[j * 3 * S], 3 * S);
        DataCopy(y[3 * S], L[j * S], S);
        DataCopy(y[4 * S], P[j * S], S);
        DataCopy(y[5 * S], A[j * S], S);
        PipeBarrier<PIPE_ALL>();
        Gather(y, x, ix.ReinterpretCast<uint32_t>(), 0, 3 * S);
        PipeBarrier<PIPE_ALL>();
        DataCopy(O[j * 6 * S], y, 6 * S);
        PipeBarrier<PIPE_ALL>();
    }
}
