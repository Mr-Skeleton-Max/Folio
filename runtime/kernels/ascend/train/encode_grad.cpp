#include "kernel_operator.h"
using namespace AscendC;
// Combine both code gradients at their common source. Quantization has
// an identity adjoint. The two 24-channel companions also differentiate
// the normalization and the factor 1/2 used by the U4 encoding.
extern "C" __global__ __aicore__ void encode_grad(GM_ADDR keys, GM_ADDR dt, GM_ADDR dq, GM_ADDR dx,
                                                  GM_ADDR dh, GM_ADDR da, GM_ADDR unused,
                                                  GM_ADDR none, uint32_t n, uint32_t flags) {
    constexpr int B = 32, C = 96 * B, S = 24 * B;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 44000 * 4);
    auto x = buf.Get<float>(), d = x[2 * S], e = d[2 * S], g = e[2 * S], u = g[C], v = u[C],
         a = v[C], h = a[C];
    auto de = h[C], tmp = de[B * 288], len = tmp[2 * S], dot = len[2 * B], b = dot[2 * B],
         c = b[16 * B], r = c[16 * B];
    auto mask = r.ReinterpretCast<uint8_t>();
    GlobalTensor<float> X, T, Q, K, H, A;
    X.SetGlobalBuffer((__gm__ float *)keys);
    T.SetGlobalBuffer((__gm__ float *)dt);
    Q.SetGlobalBuffer((__gm__ float *)dq);
    K.SetGlobalBuffer((__gm__ float *)dx);
    H.SetGlobalBuffer((__gm__ float *)dh);
    A.SetGlobalBuffer((__gm__ float *)da);
    for (int i = GetBlockIdx() * B; i < (int)n; i += GetBlockNum() * B) {
        DataCopy(x, X[i * 288 + 168], {B, 3, 33, 0});
        DataCopy(x[S], X[i * 288 + 264], {B, 3, 33, 0});
        DataCopy(g, T[i * 240], {B, 12, 18, 0});
        DataCopy(u, T[(n + i) * 240], {B, 12, 18, 0});
        DataCopy(h, T[i * 240 + 144], {B, 12, 18, 0});
        DataCopy(a, T[(n + i) * 240 + 144], {B, 12, 18, 0});
        DataCopy(v, Q[i * 96], C);
        for (int j = 0; j < 2; j++) {
            DataCopy(d[j * S], T[i * 240 + 96 + 24 * j], {B, 3, 27, 0});
            DataCopy(e[j * S], T[(n + i) * 240 + 96 + 24 * j], {B, 3, 27, 0});
        }
        Duplicate(de, 0.f, B * 288);
        PipeBarrier<PIPE_ALL>();
        Mul(tmp, x, x, 2 * S);
        Add(g, g, u, C);
        Add(a, a, v, C);
        Add(d, d, e, 2 * S);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(len, tmp, 24, 2 * B, 1, 1, 3);
        Muls(d, d, .5f, 2 * S);
        Adds(de, g, 0.f, 64, B, {1, 1, 36, 12});
        Adds(de[64], g[64], 0.f, 32, B, {1, 1, 36, 12});
        PipeBarrier<PIPE_V>();
        Sqrt(len, len, 2 * B);
        PipeBarrier<PIPE_V>();
        CompareScalar(mask, len, 1.e-12f, CMPMODE::GE, 2 * B);
        PipeBarrier<PIPE_V>();
        Maxs(len, len, 1.e-12f, 2 * B);
        PipeBarrier<PIPE_V>();
        Brcb(b, len, B / 4, {1, 8});
        PipeBarrier<PIPE_V>();
        Div(x, x, b, 24, 2 * B, {1, 1, 0, 3, 3, 1});
        PipeBarrier<PIPE_V>();
        Mul(tmp, d, x, 2 * S);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dot, tmp, 24, 2 * B, 1, 1, 3);
        PipeBarrier<PIPE_V>();
        Select(dot, mask, dot, 0.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, 2 * B);
        PipeBarrier<PIPE_V>();
        Brcb(c, dot, B / 4, {1, 8});
        PipeBarrier<PIPE_V>();
        Mul(tmp, x, c, 24, 2 * B, {1, 1, 0, 3, 3, 1});
        PipeBarrier<PIPE_V>();
        Sub(d, d, tmp, 2 * S);
        PipeBarrier<PIPE_V>();
        Div(de[168], d, b, 24, B, {1, 1, 0, 36, 3, 1});
        Div(de[264], d[S], b[B * 8], 24, B, {1, 1, 0, 36, 3, 1});
        PipeBarrier<PIPE_ALL>();
        DataCopy(K[i * 288], de, B * 288);
        DataCopy(H[i * 96], h, C);
        DataCopy(A[i * 96], a, C);
        PipeBarrier<PIPE_ALL>();
    }
}
