#include "kernel_operator.h"
using namespace AscendC;
namespace l2 {
constexpr int B = 128;
// Reduce the 96 features in the same order as the native vector norm.
// The last 32 lanes fold into the first 32 before the 64-lane reduction.
// Use the saved length to mask the radial derivative on the epsilon branch.
template <int D, bool Back>
__aicore__ inline void run(GM_ADDR x, GM_ADDR y, GM_ADDR dy, GM_ADDR dx, GM_ADDR len, uint32_t n,
                           float eps) {
    GlobalTensor<float> X, Y, G, H, L;
    X.SetGlobalBuffer((__gm__ float *)x);
    Y.SetGlobalBuffer((__gm__ float *)y);
    G.SetGlobalBuffer((__gm__ float *)dy);
    H.SetGlobalBuffer((__gm__ float *)dx);
    L.SetGlobalBuffer((__gm__ float *)len);
    constexpr int N = D * B, stride = D / 8;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, (N * 3 + 4096) * 4);
    auto a = buf.Get<float>(), b = a[N], c = b[N], r = c[N], q = r[B], p = q[B], wv = p[B],
         wb = wv[B * 8], aux = wb[B * 8];
    auto mask = aux.ReinterpretCast<uint8_t>();
    for (int i = GetBlockIdx() * B; i < int(n); i += GetBlockNum() * B) {
        if (Back) {
            DataCopy(a, Y[i * D], N);
            DataCopy(b, G[i * D], N);
            DataCopy(r, L[i], B);
        } else
            DataCopy(a, X[i * D], N);
        PipeBarrier<PIPE_ALL>();
        if (Back) {
            Mul(c, a, b, N);
            CompareScalar(mask, r, eps, CMPMODE::GE, B);
        } else
            Mul(c, a, a, N);
        PipeBarrier<PIPE_V>();
        if constexpr (D == 96) {
            Add(c, c, c[64], 32, B, {1, 1, 1, 12, 12, 12});
            PipeBarrier<PIPE_V>();
        }
        WholeReduceSum(p, c, 64, B, 1, 1, stride);
        PipeBarrier<PIPE_V>();
        if (Back) {
            Select(p, mask, p, 0.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, B);
            PipeBarrier<PIPE_V>();
            Brcb(wv, p, B / 8, {1, 8});
            PipeBarrier<PIPE_V>();
            Mul(c, a, wv, 64, B, {1, 1, 0, stride, stride, 1});
            if constexpr (D == 96)
                Mul(c[64], a[64], wv, 32, B, {1, 1, 0, stride, stride, 1});
            PipeBarrier<PIPE_V>();
            Sub(a, b, c, N);
        } else
            Sqrt(r, p, B);
        PipeBarrier<PIPE_V>();
        Maxs(q, r, eps, B);
        PipeBarrier<PIPE_V>();
        Brcb(wb, q, B / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        Div(c, a, wb, 64, B, {1, 1, 0, stride, stride, 1});
        if constexpr (D == 96)
            Div(c[64], a[64], wb, 32, B, {1, 1, 0, stride, stride, 1});
        PipeBarrier<PIPE_ALL>();
        if (Back)
            DataCopy(H[i * D], c, N);
        else {
            DataCopy(Y[i * D], c, N);
            DataCopy(L[i], r, B);
        }
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace l2
extern "C" __global__ __aicore__ void unit_norm(GM_ADDR x, GM_ADDR y, GM_ADDR g, GM_ADDR h,
                                                GM_ADDR l, GM_ADDR u, GM_ADDR v, GM_ADDR w,
                                                uint32_t n, uint32_t flags) {
    float eps = (flags & 2) ? 1.e-5f : 1.e-12f;
    if (flags & 1) {
        if (flags & 4)
            l2::run<64, true>(x, y, g, h, l, n, eps);
        else
            l2::run<96, true>(x, y, g, h, l, n, eps);
    } else {
        if (flags & 4)
            l2::run<64, false>(x, y, g, h, l, n, eps);
        else
            l2::run<96, false>(x, y, g, h, l, n, eps);
    }
}
