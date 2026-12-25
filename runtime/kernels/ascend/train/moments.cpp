#include "kernel_operator.h"
using namespace AscendC;
// Four traces per token use a shared 96-vector. Alignment uses one pair.
// Keep the NPU sum order: fold lanes 64..95 into 0..31, then reduce 64.
namespace mom {
constexpr int B = 16, D = 96, N = D * B, H = 4;
using V = LocalTensor<float>;
__aicore__ inline GlobalTensor<float> gm(GM_ADDR a) {
    GlobalTensor<float> t;
    t.SetGlobalBuffer((__gm__ float *)a);
    return t;
}
__aicore__ inline void reduce(V out, V tmp, int n) {
    Add(tmp, tmp, tmp[64], 32, n, {1, 1, 1, 12, 12, 12});
    PipeBarrier<PIPE_V>();
    WholeReduceSum(out, tmp, 64, n, 1, 1, 12);
    PipeBarrier<PIPE_V>();
}
template <int R> __aicore__ inline void scale(V y, V x, V a) {
    Mul(y, x, a, 64, R, {1, 1, 0, 12, 12, 1});
    Mul(y[64], x[64], a, 32, R, {1, 1, 0, 12, 12, 1});
}
// Output for 16 rows: two [16,4] planes for writing, or three [16]
// planes (inner product and two squared norms) for alignment.
template <bool Write, bool Back>
__aicore__ inline void run(GM_ADDR v, GM_ADDR m, GM_ADDR dir, GM_ADDR aux, GM_ADDR dv, GM_ADDR dm,
                           GM_ADDR dd, int rows) {
    auto X = gm(v), M = gm(m), U = gm(dir), A = gm(aux), DX = gm(dv), DM = gm(dm), DU = gm(dd);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 40000 * 4);
    auto x = buf.Get<float>(), z = x[N], u = z[4 * N], tmp = u[4 * N], d = tmp[4 * N], e = d[4 * N],
         r = e[4 * N], w = r[8 * B];
    for (int i = GetBlockIdx() * B; i < rows; i += GetBlockNum() * B) {
        DataCopy(x, X[i * D], N);
        DataCopy(z, M[i * D * (Write ? 4 : 1)], Write ? 4 * N : N);
        if (Write)
            DataCopy(u, U[i * D * 4], 4 * N);
        if (Back)
            DataCopy(r, A[i * (Write ? 8 : 3)], B * (Write ? 8 : 3));
        PipeBarrier<PIPE_ALL>();
        if (!Back) {
            if (Write) {
                for (int h = 0; h < 4; h++)
                    for (int o = 0; o < 96; o += 64)
                        Mul(tmp[h * D + o], u[h * D + o], x[o], o ? 32 : 64, B,
                            {1, 1, 1, 48, 48, 12});
                PipeBarrier<PIPE_V>();
                reduce(r, tmp, B * 4);
                for (int h = 0; h < 4; h++)
                    for (int o = 0; o < 96; o += 64)
                        Mul(tmp[h * D + o], z[h * D + o], x[o], o ? 32 : 64, B,
                            {1, 1, 1, 48, 48, 12});
                PipeBarrier<PIPE_V>();
                reduce(r[4 * B], tmp, B * 4);
            } else {
                Mul(tmp, x, z, N);
                Mul(tmp[N], z, z, N);
                Mul(tmp[2 * N], x, x, N);
                PipeBarrier<PIPE_V>();
                reduce(r, tmp, B * 3);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(A[i * (Write ? 8 : 3)], r, B * (Write ? 8 : 3));
        } else {
            Brcb(w, r, Write ? B : B * 3 / 8, {1, 8});
            PipeBarrier<PIPE_V>();
            if (Write) {
                scale<4 * B>(d, u, w);
                scale<4 * B>(e, z, w[4 * B * 8]);
                PipeBarrier<PIPE_V>();
                Add(tmp, d, e, 4 * N);
                for (int h = 0; h < 4; h++)
                    for (int o = 0; o < 96; o += 64) {
                        Mul(d[h * D + o], x[o], w[4 * B * 8 + h * 8], o ? 32 : 64, B,
                            {1, 1, 0, 48, 12, 4});
                        Mul(e[h * D + o], x[o], w[h * 8], o ? 32 : 64, B, {1, 1, 0, 48, 12, 4});
                    }
                PipeBarrier<PIPE_V>();
                for (int h = 1; h < 4; h++) {
                    for (int o = 0; o < 96; o += 64)
                        Add(tmp[o], tmp[o], tmp[h * D + o], o ? 32 : 64, B, {1, 1, 1, 48, 48, 48});
                    PipeBarrier<PIPE_V>();
                }
                PipeBarrier<PIPE_ALL>();
                DataCopy(DX[i * D], tmp, {B, 12, 36, 0});
                DataCopy(DM[i * 4 * D], d, 4 * N);
                DataCopy(DU[i * 4 * D], e, 4 * N);
            } else {
                scale<B>(d, z, w);
                scale<B>(e, x, w);
                scale<B>(tmp, x, w[2 * B * 8]);
                scale<B>(tmp[N], z, w[B * 8]);
                PipeBarrier<PIPE_V>();
                Muls(tmp, tmp, 2.f, 2 * N);
                PipeBarrier<PIPE_V>();
                Add(d, d, tmp, N);
                Add(e, e, tmp[N], N);
                PipeBarrier<PIPE_ALL>();
                DataCopy(DX[i * D], d, N);
                DataCopy(DM[i * D], e, N);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace mom
extern "C" __global__ __aicore__ void moments(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d, GM_ADDR e,
                                              GM_ADDR f, GM_ADDR g, GM_ADDR h, uint32_t n,
                                              uint32_t op) {
    if (op == 0)
        mom::run<false, false>(a, b, c, d, e, f, g, n);
    if (op == 1)
        mom::run<false, true>(a, b, c, d, e, f, g, n);
    if (op == 2)
        mom::run<true, false>(a, b, c, d, e, f, g, n);
    if (op == 3)
        mom::run<true, true>(a, b, c, d, e, f, g, n);
}
