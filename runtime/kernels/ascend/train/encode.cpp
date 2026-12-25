#include "kernel_operator.h"
using namespace AscendC;
// Reuse the local code in both halves of the table. Quantization is
// straight-through in Python. Bucket signs use the unquantized state.
namespace code {
constexpr int T = 8192, B = 16, N = B * 96, L = B * 24;
using V = LocalTensor<float>;
__aicore__ inline GlobalTensor<float> gm(GM_ADDR p) {
    GlobalTensor<float> g;
    g.SetGlobalBuffer((__gm__ float *)p);
    return g;
}
__aicore__ inline void quant(V x, V tmp, int n) {
    auto i = tmp.ReinterpretCast<int32_t>();
    Muls(x, x, 256.f, n);
    PipeBarrier<PIPE_V>();
    Cast(i, x, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_V>();
    Cast(x, i, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    Maxs(x, x, -127.f, n);
    PipeBarrier<PIPE_V>();
    Mins(x, x, 127.f, n);
    PipeBarrier<PIPE_V>();
}
__aicore__ inline void sum(V out, V m, V c, V tmp, V scratch) {
    Mul(tmp, m, c, 64, B, {1, 1, 1, 12, 12, 0});
    Mul(tmp[64], m[64], c[64], 32, B, {1, 1, 1, 12, 12, 0});
    PipeBarrier<PIPE_V>();
    WholeReduceSum(out, tmp, 64, B, 1, 1, 12);
    WholeReduceSum(scratch, tmp[64], 32, B, 1, 1, 12);
    PipeBarrier<PIPE_V>();
    Add(out, out, scratch, B);
    PipeBarrier<PIPE_V>();
}
} // namespace code
extern "C" __global__ __aicore__ void encode_u4(GM_ADDR keys, GM_ADDR hist, GM_ADDR ask,
                                                GM_ADDR coeff, GM_ADDR table, GM_ADDR query,
                                                GM_ADDR buckets, GM_ADDR requests, uint32_t n,
                                                uint32_t unused) {
    using namespace code;
    auto X = gm(keys), H = gm(hist), A = gm(ask), C = gm(coeff);
    auto Y = gm(table), Q = gm(query), P = gm(buckets), R = gm(requests);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 26000 * 4);
    auto m = buf.Get<float>(), x = m[N], h = x[N], a = h[N], s = a[N], tmp = s[2 * L],
         coef = tmp[5 * N];
    auto r = coef[192], lo = r[2 * B], hi = lo[B], br = hi[B], bits = br[B * 16], loc = bits[B * 8],
         hash = loc[B], req = hash[B];
    auto mask = bits.ReinterpretCast<uint8_t>();
    auto signs = bits.ReinterpretCast<uint16_t>();
    DataCopy(coef, C, 192);
    for (int j = GetBlockIdx() * B; j < T; j += GetBlockNum() * B) {
        DataCopy(m, X[j * 288 + 192], {B, 12, 24, 0});
        DataCopy(x, X[j * 288], {B, 12, 24, 0});
        DataCopy(s, X[j * 288 + 168], {B, 3, 33, 0});
        DataCopy(s[L], X[j * 288 + 264], {B, 3, 33, 0});
        DataCopy(h, H[j * 96], N);
        DataCopy(a, A[j * 96], N);
        Duplicate(req, 0.f, B * 8);
        PipeBarrier<PIPE_ALL>();
        CompareScalar(mask, h, 0.f, CMPMODE::GE, 2 * N);
        Mul(tmp, s, s, 2 * L);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(r, tmp, 24, B * 2, 1, 1, 3);
        PipeBarrier<PIPE_V>();
        Sqrt(r, r, B * 2);
        PipeBarrier<PIPE_V>();
        Maxs(r, r, 1.e-12f, B * 2);
        PipeBarrier<PIPE_V>();
        Brcb(br, r, B * 2 / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        Div(s, s, br, 24, B * 2, {1, 1, 0, 3, 3, 1});
        PipeBarrier<PIPE_V>();
        Muls(s, s, 0.5f, 2 * L);
        PipeBarrier<PIPE_V>();
        quant(m, tmp, 4 * N + 2 * L);
        sum(lo, m, coef, tmp, r);
        sum(hi, m, coef[96], tmp, r);
        Muls(x, x, 1.f / 256, 3 * N + 2 * L);
        PipeBarrier<PIPE_ALL>();
        for (int i = 0; i < B; i++) {
            int addr = ((int)lo.GetValue(i) + 256 * (int)hi.GetValue(i)) % 81920;
            if (addr < 0)
                addr += 81920;
            loc.SetValue(i, (float)addr);
            hash.SetValue(i, (float)(signs.GetValue(i * 6 + 3) & 16383));
            req.SetValue(8 * i, (float)addr);
            req.SetValue(8 * i + 1, (float)(signs.GetValue((i + B) * 6 + 3) & 16383));
            req.SetValue(8 * i + 2, (float)(j + i));
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(P[j], loc, B);
        DataCopy(P[T + j], hash, B);
        DataCopy(R[j * 8], req, B * 8);
        DataCopy(Q[j * 96], a, N);
        for (int k = 0; k < 2; k++) {
            int pos = (k * T + j) * 240;
            DataCopy(Y[pos], x, {B, 12, 0, 18});
            DataCopy(Y[pos + 96], s, {B, 3, 0, 27});
            DataCopy(Y[pos + 120], s[L], {B, 3, 0, 27});
            DataCopy(Y[pos + 144], h[k * N], {B, 12, 0, 18});
        }
        PipeBarrier<PIPE_ALL>();
    }
}
