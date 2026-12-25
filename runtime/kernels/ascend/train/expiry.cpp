#include "kernel_operator.h"
using namespace AscendC;
// Count the visible keys at the first query of each 64-row tile.
// The next 63 rows each contribute one new key to the tile union.
// Compute the count in FP32 after reducing groups of 128 binary flags.
extern "C" __global__ __aicore__ void expire_scaled(GM_ADDR last, GM_ADDR idx, GM_ADDR blocked,
                                                    GM_ADDR aux, GM_ADDR u, GM_ADDR v, GM_ADDR q,
                                                    GM_ADDR p, uint32_t s, uint32_t f) {
    constexpr int T = 8192;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 162 * 1024);
    auto end = buf.Get<float>(), pos = end[T];
    auto bit = pos[T].ReinterpretCast<uint8_t>(), other = bit[T / 8];
    auto one = other[T / 8].ReinterpretCast<half>(), row = one[T];
    auto out = row[T].ReinterpretCast<uint8_t>();
    GlobalTensor<float> a, b;
    GlobalTensor<uint8_t> y;
    a.SetGlobalBuffer((__gm__ float *)last);
    b.SetGlobalBuffer((__gm__ float *)idx);
    y.SetGlobalBuffer((__gm__ uint8_t *)blocked);
    GlobalTensor<float> table, query;
    table.SetGlobalBuffer((__gm__ float *)aux);
    query.SetGlobalBuffer((__gm__ float *)u);
    GlobalTensor<bfloat16_t> right, coef;
    right.SetGlobalBuffer((__gm__ bfloat16_t *)v);
    coef.SetGlobalBuffer((__gm__ bfloat16_t *)q);
    auto cnt = out[T].ReinterpretCast<half>();
    auto temp = cnt[64].ReinterpretCast<float>(), qs = temp[64], factor = qs[256],
         scale = factor[8];
    auto base = scale[256].ReinterpretCast<bfloat16_t>(), src = base[512];
    DataCopy(end, a, T);
    DataCopy(pos, b, T);
    Duplicate(one, (half)1, T);
    PipeBarrier<PIPE_ALL>();
    for (int i = GetBlockIdx(); i < T; i += GetBlockNum()) {
        CompareScalar(bit, end, (float)i, CMPMODE::LT, T);
        CompareScalar(other, pos, (float)i, CMPMODE::GT, T);
        PipeBarrier<PIPE_V>();
        Or(bit.ReinterpretCast<uint16_t>(), bit.ReinterpretCast<uint16_t>(),
           other.ReinterpretCast<uint16_t>(), T / 16);
        PipeBarrier<PIPE_V>();
        Select(row, bit, one, (half)0, SELMODE::VSEL_TENSOR_SCALAR_MODE, T);
        PipeBarrier<PIPE_V>();
        Cast(out, row, RoundMode::CAST_NONE, T);
        PipeBarrier<PIPE_ALL>();
        DataCopy(y[i * T], out, T);
        if ((i & 63) == 0) {
            WholeReduceSum(cnt, row, 128, 64, 1, 1, 8);
            DataCopy(qs, query[i * 4], 256);
            DataCopy(src, right[i * 4], 256);
            PipeBarrier<PIPE_V>();
            Cast(temp, cnt, RoundMode::CAST_NONE, 64);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(temp, temp, 64, 1, 1, 1, 8);
            PipeBarrier<PIPE_ALL>();
            DataCopy(factor, table[T - (int)temp.GetValue(0)], 8);
            PipeBarrier<PIPE_ALL>();
            float z = factor.GetValue(0);
            Muls(qs, qs, z, 256);
            Duplicate(scale, z, 256);
            PipeBarrier<PIPE_V>();
            Cast(base, qs, RoundMode::CAST_RINT, 256);
            Cast(base[256], scale, RoundMode::CAST_RINT, 256);
            PipeBarrier<PIPE_ALL>();
            DataCopy(coef[i * 4], base, 256);
            DataCopy(coef[T * 4 + i * 4], base[256], 256);
            DataCopy(coef[T * 8 + i * 4], src, 256);
        }
        PipeBarrier<PIPE_ALL>();
    }
}
// Traverse the token-sorted permutation in both directions. A key expires
// after the next occurrence or the 64-position window, whichever is later.
extern "C" __global__ __aicore__ void expire_pair(GM_ADDR raw, GM_ADDR by, GM_ADDR inverse,
                                                  GM_ADDR index, GM_ADDR same, GM_ADDR horizon,
                                                  GM_ADDR q, GM_ADDR p, uint32_t s, uint32_t f) {
    constexpr int T = 8192, R = 256;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 158 * 1024);
    auto x = buf.Get<float>(), order = x[T], tok = order[T + 8], tmp = tok[T + 8], old = tmp[R],
         now = old[R], after = now[R], expiry = after[R], floor = expiry[R], sameval = floor[R],
         one = sameval[R];
    auto prev = one[R].ReinterpretCast<int32_t>(), next = prev[R], inv = next[R], ptr = inv[R];
    auto flag = ptr[T].ReinterpretCast<uint8_t>();
    GlobalTensor<float> X, O, I, M, Y;
    GlobalTensor<int32_t> U;
    X.SetGlobalBuffer((__gm__ float *)raw);
    O.SetGlobalBuffer((__gm__ float *)by);
    U.SetGlobalBuffer((__gm__ int32_t *)inverse);
    I.SetGlobalBuffer((__gm__ float *)index);
    M.SetGlobalBuffer((__gm__ float *)same);
    Y.SetGlobalBuffer((__gm__ float *)horizon);
    int j = GetBlockIdx() * R;
    if (j >= T)
        return;
    DataCopy(x, X, T);
    DataCopy(order, O, T);
    DataCopy(inv, U[j], R);
    DataCopy(tmp, I[j], R);
    Duplicate(tok[T], -1.f, 8);
    Duplicate(order[T], float(T), 8);
    Duplicate(one, 1.f, R);
    PipeBarrier<PIPE_ALL>();
    Cast(ptr, order, RoundMode::CAST_RINT, T);
    Adds(floor, tmp, 64.f, R);
    Adds(old, tmp, -1.f, R);
    PipeBarrier<PIPE_V>();
    Muls(ptr, ptr, 4, T);
    Cast(prev, old, RoundMode::CAST_RINT, R);
    Muls(next, inv, 4, R);
    PipeBarrier<PIPE_V>();
    Gather(tok, x, ptr.ReinterpretCast<uint32_t>(), 0, T);
    Muls(prev, prev, 4, R);
    Adds(next, next, 4, R);
    PipeBarrier<PIPE_ALL>();
    if (j == 0)
        prev.SetValue(0, 4 * T);
    PipeBarrier<PIPE_ALL>();
    Gather(old, tok, prev.ReinterpretCast<uint32_t>(), 0, R);
    Gather(after, tok, next.ReinterpretCast<uint32_t>(), 0, R);
    Gather(expiry, order, next.ReinterpretCast<uint32_t>(), 0, R);
    PipeBarrier<PIPE_V>();
    Compare(flag, old, tok[j], CMPMODE::EQ, R);
    PipeBarrier<PIPE_V>();
    Select(sameval, flag, one, 0.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, R);
    PipeBarrier<PIPE_V>();
    Compare(flag, x[j], after, CMPMODE::EQ, R);
    Max(expiry, expiry, floor, R);
    PipeBarrier<PIPE_V>();
    Select(now, flag, expiry, float(T), SELMODE::VSEL_TENSOR_SCALAR_MODE, R);
    PipeBarrier<PIPE_ALL>();
    DataCopy(M[j], sameval, R);
    DataCopy(Y[j], now, R);
    PipeBarrier<PIPE_ALL>();
}

// One pass over the visibility matrix. Each core reuses 8k lifetimes
// for eight adjacent queries and writes bool bytes directly.
extern "C" __global__ __aicore__ void stream_mask(GM_ADDR positions, GM_ADDR ends, GM_ADDR dst,
                                                  GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d,
                                                  GM_ADDR e, uint32_t width, uint32_t start) {
    constexpr int W = 8192;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 132 * 1024);
    auto pos = buf.Get<float>(), last = pos[W];
    auto bit = last[W].ReinterpretCast<uint8_t>(), other = bit[W / 8];
    auto one = other[W / 8].ReinterpretCast<half>(), tmp = one[W];
    auto out = tmp[W].ReinterpretCast<uint8_t>();
    GlobalTensor<float> X, Y;
    GlobalTensor<uint8_t> Z;
    X.SetGlobalBuffer((__gm__ float *)positions);
    Y.SetGlobalBuffer((__gm__ float *)ends);
    Z.SetGlobalBuffer((__gm__ uint8_t *)dst);
    Duplicate(one, (half)1, W);
    for (int q = GetBlockIdx() * 8; q < 32768; q += 8 * GetBlockNum()) {
        for (int off = 0; off < int(width); off += W) {
            int m = width - off > W ? W : width - off;
            int i = (q / 512) * width + off;
            DataCopy(pos, X[i], m);
            DataCopy(last, Y[i], m);
            PipeBarrier<PIPE_ALL>();
            for (int j = q; j < q + 8; j++) {
                CompareScalar(bit, pos, (float)(j + int(start)), CMPMODE::GT, m);
                CompareScalar(other, last, (float)(j + int(start)), CMPMODE::LT, m);
                PipeBarrier<PIPE_V>();
                Or(bit.ReinterpretCast<uint16_t>(), bit.ReinterpretCast<uint16_t>(),
                   other.ReinterpretCast<uint16_t>(), (m + 511) / 512 * 32);
                PipeBarrier<PIPE_V>();
                Select(tmp, bit, one, (half)0, SELMODE::VSEL_TENSOR_SCALAR_MODE, m);
                PipeBarrier<PIPE_V>();
                Cast(out, tmp, RoundMode::CAST_NONE, m);
                PipeBarrier<PIPE_ALL>();
                DataCopy(Z[j * width + off], out, m);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
}
