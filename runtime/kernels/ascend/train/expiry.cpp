#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void expire8(GM_ADDR last, GM_ADDR idx, GM_ADDR blocked,
                                              GM_ADDR aux, GM_ADDR u, GM_ADDR v, GM_ADDR q,
                                              GM_ADDR p, uint32_t s, uint32_t f) {
    constexpr int T = 8192;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 128 * 1024);
    auto end = buf.Get<float>(), pos = end[T];
    auto bit = pos[T].ReinterpretCast<uint8_t>(), other = bit[T / 8];
    auto one = other[T / 8].ReinterpretCast<half>(), row = one[T];
    auto out = row[T].ReinterpretCast<uint8_t>();
    GlobalTensor<float> a, b;
    GlobalTensor<uint8_t> y;
    a.SetGlobalBuffer((__gm__ float *)last);
    b.SetGlobalBuffer((__gm__ float *)idx);
    y.SetGlobalBuffer((__gm__ uint8_t *)blocked);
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
        PipeBarrier<PIPE_ALL>();
    }
}
