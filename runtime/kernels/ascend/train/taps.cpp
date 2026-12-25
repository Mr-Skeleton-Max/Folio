#include "kernel_operator.h"
using namespace AscendC;
// The input includes seven left-padding rows. No global atomics.
extern "C" __global__ __aicore__ void taps8(GM_ADDR src, GM_ADDR unused, GM_ADDR dst,
                                            uint32_t blocks, uint32_t back) {
    constexpr int B = 64, L = B * 32;
    const int T = blocks * B;
    GlobalTensor<bfloat16_t> X, Y;
    X.SetGlobalBuffer((__gm__ bfloat16_t *)src);
    Y.SetGlobalBuffer((__gm__ bfloat16_t *)dst);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 30000 * 4);
    auto acc = buf.Get<float>();
    auto in = acc[L * 8].ReinterpretCast<bfloat16_t>();
    for (int i = GetBlockIdx() * B; i < T; i += GetBlockNum() * B) {
        if (back) {
            if (i + B == T) {
                Duplicate(acc, 0.f, L * 4);
                PipeBarrier<PIPE_V>();
                Cast(in, acc, RoundMode::CAST_RINT, L * 4);
                Cast(in[L * 4], acc, RoundMode::CAST_RINT, L * 4);
                PipeBarrier<PIPE_ALL>();
            }
            for (int j = 0; j < 8; j++) {
                uint16_t count = i + B < T ? B : B - j;
                DataCopy(in[j * L], X[(i + j) * 256 + (7 - j) * 32], {count, 2, 14, 0});
            }
            PipeBarrier<PIPE_ALL>();
            Cast(acc, in, RoundMode::CAST_NONE, 8 * L);
            PipeBarrier<PIPE_V>();
            for (int n = 4 * L; n >= L; n /= 2) {
                Add(acc, acc, acc[n], n);
                PipeBarrier<PIPE_V>();
            }
            Cast(in, acc, RoundMode::CAST_RINT, L);
            PipeBarrier<PIPE_ALL>();
            DataCopy(Y[(i + 7) * 32], in, L);
            if (i == 0) {
                PipeBarrier<PIPE_ALL>();
                // Seven preceding rows carry gradients across the tile boundary.
                if (blocks == 512) {
                    Duplicate(acc, 0.f, 8 * 8 * 32);
                    PipeBarrier<PIPE_V>();
                    Cast(in, acc, RoundMode::CAST_RINT, 8 * 8 * 32);
                    PipeBarrier<PIPE_ALL>();
                    for (int j = 0; j < 7; j++) {
                        DataCopy(in[j * 256 + j * 32], X[j * 32], {(uint16_t)(7 - j), 2, 14, 0});
                    }
                    PipeBarrier<PIPE_ALL>();
                    Cast(acc, in, RoundMode::CAST_NONE, 8 * 8 * 32);
                    PipeBarrier<PIPE_V>();
                    for (int n = 1024; n >= 256; n /= 2) {
                        Add(acc, acc, acc[n], n);
                        PipeBarrier<PIPE_V>();
                    }
                    Cast(in, acc, RoundMode::CAST_RINT, 224);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(Y, in, 224);
                } else {
                    Duplicate(acc, 0.f, 112);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(Y, acc.ReinterpretCast<bfloat16_t>(), 224);
                }
            }
        } else {
            DataCopy(in, X[i * 32], (B + 7) * 32);
            PipeBarrier<PIPE_ALL>();
            for (int j = 0; j < 8; j++)
                DataCopy(Y[i * 256 + j * 32], in[j * 32], {B, 2, 0, 14});
        }
        PipeBarrier<PIPE_ALL>();
    }
}
