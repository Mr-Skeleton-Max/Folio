#include "kernel_operator.h"
using namespace AscendC;

// One query per work item. The candidate ordinal is a device value, never a
// dynamic host shape. Invalid rows have zero score and zero gradient.
constexpr int C = 240, N = 64;
// Bits mark the original candidate slots including holes between duplicate
// pages. Preserve all slot ordinals for the ranking loss and its gradient.
// Vector products stop at the highest live bit. Empty requests bypass them.
extern "C" __global__ __aicore__ void match_slots(GM_ADDR table, GM_ADDR indices, GM_ADDR out,
                                                  GM_ADDR gradient, GM_ADDR u, GM_ADDR v, GM_ADDR w,
                                                  GM_ADDR z, uint32_t tasks, uint32_t rows) {
    // Direct replay uses absolute ordinals. Both code sources contain
    // exact multiples of 1/256, representable without rounding in BF16.
    const bool direct = (rows >> 31) != 0;
    const int start = rows & 0x7fffffff;
    if (direct)
        rows = tasks;
    GlobalTensor<bfloat16_t> past, current;
    GlobalTensor<float> adj;
    past.SetGlobalBuffer((__gm__ bfloat16_t *)u);
    current.SetGlobalBuffer((__gm__ bfloat16_t *)v);
    adj.SetGlobalBuffer((__gm__ float *)w);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> work;
    pipe.InitBuffer(work, (2 * N * C + N * C / 2 + 8 + C + 9 * N) * 4);
    auto k = work.Get<float>(), p = k[N * C], q = p[N * C], idx = q[C], s = idx[N], temp = s[4 * N];
    auto mask = temp[2 * N].ReinterpretCast<uint8_t>();
    GlobalTensor<float> x, ids, y;
    x.SetGlobalBuffer((__gm__ float *)table);
    ids.SetGlobalBuffer((__gm__ float *)indices);
    y.SetGlobalBuffer((__gm__ float *)out);
    auto codes = mask[32].ReinterpretCast<bfloat16_t>();
    for (uint32_t j = GetBlockIdx(); j < tasks; j += GetBlockNum()) {
        DataCopy(idx, ids[j * N], N);
        DataCopy(q, x[(rows + j) * C], C);
        Duplicate(s, 0.f, N * 4);
        PipeBarrier<PIPE_ALL>();
        CompareScalar(mask, idx, 0.f, CMPMODE::GE, N);
        if (direct) {
            Duplicate(k, 0.f, N * C / 2);
            PipeBarrier<PIPE_V>();
            Cast(codes, k, RoundMode::CAST_RINT, N * C / 2);
            Cast(codes[N * C / 2], k, RoundMode::CAST_RINT, N * C / 2);
        } else
            Duplicate(k, 0.0f, N * C);
        PipeBarrier<PIPE_ALL>();
        uint64_t valid = mask.ReinterpretCast<uint64_t>().GetValue(0);
        int len = valid ? 64 - __builtin_clzll(valid) : 0;
        if (!len) {
            DataCopy(y[j * 4 * N], s, 4 * N);
            PipeBarrier<PIPE_ALL>();
            continue;
        }
        for (uint64_t bits = valid; bits; bits &= bits - 1) {
            int i = __builtin_ctzll(bits);
            int a = (int)idx.GetValue(i);
            if (direct) {
                if (a < start)
                    DataCopy(codes[i * C], past[a * C], C);
                else
                    DataCopy(codes[i * C], current[(a - start) * C], C);
            } else if (a >= 0 && a < (int)rows)
                DataCopy(k[i * C], x[a * C], C);
        }
        PipeBarrier<PIPE_ALL>();
        if (direct) {
            Cast(k, codes, RoundMode::CAST_NONE, len * C);
            PipeBarrier<PIPE_V>();
        }
        for (int i = 0; i < 3; i++)
            Mul(p[i * 64], k[i * 64], q[i * 64], 64, len, {1, 1, 1, 30, 30, 0});
        Mul(p[192], k[192], q[192], 48, len, {1, 1, 1, 30, 30, 0});
        PipeBarrier<PIPE_V>();
        WholeReduceSum(s, p, 64, len, 1, 1, 30);
        WholeReduceSum(temp, p[64], 32, len, 1, 1, 30);
        WholeReduceSum(s[N], p[96], 24, len, 1, 1, 30);
        WholeReduceSum(s[2 * N], p[120], 24, len, 1, 1, 30);
        WholeReduceSum(s[3 * N], p[144], 64, len, 1, 1, 30);
        WholeReduceSum(temp[N], p[208], 32, len, 1, 1, 30);
        PipeBarrier<PIPE_V>();
        Add(s, s, temp, len);
        Add(s[3 * N], s[3 * N], temp[N], len);
        PipeBarrier<PIPE_ALL>();
        DataCopy(y[j * 4 * N], s, 4 * N);
        PipeBarrier<PIPE_ALL>();
    }
}

// One 32-byte block per candidate. Zero operand stride broadcasts a single
// block along a feature group; the next repeat consumes the next candidate.
extern "C" __global__ __aicore__ void match_deriv(GM_ADDR table, GM_ADDR recipe, GM_ADDR out,
                                                  GM_ADDR gradient, GM_ADDR u, GM_ADDR v, GM_ADDR w,
                                                  GM_ADDR z, uint32_t tasks, uint32_t rows) {
    // Direct replay uses absolute ordinals. Both code sources contain
    // exact multiples of 1/256, representable without rounding in BF16.
    const bool direct = (rows >> 31) != 0;
    const int start = rows & 0x7fffffff;
    if (direct)
        rows = tasks;
    GlobalTensor<bfloat16_t> past, current;
    GlobalTensor<float> adj;
    past.SetGlobalBuffer((__gm__ bfloat16_t *)u);
    current.SetGlobalBuffer((__gm__ bfloat16_t *)v);
    adj.SetGlobalBuffer((__gm__ float *)w);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> work;
    pipe.InitBuffer(work, (2 * N * C + N * C / 2 + 8 + 2 * C + 6 * N + 32 * N) * 4);
    auto p = work.Get<float>(), dk = p[N * C], q = dk[N * C], idx = q[C], g = idx[N], dq = g[4 * N],
         bg = dq[C];
    auto mask = bg[32 * N].ReinterpretCast<uint8_t>();
    GlobalTensor<float> x, steps, y, grad;
    grad.SetGlobalBuffer((__gm__ float *)gradient);
    x.SetGlobalBuffer((__gm__ float *)table);
    steps.SetGlobalBuffer((__gm__ float *)recipe);
    y.SetGlobalBuffer((__gm__ float *)out);
    auto codes = mask[32].ReinterpretCast<bfloat16_t>();
    for (uint32_t j = GetBlockIdx(); j < tasks; j += GetBlockNum()) {
        DataCopy(idx, steps[j * N], N);
        DataCopy(g, grad[j * 4 * N], 4 * N);
        DataCopy(q, x[(rows + j) * C], C);
        Duplicate(dq, 0.0f, C);
        PipeBarrier<PIPE_ALL>();
        CompareScalar(mask, idx, 0.f, CMPMODE::GE, N);
        Brcb(bg, g, 4 * N / 8, {1, 8});
        PipeBarrier<PIPE_ALL>();
        uint64_t valid = mask.ReinterpretCast<uint64_t>().GetValue(0);
        int len = valid ? 64 - __builtin_clzll(valid) : 0;
        if (!len) {
            DataCopy(y[(rows + j) * C], dq, C);
            PipeBarrier<PIPE_ALL>();
            continue;
        }
        for (uint64_t bits = valid; bits; bits &= bits - 1) {
            int i = __builtin_ctzll(bits);
            int a = (int)idx.GetValue(i);
            if (direct) {
                if (a < start)
                    DataCopy(codes[i * C], past[a * C], C);
                else
                    DataCopy(codes[i * C], current[(a - start) * C], C);
            } else if (a >= 0 && a < (int)rows)
                DataCopy(p[i * C], x[a * C], C);
        }
        PipeBarrier<PIPE_ALL>();
        if (direct) {
            Cast(p, codes, RoundMode::CAST_NONE, len * C);
            PipeBarrier<PIPE_V>();
        }
        for (int i = 0; i < 6; i++) {
            int off = i == 0 ? 0 : i == 1 ? 64 : i == 2 ? 96 : i == 3 ? 120 : i == 4 ? 144 : 208;
            int span = i == 0 || i == 4 ? 64 : i == 2 || i == 3 ? 24 : 32;
            int plane = i < 2 ? 0 : i == 2 ? 1 : i == 3 ? 2 : 3;
            Mul(p[off], p[off], bg[plane * N * 8], span, len, {1, 1, 0, 30, 30, 1});
            Mul(dk[off], q[off], bg[plane * N * 8], span, len, {1, 1, 0, 30, 0, 1});
        }
        PipeBarrier<PIPE_ALL>();
        SetAtomicAdd<float>();
        for (uint64_t bits = valid; bits; bits &= bits - 1) {
            int i = __builtin_ctzll(bits);
            int a = (int)idx.GetValue(i);
            if (direct && a < start)
                DataCopy(adj[a * C], dk[i * C], C);
            else {
                if (direct)
                    a -= start;
                if (a < 0 || a >= (int)rows)
                    continue;
                DataCopy(y[a * C], dk[i * C], C);
            }
            Add(dq, dq, p[i * C], C);
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_ALL>();
        SetAtomicNone();
        DataCopy(y[(rows + j) * C], dq, C);
        PipeBarrier<PIPE_ALL>();
    }
}
