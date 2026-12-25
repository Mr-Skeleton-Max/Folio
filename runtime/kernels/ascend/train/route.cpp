#include "kernel_operator.h"
using namespace AscendC;
// Each bit of the second summary covers 64 consecutive anchors. Select
// both branches newest first, leaving a rank hole at each duplicate.
extern "C" __global__ __aicore__ void u4_route(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d,
                                               GM_ADDR e, GM_ADDR f, GM_ADDR h, GM_ADDR i,
                                               uint32_t n, uint32_t flags) {
    constexpr int T = 8192;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 22400 * 4);
    auto x = buf.Get<float>(), req = x[2 * T], out = req[8];
    auto bit = out[64].ReinterpretCast<uint8_t>(), hi = bit[2048], hh = hi[256];
    auto word = bit.ReinterpretCast<uint64_t>(), group = hh.ReinterpretCast<uint64_t>();
    auto tmp = hh[32].ReinterpretCast<half>();
    GlobalTensor<float> X, Q, Y;
    X.SetGlobalBuffer((__gm__ float *)a);
    Q.SetGlobalBuffer((__gm__ float *)b);
    Y.SetGlobalBuffer((__gm__ float *)c);
    // For the resident 32k tile visit four 8k slabs newest first.
    // Carry the two remaining quotas in scratch columns of the request.
    const int base = flags ? (flags - 1) * T : 0;
    DataCopy(x, X[base], T);
    DataCopy(x[T], X[n + base], T);
    for (int j = base + GetBlockIdx(); j < int(n); j += GetBlockNum()) {
        DataCopy(req, Q[j * 8], 8);
        if (flags && j >= base + T)
            DataCopy(out, Y[j * 64], 64);
        else
            Duplicate(out, -1.f, 64);
        PipeBarrier<PIPE_ALL>();
        CompareScalar(bit, x, req.GetValue(0), CMPMODE::EQ, T);
        CompareScalar(bit[1024], x[T], req.GetValue(1), CMPMODE::EQ, T);
        int end = (int)req.GetValue(2) - 65 - base;
        if (end > T)
            end = T;
        PipeBarrier<PIPE_V>();
        Cast(tmp, bit, RoundMode::CAST_NONE, 2048);
        PipeBarrier<PIPE_V>();
        CompareScalar(hi, tmp, (half)0, CMPMODE::NE, 2048);
        PipeBarrier<PIPE_V>();
        Cast(tmp, hi, RoundMode::CAST_NONE, 256);
        PipeBarrier<PIPE_V>();
        CompareScalar(hh, tmp, (half)0, CMPMODE::NE, 256);
        PipeBarrier<PIPE_ALL>();
        int left = 48, right = 16;
        if (flags && j >= base + T) {
            left = (int)req.GetValue(3);
            right = (int)req.GetValue(4);
        }
        int count = 64 - left - right;
        for (int l = end > 0 ? (end - 1) / 4096 : -1; l >= 0 && count < 64; l--) {
            uint64_t groups = group.GetValue(l) | group.GetValue(2 + l);
            int valid = (end - 1) / 64 - l * 64 + 1;
            if (valid < 64)
                groups &= (1ULL << valid) - 1;
            while (groups && count < 64) {
                int top = 63 - __builtin_clzll(groups), k = l * 64 + top;
                groups ^= 1ULL << top;
                uint64_t lo = word.GetValue(k), hi0 = word.GetValue(128 + k);
                int keep = end - k * 64;
                if (keep < 64) {
                    uint64_t m = (1ULL << keep) - 1;
                    lo &= m;
                    hi0 &= m;
                }
                while ((left && lo) || (right && hi0)) {
                    uint64_t live = (left ? lo : 0) | (right ? hi0 : 0);
                    int b0 = 63 - __builtin_clzll(live);
                    uint64_t hit = 1ULL << b0;
                    out.SetValue(count, float(base + k * 64 + b0));
                    if (left && (lo & hit)) {
                        --left;
                        ++count;
                        lo ^= hit;
                    }
                    if (right && (hi0 & hit)) {
                        --right;
                        ++count;
                        hi0 ^= hit;
                    }
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        if (base) {
            req.SetValue(3, float(left));
            req.SetValue(4, float(right));
            PipeBarrier<PIPE_ALL>();
            DataCopy(Q[j * 8], req, 8);
        }
        DataCopy(Y[j * 64], out, 64);
        PipeBarrier<PIPE_ALL>();
    }
}

// Exploration repeats local lanes 1 and 2 and probes one additional
// sign bucket per round. Preserve all duplicate holes at the original ranks.
extern "C" __global__ __aicore__ void u4_explore(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR d,
                                                 GM_ADDR e, GM_ADDR f, GM_ADDR h, GM_ADDR i,
                                                 uint32_t n, uint32_t extra) {
    constexpr int T = 8192;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 35000 * 4);
    auto x = buf.Get<float>(), lane = x[2 * T], req = lane[T], ix = req[8], out = ix[8];
    auto bit = out[160].ReinterpretCast<uint8_t>(), hi = bit[4096], hh = hi[512];
    auto word = bit.ReinterpretCast<uint64_t>(), group = hh.ReinterpretCast<uint64_t>();
    auto tmp = hh[64].ReinterpretCast<half>();
    GlobalTensor<float> X, Q, Y, L, J;
    X.SetGlobalBuffer((__gm__ float *)a);
    Q.SetGlobalBuffer((__gm__ float *)b);
    Y.SetGlobalBuffer((__gm__ float *)c);
    L.SetGlobalBuffer((__gm__ float *)d);
    J.SetGlobalBuffer((__gm__ float *)e);
    DataCopy(x, X, 2 * T);
    DataCopy(lane, L, T);
    int width = 64 + 48 * extra;
    for (int j = GetBlockIdx(); j < T; j += GetBlockNum()) {
        DataCopy(req, Q[j * 8], 8);
        DataCopy(ix, J[j * 8], 8);
        Duplicate(out, -1.f, 160);
        PipeBarrier<PIPE_ALL>();
        float addr = req.GetValue(1);
        CompareScalar(bit, x, req.GetValue(0), CMPMODE::EQ, T);
        CompareScalar(bit[1024], x[T], addr, CMPMODE::EQ, T);
        CompareScalar(bit[2048], x[T], addr + ix.GetValue(0), CMPMODE::EQ, T);
        if (extra == 2)
            CompareScalar(bit[3072], x[T], addr + ix.GetValue(1), CMPMODE::EQ, T);
        else
            Duplicate(bit[3072].ReinterpretCast<int16_t>(), (int16_t)0, 512);
        int end = j - 65;
        PipeBarrier<PIPE_V>();
        Cast(tmp, bit, RoundMode::CAST_NONE, 4096);
        PipeBarrier<PIPE_V>();
        CompareScalar(hi, tmp, (half)0, CMPMODE::NE, 4096);
        PipeBarrier<PIPE_V>();
        Cast(tmp, hi, RoundMode::CAST_NONE, 512);
        PipeBarrier<PIPE_V>();
        CompareScalar(hh, tmp, (half)0, CMPMODE::NE, 512);
        PipeBarrier<PIPE_ALL>();
        int a0 = 48, a1 = 16, a2 = 16, a3 = extra == 2 ? 16 : 0, count = 0;
        for (int l = end > 0 ? (end - 1) / 4096 : -1; l >= 0; l--) {
            uint64_t groups = group.GetValue(l) | group.GetValue(2 + l) | group.GetValue(4 + l) |
                              group.GetValue(6 + l);
            int valid = (end - 1) / 64 - l * 64 + 1;
            if (valid < 64)
                groups &= (1ULL << valid) - 1;
            while (groups) {
                int top = 63 - __builtin_clzll(groups), k = l * 64 + top;
                groups ^= 1ULL << top;
                uint64_t s0 = word.GetValue(k), s1 = word.GetValue(128 + k),
                         s2 = word.GetValue(256 + k), s3 = word.GetValue(384 + k);
                int keep = end - k * 64;
                uint64_t m = keep < 64 ? (1ULL << keep) - 1 : ~0ULL;
                uint64_t live;
                while (
                    count < width &&
                    (live = ((a0 ? s0 : 0) | (a1 ? s1 : 0) | (a2 ? s2 : 0) | (a3 ? s3 : 0)) & m)) {
                    int b0 = 63 - __builtin_clzll(live);
                    uint64_t hit = 1ULL << b0;
                    int at = k * 64 + b0;
                    out.SetValue(count, float(at));
                    if (a0 && (s0 & hit)) {
                        --a0;
                        ++count;
                        if (lane.GetValue(at) != 0.f)
                            count += extra;
                    }
                    if (a1 && (s1 & hit)) {
                        --a1;
                        ++count;
                    }
                    if (a2 && (s2 & hit)) {
                        --a2;
                        ++count;
                    }
                    if (a3 && (s3 & hit)) {
                        --a3;
                        ++count;
                    }
                    m ^= hit;
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(Y[j * width], out, width);
        PipeBarrier<PIPE_ALL>();
    }
}
