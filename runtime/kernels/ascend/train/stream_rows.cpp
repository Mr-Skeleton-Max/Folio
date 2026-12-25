#include "kernel_operator.h"
using namespace AscendC;
namespace replay_rows {
using BF = bfloat16_t;
template <class T> __aicore__ inline GlobalTensor<T> gm(GM_ADDR p) {
    GlobalTensor<T> g;
    g.SetGlobalBuffer((__gm__ T *)p);
    return g;
}

// Input row IDs are unique within a request. The live frontier, page
// packing and candidate compaction each emit a single row per producer.
// Consecutive requests on the same stream accumulate in reverse time order.
template <class T, int D>
__aicore__ inline void merge(GM_ADDR ptr, GM_ADDR indices, GM_ADDR gradients, uint32_t n,
                             uint32_t limit) {
    constexpr int B = 16, W = B * D;
    auto bank = gm<T>(ptr), grad = gm<T>(gradients);
    auto ids = gm<int32_t>(indices);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 128 * 1024);
    auto x = buf.Get<float>(), y = x[W];
    auto id = y[W].ReinterpretCast<int32_t>();
    auto src = id[B].ReinterpretCast<T>(), g = src[W];
    for (uint32_t j = GetBlockIdx() * B; j < n; j += GetBlockNum() * B) {
        int m = (n - j) < B ? n - j : B;
        // Index arrays are padded to B, data arrays end at n.
        DataCopy(id, ids[j], B);
        DataCopy(g, grad[j * D], m * D);
        PipeBarrier<PIPE_ALL>();
        for (int i = 0; i < m; i++) {
            uint32_t row = id.GetValue(i);
            if (row < limit)
                DataCopy(src[i * D], bank[row * D], D);
        }
        PipeBarrier<PIPE_ALL>();
        if constexpr (sizeof(T) == 2) {
            Cast(x, src, RoundMode::CAST_NONE, 2 * W);
            PipeBarrier<PIPE_V>();
            Add(x, x, y, W);
            PipeBarrier<PIPE_V>();
            Cast(src, x, RoundMode::CAST_RINT, W);
        } else {
            Add(src, src, g, W);
        }
        PipeBarrier<PIPE_ALL>();
        for (int i = 0; i < m; i++) {
            uint32_t row = id.GetValue(i);
            if (row < limit)
                DataCopy(bank[row * D], src[i * D], D);
        }
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace replay_rows
using namespace replay_rows;
extern "C" __global__ __aicore__ void merge_rows(GM_ADDR ptr, GM_ADDR ids, GM_ADDR g, GM_ADDR a,
                                                 GM_ADDR b, GM_ADDR c, GM_ADDR d, GM_ADDR e,
                                                 uint32_t n, uint32_t flags) {
    uint32_t rows = flags >> 10;
    switch (flags & 1023) {
    case 512:
        merge<BF, 512>(ptr, ids, g, n, rows);
        break;
    case 480:
        merge<float, 480>(ptr, ids, g, n, rows);
        break;
    case 240:
        merge<float, 240>(ptr, ids, g, n, rows);
        break;
    }
}

// Gather interleaved Ledger K and V once. Scale just the positional
// 32 channels per head and emit the two contiguous BSH tensors.
extern "C" __global__ __aicore__ void gather_ledger(GM_ADDR kv, GM_ADDR scale, GM_ADDR flat,
                                                    GM_ADDR key, GM_ADDR val, GM_ADDR a, GM_ADDR b,
                                                    GM_ADDR c, uint32_t n, uint32_t limit) {
    constexpr int B = 32, H = B * 4, W = B * 512;
    auto src = gm<BF>(kv), r = gm<BF>(scale), k = gm<BF>(key), v = gm<BF>(val);
    auto ids = gm<int32_t>(flat);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 128 * 1024);
    auto x = buf.Get<float>(), w = x[W], br = w[H];
    auto idx = br[8 * H].ReinterpretCast<int32_t>();
    auto data = idx[B].ReinterpretCast<BF>(), wt = data[W];
    for (uint32_t j = GetBlockIdx() * B; j < n; j += GetBlockNum() * B) {
        DataCopy(idx, ids[j], B);
        DataCopy(wt, r[j * 4], H);
        PipeBarrier<PIPE_ALL>();
        for (int i = 0; i < B; i++) {
            uint32_t row = idx.GetValue(i);
            if (row < limit)
                DataCopy(data[i * 512], src[row * 512], 512);
        }
        PipeBarrier<PIPE_ALL>();
        Cast(x, data, RoundMode::CAST_NONE, W);
        Cast(w, wt, RoundMode::CAST_NONE, H);
        PipeBarrier<PIPE_V>();
        Brcb(br, w, H / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        Mul(x[32], x[32], br, 32, H, {1, 1, 0, 16, 16, 1});
        PipeBarrier<PIPE_V>();
        Cast(data, x, RoundMode::CAST_RINT, W);
        PipeBarrier<PIPE_ALL>();
        DataCopy(k[j * 256], data, {H, 4, 4, 0});
        DataCopy(v[j * 256], data[64], {H, 4, 4, 0});
        PipeBarrier<PIPE_ALL>();
    }
}
