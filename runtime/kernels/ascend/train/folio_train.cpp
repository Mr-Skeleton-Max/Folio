#include "kernel_operator.h"
using namespace AscendC;

// Each vector core owns a complete row. Reuse the BF16 staging area for
// reduction scratch after promoting the logits. Return the adjoint in place.
extern "C" __global__ __aicore__ void folio_ce(
    GM_ADDR scores, GM_ADDR labels, GM_ADDR losses, uint32_t rows, uint32_t total) {
    constexpr int N = 32000;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> work;
    pipe.InitBuffer(work, (N + N/2 + 128)*4);
    auto x = work.Get<float>(), tmp = x[N], r = tmp[N/2], id = r[64];
    auto stage = tmp.ReinterpretCast<bfloat16_t>();
    GlobalTensor<bfloat16_t> a;
    GlobalTensor<float> b,c;
    a.SetGlobalBuffer((__gm__ bfloat16_t*)scores);
    b.SetGlobalBuffer((__gm__ float*)labels);
    c.SetGlobalBuffer((__gm__ float*)losses);
    for (uint32_t j=GetBlockIdx(); j<rows; j+=GetBlockNum()) {
        DataCopy(stage,a[j*N],N);
        DataCopy(id,b[j*8],8);
        PipeBarrier<PIPE_ALL>();
        int label = (int)id.GetValue(0);
        if (label<0 || label>=N) label=0;
        Cast(x,stage,RoundMode::CAST_NONE,N);
        PipeBarrier<PIPE_V>();
        ReduceMax(r,x,tmp,64,250,8,false);
        PipeBarrier<PIPE_V>();
        ReduceMax(r[8],x[16000],tmp,64,250,8,false);
        PipeBarrier<PIPE_ALL>();
        float high=r.GetValue(0), other=r.GetValue(8);
        high=high>other?high:other;
        float correct=x.GetValue(label);
        Adds(x,x,-high,N);
        PipeBarrier<PIPE_V>();
        Exp(x,x,N);
        PipeBarrier<PIPE_V>();
        ReduceSum(r,x,tmp,64,250,8);
        PipeBarrier<PIPE_V>();
        ReduceSum(r[8],x[16000],tmp,64,250,8);
        PipeBarrier<PIPE_ALL>();
        float sum=r.GetValue(0)+r.GetValue(8);
        Duplicate(r,sum,8);
        PipeBarrier<PIPE_V>();
        Ln(r,r,8);
        PipeBarrier<PIPE_V>();
        Adds(r,r,high-correct,8);
        Muls(x,x,1.f/(sum*total),N);
        PipeBarrier<PIPE_ALL>();
        x.SetValue(label,x.GetValue(label)-1.f/total);
        PipeBarrier<PIPE_ALL>();
        Cast(stage,x,RoundMode::CAST_RINT,N);
        PipeBarrier<PIPE_ALL>();
        DataCopy(a[j*N],stage,N);
        DataCopy(c[j*8],r,8);
        PipeBarrier<PIPE_ALL>();
    }
}
