#include "kernel_operator.h"
using namespace AscendC;
// A task owns a whole occurrence list, one rate and a slice of 96 channels.
// The stride doubles exactly as in Times.forward. Neither input to a stage
// is overwritten until all products for that stage have been formed.
extern "C" __global__ __aicore__ void scan69(GM_ADDR packed,GM_ADDR init,GM_ADDR out,uint32_t tasks,uint32_t stride){
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    constexpr int size=12288;
    pipe.InitBuffer(buf, (3*size+8)*4);
    auto a=buf.Get<float>(),end=a[size],tmp=end[size],meta=tmp[size];
    GlobalTensor<float> x,y,c;
    x.SetGlobalBuffer((__gm__ float*)packed);
    c.SetGlobalBuffer((__gm__ float*)init);
    y.SetGlobalBuffer((__gm__ float*)out);
    for(uint32_t j=GetBlockIdx();j<tasks;j+=GetBlockNum()){
        DataCopy(meta,x[8*j],8);
        PipeBarrier<PIPE_ALL>();
        auto m=meta.ReinterpretCast<int32_t>();
        int pos=m.GetValue(0),count=m.GetValue(1),width=m.GetValue(2),total=m.GetValue(3);
        DataCopyParams read{(uint16_t)count,(uint16_t)(width/8),(uint16_t)((stride-width)/8),0};
        DataCopyParams write{(uint16_t)count,(uint16_t)(width/8),0,(uint16_t)((stride-width)/8)};
        DataCopy(a,x[8*tasks+pos],read);
        DataCopy(end,x[8*tasks+pos+total],read);
        PipeBarrier<PIPE_ALL>();
        int n=width*count;
        for(int step=width;step<n;step*=2){
            Mul(tmp,a[step],end,n-step);
            PipeBarrier<PIPE_V>();
            Add(end[step],end[step],tmp,n-step);
            PipeBarrier<PIPE_V>();
            Mul(tmp,a[step],a,n-step);
            PipeBarrier<PIPE_V>();
            Adds(a[step],tmp,0.f,n-step);
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(tmp,c[pos],read);
        PipeBarrier<PIPE_ALL>();
        Mul(tmp,a,tmp,n);
        PipeBarrier<PIPE_V>();
        Add(end,end,tmp,n);
        PipeBarrier<PIPE_ALL>();
        DataCopy(y[pos],end,write);
        PipeBarrier<PIPE_ALL>();
    }
}
