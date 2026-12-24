#include "kernel_operator.h"
using namespace AscendC;
constexpr int C=240,N=64;
// One 32-byte block per candidate. Zero operand stride broadcasts a single
// block along a feature group; the next repeat consumes the next candidate.
extern "C" __global__ __aicore__ void match57_grad(GM_ADDR table,GM_ADDR recipe,GM_ADDR out,uint32_t tasks,uint32_t rows){
    TPipe pipe;
    TBuf<QuePosition::VECCALC> work;
    pipe.InitBuffer(work,(2*N*C+2*C+5*N+32*N)*4);
    auto p=work.Get<float>(),dk=p[N*C],q=dk[N*C],idx=q[C],g=idx[N],dq=g[4*N],bg=dq[C];
    GlobalTensor<float> x,steps,y;
    x.SetGlobalBuffer((__gm__ float*)table);
    steps.SetGlobalBuffer((__gm__ float*)recipe);
    y.SetGlobalBuffer((__gm__ float*)out);
    for(uint32_t j=GetBlockIdx();j<tasks;j+=GetBlockNum()){
        DataCopy(idx,steps[j*5*N],5*N);
        DataCopy(q,x[(rows+j)*C],C);
        Duplicate(dq,0.0f,C);
        PipeBarrier<PIPE_ALL>();
        Brcb(bg,g,4*N/8,{1,8});
        for(int i=0;i<N;i++){
            int a=(int)idx.GetValue(i);
            if(a>=0 && a<(int)rows) DataCopy(p[i*C],x[a*C],C);
        }
        PipeBarrier<PIPE_ALL>();
        for(int i=0;i<6;i++){
            int off=i==0?0:i==1?64:i==2?96:i==3?120:i==4?144:208;
            int len=i==0||i==4?64:i==2||i==3?24:32;
            int plane=i<2?0:i==2?1:i==3?2:3;
            Mul(p[off],p[off],bg[plane*N*8],len,N,{1,1,0,30,30,1});
            Mul(dk[off],q[off],bg[plane*N*8],len,N,{1,1,0,30,0,1});
        }
        PipeBarrier<PIPE_ALL>();
        SetAtomicAdd<float>();
        for(int i=0;i<N;i++){
            int a=(int)idx.GetValue(i);
            if(a<0 || a>=(int)rows) continue;
            DataCopy(y[a*C],dk[i*C],C);
            Add(dq,dq,p[i*C],C);
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_ALL>();
        SetAtomicNone();
        DataCopy(y[(rows+j)*C],dq,C);
        PipeBarrier<PIPE_ALL>();
    }
}

// Scatter both attention adjoints directly from native BSH tensors.
// One core interleaves K,V in local memory, rounds the position channel
// on the original bfloat16 grid and atomically adds float32 rows.
extern "C" __global__ __aicore__ void scatter57(
    GM_ADDR key,GM_ADDR value,GM_ADDR scale,GM_ADDR flat,GM_ADDR dst,uint32_t count,uint32_t total){
    constexpr int R=32,H=4*R,W=512*R;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> work;
    pipe.InitBuffer(work,128*1024);
    auto x=work.Get<float>(),w=x[W],bg=w[H];
    auto idx=bg[8*H].ReinterpretCast<int32_t>();
    auto data=idx[R].ReinterpretCast<bfloat16_t>(),wt=data[W];
    GlobalTensor<bfloat16_t> k,v,r;
    GlobalTensor<int32_t> id;
    GlobalTensor<float> out;
    k.SetGlobalBuffer((__gm__ bfloat16_t*)key);
    v.SetGlobalBuffer((__gm__ bfloat16_t*)value);
    r.SetGlobalBuffer((__gm__ bfloat16_t*)scale);
    id.SetGlobalBuffer((__gm__ int32_t*)flat);
    out.SetGlobalBuffer((__gm__ float*)dst);
    for(uint32_t j=GetBlockIdx()*R;j<count;j+=GetBlockNum()*R){
        DataCopy(idx,id[j],R);
        DataCopy(wt,r[j*4],H);
        DataCopy(data,k[j*256],{H,4,0,4});
        DataCopy(data[64],v[j*256],{H,4,0,4});
        PipeBarrier<PIPE_ALL>();
        Cast(x,data,RoundMode::CAST_NONE,W);
        Cast(w,wt,RoundMode::CAST_NONE,H);
        PipeBarrier<PIPE_V>();
        Brcb(bg,w,H/8,{1,8});
        PipeBarrier<PIPE_V>();
        Mul(x[32],x[32],bg,32,H,{1,1,0,16,16,1});
        PipeBarrier<PIPE_V>();
        Cast(data,x,RoundMode::CAST_RINT,W);
        PipeBarrier<PIPE_V>();
        Cast(x,data,RoundMode::CAST_NONE,W);
        PipeBarrier<PIPE_ALL>();
        SetAtomicAdd<float>();
        for(int i=0;i<R;i++){
            uint32_t row=idx.GetValue(i);
            if(row<total)DataCopy(out[row*512],x[i*512],512);
        }
        PipeBarrier<PIPE_ALL>();
        SetAtomicNone();
    }
}
