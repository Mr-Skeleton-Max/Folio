#include "kernel_operator.h"
using namespace AscendC;

// One query per work item. The candidate ordinal is a device value, never a
// dynamic host shape. Invalid rows have zero score and zero gradient.
constexpr int C=240,N=64;
extern "C" __global__ __aicore__ void match53(GM_ADDR table,GM_ADDR indices,GM_ADDR out,uint32_t tasks,uint32_t rows){
    TPipe pipe;
    TBuf<QuePosition::VECCALC> work;
    pipe.InitBuffer(work,(2*N*C+C+8*N)*4);
    auto k=work.Get<float>(),p=k[N*C],q=p[N*C],idx=q[C],s=idx[N],temp=s[4*N];
    GlobalTensor<float> x,ids,y;
    x.SetGlobalBuffer((__gm__ float*)table);
    ids.SetGlobalBuffer((__gm__ float*)indices);
    y.SetGlobalBuffer((__gm__ float*)out);
    for(uint32_t j=GetBlockIdx();j<tasks;j+=GetBlockNum()){
        DataCopy(idx,ids[j*N],N);
        DataCopy(q,x[(rows+j)*C],C);
        Duplicate(k,0.0f,N*C);
        PipeBarrier<PIPE_ALL>();
        for(int i=0;i<N;i++){
            int a=(int)idx.GetValue(i);
            if(a>=0 && a<(int)rows) DataCopy(k[i*C],x[a*C],C);
        }
        PipeBarrier<PIPE_ALL>();
        for(int i=0;i<3;i++) Mul(p[i*64],k[i*64],q[i*64],64,N,{1,1,1,30,30,0});
        Mul(p[192],k[192],q[192],48,N,{1,1,1,30,30,0});
        PipeBarrier<PIPE_V>();
        WholeReduceSum(s,p,64,N,1,1,30);
        WholeReduceSum(temp,p[64],32,N,1,1,30);
        WholeReduceSum(s[N],p[96],24,N,1,1,30);
        WholeReduceSum(s[2*N],p[120],24,N,1,1,30);
        WholeReduceSum(s[3*N],p[144],64,N,1,1,30);
        WholeReduceSum(temp[N],p[208],32,N,1,1,30);
        PipeBarrier<PIPE_V>();
        Add(s,s,temp,N);
        Add(s[3*N],s[3*N],temp[N],N);
        PipeBarrier<PIPE_ALL>();
        DataCopy(y[j*4*N],s,4*N);
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void match53_grad(GM_ADDR table,GM_ADDR recipe,GM_ADDR out,uint32_t tasks,uint32_t rows){
    TPipe pipe;
    TBuf<QuePosition::VECCALC> work;
    pipe.InitBuffer(work,(3*N*C+C+5*N+512)*4);
    auto k=work.Get<float>(),dk=k[N*C],p=dk[N*C],q=p[N*C],idx=q[C],g=idx[N],dq=g[4*N];
    GlobalTensor<float> x,steps,y;
    x.SetGlobalBuffer((__gm__ float*)table);
    steps.SetGlobalBuffer((__gm__ float*)recipe);
    y.SetGlobalBuffer((__gm__ float*)out);
    for(uint32_t j=GetBlockIdx();j<tasks;j+=GetBlockNum()){
        DataCopy(idx,steps[j*5*N],5*N);
        DataCopy(q,x[(rows+j)*C],C);
        Duplicate(dq,0.0f,C);
        PipeBarrier<PIPE_ALL>();
        for(int i=0;i<N;i++){
            int a=(int)idx.GetValue(i);
            if(a>=0 && a<(int)rows) DataCopy(k[i*C],x[a*C],C);
        }
        PipeBarrier<PIPE_ALL>();
        for(int i=0;i<N;i++){
            int a=(int)idx.GetValue(i);
            if(a<0 || a>=(int)rows) continue;
            for(int c=0;c<4;c++){
                int off=c==0?0:(c==1?96:(c==2?120:144));
                int len=c==0||c==3?96:24;
                float v=g.GetValue(c*N+i);
                Muls(p[i*C+off],k[i*C+off],v,len);
                Muls(dk[i*C+off],q[off],v,len);
            }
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

// 16 cold slots, 4 heads with separate content and position channels.
// Reuse dot and pool as reverse operators. Accumulate repeated source
// gradients at their original positions, including cross-tile reads.
template<int MODE>
__aicore__ inline void sparse(GM_ADDR table, GM_ADDR recipe, GM_ADDR output,uint32_t tasks,uint32_t rows) {
    constexpr int D=256,S=16;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> work;
    pipe.InitBuffer(work,11000*4);
    auto k=work.Get<float>(), p=k[S*D], idx=p[S*D], q=idx[16], score=q[D], result=score[S*8];
    GlobalTensor<float> x,meta,y;
    x.SetGlobalBuffer((__gm__ float*)table);
    meta.SetGlobalBuffer((__gm__ float*)recipe);
    y.SetGlobalBuffer((__gm__ float*)output);
    for(uint32_t j=GetBlockIdx();j<tasks;j+=GetBlockNum()){
        if constexpr (MODE==0) {
            DataCopy(idx,meta[j*(D+16)],D+16);
        } else {
            DataCopy(idx,meta[j*144],16);
            DataCopy(score,meta[j*144+16],128);
            if constexpr (MODE==2) DataCopy(q,x[j*D],D);
        }
        if constexpr (MODE!=2) Duplicate(k,0.0f,S*D);
        PipeBarrier<PIPE_ALL>();
        if constexpr (MODE!=2) {
            for(int i=0;i<S;i++){
                int a=(int)idx.GetValue(i);
                if(a>=0 && a<(int)rows) DataCopy(k[i*D],x[a*D],D);
            }
            PipeBarrier<PIPE_ALL>();
        }
        if constexpr (MODE==0) {
            for(int i=0;i<4;i++) Mul(p[i*64],k[i*64],q[i*64],64,S,{1,1,1,32,32,0});
            PipeBarrier<PIPE_V>();
            WholeReduceSum(result,p,32,128,1,1,4);
            PipeBarrier<PIPE_ALL>();
            DataCopy(y[j*128],result,128);
        } else {
            // Broadcast 16 rows x 8 half-head weights once instead of issuing
            // 128 scalar reads and multiplies. Missing rows in k are zero.
            auto bg=result[S*8];
            Brcb(bg,score,S,{1,8});
            PipeBarrier<PIPE_V>();
            if constexpr (MODE==1) {
                Mul(p,k,bg,32,S*8,{1,1,0,4,4,1});
            } else {
                for(int h=0;h<8;h++)
                    Mul(p[h*32],q[h*32],bg[h*8],32,S,{1,1,0,32,0,8});
            }
            PipeBarrier<PIPE_ALL>();
            if constexpr (MODE==1){
                for(int n=S/2;n>0;n/=2){
                    Add(p,p,p[n*D],n*D);
                    PipeBarrier<PIPE_V>();
                }
                PipeBarrier<PIPE_ALL>();
                DataCopy(y[j*D],p,D);
            } else {
                SetAtomicAdd<float>();
                for(int i=0;i<S;i++){
                    int a=(int)idx.GetValue(i);
                    if(a>=0 && a<(int)rows) DataCopy(y[a*D],p[i*D],D);
                }
                PipeBarrier<PIPE_ALL>();
                SetAtomicNone();
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void dot53(GM_ADDR a,GM_ADDR b,GM_ADDR y,uint32_t n,uint32_t r){sparse<0>(a,b,y,n,r);}
extern "C" __global__ __aicore__ void pool53(GM_ADDR a,GM_ADDR b,GM_ADDR y,uint32_t n,uint32_t r){sparse<1>(a,b,y,n,r);}
extern "C" __global__ __aicore__ void add53(GM_ADDR a,GM_ADDR b,GM_ADDR y,uint32_t n,uint32_t r){sparse<2>(a,b,y,n,r);}
