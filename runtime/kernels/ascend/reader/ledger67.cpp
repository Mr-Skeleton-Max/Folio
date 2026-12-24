#include "kernel_operator.h"
using namespace AscendC;
using BF = bfloat16_t;
using FP = LocalTensor<float>;

template<int N>
__aicore__ inline void tree(FP x){
    for (int j=N/2;j>0;j>>=1){
        Add(x,x,x[j*64],64*j);
        PipeBarrier<PIPE_V>();
    }
}

// One query/head per work item. Source strides are in 32-byte blocks.
// Hot rows overlap across adjacent queries; never expand them into a 65x bank.
extern "C" __global__ __aicore__ void prefill67(
    GM_ADDR query,GM_ADDR hot,GM_ADDR cold,GM_ADDR ids,GM_ADDR confidence,
    GM_ADDR params,GM_ADDR output,GM_ADDR remote,uint32_t n,uint32_t start){
    constexpr int N=81,D=N*64;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf,(4*D+3072)*4);
    auto k=buf.Get<float>(),v=k[D],prod=v[D],q=prod[D],score=q[64],tmp=score[128];
    auto par=tmp[128]; auto anchor=par[16].ReinterpretCast<int64_t>();
    auto conf=par[24],decay=conf[8],s0=decay[128],s1=s0[128],bias=s1[128],broadcast=bias[128];
    auto kb=broadcast[704].ReinterpretCast<BF>(),vb=kb[D],qb=vb[D];
    GlobalTensor<BF> Q,H,C,Y;
    GlobalTensor<int64_t> I;
    GlobalTensor<float> F,P,R;
    Q.SetGlobalBuffer((__gm__ BF*)query);
    H.SetGlobalBuffer((__gm__ BF*)hot);
    C.SetGlobalBuffer((__gm__ BF*)cold);
    I.SetGlobalBuffer((__gm__ int64_t*)ids);
    F.SetGlobalBuffer((__gm__ float*)confidence);
    P.SetGlobalBuffer((__gm__ float*)params);
    Y.SetGlobalBuffer((__gm__ BF*)output);
    R.SetGlobalBuffer((__gm__ float*)remote);
    DataCopy(par,P,16);
    PipeBarrier<PIPE_ALL>();
    int h=GetBlockIdx()%4;
    float gamma=par.GetValue(12+h);
    // 40 blocks, always in groups of four heads. Local distances are invariant.
    for(int i=0;i<65;i++)decay.SetValue(i,(64-i)*gamma);
    for(int i=81;i<128;i++)decay.SetValue(i,0.f);
    PipeBarrier<PIPE_ALL>();
    for(uint32_t task=GetBlockIdx();task<n*4;task+=GetBlockNum()){
        uint32_t row=task/4;
        int64_t at=(int64_t)start+row;
        int hotBase=row*512+h*64, coldBase=row*8192+h*64;
        DataCopy(qb,Q[task*64],64);
        DataCopy(anchor,I[row*4],4);
        DataCopy(conf,F[(row&~1u)*4],8);
        DataCopy(kb,H[hotBase],{65,4,28,0});
        DataCopy(vb,H[hotBase+256],{65,4,28,0});
        DataCopy(kb[65*64],C[coldBase],{16,4,28,0});
        DataCopy(vb[65*64],C[coldBase+256],{16,4,28,0});
        Duplicate(bias,0.f,128);
        Duplicate(s0,0.f,128);
        Duplicate(s1,0.f,128);
        PipeBarrier<PIPE_ALL>();
        Cast(q,qb,RoundMode::CAST_NONE,64);
        Cast(k,kb,RoundMode::CAST_NONE,D);
        Cast(v,vb,RoundMode::CAST_NONE,D);
        int missing=0;
        for(int page=0;page<4;page++){
            int64_t id=anchor.GetValue(page);
            int64_t first=((id+1)/4)*4;
            float prior=par.GetValue(h)+par.GetValue(4+h)*conf.GetValue((row%2)*4+page);
            for(int j=0;j<4;j++){
                int i=65+4*page+j;
                int64_t pos=first+j;
                if(id<0 || pos>=at-64){
                    missing|=1<<(i-65);
                    decay.SetValue(i,0.f);
                }else{
                    decay.SetValue(i,(float)(at-pos)*gamma);
                    bias.SetValue(i,prior+(((id+1)%4)==j?par.GetValue(8+h):0.f));
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        Exp(tmp,decay,128);
        Mul(prod,k,q,64,N,{1,1,1,8,8,0});
        PipeBarrier<PIPE_V>();
        WholeReduceSum(s0,prod,32,N,1,1,8);
        WholeReduceSum(s1,prod[32],32,N,1,1,8);
        PipeBarrier<PIPE_V>();
        Mul(score,s1,tmp,128);
        PipeBarrier<PIPE_V>();
        Add(score,score,s0,128);
        PipeBarrier<PIPE_V>();
        Muls(score,score,.125f,128);
        PipeBarrier<PIPE_V>();
        Add(score,score,bias,128);
        PipeBarrier<PIPE_ALL>();
        for(int j=0;j<64 && j<64-at;j++)score.SetValue(j,-1.e4f);
        for(int j=0;j<16;j++)if(missing&(1<<j))score.SetValue(65+j,-1.e4f);
        for(int i=N;i<128;i++)score.SetValue(i,-1.e20f);
        PipeBarrier<PIPE_ALL>();
        Max(tmp,score,score[64],64);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(tmp[64],tmp,64,1,1,1,8);
        PipeBarrier<PIPE_ALL>();
        Adds(score,score,-tmp.GetValue(64),128);
        PipeBarrier<PIPE_V>();
        Exp(score,score,128);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(tmp,score,64,2,1,1,8);
        PipeBarrier<PIPE_ALL>();
        Muls(score,score,1.f/(tmp.GetValue(0)+tmp.GetValue(1)),128);
        PipeBarrier<PIPE_V>();
        Brcb(broadcast,score,11,{1,8});
        PipeBarrier<PIPE_V>();
        Mul(prod,v,broadcast,64,N,{1,1,0,8,8,1});
        PipeBarrier<PIPE_V>();
        tree<64>(prod);
        tree<16>(prod[65*64]);
        Add(prod,prod,prod[4096],64);
        PipeBarrier<PIPE_V>();
        Add(prod,prod,prod[65*64],64);
        PipeBarrier<PIPE_V>();
        Cast(qb,prod,RoundMode::CAST_RINT,64);
        PipeBarrier<PIPE_ALL>();
        DataCopy(Y[task*64],qb,64);
        if(h==0)DataCopy(R[row*64],prod[65*64],64);
        PipeBarrier<PIPE_ALL>();
    }
}
