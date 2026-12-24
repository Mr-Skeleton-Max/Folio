#include "kernel_operator.h"
using namespace AscendC;
using FP=LocalTensor<float>;
using BF=LocalTensor<bfloat16_t>;

// Preserve the rounding points used by the split-horizon positional transform.
__aicore__ inline void rotate(BF x,BF cs,FP tmp,BF tmp16){
    auto u=tmp,v=u[16],c=v[16],s=c[16],ac=s[16],bs=ac[16],as=bs[16],bc=as[16];
    Cast(u,x[32],RoundMode::CAST_NONE,32);
    Cast(c,cs,RoundMode::CAST_NONE,32);
    PipeBarrier<PIPE_V>();
    Mul(ac,u,c,16);Mul(bs,v,s,16);Mul(as,u,s,16);Mul(bc,v,c,16);
    PipeBarrier<PIPE_V>();
    Cast(tmp16,ac,RoundMode::CAST_RINT,64);
    PipeBarrier<PIPE_V>();
    Cast(ac,tmp16,RoundMode::CAST_NONE,64);
    PipeBarrier<PIPE_V>();
    Sub(u,ac,bs,16);Add(v,as,bc,16);
    PipeBarrier<PIPE_V>();
    Cast(x[32],u,RoundMode::CAST_RINT,32);
    PipeBarrier<PIPE_V>();
}

// Head-local stable softmax and projection. Scores outside [0,N) are -infinity.
// Values are scaled in FP32. The last 16 rows can also feed the learned copy head.
template<int N>
__aicore__ inline void aggregate(FP scores,FP values,FP prod,FP tmp){
    float maxv=scores.GetValue(0);
    for(int i=1;i<N;++i){
        float s=scores.GetValue(i);
        maxv=s>maxv?s:maxv;
    }
    Adds(scores,scores,-maxv,128);
    PipeBarrier<PIPE_V>();
    Exp(scores,scores,128);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(tmp,scores,64,2,1,1,8);
    PipeBarrier<PIPE_ALL>();
    float inv=1.f/(tmp.GetValue(0)+tmp.GetValue(1));
    for(int i=0;i<N;i++)Muls(prod[i*64],values[i*64],scores.GetValue(i)*inv,64);
    PipeBarrier<PIPE_V>();
}
template<int N>
__aicore__ inline void tree(FP data){
    for(int j=N/2;j>0;j>>=1){
        Add(data,data,data[j*64],64*j);
        PipeBarrier<PIPE_V>();
    }
}

// One vector core per head. State layout [4,2,64,64], unscaled rotated K
// and original V. Keep the 64 newest rows for the next step.
extern "C" __global__ __aicore__ void local46(GM_ADDR x,GM_ADDR state,GM_ADDR output,uint32_t heads,uint32_t unused){
    constexpr int N=65,D=N*64;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf,(4*D+1536)*4);
    auto k=buf.Get<float>(),v=k[D],prod=v[D],q=prod[D],score=q[64],tmp=score[128],scale=tmp[128];
    auto kb=scale[80].ReinterpretCast<bfloat16_t>(),vb=kb[D],qb=vb[D],cs=qb[64],sb=cs[32],tb=sb[80];
    GlobalTensor<bfloat16_t> a,b,y;
    a.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    b.SetGlobalBuffer((__gm__ bfloat16_t*)state);
    y.SetGlobalBuffer((__gm__ bfloat16_t*)output);
    int h=GetBlockIdx(),base=h*8192;
    DataCopy(kb,b[base],4096);DataCopy(vb,b[base+4096],4096);
    DataCopy(qb,a[64*h],64);DataCopy(kb[4096],a[256+64*h],64);
    DataCopy(vb[4096],a[512+64*h],64);
    DataCopy(cs,a[768+16*h],{2,1,3,0});
    DataCopy(sb,a[896+80*h],80);
    PipeBarrier<PIPE_ALL>();
    rotate(qb,cs,tmp,tb);
    rotate(kb[4096],cs,tmp,tb);
    PipeBarrier<PIPE_ALL>();
    DataCopy(b[base],kb[64],4096);DataCopy(b[base+4096],vb[64],4096);
    Cast(q,qb,RoundMode::CAST_NONE,64);
    Cast(k,kb,RoundMode::CAST_NONE,D);
    Cast(v,vb,RoundMode::CAST_NONE,D);
    Cast(scale,sb,RoundMode::CAST_NONE,80);
    Duplicate(score,-1.e20f,128);
    PipeBarrier<PIPE_ALL>();
    Muls(q[32],q[32],scale.GetValue(0),32);
    for(int i=0;i<N;i++)Muls(k[64*i+32],k[64*i+32],scale.GetValue(i+1),32);
    PipeBarrier<PIPE_V>();
    Cast(qb,q,RoundMode::CAST_RINT,64);
    Cast(kb,k,RoundMode::CAST_RINT,D);
    PipeBarrier<PIPE_V>();
    Cast(q,qb,RoundMode::CAST_NONE,64);
    Cast(k,kb,RoundMode::CAST_NONE,D);
    PipeBarrier<PIPE_V>();
    Mul(prod,k,q,64,N,{1,1,1,8,8,0});
    PipeBarrier<PIPE_V>();
    WholeReduceSum(score,prod,64,N,1,1,8);
    PipeBarrier<PIPE_V>();
    Muls(score,score,.125f,128);
    PipeBarrier<PIPE_ALL>();
    aggregate<N>(score,v,prod,tmp);
    tree<64>(prod);
    Add(prod,prod,prod[4096],64);
    PipeBarrier<PIPE_V>();
    Cast(tb,prod,RoundMode::CAST_RINT,64);
    PipeBarrier<PIPE_ALL>();
    DataCopy(y[64*h],tb,64);
}

// Joint reader, 65 hot + 16 gathered rows. x contains Q in BF16, four
// int64 anchors, confidence, cold bias, confidence scale, focus bias and decay.
// Output is four FP32 heads plus the remote component of head zero.
extern "C" __global__ __aicore__ void joint46(GM_ADDR x,GM_ADDR bank,GM_ADDR output,uint32_t heads,uint32_t at){
    constexpr int N=81,D=N*64;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf,(4*D+2048)*4);
    auto k=buf.Get<float>(),v=k[D],prod=v[D],q=prod[D],score=q[64],tmp=score[128];
    auto meta=tmp[128],decay=meta[32],s0=decay[128],s1=s0[128],bias=s1[128];
    auto kb=bias[128].ReinterpretCast<bfloat16_t>(),vb=kb[D],qb=vb[D];
    GlobalTensor<bfloat16_t> a,b;
    GlobalTensor<float> y;
    a.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    b.SetGlobalBuffer((__gm__ bfloat16_t*)bank);
    y.SetGlobalBuffer((__gm__ float*)output);
    int h=GetBlockIdx();
    DataCopy(qb,a[64*h],64);
    DataCopy(meta.ReinterpretCast<bfloat16_t>(),a[256],64);
    DataCopy(kb,b[64*h],{N,4,28,0});
    DataCopy(vb,b[256+64*h],{N,4,28,0});
    Duplicate(decay,0.f,128);
    Duplicate(bias,0.f,128);
    Duplicate(s0,0.f,128);
    Duplicate(s1,0.f,128);
    PipeBarrier<PIPE_ALL>();
    Cast(q,qb,RoundMode::CAST_NONE,64);
    Cast(k,kb,RoundMode::CAST_NONE,D);
    Cast(v,vb,RoundMode::CAST_NONE,D);
    auto ids=meta.ReinterpretCast<int64_t>();
    float gamma=meta.GetValue(24+h);
    for(int i=0;i<65;i++)decay.SetValue(i,(64-i)*gamma);
    int missing=0;
    for(int page=0;page<4;page++){
        int64_t anchor=ids.GetValue(page);
        int64_t first=((anchor+1)/4)*4;
        float prior=meta.GetValue(12+h)+meta.GetValue(16+h)*meta.GetValue(8+page);
        for(int j=0;j<4;j++){
            int i=65+4*page+j;
            int64_t pos=first+j;
            if(anchor<0 || pos>=((int64_t)at-64)){
                missing|=1<<(i-65);
            }else{
                decay.SetValue(i,(float)(at-pos)*gamma);
                bias.SetValue(i,prior+(((anchor+1)%4)==j?meta.GetValue(20+h):0.f));
            }
        }
    }
    PipeBarrier<PIPE_ALL>();
    Exp(decay,decay,128);
    Mul(prod,k,q,64,N,{1,1,1,8,8,0});
    PipeBarrier<PIPE_V>();
    WholeReduceSum(s0,prod,32,N,1,1,8);
    WholeReduceSum(s1,prod[32],32,N,1,1,8);
    PipeBarrier<PIPE_V>();
    Mul(score,s1,decay,128);
    PipeBarrier<PIPE_V>();
    Add(score,score,s0,128);
    PipeBarrier<PIPE_V>();
    Muls(score,score,.125f,128);
    PipeBarrier<PIPE_V>();
    Add(score,score,bias,128);
    PipeBarrier<PIPE_ALL>();
    for(int j=0;j<16;j++)if(missing&(1<<j))score.SetValue(65+j,-1.e4f);
    for(int i=N;i<128;i++)score.SetValue(i,-1.e20f);
    PipeBarrier<PIPE_ALL>();
    aggregate<N>(score,v,prod,tmp);
    tree<64>(prod);
    tree<16>(prod[65*64]);
    Add(prod,prod,prod[4096],64);
    PipeBarrier<PIPE_V>();
    Add(prod,prod,prod[65*64],64);
    PipeBarrier<PIPE_ALL>();
    DataCopy(y[64*h],prod,64);
    if(h==0)DataCopy(y[256],prod[65*64],64);
}
