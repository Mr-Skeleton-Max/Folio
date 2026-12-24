#include "kernel_operator.h"
using namespace AscendC;
using V=LocalTensor<float>;
__aicore__ inline void quantize(V a,V x,V tmp,int n,float scale){
    Muls(a,x,scale,n);
    PipeBarrier<PIPE_V>();
    Maxs(a,a,-127.f,n);
    PipeBarrier<PIPE_V>();
    Mins(a,a,127.f,n);
    PipeBarrier<PIPE_V>();
    auto t=tmp.ReinterpretCast<int32_t>();
    Cast(t,a,RoundMode::CAST_RINT,n);
    PipeBarrier<PIPE_V>();
    Cast(a,t,RoundMode::CAST_NONE,n);
    PipeBarrier<PIPE_V>();
}
__aicore__ inline void reduce96(V out,V rows,V q,V tmp,int n,int stride){
    Duplicate(tmp[4096],0.f,4096);
    PipeBarrier<PIPE_V>();
    Mul(tmp,rows,q,64,n,{1,1,1,8,(uint8_t)stride,0});
    PipeBarrier<PIPE_V>();
    Mul(tmp[4096],rows[64],q[64],32,n,{1,1,1,8,(uint8_t)stride,0});
    PipeBarrier<PIPE_V>();
    Add(tmp,tmp,tmp[4096],64,n,{1,1,1,8,8,8});
    PipeBarrier<PIPE_V>();
    WholeReduceSum(out,tmp,64,n,1,1,8);
    PipeBarrier<PIPE_V>();
}
__aicore__ inline void reduce24(V out,V rows,V q,V tmp){
    Mul(tmp,rows,q,24,64,{1,1,1,3,32,0});
    PipeBarrier<PIPE_V>();
    WholeReduceSum(out,tmp,24,64,1,1,3);
    PipeBarrier<PIPE_V>();
}
// One query per task, one 16 KiB snapshot. Return four anchors and four confidences.
extern "C" __global__ __aicore__ void rank69(GM_ADDR records,GM_ADDR packed,GM_ADDR result,uint32_t tasks,uint32_t width){
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf,40960*4);
    auto base=buf.Get<float>();
    auto raw=base.ReinterpretCast<int8_t>();
    auto halfs=base[4096].ReinterpretCast<half>();
    auto x=base[12288],t=x[16384],w=t[8192],q=w[304],k=q[480],ask=k[144];
    auto l=ask[96],a=l[64],b=a[64],h=b[64],prior=h[64],mix=prior[8],loc=mix[192],logit=loc[64],scores=logit[64],y=scores[64];
    GlobalTensor<float> src,inputs,out;
    src.SetGlobalBuffer((__gm__ float*)records);
    inputs.SetGlobalBuffer((__gm__ float*)packed);
    out.SetGlobalBuffer((__gm__ float*)result);
    DataCopy(w,inputs,304);
    for(int j=GetBlockIdx();j<tasks;j+=GetBlockNum()){
        DataCopy(base,src[j*4096],4096);
        DataCopy(q,inputs[304+480*j],480);
        PipeBarrier<PIPE_ALL>();
        Cast(halfs,raw,RoundMode::CAST_NONE,16384);
        PipeBarrier<PIPE_V>();
        Cast(x,halfs,RoundMode::CAST_NONE,16384);
        PipeBarrier<PIPE_V>();
        quantize(k,q,t,96,256.f);
        quantize(ask,q[384],t,96,256.f);
        for(int i=0;i<2;i++){
            auto v=q[168+96*i];
            Mul(t,v,v,24);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(t[32],t,24,1,1,1,3);
            PipeBarrier<PIPE_V>();
            Sqrt(t[32],t[32],8);
            PipeBarrier<PIPE_ALL>();
            float d=t.GetValue(32);
            quantize(k[96+i*24],v,t,24,128.f/(d>1.e-12f?d:1.e-12f));
        }
        reduce96(l,x[8],k,t,64,32);
        reduce96(h,x[104],ask,t,64,32);
        reduce24(a,x[200],k[96],t);
        reduce24(b,x[224],k[120],t);
        Muls(l,l,1.f/65536,64);
        Muls(h,h,1.f/65536,64);
        Muls(a,a,1.f/16384,128);
        Muls(ask,ask,1.f/256,96);
        PipeBarrier<PIPE_V>();
        reduce96(prior,w,ask,t,3,12);
        PipeBarrier<PIPE_ALL>();
        for(int i=0;i<3;i++){
            Muls(t,l,w.GetValue(288+i*3),64);
            Muls(t[64],a,w.GetValue(289+i*3),64);
            Muls(t[128],b,w.GetValue(290+i*3),64);
            PipeBarrier<PIPE_V>();
            Add(t,t,t[64],64);
            PipeBarrier<PIPE_V>();
            Add(t,t,t[128],64);
            PipeBarrier<PIPE_V>();
            Adds(mix[64*i],t,prior.GetValue(i)+w.GetValue(297+i),64);
            PipeBarrier<PIPE_V>();
        }
        Max(t,mix,mix[64],64);
        PipeBarrier<PIPE_V>();
        Max(t,t,mix[128],64);
        PipeBarrier<PIPE_V>();
        Sub(mix,mix,t,64,3,{1,1,1,8,8,0});
        PipeBarrier<PIPE_V>();
        Exp(mix,mix,192);
        PipeBarrier<PIPE_V>();
        Add(t,mix,mix[64],64);
        PipeBarrier<PIPE_V>();
        Add(t,t,mix[128],64);
        PipeBarrier<PIPE_V>();
        Div(mix,mix,t,64,3,{1,1,1,8,8,0});
        PipeBarrier<PIPE_V>();
        Mul(mix,mix,l,192);
        PipeBarrier<PIPE_V>();
        Add(loc,mix,mix[64],64);
        PipeBarrier<PIPE_V>();
        Add(loc,loc,mix[128],64);
        Adds(t,h,-w.GetValue(300),64);
        PipeBarrier<PIPE_V>();
        Muls(t,t,18.f,64);
        Muls(scores,loc,4.f,64);
        Muls(logit,loc,48.f,64);
        PipeBarrier<PIPE_V>();
        Exp(t,t,64);
        Add(scores,scores,h,64);
        PipeBarrier<PIPE_V>();
        Adds(t,t,1.f,64);
        PipeBarrier<PIPE_V>();
        Ln(t,t,64);
        PipeBarrier<PIPE_V>();
        Add(logit,logit,t,64);
        PipeBarrier<PIPE_ALL>();
        int pos[64],sel[4]={-1,-1,-1,-1},ids[4]={0,0,0,0};
        float best[4]={-1.e4f,-1.e4f,-1.e4f,-1.e4f},maximum=-1.e4f;
        auto p=base.ReinterpretCast<int32_t>();
        for(int i=0;i<64;i++){
            int r=p.GetValue(64*i);
            pos[i]=r;
            // Local records rotate across exactly one lane, the history page may repeat one.
            if(i>=48&&r)for(int j=0;j<48;j++)if(pos[j]==r){r=0;break;}
            if(!r){logit.SetValue(i,-1.e4f);continue;}
            float v=scores.GetValue(i),z=logit.GetValue(i);
            if(z>maximum)maximum=z;
            int d=3;
            for(int u=0;u<4;u++)if(ids[u]&&(r>>2)==(ids[u]>>2))d=u;
            if(v<best[d]||(v==best[d]&&r<=ids[d]))continue;
            while(d>0&&(v>best[d-1]||(v==best[d-1]&&r>ids[d-1]))){
                sel[d]=sel[d-1];ids[d]=ids[d-1];best[d]=best[d-1];d--;
            }
            sel[d]=i;ids[d]=r;best[d]=v;
        }
        PipeBarrier<PIPE_ALL>();
        Adds(logit,logit,-maximum,64);
        PipeBarrier<PIPE_V>();
        Exp(t,logit,64);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(t[64],t,64,1,1,1,8);
        PipeBarrier<PIPE_V>();
        Ln(t[64],t[64],8);
        PipeBarrier<PIPE_ALL>();
        for(int i=0;i<4;i++){
            int d=sel[i];
            y.SetValue(i,ids[i]-1);
            y.SetValue(i+4,d<0?0.f:logit.GetValue(d)-t.GetValue(64)+24.f*(loc.GetValue(d)-1.f));
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(out[8*j],y,8);
        PipeBarrier<PIPE_ALL>();
    }
}
