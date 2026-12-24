// Assembled with the original block69 query projection and learned mixture
// by coarse.sh. No training-time labels or lexical matching.
#include "rank_helpers.h"
constexpr int CAP=1048576;
constexpr int RING=CAP+512; // do not let a later write evict an earlier query's records
extern "C" __global__ __aicore__ void pack71(GM_ADDR raw,GM_ADDR unused,GM_ADDR out,uint32_t n,uint32_t start){
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf,4096*4);
    auto a=buf.Get<float>(),x=a[256];auto f=x[256].ReinterpretCast<half>();
    auto ints=x[512].ReinterpretCast<int32_t>();
    GlobalTensor<float> src,dst;
    src.SetGlobalBuffer((__gm__ float*)raw);
    dst.SetGlobalBuffer((__gm__ float*)out);
    for(int i=GetBlockIdx();i<n;i+=GetBlockNum()){
        DataCopy(a,src[8192+((start+i)&1023)*64],64);
        PipeBarrier<PIPE_ALL>();
        Cast(f,a.ReinterpretCast<int8_t>(),RoundMode::CAST_NONE,256);
        PipeBarrier<PIPE_V>();
        Cast(x,f,RoundMode::CAST_NONE,256);
        PipeBarrier<PIPE_V>();
        Muls(x,x,1.f/9.f,256);
        PipeBarrier<PIPE_V>();
        Cast(ints,x,RoundMode::CAST_RINT,256);
        PipeBarrier<PIPE_V>();
        Cast(x,ints,RoundMode::CAST_NONE,256);
        PipeBarrier<PIPE_V>();
        Mins(x,x,7.f,256);
        PipeBarrier<PIPE_V>();
        Maxs(x,x,-7.f,256);
        PipeBarrier<PIPE_V>();
        Adds(x,x,8.f,128);
        Muls(x[128],x[128],16.f,128);
        PipeBarrier<PIPE_V>();
        Add(x,x,x[128],128);
        PipeBarrier<PIPE_V>();
        Cast(f,x,RoundMode::CAST_NONE,128);
        PipeBarrier<PIPE_V>();
        Cast(a.ReinterpretCast<int8_t>(),f,RoundMode::CAST_NONE,128);
        PipeBarrier<PIPE_ALL>();
        DataCopy(dst[((start+i)%RING)*32],a,32);
        PipeBarrier<PIPE_ALL>();
    }
}
extern "C" __global__ __aicore__ void filter71(GM_ADDR records,GM_ADDR packed,GM_ADDR result,uint32_t tasks,uint32_t flags){
    int budget=flags&31,start=flags>>5;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf,40960*4);
    auto base=buf.Get<float>();
    auto raw=base.ReinterpretCast<int8_t>();
    auto halfs=base[8192].ReinterpretCast<half>();
    auto x=base[12288],t=x[16384],w=t[8192],q=w[304],k=q[480],ask=k[144];
    auto l=ask[96],a=l[64],b=a[64],h=b[64],prior=h[64],mix=prior[8],loc=mix[192],logit=loc[64],scores=logit[64],y=scores[64];
    GlobalTensor<float> src,inputs,out;
    src.SetGlobalBuffer((__gm__ float*)records);
    inputs.SetGlobalBuffer((__gm__ float*)packed);
    out.SetGlobalBuffer((__gm__ float*)result);
    DataCopy(w,inputs,304);
    for(int j=GetBlockIdx();j<tasks;j+=GetBlockNum()){
        DataCopy(q,inputs[304+480*j],480);
        DataCopy(y,inputs[304+480*tasks+j*64],64);
        PipeBarrier<PIPE_ALL>();
        auto pos=y.ReinterpretCast<int32_t>();
        int count=0;
        for(int i=0;i<64;i++){
            int p=pos.GetValue(i);
            if(p>0&&p>start+j-CAP)count++;
        }
        if(count<=budget){
            DataCopy(out[64*j],y,64);
            PipeBarrier<PIPE_ALL>();
            continue;
        }
        for(int i=0;i<64;i++){
            int p=pos.GetValue(i);
            DataCopy(base[32*i],src[p>0?((p-1)%RING)*32:0],32);
        }
        PipeBarrier<PIPE_ALL>();
        Cast(halfs,raw,RoundMode::CAST_NONE,8192);
        PipeBarrier<PIPE_V>();
        Cast(base,halfs,RoundMode::CAST_NONE,8192);
        PipeBarrier<PIPE_V>();
        Muls(t,base,1.f/16.f,8192);
        PipeBarrier<PIPE_V>();
        Cast(x.ReinterpretCast<int32_t>(),t,RoundMode::CAST_FLOOR,8192);
        PipeBarrier<PIPE_V>();
        Cast(t,x.ReinterpretCast<int32_t>(),RoundMode::CAST_NONE,8192);
        PipeBarrier<PIPE_V>();
        Muls(x,t,16.f,8192);
        PipeBarrier<PIPE_V>();
        Sub(base,base,x,8192);
        PipeBarrier<PIPE_V>();
        Adds(base,base,-8.f,8192);
        PipeBarrier<PIPE_V>();
        Muls(base,base,9.f,8192);
        Muls(t,t,9.f,8192);
        PipeBarrier<PIPE_ALL>();
        DataCopy(x,base,{64,16,0,16});
        DataCopy(x[128],t,{64,16,0,16});
        PipeBarrier<PIPE_ALL>();
        #include "mix.h"
        PipeBarrier<PIPE_ALL>();
        int best[16],pages[16];
        float vals[16];
        for(int d=0;d<budget;d++){best[d]=0;pages[d]=-1;vals[d]=-1.e4f;}
        for(int i=0;i<64;i++){
            int p=pos.GetValue(i);
            if(!p||p<=start+j-CAP)continue;
            float v=scores.GetValue(i);
            int d=budget-1,pg=p>>2;
            if(v<vals[d])continue;
            for(int m=0;m<budget;m++)if(pages[m]==pg){d=m;break;}
            if(v<vals[d]||(v==vals[d]&&p<=best[d]))continue;
            while(d>0&&(v>vals[d-1]||(v==vals[d-1]&&p>best[d-1]))){
                vals[d]=vals[d-1];best[d]=best[d-1];pages[d]=pages[d-1];d--;
            }
            vals[d]=v;best[d]=p;pages[d]=pg;
        }
        for(int i=0;i<64;i++){
            int p=pos.GetValue(i);
            if(!p||p<=start+j-CAP)continue;
            bool keep=false;
            for(int m=0;m<budget;m++)if(pages[m]==(p>>2)){keep=true;break;}
            if(!keep)pos.SetValue(i,0);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(out[j*64],y,64);
        PipeBarrier<PIPE_ALL>();
    }
}
