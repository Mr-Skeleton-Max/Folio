#include "kernel_operator.h"
using namespace AscendC;

// Two bitmaps suffice: the three striped pages together are the 48 latest
// matches. Merge in descending time order, retaining a hole at each duplicate
// to preserve the ordering and reduction layout of the reference.
extern "C" __global__ __aicore__ void route44(GM_ADDR x, GM_ADDR queries, GM_ADDR y, uint32_t tasks, uint32_t shape) {
    const uint32_t t=shape&16383, nq=shape>>14;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> work;
    pipe.InitBuffer(work,(16384+512+8+128)*4);
    auto row=work.Get<float>();
    auto mask=row[16384].ReinterpretCast<uint8_t>();
    auto words=mask.ReinterpretCast<uint64_t>();
    auto req=row[16384+512], ids=req[8], out=ids[64];
    GlobalTensor<float> gx,gq,gy;
    gx.SetGlobalBuffer((__gm__ float*)x);
    gq.SetGlobalBuffer((__gm__ float*)queries);
    gy.SetGlobalBuffer((__gm__ float*)y);
    uint32_t last=0xffffffff;
    for(uint32_t j=GetBlockIdx();j<tasks;j+=GetBlockNum()) {
        uint32_t b=j/nq;
        if(last!=b) DataCopy(row,gx[b*2*t],2*t);
        last=b;
        DataCopy(req,gq[j*8],8);
        PipeBarrier<PIPE_ALL>();
        CompareScalar(mask,row,req.GetValue(0),CMPMODE::EQ,t);
        CompareScalar(mask[1024],row[t],req.GetValue(1),CMPMODE::EQ,t);
        Duplicate(out,-1.0f,64);
        int end=(int)req.GetValue(2)-65;
        PipeBarrier<PIPE_ALL>();
        int mid=0,stop=48;
        for(int a=0;a<2;++a){
            int count=a?48:0,limit=a?64:48;
            for(int k=end>0?(end-1)/64:-1;k>=0 && count<limit;--k){
                uint64_t v=words.GetValue(128*a+k);
                int valid=end-(k<<6);
                if(valid<64) v&=((uint64_t)1<<valid)-1;
                while(v && count<limit) {
                    int bit=63-__builtin_clzll(v);
                    ids.SetValue(count++,(float)(k*64+bit));
                    v^=(uint64_t)1<<bit;
                }
            }
            if(a)stop=count;else mid=count;
        }
        int p=0,r=48,n=0;
        float prev=-1.f;
        while(p<mid || r<stop){
            float v1=p<mid?ids.GetValue(p):-1.f;
            float v2=r<stop?ids.GetValue(r):-1.f;
            float v;
            if(v1>=v2){v=v1;++p;}else{v=v2;++r;}
            if(v!=prev)out.SetValue(n,v);
            ++n;prev=v;
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(gy[j*64],out,64);
        PipeBarrier<PIPE_ALL>();
    }
}

// Exact top four distinct pages, most recent anchor first on equal scores.
extern "C" __global__ __aicore__ void pick44(GM_ADDR positions, GM_ADDR scores, GM_ADDR slots, uint32_t tasks,uint32_t width) {
    TPipe pipe;
    TBuf<QuePosition::VECCALC> work;
    pipe.InitBuffer(work,(2*160+8)*4);
    auto ids=work.Get<float>(),values=ids[160],out=values[160];
    GlobalTensor<float> gi,gs,go;
    gi.SetGlobalBuffer((__gm__ float*)positions);
    gs.SetGlobalBuffer((__gm__ float*)scores);
    go.SetGlobalBuffer((__gm__ float*)slots);
    for(uint32_t j=GetBlockIdx();j<tasks;j+=GetBlockNum()){
        DataCopy(ids,gi[j*width],width);
        DataCopy(values,gs[j*width],width);
        Duplicate(out,-1.0f,8);
        PipeBarrier<PIPE_ALL>();
        int picks[4]={-1,-1,-1,-1};
        float best[4]={-1.e4f,-1.e4f,-1.e4f,-1.e4f};
        int page[4]={-1,-1,-1,-1};
        for(int i=0;i<(int)width;i++){
            int at=(int)ids.GetValue(i);
            if(at<0)continue;
            float val=values.GetValue(i);
            if(val<=best[3])continue;
            int pg=(at+1)>>2, old=3;
            for(int z=0;z<4;z++){if(page[z]==pg)old=z;}
            if(val<=best[old])continue;
            while(old>0 && val>best[old-1]){
                best[old]=best[old-1];page[old]=page[old-1];picks[old]=picks[old-1];--old;
            }
            best[old]=val;page[old]=pg;picks[old]=i;
        }
        for(int z=0;z<4;z++)out.SetValue(z,(float)picks[z]);
        PipeBarrier<PIPE_ALL>();
        DataCopy(go[j*8],out,8);
        PipeBarrier<PIPE_ALL>();
    }
}

// Split-horizon rotation. Transfer content unchanged. Preserve both intermediate
// bfloat16 product roundings; the adjoint is the same transform with -sin.
extern "C" __global__ __aicore__ void rotate44(GM_ADDR x, GM_ADDR cs, GM_ADDR y, uint32_t tasks,uint32_t shape) {
    const uint32_t width=shape&255, t=(shape>>8)&65535, dim=width*64;
    const bool inverse=shape>>31;
    constexpr int D=1024;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> tmp;
    pipe.InitBuffer(tmp,14*D*4);
    auto u=tmp.Get<float>(),v=u[D],c=v[D],s=c[D],ac=s[D],bs=ac[D],as=bs[D],bc=as[D];
    auto in=bc[D].ReinterpretCast<bfloat16_t>(), main=in[4*D], out=main[2*D];
    GlobalTensor<bfloat16_t> gx,gc,gy;
    gx.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    gc.SetGlobalBuffer((__gm__ bfloat16_t*)cs);
    gy.SetGlobalBuffer((__gm__ bfloat16_t*)y);
    const uint16_t rows=(uint16_t)(4*width);
    for(uint32_t j=GetBlockIdx();j<tasks;j+=GetBlockNum()){
        const uint32_t a=j*width*256,off=(j*width%t)*64;
        DataCopy(main,gx[a],{rows,2,2,0});
        DataCopy(in,gx[a+32],{rows,1,3,0});
        DataCopy(in[D],gx[a+48],{rows,1,3,0});
        DataCopy(in[2*D],gc[off],dim);
        DataCopy(in[3*D],gc[t*64+off],dim);
        PipeBarrier<PIPE_ALL>();
        Cast(u,in,RoundMode::CAST_NONE,dim);
        Cast(v,in[D],RoundMode::CAST_NONE,dim);
        Cast(c,in[2*D],RoundMode::CAST_NONE,dim);
        Cast(s,in[3*D],RoundMode::CAST_NONE,dim);
        PipeBarrier<PIPE_V>();
        Mul(ac,u,c,dim);Mul(bs,v,s,dim);Mul(as,u,s,dim);Mul(bc,v,c,dim);
        PipeBarrier<PIPE_V>();
        Cast(in,ac,RoundMode::CAST_RINT,dim);
        Cast(in[D],bs,RoundMode::CAST_RINT,dim);
        Cast(in[2*D],as,RoundMode::CAST_RINT,dim);
        Cast(in[3*D],bc,RoundMode::CAST_RINT,dim);
        PipeBarrier<PIPE_V>();
        Cast(ac,in,RoundMode::CAST_NONE,dim);Cast(bs,in[D],RoundMode::CAST_NONE,dim);
        Cast(as,in[2*D],RoundMode::CAST_NONE,dim);Cast(bc,in[3*D],RoundMode::CAST_NONE,dim);
        PipeBarrier<PIPE_V>();
        if(inverse){
            Add(u,ac,bs,dim);Sub(v,bc,as,dim);
        }else{
            Sub(u,ac,bs,dim);Add(v,as,bc,dim);
        }
        PipeBarrier<PIPE_V>();
        Cast(out,u,RoundMode::CAST_RINT,dim);
        Cast(out[D],v,RoundMode::CAST_RINT,dim);
        PipeBarrier<PIPE_ALL>();
        DataCopy(gy[a],main,{rows,2,0,2});
        DataCopy(gy[a+32],out,{rows,1,0,3});
        DataCopy(gy[a+48],out[D],{rows,1,0,3});
        PipeBarrier<PIPE_ALL>();
    }
}

// One token, 64 preceding positions plus self. The split-horizon factors
// are already applied to Q and K. Each core handles one attention head.
extern "C" __global__ __aicore__ void window44(GM_ADDR qk,GM_ADDR value,GM_ADDR result,uint32_t heads,uint32_t width){
    constexpr int N=65,D=N*64;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, (4*D+1024)*4);
    auto k=buf.Get<float>(),v=k[D],prod=v[D],q=prod[D],score=q[64],tmp=score[128];
    auto in=tmp[128].ReinterpretCast<bfloat16_t>();
    GlobalTensor<bfloat16_t> a,b,y;
    a.SetGlobalBuffer((__gm__ bfloat16_t*)qk);
    b.SetGlobalBuffer((__gm__ bfloat16_t*)value);
    y.SetGlobalBuffer((__gm__ bfloat16_t*)result);
    uint32_t h=GetBlockIdx()*64;
    DataCopy(in,a[h],{N+1,4,12,0});
    DataCopy(in[D+64],b[h],{N,4,12,0});
    PipeBarrier<PIPE_ALL>();
    Cast(q,in,RoundMode::CAST_NONE,64);
    Cast(k,in[64],RoundMode::CAST_NONE,D);
    Cast(v,in[D+64],RoundMode::CAST_NONE,D);
    Duplicate(score,-1.e20f,128);
    PipeBarrier<PIPE_V>();
    Mul(prod,k,q,64,N,{1,1,1,8,8,0});
    PipeBarrier<PIPE_V>();
    WholeReduceSum(score,prod,64,N,1,1,8);
    PipeBarrier<PIPE_V>();
    Muls(score,score,0.125f,128);
    PipeBarrier<PIPE_ALL>();
    float maxv=score.GetValue(0);
    for(int i=1;i<N;i++){
        float s=score.GetValue(i);
        maxv=s>maxv?s:maxv;
    }
    Adds(score,score,-maxv,128);
    PipeBarrier<PIPE_V>();
    Exp(score,score,128);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(tmp,score,64,2,1,1,8);
    PipeBarrier<PIPE_ALL>();
    float inv=1.f/(tmp.GetValue(0)+tmp.GetValue(1));
    for(int i=0;i<N;i++){
        Muls(prod[i*64],v[i*64],score.GetValue(i)*inv,64);
    }
    PipeBarrier<PIPE_V>();
    for(int j=32;j>0;j>>=1){
        Add(prod,prod,prod[j*64],64*j);
        PipeBarrier<PIPE_V>();
    }
    Add(prod,prod,prod[4096],64);
    PipeBarrier<PIPE_V>();
    Cast(in,prod,RoundMode::CAST_RINT,64);
    PipeBarrier<PIPE_ALL>();
    DataCopy(y[h],in,64);
}
