#include "kernel_operator.h"
using namespace AscendC;
using F=LocalTensor<float>;
using I=LocalTensor<int32_t>;
using G=GlobalTensor<float>;
constexpr int W=81920, H=W*3, COUNTER=262144*1024;
constexpr int BASE=1024*8, MASK=1023, LAG=66;
__aicore__ inline int bits(F v){
    int k=0;
    for(int j=0;j<14;j++)k|=(v.GetValue(j)>=0.f?1:0)<<j;
    return k;
}
// Layout in the pending ring: 1024 x 8 address words then 1024 x 256-byte records.
extern "C" __global__ __aicore__ void prepare70(GM_ADDR input, GM_ADDR weights, GM_ADDR ring,uint32_t n,uint32_t t){
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf,4096*4);
    auto src=buf.Get<float>(),coeff=src[480],v=coeff[96],tmp=v[256],dst=tmp[512],meta=dst[64];
    auto ints=tmp.ReinterpretCast<int32_t>();
    G x,w,y;
    x.SetGlobalBuffer((__gm__ float*)input);
    w.SetGlobalBuffer((__gm__ float*)weights);
    y.SetGlobalBuffer((__gm__ float*)ring);
    DataCopy(coeff,w,96);
    for(int i=GetBlockIdx();i<n;i+=GetBlockNum()){
        DataCopy(src,x[480*i],480);
        Duplicate(v,0.f,256);
        Duplicate(meta,0.f,8);
        PipeBarrier<PIPE_ALL>();
        Muls(tmp[128],src[192],256.f,96);
        Muls(v[8],src,256.f,96);
        Muls(v[104],src[288],256.f,96);
        PipeBarrier<PIPE_V>();
        Maxs(tmp[128],tmp[128],-127.f,96);
        PipeBarrier<PIPE_V>();
        Mins(tmp[128],tmp[128],127.f,96);
        PipeBarrier<PIPE_V>();
        Cast(ints,tmp[128],RoundMode::CAST_RINT,96);
        PipeBarrier<PIPE_ALL>();
        int hash=0;
        auto c=coeff.ReinterpretCast<int32_t>();
        for(int k=0;k<96;k++)hash+=ints.GetValue(k)*c.GetValue(k);
        auto addr=meta.ReinterpretCast<int32_t>();
        addr.SetValue(0,(hash%W+W)%W);
        addr.SetValue(1,bits(src[336]));
        addr.SetValue(2,bits(src[432]));
        for(int j=0;j<2;j++){
            auto d=src[168+96*j];
            Mul(tmp,d,d,24);
            PipeBarrier<PIPE_V>();
            Add(tmp,tmp,tmp[8],8);
            PipeBarrier<PIPE_V>();
            Add(tmp,tmp,tmp[16],8);
            PipeBarrier<PIPE_ALL>();
            float s=((tmp.GetValue(0)+tmp.GetValue(1))+(tmp.GetValue(2)+tmp.GetValue(3)))+
                    ((tmp.GetValue(4)+tmp.GetValue(5))+(tmp.GetValue(6)+tmp.GetValue(7)));
            Duplicate(tmp,s,24);
            PipeBarrier<PIPE_V>();
            Sqrt(tmp,tmp,24);
            PipeBarrier<PIPE_V>();
            Maxs(tmp,tmp,1.e-12f,24);
            PipeBarrier<PIPE_V>();
            Div(tmp,d,tmp,24);
            PipeBarrier<PIPE_V>();
            Muls(v[200+24*j],tmp,128.f,24);
            PipeBarrier<PIPE_V>();
        }
        Maxs(v,v,-127.f,256);
        PipeBarrier<PIPE_V>();
        Mins(v,v,127.f,256);
        PipeBarrier<PIPE_V>();
        Cast(ints,v,RoundMode::CAST_RINT,256);
        PipeBarrier<PIPE_V>();
        Cast(v,ints,RoundMode::CAST_NONE,256);
        PipeBarrier<PIPE_V>();
        auto halves=tmp.ReinterpretCast<half>();
        Cast(halves,v,RoundMode::CAST_NONE,256);
        PipeBarrier<PIPE_V>();
        Cast(dst.ReinterpretCast<int8_t>(),halves,RoundMode::CAST_NONE,256);
        PipeBarrier<PIPE_ALL>();
        dst.ReinterpretCast<int32_t>().SetValue(0,t+i+1);
        int idx=(t+i)&MASK;
        PipeBarrier<PIPE_ALL>();
        DataCopy(y[idx*8],meta,8);
        DataCopy(y[BASE+idx*64],dst,64);
        PipeBarrier<PIPE_ALL>();
    }
}
__aicore__ inline int physical(int j,int kind){
    return kind?j:((j%3)*16+j/3);
}
__aicore__ inline int bucket(int id,int kind){
    return (kind?H+id:id*3)*1024;
}
__aicore__ inline int counter(int id,int kind){
    return COUNTER+(kind?W+id:id)*8;
}
// Immutable table snapshot plus only the records already visible at this query.
// Keep the original 16-slot lane order when rotating over the 48 local slots.
extern "C" __global__ __aicore__ void gather70(GM_ADDR ring,GM_ADDR table,GM_ADDR snapshot,uint32_t n,uint32_t t){
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf,13312*4);
    auto meta=buf.Get<float>(),data=meta[8192],cursor=data[4096];
    auto keys=meta.ReinterpretCast<int32_t>();
    G x,s,out;
    x.SetGlobalBuffer((__gm__ float*)ring);
    s.SetGlobalBuffer((__gm__ float*)table);
    out.SetGlobalBuffer((__gm__ float*)snapshot);
    DataCopy(meta,x,8192);
    PipeBarrier<PIPE_ALL>();
    int first=(int)t-LAG;
    for(int j=GetBlockIdx();j<n;j+=GetBlockNum()){
        int idx=((t+j)&MASK)*8;
        int a=keys.GetValue(idx),b=keys.GetValue(idx+2);
        DataCopy(data,s[bucket(a,0)],3072);
        DataCopy(data[3072],s[bucket(b,1)],1024);
        DataCopy(cursor,s[counter(a,0)],8);
        DataCopy(cursor[8],s[counter(b,1)],8);
        PipeBarrier<PIPE_ALL>();
        int pa=cursor.ReinterpretCast<int32_t>().GetValue(0);
        int pb=cursor.ReinterpretCast<int32_t>().GetValue(8);
        for(int k=first<0?0:first;k<=first+j;k++){
            int r=k&MASK;
            if(keys.GetValue(r*8)==a){
                DataCopy(data[physical(pa,0)*64],x[BASE+r*64],64);
                pa=(pa+1)%48;
            }
            if(keys.GetValue(r*8+1)==b){
                DataCopy(data[3072+pb*64],x[BASE+r*64],64);
                pb=(pb+1)%16;
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(out[4096*j],data,4096);
        PipeBarrier<PIPE_ALL>();
    }
}
// Exactly one writer per bucket. The first occurrence appends every matching record.
extern "C" __global__ __aicore__ void publish70(GM_ADDR ring,GM_ADDR table,GM_ADDR target,uint32_t n,uint32_t t){
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf,9216*4);
    auto meta=buf.Get<float>(),cursor=meta[8192],r=cursor[8];
    auto keys=meta.ReinterpretCast<int32_t>();
    G x,s,out;
    x.SetGlobalBuffer((__gm__ float*)ring);
    s.SetGlobalBuffer((__gm__ float*)table);
    out.SetGlobalBuffer((__gm__ float*)target);
    DataCopy(meta,x,8192);
    PipeBarrier<PIPE_ALL>();
    int first=(int)t-LAG,lo=first<0?0:first,hi=first+(int)n;
    for(int i=GetBlockIdx();i<2*(hi-lo);i+=GetBlockNum()){
        int kind=i%2,j=lo+i/2;
        int id=keys.GetValue((j&MASK)*8+kind);
        bool skip=false;
        for(int k=lo;k<j;k++){
            if(keys.GetValue((k&MASK)*8+kind)==id){skip=true;break;}
        }
        if(skip)continue;
        int ptr=counter(id,kind),page=bucket(id,kind);
        DataCopy(cursor,s[ptr],8);
        PipeBarrier<PIPE_ALL>();
        int p=cursor.ReinterpretCast<int32_t>().GetValue(0);
        for(int k=j;k<hi;k++){
            if(keys.GetValue((k&MASK)*8+kind)!=id)continue;
            DataCopy(r,x[BASE+(k&MASK)*64],64);
            PipeBarrier<PIPE_ALL>();
            DataCopy(out[page+physical(p,kind)*64],r,64);
            PipeBarrier<PIPE_ALL>();
            p=(p+1)%(kind?16:48);
        }
        cursor.ReinterpretCast<int32_t>().SetValue(0,p);
        PipeBarrier<PIPE_ALL>();
        DataCopy(out[ptr],cursor,8);
        PipeBarrier<PIPE_ALL>();
    }
}
