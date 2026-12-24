#include "kernel_operator.h"
using namespace AscendC;
using G=GlobalTensor<float>;
constexpr int W=81920,H=W*3,CTR=262144*16,MASK=1023,LAG=66;
__aicore__ inline int physical(int j,int kind){return kind?j:(j%3)*16+j/3;}
__aicore__ inline int bucket(int id,int kind){return (kind?H+id:id*3)*16;}
__aicore__ inline int counter(int id,int kind){return CTR+(kind?W+id:id)*8;}
// Each slot stores only anchor+1. Zero is invalid. Overlay the visible prefix in UB.
extern "C" __global__ __aicore__ void gather71(GM_ADDR ring,GM_ADDR table,GM_ADDR snapshot,uint32_t n,uint32_t t){
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf,8448*4);
    auto meta=buf.Get<float>(),data=meta[8192],cursor=data[64];
    auto keys=meta.ReinterpretCast<int32_t>(),ids=data.ReinterpretCast<int32_t>();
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
        DataCopy(data,s[bucket(a,0)],48);
        DataCopy(data[48],s[bucket(b,1)],16);
        DataCopy(cursor,s[counter(a,0)],8);
        DataCopy(cursor[8],s[counter(b,1)],8);
        PipeBarrier<PIPE_ALL>();
        int pa=cursor.ReinterpretCast<int32_t>().GetValue(0);
        int pb=cursor.ReinterpretCast<int32_t>().GetValue(8);
        for(int k=first<0?0:first;k<=first+j;k++){
            int r=k&MASK;
            if(keys.GetValue(r*8)==a){
                ids.SetValue(physical(pa,0),k+1);
                pa=(pa+1)%48;
            }
            if(keys.GetValue(r*8+1)==b){
                ids.SetValue(48+pb,k+1);
                pb=(pb+1)%16;
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(out[64*j],data,64);
        PipeBarrier<PIPE_ALL>();
    }
}
extern "C" __global__ __aicore__ void publish71(GM_ADDR ring,GM_ADDR table,GM_ADDR target,uint32_t n,uint32_t t){
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf,8448*4);
    auto meta=buf.Get<float>(),cursor=meta[8192],data=cursor[8];
    auto keys=meta.ReinterpretCast<int32_t>(),ids=data.ReinterpretCast<int32_t>();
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
        int ptr=counter(id,kind),page=bucket(id,kind),w=kind?16:48;
        DataCopy(cursor,s[ptr],8);
        DataCopy(data,s[page],w);
        PipeBarrier<PIPE_ALL>();
        int p=cursor.ReinterpretCast<int32_t>().GetValue(0);
        for(int k=j;k<hi;k++){
            if(keys.GetValue((k&MASK)*8+kind)!=id)continue;
            ids.SetValue(physical(p,kind),k+1);
            p=(p+1)%w;
        }
        cursor.ReinterpretCast<int32_t>().SetValue(0,p);
        PipeBarrier<PIPE_ALL>();
        DataCopy(out[page],data,w);
        DataCopy(out[ptr],cursor,8);
        PipeBarrier<PIPE_ALL>();
    }
}
