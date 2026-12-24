#include "kernel_operator.h"
using namespace AscendC;
using Vec = LocalTensor<float>;

// Reduce one 96-dimensional vector. The dot and accumulator stay in FP32.
__aicore__ inline float dot96(Vec a,Vec b,Vec scratch){
    Mul(scratch,a,b,96);
    PipeBarrier<PIPE_V>();
    Add(scratch,scratch,scratch[64],32);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(scratch[96],scratch,64,1,1,1,8);
    PipeBarrier<PIPE_ALL>();
    return scratch.GetValue(96);
}
__aicore__ inline void normal(Vec out,Vec a,Vec scratch,float eps=1.e-5f){
    float ss=dot96(a,a,scratch);
    Duplicate(scratch,ss,8);
    PipeBarrier<PIPE_V>();
    Sqrt(scratch,scratch,8);
    PipeBarrier<PIPE_ALL>();
    float d=scratch.GetValue(0);
    Muls(out,a,1.f/(d>eps?d:eps),96);
    PipeBarrier<PIPE_ALL>();
}

// One task per distinct token. Publish its final state only after its last occurrence.
// params: rates[4],base,slope,pad[2],judge weights[48,24],bias[48],weights[48],bias[1].
extern "C" __global__ __aicore__ void times69(GM_ADDR x,GM_ADDR state,GM_ADDR output,uint32_t tasks,uint32_t n){
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf,8192*4);
    auto v=buf.Get<float>(),params=v[96],mat=params[1264],h=mat[384],dir=h[96],features=dir[384];
    auto w=params[8],b=w[1152],w2=b[48],b2=w2[48],scratch=features[24],prod=scratch[128];
    auto hidden=prod[1152],tmp=hidden[48],result=tmp[128];
    GlobalTensor<float> gx,gs,gy;
    gx.SetGlobalBuffer((__gm__ float*)x);
    gs.SetGlobalBuffer((__gm__ float*)state);
    gy.SetGlobalBuffer((__gm__ float*)output);
    // Packed header: weights, then token, begin, count, chronological permutation.
    auto groups=result[96].ReinterpretCast<int32_t>();
    DataCopy(params,gx,1264);
    DataCopy(groups.ReinterpretCast<float>(),gx[1264],4*n);
    PipeBarrier<PIPE_ALL>();
    for(uint32_t task=GetBlockIdx();task<tasks;task+=GetBlockNum()){
        int id=groups.GetValue(task);
        int begin=groups.GetValue(n+task),count=groups.GetValue(2*n+task);
        int mo=id*384,ho=32000*384+id*96;
        DataCopy(mat,gs[mo],384);
        DataCopy(h,gs[ho],96);
        for(int item=begin;item<begin+count;item++){
            int row=groups.GetValue(3*n+item);
            DataCopy(v,gx[1264+4*n+96*row],96);
            PipeBarrier<PIPE_ALL>();
            normal(result,h,scratch);
            float sum=0.f;
            for(int i=0;i<4;i++){
                normal(dir[96*i],mat[96*i],scratch);
                float c=dot96(dir[96*i],v,scratch);
                features.SetValue(i,c);
                features.SetValue(i+4,dot96(mat[96*i],v,scratch));
                sum+=c;
            }
            for(int i=0;i<4;i++){
                for(int j=0;j<=i;j++){
                    float c=dot96(dir[96*i],dir[96*j],scratch);
                    features.SetValue(8+4*i+j,c);
                    features.SetValue(8+4*j+i,c);
                }
            }
            PipeBarrier<PIPE_ALL>();
            Mul(prod,w,features,24,48,{1,1,1,3,3,0});
            PipeBarrier<PIPE_V>();
            WholeReduceSum(hidden,prod,24,48,1,1,3);
            PipeBarrier<PIPE_V>();
            Add(hidden,hidden,b,48);
            PipeBarrier<PIPE_V>();
            Muls(tmp,hidden,-1.f,48);
            PipeBarrier<PIPE_V>();
            Exp(tmp,tmp,48);
            PipeBarrier<PIPE_V>();
            Adds(tmp,tmp,1.f,48);
            PipeBarrier<PIPE_V>();
            Div(hidden,hidden,tmp,48);
            PipeBarrier<PIPE_V>();
            Mul(hidden,hidden,w2,48);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(tmp,hidden,48,1,1,1,8);
            PipeBarrier<PIPE_ALL>();
            float z=params.GetValue(4)+params.GetValue(5)*sum*.25f+tmp.GetValue(0)+b2.GetValue(0);
            Duplicate(tmp,-z,8);
            PipeBarrier<PIPE_V>();
            Exp(tmp,tmp,8);
            PipeBarrier<PIPE_ALL>();
            float gate=1.f/(1.f+tmp.GetValue(0));
            for(int i=0;i<5;i++){
                auto row=mat[i*96];
                float r=i==4?gate:params.GetValue(i);
                Sub(tmp,v,row,96);
                PipeBarrier<PIPE_V>();
                Muls(tmp,tmp,r,96);
                PipeBarrier<PIPE_V>();
                Add(row,row,tmp,96);
                PipeBarrier<PIPE_V>();
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(gy[row*96],result,96);
            PipeBarrier<PIPE_ALL>();
        }
        DataCopy(gs[mo],mat,384);
        DataCopy(gs[ho],h,96);
        PipeBarrier<PIPE_ALL>();
    }
}
