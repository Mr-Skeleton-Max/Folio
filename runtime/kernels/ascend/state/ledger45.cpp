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

// One invocation owns one token. Read the old trace before updating either state.
// params: rates[4],base,slope,pad[2],judge weights[48,24],bias[48],weights[48],bias[1].
extern "C" __global__ __aicore__ void times45(GM_ADDR x,GM_ADDR state,GM_ADDR output,uint32_t tasks,uint32_t id){
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf,6144*4);
    auto v=buf.Get<float>(),params=v[96],mat=params[1264],h=mat[384],dir=h[96],features=dir[384];
    auto w=params[8],b=w[1152],w2=b[48],b2=w2[48],scratch=features[24],prod=scratch[128];
    auto hidden=prod[1152],tmp=hidden[48],result=tmp[128];
    GlobalTensor<float> gx,gs,gy;
    gx.SetGlobalBuffer((__gm__ float*)x);
    gs.SetGlobalBuffer((__gm__ float*)state);
    gy.SetGlobalBuffer((__gm__ float*)output);
    int mo=id*384,ho=32000*384+id*96;
    DataCopy(v,gx,1360);
    DataCopy(mat,gs[mo],384);
    DataCopy(h,gs[ho],96);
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
    DataCopy(gs[mo],mat,384);
    DataCopy(gs[ho],h,96);
    DataCopy(gy,result,96);
}

// Packed state: the previous 23 rows of [history, query, gate0, gate1, pad6],
// followed by the immutable sign binding, lag and affinity coefficients.
extern "C" __global__ __aicore__ void pool45(GM_ADDR x,GM_ADDR state,GM_ADDR output,uint32_t tasks,uint32_t unused){
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf,12288*4);
    auto rows=buf.Get<float>(),last=rows[4600],sign=rows[4800],lag=sign[2304],aff=lag[48];
    auto hist=aff[8],mem=hist[96],proj=mem[96],tmp=proj[104],scratch=tmp[128];
    auto result=scratch[128],weights=result[192],pool=weights[64],p=pool[96];
    GlobalTensor<float> gx,gs,gy;
    gx.SetGlobalBuffer((__gm__ float*)x);
    gs.SetGlobalBuffer((__gm__ float*)state);
    gy.SetGlobalBuffer((__gm__ float*)output);
    DataCopy(rows,gs,4600);
    DataCopy(sign,gs[4600],2360);
    DataCopy(hist,gx,296);
    Duplicate(last,0.f,200);
    PipeBarrier<PIPE_ALL>();
    // F.normalize on the query projection uses the default epsilon.
    normal(tmp,proj,scratch,1.e-12f);
    Muls(tmp,tmp,.12f,96);
    PipeBarrier<PIPE_V>();
    Add(last[96],mem,tmp,96);
    Muls(last,hist,1.f,96);
    PipeBarrier<PIPE_V>();
    float a=dot96(hist,mem,scratch),b=dot96(mem,mem,scratch),c=dot96(hist,hist,scratch);
    for(int d=0;d<2;d++){
        float gate=proj.GetValue(96+d)+aff.GetValue(3*d)*a+aff.GetValue(3*d+1)*b+aff.GetValue(3*d+2)*c;
        last.SetValue(192+d,gate);
    }
    PipeBarrier<PIPE_ALL>();
    for(int d=0;d<2;d++){
        float mx=-1.e30f;
        for(int i=0;i<24;i++){
            float value=rows.GetValue(200*i+192+d)+lag.GetValue(2*i+d);
            weights.SetValue(i,value);
            if(value>mx)mx=value;
        }
        PipeBarrier<PIPE_ALL>();
        Adds(weights,weights,-mx,24);
        PipeBarrier<PIPE_V>();
        Exp(weights,weights,24);
        Duplicate(pool,0.f,96);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(tmp,weights,24,1,1,1,8);
        PipeBarrier<PIPE_ALL>();
        float inv=1.f/tmp.GetValue(0);
        for(int i=0;i<24;i++){
            Mul(p,rows[200*i+96*d],sign[96*i],96);
            PipeBarrier<PIPE_V>();
            Muls(p,p,weights.GetValue(i)*inv,96);
            PipeBarrier<PIPE_V>();
            Add(pool,pool,p,96);
            PipeBarrier<PIPE_V>();
        }
        normal(result[96*d],pool,scratch);
    }
    PipeBarrier<PIPE_ALL>();
    DataCopy(gs,rows[200],4600);
    DataCopy(gy,result,192);
}
