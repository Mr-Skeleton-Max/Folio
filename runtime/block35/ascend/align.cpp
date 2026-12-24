#include "kernel_operator.h"
using namespace AscendC;

// Causal depthwise filtering. One vector instruction processes 64 channels
// across 64 time rows. No global tensor of shape [batch,time,window,192].
constexpr int C = 192;
constexpr int W = 24;
constexpr int R = 64;
constexpr int X = (R + W - 1)*C;
constexpr int Y = R*C;
constexpr int K = W*C;

extern "C" __global__ __aicore__ void align35_forward(GM_ADDR x, GM_ADDR w, GM_ADDR y, uint32_t tiles, uint32_t perBatch) {
    TPipe pipe;
    TBuf<QuePosition::VECCALC> work;
    pipe.InitBuffer(work, (X+Y+K)*sizeof(float));
    LocalTensor<float> a=work.Get<float>();
    LocalTensor<float> out=a[X], filt=a[X+Y];
    GlobalTensor<float> gx,gw,gy;
    gx.SetGlobalBuffer((__gm__ float*)x);
    gw.SetGlobalBuffer((__gm__ float*)w);
    gy.SetGlobalBuffer((__gm__ float*)y);
    DataCopy(filt,gw,K);
    for (uint32_t i=GetBlockIdx();i<tiles;i+=GetBlockNum()) {
        DataCopy(a,gx[i*Y+(i/perBatch)*(W-1)*C],X);
        PipeBarrier<PIPE_ALL>();
        for (int c=0;c<C;c+=64) {
            Mul(out[c],a[c],filt[c],64,R,{1,1,1,24,24,0});
        }
        for (int j=1;j<W;j++) {
            PipeBarrier<PIPE_V>();
            for (int c=0;c<C;c+=64) {
                MulAddDst(out[c],a[j*C+c],filt[j*C+c],64,R,{1,1,1,24,24,0});
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(gy[i*Y],out,Y);
        PipeBarrier<PIPE_ALL>();
    }
}

// Each task reduces a 64-row tile for a single lag. The host graph reduces
// these small partials across tiles and back to the two learned lag vectors.
extern "C" __global__ __aicore__ void align35_dw(GM_ADDR x, GM_ADDR dy, GM_ADDR dw, uint32_t tiles, uint32_t perBatch) {
    TPipe pipe;
    TBuf<QuePosition::VECCALC> work;
    pipe.InitBuffer(work, 2*Y*sizeof(float));
    LocalTensor<float> a=work.Get<float>(), grad=a[Y];
    GlobalTensor<float> gx,gg,go;
    gx.SetGlobalBuffer((__gm__ float*)x);
    gg.SetGlobalBuffer((__gm__ float*)dy);
    go.SetGlobalBuffer((__gm__ float*)dw);
    for(uint32_t task=GetBlockIdx();task<tiles*W;task+=GetBlockNum()){
        uint32_t i=task/W, j=task%W;
        DataCopy(a,gx[i*Y+((i/perBatch)*(W-1)+j)*C],Y);
        DataCopy(grad,gg[i*Y],Y);
        PipeBarrier<PIPE_ALL>();
        Mul(a,a,grad,Y);
        for (int n=Y/2;n>=C;n/=2) {
            PipeBarrier<PIPE_V>();
            Add(a,a,a[n],n);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(go[task*C],a,C);
        PipeBarrier<PIPE_ALL>();
    }
}

// One parallel doubling stage of an associative segmented scan. A zero
// transition denotes a segment start. Packed A has 8 replicas for alignment,
// then B holds 96 features per row. All rows of a stage are independent.
extern "C" __global__ __aicore__ void scan35_stage(GM_ADDR x, GM_ADDR unused, GM_ADDR y, uint32_t rows, uint32_t gap) {
    constexpr int D=96;
    constexpr int V=R*D;
    constexpr int S=R*8;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> work;
    pipe.InitBuffer(work,2*(V+S)*sizeof(float));
    LocalTensor<float> b=work.Get<float>(), prev=b[V], a=b[2*V], pa=b[2*V+S];
    GlobalTensor<float> gx,gy;
    gx.SetGlobalBuffer((__gm__ float*)x);
    gy.SetGlobalBuffer((__gm__ float*)y);
    for(uint32_t i=GetBlockIdx()*R;i<rows;i+=GetBlockNum()*R){
        DataCopy(a,gx[i*8],S);
        DataCopy(b,gx[rows*8+i*D],V);
        uint32_t skip=(i<gap)?((gap-i<R)?gap-i:R):0;
        if(skip<R){
            DataCopy(pa[skip*8],gx[(i+skip-gap)*8],(R-skip)*8);
            DataCopy(prev[skip*D],gx[rows*8+(i+skip-gap)*D],(R-skip)*D);
        }
        PipeBarrier<PIPE_ALL>();
        if(skip<R){
            MulAddDst(b[skip*D],prev[skip*D],a[skip*8],64,R-skip,{1,1,0,12,12,1});
            MulAddDst(b[skip*D+64],prev[skip*D+64],a[skip*8],32,R-skip,{1,1,0,12,12,1});
            PipeBarrier<PIPE_V>();
            Mul(a[skip*8],a[skip*8],pa[skip*8],(R-skip)*8);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(gy[i*8],a,S);
        DataCopy(gy[rows*8+i*D],b,V);
        PipeBarrier<PIPE_ALL>();
    }
}

// A row of each address table stays in UB across query rows. The only
// global output is 16 position ids per requested bucket. The upper bound
// q-65 is exclusive, including for the first partially visible bitmap word.
extern "C" __global__ __aicore__ void route35_top16(GM_ADDR x, GM_ADDR queries, GM_ADDR y, uint32_t tasks, uint32_t shape) {
    const uint32_t t=shape&16383, nq=(shape>>14)&16383, slots=shape>>28;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> work;
    pipe.InitBuffer(work, (8192+256+32)*sizeof(float));
    auto row=work.Get<float>();
    auto mask=row[8192].ReinterpretCast<uint8_t>();
    auto words=mask.ReinterpretCast<uint64_t>();
    auto req=row[8192+256], ids=row[8192+272];
    GlobalTensor<float> gx,gq,gy;
    gx.SetGlobalBuffer((__gm__ float*)x);
    gq.SetGlobalBuffer((__gm__ float*)queries);
    gy.SetGlobalBuffer((__gm__ float*)y);
    uint32_t last=0xffffffff;
    for(uint32_t job=GetBlockIdx();job<tasks;job+=GetBlockNum()){
        uint32_t group=job/nq, slot=group%slots, batch=group/slots;
        uint32_t table=batch*4+(slot<4?slot:1+(slot-4)%3);
        uint32_t qid=batch*nq+job%nq;
        if(last!=table) DataCopy(row,gx[table*t],t);
        last=table;
        DataCopy(req,gq[qid*16],16);
        PipeBarrier<PIPE_ALL>();
        float tag=req.GetValue(slot);
        int end=(int)req.GetValue(15)-65;
        CompareScalar(mask,row,tag,CMPMODE::EQ,t);
        Duplicate(ids,-1.0f,16);
        PipeBarrier<PIPE_ALL>();
        int count=0;
        for(int k=(end>0?(end-1)/64:-1);k>=0 && count<16;--k){
            uint64_t v=words.GetValue(k);
            int valid=end-(k<<6);
            if(valid<64) v&=(((uint64_t)1<<valid)-1);
            while(v && count<16){
                int bit=63-__builtin_clzll(v);
                ids.SetValue(count++,(float)(k*64+bit));
                v^=((uint64_t)1<<bit);
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(gy[(qid*slots+slot)*16],ids,16);
        PipeBarrier<PIPE_ALL>();
    }
}
