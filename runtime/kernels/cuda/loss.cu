// Mean full-vocabulary cross entropy. Keep logits and gradients in BF16
// and the reductions in FP32. Each thread holds at most 32 vocabulary scores.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

template<bool maximum>
__device__ float block_reduce(float x, float* buf) {
    int i=threadIdx.x;
    for (int n=16;n;n/=2) {
        float y=__shfl_down_sync(0xffffffff,x,n);
        x=maximum? fmaxf(x,y): x+y;
    }
    if (i%32==0) buf[i/32]=x;
    __syncthreads();
    x=buf[i%32];
    for (int n=16;n;n/=2) {
        float y=__shfl_xor_sync(0xffffffff,x,n);
        x=maximum? fmaxf(x,y): x+y;
    }
    return x;
}

__global__ void criterion(const __nv_bfloat16* logits, const int64_t* target,
                           float* loss, __nv_bfloat16* grad) {
    __shared__ float buf[64];
    int row=blockIdx.x, i=threadIdx.x;
    int64_t label=target[row];
    const auto* z=logits+row*32000;
    float values[32], best=-INFINITY;
    #pragma unroll
    for(int j=0;j<32;++j) {
        int p=1024*j+i;
        values[j]=p<32000? __bfloat162float(z[p]): -INFINITY;
        best=fmaxf(best,values[j]);
    }
    float top=block_reduce<true>(best,buf), sum=0.f;
    #pragma unroll
    for(int j=0;j<32;++j) {
        values[j]=expf(values[j]-top);
        sum+=values[j];
    }
    sum=block_reduce<false>(sum,buf+32);
    if(!i) loss[row]=(label>=0 && label<32000)? (top-__bfloat162float(z[label]))+logf(sum):NAN;
    float inv=1.f/sum;
    #pragma unroll
    for(int j=0;j<32;++j) {
        int p=1024*j+i;
        if(p<32000) grad[row*32000+p]=__float2bfloat16_rn((values[j]*inv-float(p==label))/gridDim.x);
    }
}

extern "C" int cross_entropy(cudaStream_t stream,int n,const __nv_bfloat16* logits,
        const int64_t* target,float* loss,__nv_bfloat16* grad) {
    criterion<<<n,1024,0,stream>>>(logits,target,loss,grad);
    return int(cudaGetLastError());
}
