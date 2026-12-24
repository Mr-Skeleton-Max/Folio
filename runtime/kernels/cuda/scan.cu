// Sorted token runs. Each CTA scans at most 16 rows, one thread per channel.
// Mode 0 summarizes the affine map of each tile. Mode 1 returns inclusive
// tile prefixes, mode 2 emits the exclusive states used by the model.
#include <cuda_runtime.h>
#include <cstdint>

__global__ void segmented(const int* token, const float* a, const float* b,
                          const float* prev, float* factors, float* out,
                          int n, int bands, int mode) {
    int tile=blockIdx.x/bands, h=blockIdx.x%bands, d=threadIdx.x;
    int start=tile*16, end=min(start+16,n);
    float acc=(mode && tile)?prev[((tile-1)*bands+h)*96+d]:0.f;
    float coeff=1.f;
    for(int i=start;i<end;++i) {
        if(i && token[i]!=token[i-1]) {
            acc=0.f;
            coeff=0.f;
        }
        int j=i*bands+h, k=j*96+d;
        if(mode==2) out[k]=acc;
        acc=fmaf(a[j],acc,b[k]);
        coeff*=a[j];
        if(mode==1) out[k]=acc;
    }
    if(!mode) {
        if(!d) factors[blockIdx.x]=coeff;
        out[blockIdx.x*96+d]=acc;
    }
}

extern "C" int scan_tiles(cudaStream_t stream, int n,int bands,int mode,
        int* token,float* a,float* b,float* prev,float* factors,float* out) {
    segmented<<<((n+15)/16)*bands,96,0,stream>>>(token,a,b,prev,factors,out,n,bands,mode);
    return int(cudaGetLastError());
}
