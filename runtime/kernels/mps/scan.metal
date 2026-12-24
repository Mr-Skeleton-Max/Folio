#include <metal_stdlib>
using namespace metal;

// Same three passes as cuda/scan.cu, independent of the longest token run.
kernel void scan_tiles(device const int* token,device const float* a,device const float* b,
                       device const float* prev,device float* factors,device float* out,
                       constant int& n,constant int& bands,constant int& mode,
                       uint group [[threadgroup_position_in_grid]],uint d [[thread_index_in_threadgroup]]) {
    int tile=group/bands,h=group%bands,start=tile*16,end=min(start+16,n);
    float acc=(mode && tile)?prev[((tile-1)*bands+h)*96+d]:0.f;
    float coeff=1.f;
    for(int i=start;i<end;++i) {
        if(i && token[i]!=token[i-1]) {
            acc=0.f;
            coeff=0.f;
        }
        int j=i*bands+h,k=j*96+d;
        if(mode==2) out[k]=acc;
        acc=fma(a[j],acc,b[k]);
        coeff*=a[j];
        if(mode==1) out[k]=acc;
    }
    if(!mode) {
        if(!d) factors[group]=coeff;
        out[group*96+d]=acc;
    }
}
