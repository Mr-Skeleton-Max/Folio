// Never materialize an [N,64,240] activation. One warp scores one candidate.
#include <cuda_runtime.h>

__global__ void match_forward(const float* bank, const float* query, const int* ids,
                              float* scores, int rows) {
    int j = blockIdx.x*8 + threadIdx.x/32, d = threadIdx.x%32;
    int r = ids[j];
    float sums[4] = {};
    if (r>=0 && r<rows) {
        const float* k = bank+r*240;
        const float* q = query+(j/64)*240;
        for (int i=d; i<96; i+=32) {
            sums[0] += k[i]*q[i];
            sums[3] += k[i+144]*q[i+144];
        }
        if (d<24) {
            sums[1] = k[d+96]*q[d+96];
            sums[2] = k[d+120]*q[d+120];
        }
    }
    for (int b=0; b<4; ++b) {
        for (int i=16; i; i/=2) sums[b]+=__shfl_down_sync(0xffffffff,sums[b],i);
        if (!d) scores[j*4+b] = sums[b];
    }
}

__global__ void match_backward(const float* bank, const float* query, const int* ids,
                              const float* grad, float* db, float* dq, int rows) {
    int n=blockIdx.x, d=threadIdx.x;
    if (d>=240) return;
    int channel = d<96 ? 0 : d<120 ? 1 : d<144 ? 2 : 3;
    float x=0, q=query[n*240+d];
    for (int i=0; i<64; ++i) {
        int j=n*64+i, r=ids[j];
        if (r<0 || r>=rows) continue;
        float g=grad[j*4+channel];
        x+=g*bank[r*240+d];
        atomicAdd(db+r*240+d,g*q);
    }
    dq[n*240+d]=x;
}

extern "C" int match(cudaStream_t stream, int n, int rows, float* bank, float* query,
                     int* ids, float* values, float* db, float* dq) {
    if (db) match_backward<<<n,256,0,stream>>>(bank,query,ids,values,db,dq,rows);
    else match_forward<<<n*8,256,0,stream>>>(bank,query,ids,values,rows);
    return int(cudaGetLastError());
}
