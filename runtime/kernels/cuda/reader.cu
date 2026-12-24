// One CTA per (query, head). The first 65 rows are local. Only the first
// head exposes its remote sum through Folio's second residual connection.
#include <cuda_runtime.h>
#include <cmath>

template<bool maximum>
__device__ float reduction(float v, float* shared) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    for (int n=16; n; n/=2) {
        float x = __shfl_down_sync(0xffffffff, v, n);
        v = maximum ? fmaxf(v, x) : v + x;
    }
    if (!lane) shared[warp] = v;
    __syncthreads();
    return maximum ? fmaxf(fmaxf(shared[0], shared[1]), fmaxf(shared[2], shared[3]))
                   : (shared[0]+shared[1]) + (shared[2]+shared[3]);
}

template<bool backward>
__global__ void reader(const float* q, const float* k, const float* v,
                       const int* index, const float* dist, const float* bias,
                       float* y, float* cold, const float* dy, const float* dc,
                       float* dq, float* dk, float* dv, float* db,
                       int rows, int width) {
    __shared__ float w[128], decay[128], ds[128], tmp[12];
    __shared__ int base[128];
    int i = threadIdx.x, h = blockIdx.x % 4, t = blockIdx.x / 4;
    int u = t*width + i, a = blockIdx.x*64, c = t*64;
    int loc = i < width ? index[u] : -1;
    bool valid = loc >= 0 && loc < rows;
    base[i] = valid ? loc*256 + h*64 : -1;
    decay[i] = valid ? exp2f(-dist[u]/float(64 << h)) : 0.f;
    float s = -INFINITY, dp = 0.f;
    if (valid) {
        float content = 0.f, position = 0.f;
        #pragma unroll
        for (int d=0; d<32; ++d) {
            content += q[a+d]*k[base[i]+d];
            position += q[a+32+d]*k[base[i]+32+d];
        }
        s = (content + decay[i]*position)*.125f + bias[u*4+h];
        if (backward) {
            for (int d=0; d<64; ++d)
                dp += v[base[i]+d]*(dy[a+d] + (i>=65 && h==0 ? dc[c+d] : 0.f));
        }
    }
    float mx = reduction<true>(s,tmp);
    float p = valid ? expf(s-mx) : 0.f;
    float sum = reduction<false>(p,tmp+4);
    w[i] = sum>0.f ? p/sum : 0.f;
    if (backward) {
        float mean = reduction<false>(w[i]*dp,tmp+8);
        ds[i] = w[i]*(dp-mean);
        if (i<width) db[u*4+h] = ds[i];
    }
    __syncthreads();
    if (i>=64) return;
    float out = 0.f, remote = 0.f;
    for (int j=0; j<width; ++j) {
        if (base[j]<0) continue;
        int pos = base[j]+i;
        if (backward) {
            float g = ds[j]*.125f*(i>=32 ? decay[j] : 1.f);
            out += g*k[pos];
            atomicAdd(dk+pos,g*q[a+i]);
            atomicAdd(dv+pos,w[j]*(dy[a+i] + (j>=65 && h==0 ? dc[c+i] : 0.f)));
        } else {
            float value = w[j]*v[pos];
            out += value;
            if (j>=65) remote += value;
        }
    }
    if (backward) dq[a+i] = out;
    else {
        y[a+i] = out;
        if (!h) cold[c+i] = remote;
    }
}

extern "C" int folio(cudaStream_t stream, int n, int rows, int width,
        float* q, float* k, float* v, int* idx, float* dist, float* bias,
        float* y, float* cold, float* dy, float* dc,
        float* dq, float* dk, float* dv, float* db) {
    if (dy) reader<true><<<n*4,128,0,stream>>>(q,k,v,idx,dist,bias,y,cold,dy,dc,dq,dk,dv,db,rows,width);
    else reader<false><<<n*4,128,0,stream>>>(q,k,v,idx,dist,bias,y,cold,dy,dc,dq,dk,dv,db,rows,width);
    return int(cudaGetLastError());
}
