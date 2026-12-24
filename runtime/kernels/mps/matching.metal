#include <metal_stdlib>
using namespace metal;

kernel void match_forward(device const float* bank, device const float* query,
                          device const int* ids, device float* scores, constant int& rows,
                          uint i [[thread_position_in_grid]]) {
    int j=i/32, d=i%32, r=ids[j];
    float4 sums=0;
    if (r>=0 && r<rows) {
        device const float* k = bank+r*240;
        device const float* q = query+(j/64)*240;
        for (int a=d; a<96; a+=32) {
            sums.x+=k[a]*q[a];
            sums.w+=k[a+144]*q[a+144];
        }
        if (d<24) {
            sums.y=k[d+96]*q[d+96];
            sums.z=k[d+120]*q[d+120];
        }
    }
    sums = simd_sum(sums);
    if (!d) for(int b=0; b<4; ++b) scores[4*j+b]=sums[b];
}

kernel void match_backward(device const float* bank, device const float* query,
                           device const int* ids, device const float* grad,
                           device atomic_float* db, device float* dq, constant int& rows,
                           uint n [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
    if (d>=240) return;
    int channel=d<96 ? 0 : d<120 ? 1 : d<144 ? 2 : 3;
    float x=0, q=query[n*240+d];
    for(int i=0; i<64; ++i) {
        int j=n*64+i, r=ids[j];
        if (r<0 || r>=rows) continue;
        float g=grad[j*4+channel];
        x+=g*bank[r*240+d];
        atomic_fetch_add_explicit(db+r*240+d,g*q,memory_order_relaxed);
    }
    dq[n*240+d]=x;
}
