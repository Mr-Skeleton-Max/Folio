#include <metal_stdlib>
using namespace metal;

// Each threadgroup has four 32-lane SIMD groups. Use separate scratch for
// each reduction so no lane can overwrite data still needed by another group.
inline float reduce128(float x, uint i, threadgroup float *tmp, bool maximum) {
    float v = maximum ? simd_max(x) : simd_sum(x);
    if (!(i%32)) tmp[i/32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return maximum ? max(max(tmp[0],tmp[1]),max(tmp[2],tmp[3]))
                   : (tmp[0]+tmp[1])+(tmp[2]+tmp[3]);
}

struct Scratch {
    float tmp[12], w[128], decay[128], ds[128];
    int base[128];
};

inline void weights(device const float* q, device const float* k,
                    device const int* index, device const float* dist, device const float* bias,
                    uint g, uint i, int rows, int width, threadgroup Scratch &s) {
    int u = (g/4)*width + i, h = g%4;
    int loc = int(i)<width ? index[u] : -1;
    bool valid = loc>=0 && loc<rows;
    int base = valid ? loc*256+h*64 : -1;
    s.base[i] = base;
    s.decay[i] = valid ? exp2(-dist[u]/float(64<<h)) : 0.f;
    float logit = -INFINITY;
    if (valid) {
        float content=0, position=0;
        for (int d=0; d<32; ++d) {
            content += q[g*64+d]*k[base+d];
            position += q[g*64+32+d]*k[base+32+d];
        }
        logit = .125f*(content+position*s.decay[i])+bias[4*u+h];
    }
    float top = reduce128(logit,i,s.tmp,true);
    float p = valid ? exp(logit-top) : 0.f;
    float total = reduce128(p,i,s.tmp+4,false);
    s.w[i] = total>0.f ? p/total : 0.f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void forward_read(device const float* q, device const float* k, device const float* v,
                         device const int* index, device const float* dist, device const float* bias,
                         device float* y, device float* cold, constant int& rows, constant int& width,
                         uint g [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup Scratch s;
    weights(q,k,index,dist,bias,g,i,rows,width,s);
    if (i>=64) return;
    float out=0, remote=0;
    for (int j=0; j<width; ++j) {
        if (s.base[j]<0) continue;
        float part = s.w[j]*v[s.base[j]+i];
        out += part;
        if (j>=65) remote += part;
    }
    y[g*64+i]=out;
    if (g%4==0) cold[(g/4)*64+i]=remote;
}

kernel void backward_read(device const float* q, device const float* k, device const float* v,
                          device const int* index, device const float* dist, device const float* bias,
                          device const float* dy, device const float* dc,
                          device float* dq, device atomic_float* dk, device atomic_float* dv,
                          device float* db, constant int& rows, constant int& width,
                          uint g [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup Scratch s;
    weights(q,k,index,dist,bias,g,i,rows,width,s);
    int a=g*64, c=(g/4)*64;
    float dp=0;
    if (s.base[i]>=0) {
        for (int d=0; d<64; ++d)
            dp+=v[s.base[i]+d]*(dy[a+d]+(g%4==0 && i>=65 ? dc[c+d] : 0.f));
    }
    float mean = reduce128(s.w[i]*dp,i,s.tmp+8,false);
    s.ds[i] = s.w[i]*(dp-mean);
    if (int(i)<width) db[((g/4)*width+i)*4+g%4] = s.ds[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i>=64) return;
    float out=0;
    for (int j=0; j<width; ++j) {
        if (s.base[j]<0) continue;
        int pos = s.base[j]+i;
        float grad = .125f*s.ds[j]*(i>=32 ? s.decay[j] : 1.f);
        out += grad*k[pos];
        atomic_fetch_add_explicit(dk+pos,grad*q[a+i],memory_order_relaxed);
        atomic_fetch_add_explicit(dv+pos,s.w[j]*(dy[a+i]+(g%4==0 && j>=65 ? dc[c+i] : 0.f)),memory_order_relaxed);
    }
    dq[a+i]=out;
}
