#include <metal_stdlib>
using namespace metal;

inline float reduce_loss(float x,uint i,threadgroup float* scratch,bool maximum) {
    float v=maximum ? simd_max(x) : simd_sum(x);
    if(i%32==0) scratch[i/32]=v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float y=scratch[i%32];
    return maximum ? simd_max(y) : simd_sum(y);
}

kernel void cross_entropy(device const bfloat* logits, device const long* target,
                          device float* loss, device bfloat* grad, constant int& count,
                          uint row [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[64];
    long label=target[row];
    device const bfloat* z=logits+row*32000;
    float best=-INFINITY;
    for(uint p=i;p<32000;p+=1024) best=max(best,float(z[p]));
    float top=reduce_loss(best,i,scratch,true), sum=0.f;
    for(uint p=i;p<32000;p+=1024) sum+=exp(float(z[p])-top);
    sum=reduce_loss(sum,i,scratch+32,false);
    if(!i) loss[row]=(label>=0 && label<32000) ? (top-float(z[label]))+log(sum) : NAN;
    for(uint p=i;p<32000;p+=1024)
        grad[row*32000+p]=bfloat((exp(float(z[p])-top)/sum-float(p==label))/float(count));
}
