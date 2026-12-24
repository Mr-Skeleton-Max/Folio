// Each request contains unique historical rows (deduplicated by pack_pages,
// remap_ids, or the live frontier). Requests are applied in reverse time order.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
#include <atomic>
#include <cmath>
#include <limits>

static inline float expand(uint16_t x) {
    uint32_t bits = uint32_t(x)<<16;
    float f;
    std::memcpy(&f,&bits,4);
    return f;
}
static inline uint16_t shrink(float f) {
    uint32_t x;
    std::memcpy(&x,&f,4);
    uint16_t out=(x+0x7fffu+((x>>16)&1))>>16;
    return (x&0x7fffffff)>0x7f800000?0x7fc0:out;
}
template<class T> static inline void sumrow(T *__restrict y,const T *__restrict x,int n) {
    for(int i=0;i<n;i++)y[i]+=x[i];
}
template<> inline void sumrow(uint16_t *__restrict y,const uint16_t *__restrict x,int n) {
    for(int i=0;i<n;i++)y[i]=shrink(expand(y[i])+expand(x[i]));
}
extern "C" int rows56(void *bank, const int64_t *idx,void *buffer,int n,int m,int stride,int bytes,int threads,int add) {
    if(n<0||m<0||threads<1||threads>16||stride<=0||stride%bytes)return 2;
    std::atomic<int> error{0};
    auto task=[&](int low,int high){
        for(int i=low;i<high;i++) {
            int64_t pos=idx[i];
            if(pos<0||pos>=m){error=1;return;}
            if(i+8<high && uint64_t(idx[i+8])<uint64_t(m))
                __builtin_prefetch((char*)bank+idx[i+8]*stride,0,1);
            auto *p=(char*)bank+pos*stride;
            auto *q=(char*)buffer+int64_t(i)*stride;
            if(!add)std::memcpy(q,p,stride);
            else if(bytes==2)sumrow((uint16_t*)p,(uint16_t*)q,stride/2);
            else sumrow((float*)p,(float*)q,stride/4);
        }
    };
    int count=std::min(threads,1+int(int64_t(n)*stride/(3<<20)));
    if(count==1)task(0,n);
    else{
        std::vector<std::thread> pool;
        for(int j=1;j<count;j++)pool.emplace_back(task,n*j/count,n*(j+1)/count);
        task(0,n/count);
        for(auto &thread:pool)thread.join();
    }
    return error;
}
