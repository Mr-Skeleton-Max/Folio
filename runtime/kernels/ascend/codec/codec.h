#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#if defined(__F16C__)
#include <immintrin.h>
struct HalfScale {
    uint16_t bits;
    HalfScale() = default;
    HalfScale(float f) : bits(_cvtss_sh(f, 0)) {}
    operator float() const { return _cvtsh_ss(bits); }
};
#elif defined(__aarch64__)
using HalfScale = __fp16;
#else
using HalfScale = _Float16;
#endif
static_assert(sizeof(HalfScale)==2);
static_assert(BITS==4 || BITS==8);
constexpr int STRIDE=512*BITS/8, KV=4*STRIDE, LIMIT=(1<<(BITS-1))-1;
static inline float read_bf(const uint8_t* p) {
    uint16_t q;
    memcpy(&q,p,2);
    uint32_t raw=uint32_t(q)<<16;
    float f;
    memcpy(&f,&raw,4);
    return f;
}
static inline void write_bf(uint8_t* p,float v) {
    uint32_t raw;
    memcpy(&raw,&v,4);
    uint16_t q=(raw+0x7fff+((raw>>16)&1))>>16;
    memcpy(p,&q,2);
}
// Four rows per extent. A 256-byte record contains 240 original index bytes
// and eight FP16 scales. Restore anchor+1 from its page/slot offset.
static inline bool pack_row(uint8_t* dst,uint8_t* scales,const uint8_t* row) {
    for(int g=0;g<8;g++) {
        float v[64],peak=0;
        for(int i=0;i<64;i++) {
            v[i]=read_bf(row+2*(64*g+i));
            if(!std::isfinite(v[i]))return false;
            peak=std::max(peak,std::abs(v[i]));
        }
        HalfScale scale=std::max(0x1p-24f,peak/LIMIT);
        if(!std::isfinite(float(scale)))return false;
        memcpy(scales+g*2,&scale,2);
        for(int i=0;i<64;i+=2) {
            int a=std::clamp(int(std::nearbyint(v[i]/float(scale))),-LIMIT,LIMIT)+LIMIT;
            int b=std::clamp(int(std::nearbyint(v[i+1]/float(scale))),-LIMIT,LIMIT)+LIMIT;
            if constexpr(BITS==8) {dst[64*g+i]=a;dst[64*g+i+1]=b;}
            else dst[32*g+i/2]=a+(b<<4);
        }
    }
    return true;
}
static inline void unpack_page(uint8_t* dst,const uint8_t* in) {
    for(int z=0;z<4;z++) {
        auto src=in+z*STRIDE;
        for(int g=0;g<8;g++) {
            HalfScale scale;
            memcpy(&scale,in+KV+z*256+240+2*g,2);
            for(int i=g*64;i<g*64+64;i++){
                int q;
                if constexpr(BITS==8)q=src[i];
                else q=(src[i/2]>>((i&1)*4))&15;
                write_bf(dst+z*1024+2*i,(q-LIMIT)*float(scale));
            }
        }
    }
}
