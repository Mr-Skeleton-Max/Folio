#include "codec.h"
#include <cassert>
#include <cstdio>
#include <random>

int main() {
    std::mt19937 rng(73);
    std::normal_distribution<float> normal;
    unsigned char row[4096],packed[KV+1024]={},restored[4096];
    double e=0,s=0;
    for(int k=0;k<128;k++){
        for(int i=0;i<2048;i++)
            write_bf(row+2*i,k?normal(rng):0);
        for(int z=0;z<4;z++)
            assert(pack_row(packed+STRIDE*z,packed+KV+z*256+240,row+z*1024));
        unpack_page(restored,packed);
        for(int i=0;i<2048;i++){
            double x=read_bf(row+2*i),y=read_bf(restored+2*i);
            assert(std::isfinite(y) && (k||!y));
            s+=x*x; e+=(x-y)*(x-y);
        }
    }
    printf("%d bits, %d bytes, relative error %.6f\n",BITS,KV+1024,sqrt(e/s));
    assert(sqrt(e/s)<(BITS==8?.01:.13));
}
