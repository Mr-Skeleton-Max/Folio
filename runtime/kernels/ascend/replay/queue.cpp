#include <cstdint>
#include <cstring>
#include <algorithm>
// Each bucket stores valid length and newest-first positions. Read a
// merged prefix only, leave a hole at each duplicate (as in pick44).
template<int W> inline void write(int* base,int pos){
    int n=std::min(base[0],W-1);
    std::memmove(base+2,base+1,n*sizeof(int));
    base[0]=n+1;
    base[1]=pos;
}
extern "C" int fast_rows(const int *rows,int *queue,int *out,int start,int n){
    constexpr int A=81920,B=16384;
    auto *second=queue+A*49;
    for(int i=start;i<start+n;i++,out+=64){
        int p=i-66;
        if(p>=0){
            int a=rows[p*3], b=rows[p*3+1];
            if(unsigned(a)>=A || unsigned(b)>=B) return 1;
            write<48>(queue+a*49,p);
            write<16>(second+b*17,p);
        }
        int a=rows[i*3], b=rows[i*3+2];
        if(unsigned(a)>=A || unsigned(b)>=B) return 2;
        const int *x=queue+a*49, *y=second+b*17;
        int l=x[0],r=y[0],j=1,k=1,last=-1,idx=0;
        std::memset(out,255,256);
        while(j<=l && k<=r){
            int v=x[j]>=y[k]?x[j++]:y[k++];
            out[idx++]=v==last?-1:v;
            last=v;
        }
        const int *z=j<=l?x+j:y+k;
        int remain=l+r-idx;
        if(remain){
            if(*z==last){++z;++idx;--remain;}
            std::memcpy(out+idx,z,remain*sizeof(int));
        }
    }
    return 0;
}
