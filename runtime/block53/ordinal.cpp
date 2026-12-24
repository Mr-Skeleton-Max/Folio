#include <cstdint>
#include <algorithm>
// Circular queues hold the 48 shared lexical and 16 state records.
// Keys inserted at t-66 are the last legal writes for query t.
extern "C" int ordinal(const int *rows,int *queue,int *out,int start,int n){
    constexpr int A=81920,B=16384;
    for(int i=start;i<start+n;i++){
        if(i>=66){
            int pos=i-66;
            int a=rows[pos*3], b=rows[pos*3+1];
            if(unsigned(a)>=A || unsigned(b)>=B) return 1;
            int *x=queue+a*49,*y=queue+A*49+b*17;
            x[1+(*x)%48]=pos; ++*x;
            y[1+(*y)%16]=pos; ++*y;
        }
        int a=rows[i*3], b=rows[i*3+2];
        if(unsigned(a)>=A || unsigned(b)>=B) return 2;
        int *x=queue+a*49,*y=queue+A*49+b*17;
        int j=0,k=0,prev=-1;
        for(int u=0;u<64;u++){
            int lhs=j<std::min(48,*x)?x[1+(*x-1-j)%48]:-1;
            int rhs=k<std::min(16,*y)?y[1+(*y-1-k)%16]:-1;
            int value=std::max(lhs,rhs);
            if(lhs>=rhs)++j;else ++k;
            *out++=value==prev?-1:value;
            prev=value;
        }
    }
    return 0;
}
