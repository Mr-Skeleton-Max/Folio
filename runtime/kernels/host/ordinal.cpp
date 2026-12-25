#include <thread>
#include <system_error>
#include <cstring>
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

// One zero-initialized table of A+B heads, two predecessor links per token,
// then two temporary heads per query in this tile. Positions are one-based.
// Capture each head causally, then expand these immutable lists in parallel.
// A later tile can reuse the temporary space for its own predecessor links.
extern "C" int linked_ordinal(const int *rows, int *work, int *out, int start, int n) {
    constexpr int A = 81920, B = 16384;
    int *last = work;
    int *next = work + A + B;
    int *heads = next + 2 * (start + n);
    for (int i = start; i < start + n; i++) {
        if (i >= 66) {
            int p = i - 66, a = rows[3 * p], b = rows[3 * p + 1];
            if (unsigned(a) >= A || unsigned(b) >= B)
                return 1;
            next[2 * p] = last[a];
            next[2 * p + 1] = last[A + b];
            last[a] = last[A + b] = p + 1;
        }
        int a = rows[i * 3], b = rows[i * 3 + 2];
        if (unsigned(a) >= A || unsigned(b) >= B)
            return 2;
        heads[2 * (i - start)] = last[a];
        heads[2 * (i - start) + 1] = last[A + b];
    }
    // The 48 lexical and 16 state slots retain their original ordinals.
    // Ties consume the lexical slot first, leaving a hole in the state slot.
    constexpr int N = 6;
    auto run = [=](int group) {
        for (int i = n * group / N; i < n * (group + 1) / N; ++i) {
            int x = heads[i * 2], y = heads[i * 2 + 1];
            int *dst = out + 64 * i;
            int l = 48, r = 16, prev = 0;
            while (x || y) {
                int v = std::max(x, y);
                *dst++ = v == prev ? -1 : v - 1;
                prev = v;
                if (x >= y)
                    x = --l ? next[2 * (x - 1)] : 0;
                else
                    y = --r ? next[2 * y - 1] : 0;
            }
            std::memset(dst, -1, (l + r) * sizeof(int));
        }
    };
    std::thread team[N - 1];

    int launched = 0;
    try {
        for (; launched < N - 1; ++launched)
            team[launched] = std::thread(run, launched + 1);
    } catch (const std::system_error &) {
        for (int j = launched + 1; j < N; j++)
            run(j);
    }
    run(0);
    for (int j = 0; j < launched; j++)
        team[j].join();
    return 0;
}
