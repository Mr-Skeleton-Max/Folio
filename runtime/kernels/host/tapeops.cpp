#include <cstdint>
#include <cstring>
#include <algorithm>
// The CPU on these Ascend nodes lacks native BF16 arithmetic. Widen using
// the high 16 bits, then round to nearest even at the original boundary.
inline float unpack(uint16_t x){
    uint32_t word=uint32_t(x)<<16;
    float f;
    std::memcpy(&f,&word,4);
    return f;
}
inline uint16_t pack(float x){
    uint32_t word;
    std::memcpy(&word,&x,4);
    if((word&0x7fffffff)>0x7f800000)return 0x7fc0;
    return uint16_t((word+0x7fff+((word>>16)&1))>>16);
}
template<typename T> inline void add(T* __restrict__ y,const T* __restrict__ x,int m){
    for(int j=0;j<m;j++) y[j]+=x[j];
}
template<> inline void add(uint16_t* __restrict__ y,const uint16_t* __restrict__ x,int m){
    for(int j=0;j<m;j++) y[j]=pack(unpack(y[j])+unpack(x[j]));
}
template<typename T>
int scatter(T* target,const int64_t *idx,const T* values,int rows,int n,int width){
    for(int i=0;i<n;i++){
        int64_t row=idx[i];
        if(row<0 || row>=rows) return 1;
        add(target+row*width,values+int64_t(i)*width,width);
    }
    return 0;
}
extern "C" int accumulate(void* dest,const int64_t* ids,const void* input,int rows,int n,int width,int bytes){
    if(bytes==4)return scatter((float*)dest,ids,(float*)input,rows,n,width);
    if(bytes==2)return scatter((uint16_t*)dest,ids,(uint16_t*)input,rows,n,width);
    return -1;
}
// Compact only addressed positions; no full-history zero fill each tile.
extern "C" int remap_ids(const int* ids,int* offsets,int64_t* old,int* out,int start,int size,int n) {
    int count=0;
    for(int i=0;i<n;i++){
        int x=ids[i];
        if(x<0)out[i]=-1;
        else if(x>=start)out[i]=x-start;
        else {
            if(offsets[x]<0){offsets[x]=size+count;old[count++]=x;}
            out[i]=offsets[x];
        }
    }
    for(int i=0;i<count;i++)offsets[old[i]]=-1;
    return count;
}

// Compact sorted adjacent pages into a pinned tensor. A row can span two
// adjacent pages; both occur consecutively in the read request.
extern "C" int gather_bytes(const uint8_t* pages,const int64_t* starts,uint8_t* out,int n,int width,int64_t total){
    for(int i=0;i<n;i++){
        if(starts[i]<0 || starts[i]+width>total)return 1;
        std::memcpy(out+int64_t(i)*width,pages+starts[i],width);
    }
    return 0;
}

// A single chronological pass. Only a newly observed occurrence can end a
// previous position's lifetime, and never before its 64-token window expires.
extern "C" int lifetimes(const int64_t* tokens,int64_t* prev,int64_t* ends,int n){
    int last[32000];
    std::fill(last,last+32000,-1);
    std::fill(ends,ends+n,n-1);
    for(int i=0;i<n;i++){
        int64_t v=tokens[i];
        if(v<0||v>=32000)return 1;
        int p=last[v];
        prev[i]=p;
        if(p>=0)ends[p]=std::max(int64_t(i),int64_t(p)+64);
        last[v]=i;
    }
    return 0;
}

// Map absolute page slots into [previous window | this tile | prior sparse rows].
// First-use order replaces a sort. The direct-address scratch is reset only at
// the distinct locations used in this call.
extern "C" int pack_pages(const int64_t* selected,int* offsets,int64_t* prior,int64_t* out,int start,int n) {
    int size=0;
    if(start)for(int i=0;i<64;i++)prior[i]=start-64+i;
    for(int i=0;i<n;i++){
        for(int j=0;j<4;j++){
            int64_t p=*selected++;
            if(p>=int64_t(start)+i-65&&p>=0)return -1;
            int64_t first=(p+1)/4*4;
            for(int k=0;k<4;k++){
                int64_t slot=first+k;
                if(p<0||slot>=int64_t(start)+i-64)*out++=-1;
                else if(!start)*out++=slot;
                else if(slot>=start-64)*out++=slot-start+64;
                else {
                    if(offsets[slot]<0){
                        prior[64+size]=slot;
                        offsets[slot]=n+64+size++;
                    }
                    *out++=offsets[slot];
                }
            }
        }
    }
    for(int i=0;i<size;i++)offsets[prior[64+i]]=-1;
    return start?64+size:0;
}

// Matrix readers consume one start per page. Older pages are disjoint
// from the 64-row halo and aligned, so all four slots are contiguous.
extern "C" int pack_starts(const int64_t *selected, int *offsets, int64_t *prior,
                           int32_t *out, int start, int n) {
    if ((start & 3) || (start && start < 64))
        return -1;
    int size = 0;
    if (start)
        for (int i = 0; i < 64; ++i)
            prior[size++] = start - 64 + i;
    for (int i = 0; i < 4 * n; ++i) {
        const int p = selected[i];
        const int end = start + i / 4 - 64;
        if (p >= 0 && p >= end - 1)
            return -1;
        const int first = (p + 1) & ~3;
        if (p < 0 || first >= end)
            out[i] = -1;
        else if (!start || first >= start - 64)
            out[i] = first - start + (start ? 64 : 0);
        else {
            int &slot = offsets[first];
            if (slot < 0) {
                slot = n + size;
                for (int j = 0; j < 4; ++j)
                    prior[size++] = first + j;
            }
            out[i] = slot;
        }
    }
    for (int i = 64; i < size; i += 4)
        offsets[prior[i]] = -1;
    return size;
}

// First 32k tile. Before each group, keep exactly the live prefix in
// chronological order, then include its 512 potential producers. The
// device mask handles causality and replacements within that group.
extern "C" int initial_layout(const int64_t *tokens, const int64_t *ends, const int64_t *prev,
                              int64_t *order, int64_t *undo, bool *valid, int32_t *positions,
                              float *expires, int width) {
    constexpr int n = 32768, vocab = 32000;
    if (width < 512 || width > n || width % 64) return 1;
    int offset[vocab + 1] = {};
    for (int i = 0; i < n; ++i) {
        if (tokens[i] < 0 || tokens[i] >= vocab) return 1;
        ++offset[tokens[i] + 1];
    }
    for (int i = 1; i < vocab; ++i) offset[i] += offset[i - 1];
    for (int i = 0; i < n; ++i) {
        int j = offset[tokens[i]]++;
        order[j] = i;
        undo[i] = j;
        valid[j] = prev[i] >= 0;
    }
    int live = 0;
    for (int start = 0; start < n; start += 512) {
        int used = 0;
        for (int j = 0; j < live; ++j) {
            int p = positions[j - width];
            if (ends[p] >= start) positions[used++] = p;
        }
        if (used + 512 > width) return 1;
        for (int p = start; p < start + 512; ++p) positions[used++] = p;
        for (int j = 0; j < used; ++j) expires[j] = float(ends[positions[j]]);
        std::fill(positions + used, positions + width, 0);
        std::fill(expires + used, expires + width, -1.f);
        live = used;
        positions += width;
        expires += width;
    }
    return 0;
}
