#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#ifdef FOLIO_POSIX
using aio_context_t = unsigned long;
#else
#include <linux/aio_abi.h>
#endif

extern "C" int scatter_io(aio_context_t,int,uint8_t*,const int64_t*,const int64_t*,int,int);

namespace {
constexpr int WIDTH=81920, PAGE=4096, MAXN=512, LAG=66;
struct Record {
    int64_t position;  // anchor + 1, zero is an empty slot
    int8_t key[96],history[96],extra[56];
};
struct Entry {
    int64_t local,history;
    Record record;
};
struct Weights {
    float query[3][96],sim[3][3],bias[3],threshold;
};
static_assert(sizeof(Record)==256 && sizeof(Entry)==272 && sizeof(Weights)==301*4);

inline int8_t quant(float x){
    return int8_t(std::clamp(std::nearbyint(256.f*x),-127.f,127.f));
}
inline int bits(const float *x){
    int mask=0;
    for(int i=0;i<14;i++)mask|=int(x[i+48]>=0)<<i;
    return mask;
}
inline float norm24(const float* x){
    float a[8]={};
    for(int i=0;i<24;i++)a[i%8]+=x[i]*x[i];
    float b=((a[0]+a[1])+(a[2]+a[3]))+((a[4]+a[5])+(a[6]+a[7]));
    return std::max(std::sqrt(b),1e-12f);
}
inline void prepare(Entry& e,const float* key,const float* hist,const int32_t* coeff,int64_t pos){
    auto& r=e.record;
    r.position=pos+1;
    int hash=0;
    for(int i=0;i<96;i++){
        r.key[i]=quant(key[i]);
        r.history[i]=quant(hist[i]);
        hash+=quant(key[192+i])*coeff[i];
    }
    for(int band=0;band<2;band++){
        const float* x=key+168+band*96;
        float d=norm24(x);
        for(int i=0;i<24;i++)r.extra[24*band+i]=quant((x[i]/d)*.5f);
    }
    std::memset(r.extra+48,0,8);
    e.local=(hash%WIDTH+WIDTH)%WIDTH;
    e.history=bits(hist);
}
template<int N>
inline int dot(const int8_t* x,const int8_t* y){
    int sum=0;
    for(int i=0;i<N;i++)sum+=int(x[i])*int(y[i]);
    return sum;
}
struct Pick {
    int64_t position;
    float score,loc,logit;
};
// Keep the strongest representative per physical page. Equal scores prefer
// the newest anchor. Confidence still normalizes over every distinct anchor.
inline void insert(Pick* best,Pick x){
    int end=3;
    for(int i=0;i<4;i++){
        if(best[i].position && (best[i].position/4==x.position/4)){
            if(x.score<=best[i].score)return;
            end=i;break;
        }
    }
    if(x.score<=best[end].score)return;
    while(end>0 && x.score>best[end-1].score){
        best[end]=best[end-1]; --end;
    }
    best[end]=x;
}
inline void rank(const Record* const* buckets,const Record& query,const float* ask,
                 const Weights& w,int64_t* chosen,float* conf){
    const Record* order[64];
    int count=0;
    for(int b=0;b<4;b++){
        for(int j=0;j<16;j++){
            const Record* r=buckets[b]+j;
            if(r->position)order[count++]=r;
        }
    }
    std::sort(order,order+count,[](const Record* a,const Record* b){
        return a->position>b->position;
    });
    int8_t aq[96];
    float prior[3],features[96];
    for(int i=0;i<96;i++){
        aq[i]=quant(ask[i]);
        features[i]=float(aq[i])/256;
    }
    for(int band=0;band<3;band++){
        float acc[8]={};
        for(int i=0;i<96;i++)acc[i%8]+=w.query[band][i]*features[i];
        prior[band]=w.bias[band]+(((acc[0]+acc[1])+(acc[2]+acc[3]))+
                                 ((acc[4]+acc[5])+(acc[6]+acc[7])));
    }
    Pick best[4];
    for(auto &x:best)x={0,-1e4f,0,0};
    float logits[64],maximum=-1e4f;
    int n=0;
    for(int j=0;j<count;j++){
        auto& r=*order[j];
        if(j && r.position==order[j-1]->position)continue;
        float l=dot<96>(r.key,query.key)/65536.f;
        float a=dot<24>(r.extra,query.extra)/16384.f;
        float b=dot<24>(r.extra+24,query.extra+24)/16384.f;
        float h=dot<96>(r.history,aq)/65536.f;
        float mix[3];
        for(int i=0;i<3;i++){
            auto s=w.sim[i];
            mix[i]=prior[i]+((l*s[0]+a*s[1])+b*s[2]);
        }
        float top=std::max({mix[0],mix[1],mix[2]});
        for(auto& x:mix)x=std::exp(x-top);
        float d=mix[0]+mix[1]+mix[2];
        float loc=l*(mix[0]/d)+a*(mix[1]/d)+b*(mix[2]/d);
        float z=18.f*(h-w.threshold);
        float logit=48.f*loc+(std::max(z,0.f)+std::log1p(std::exp(-std::abs(z))));
        logits[n++]=logit;
        maximum=std::max(maximum,logit);
        insert(best,{r.position,4.f*loc+h,loc,logit});
    }
    float sum=0;
    for(int j=0;j<n;j++)sum+=std::exp(logits[j]-maximum);
    float logsum=n?std::log(sum):0;
    for(int i=0;i<4;i++){
        chosen[i]=best[i].position-1;
        conf[i]=best[i].position?(best[i].logit-maximum-logsum)+24.f*(best[i].loc-1.f):0;
    }
}
template<class T>
inline int unique(T* a,int n){
    std::sort(a,a+n);
    return int(std::unique(a,a+n)-a);
}
}

extern "C" int fetch69(aio_context_t ctx,int kvfd,int64_t t,int n,uint8_t* arena,
        const int64_t* chosen,uint8_t* out){
    if(n<1||n>MAXN||t<0)return -22;
    int64_t live[4*MAXN];
    int nk=0;
    for(int i=0;i<n;i++){
        for(int h=0;h<4;h++){
            int64_t id=chosen[i*4+h];
            if(id>t+i-LAG && id>=0)return -22;
            if(id>=0 && (id+1)/4<t/4)live[nk++]=(id+1)/4;
        }
    }
    {
        nk=unique(live,nk);
        auto kv=arena+3072*PAGE;
        int rc=scatter_io(ctx,kvfd,kv,live,nullptr,nk,0);
        if(rc)return rc;
        for(int i=0;i<4*n;i++){
            if(chosen[i]<0)continue;
            int64_t p=(chosen[i]+1)/4;
            if(p<t/4){
                auto idx=std::lower_bound(live,live+nk,p)-live;
                std::memcpy(out+i*PAGE,kv+idx*PAGE,PAGE);
            }
        }
    }
    return nk;
}

// One call per block and tile. Index pages are fetched once. Applying a write
// immediately before its query avoids materializing 512 x 4 page snapshots.
extern "C" int index69(aio_context_t ctx,int fd,int kvfd,int64_t t,int n,
        const float* key,int ks,const float* hist,int hs,const float* ask,int qs,
        const int32_t* coeff,const Weights* w,uint8_t* arena,uint8_t* cursor,
        uint8_t* lanes,Entry* queue,int64_t* dirty,int64_t* slots,int64_t* counts,
        int64_t* chosen,float* conf,uint8_t* out){
    if(n<1||n>MAXN||t<0)return -22;
    int pending=int(std::min<int64_t>(t,LAG));
    int writes=std::max(0,pending+n-LAG);
    int64_t pages[6*MAXN],live[6*MAXN],dest[6*MAXN],wp[MAXN][2];
    int64_t reads[MAXN][4];
    int np=0,nd=0,nl=0;
    for(int i=0;i<n;i++){
        auto& q=queue[pending+i];
        prepare(q,key+i*ks,hist+i*hs,coeff,t+i);
        if(ask){
            for(int j=0;j<3;j++)pages[np++]=reads[i][j]=q.local+j*WIDTH;
            pages[np++]=reads[i][3]=3*WIDTH+bits(ask+i*qs);
        }
    }
    for(int i=0;i<writes;i++){
        auto& q=queue[i];
        auto& lane=lanes[q.local];
        pages[np++]=dirty[nd++]=wp[i][0]=lane*WIDTH+q.local;
        pages[np++]=dirty[nd++]=wp[i][1]=3*WIDTH+q.history;
        lane=(lane+1)%3;
    }
    nd=unique(dirty,nd);
    np=unique(pages,np);
    for(int i=0;i<np;i++){
        if(cursor[pages[i]]){
            live[nl]=pages[i];dest[nl++]=i;
        }else std::memset(arena+PAGE*i,0,PAGE);
    }
    int rc=scatter_io(ctx,fd,arena,live,dest,nl,0);
    if(rc)return rc;
    auto slot=[&](int64_t p){return std::lower_bound(pages,pages+np,p)-pages;};
    auto page=[&](int64_t p){return reinterpret_cast<Record*>(arena+slot(p)*PAGE);};
    for(int i=0;i<nd;i++)slots[i]=slot(dirty[i]);
    int nk=0;
    for(int i=0;i<n;i++){
        int j=i-(n-writes);
        if(j>=0){
            for(auto p:wp[j]){
                auto& c=cursor[p];
                int off=c%16;
                page(p)[off]=queue[j].record;
                c=off+1;
            }
        }
        if(!ask)continue;
        const Record* banks[4];
        for(int h=0;h<4;h++)banks[h]=page(reads[i][h]);
        // A null selection buffer requests four chronological snapshots per query.
        if(!chosen){
            for(int h=0;h<4;h++)std::memcpy(out+(4*i+h)*PAGE,banks[h],PAGE);
            continue;
        }
        rank(banks,queue[pending+i].record,ask+i*qs,*w,chosen+i*4,conf+i*4);
    }
    if(ask && chosen){
        nk=fetch69(ctx,kvfd,t,n,arena,chosen,out);
        if(nk<0)return nk;
    }
    counts[0]=nl;counts[1]=nk;counts[2]=nd;
    return 0;
}
