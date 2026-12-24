#include <cstdint>
#include <algorithm>
#include <array>
struct Record {
    int64_t position;
    int8_t key[96],history[96],extra[56];
};
static_assert(sizeof(Record)==256);

template<int N>
int dot(const int8_t* x, const int8_t* y){
    int total=0;
    for(int i=0;i<N;i++) total+=int(x[i])*int(y[i]);
    return total;
}
// Dot products are exactly representable. Leave the learned floating-point
// mixture, softmax and distinct-page top four to the original NumPy path.
extern "C" void gather_scores(const Record* rows, const int8_t* keys,const int8_t* ask,
                             int64_t* ids,float* sims,float* hist,int n) {
    for(int q=0;q<n;q++){
        std::array<const Record*,64> order;
        int k=0;
        for(int i=0;i<64;i++)if(rows[i].position)order[k++]=rows+i;
        std::sort(order.begin(),order.begin()+k,[](const Record* a,const Record* b){
            return a->position>b->position;
        });
        for(int i=0;i<k;i++){
            auto r=order[i];
            if(i&&r->position==order[i-1]->position)continue;
            ids[i]=r->position-1;
            sims[i*3]=float(dot<96>(r->key,keys))/65536.f;
            sims[i*3+1]=float(dot<24>(r->extra,keys+96))/16384.f;
            sims[i*3+2]=float(dot<24>(r->extra+24,keys+120))/16384.f;
            hist[i]=float(dot<96>(r->history,ask))/65536.f;
        }
        rows+=64;ids+=64;sims+=192;hist+=64;keys+=144;ask+=96;
    }
}
