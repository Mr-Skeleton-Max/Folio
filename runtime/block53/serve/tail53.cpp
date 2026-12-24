// Reuse the exact tensor descriptors, scratch allocation and ACLNN wrappers.
#include "../../block47/ascend/stack47.cpp"
extern "C" int tail53(Ptr x,Ptr y,Ptr out,Ptr buf,void* ws,Ptr* pointers,int mode){
    try{
        std::array<Ptr,9> w;
        std::copy(pointers,pointers+9,w.begin());
        auto s=c10_npu::getCurrentNPUStream().stream();
        at_npu::native::OpCommand op;
        op.Name("LedgerTail53").SetCustomHandler([=]()->int{
            try{
                Chain chain(s,ws,buf+8000);
                Ptr normed=buf,tmp=buf+256,skip=buf+512,gate=buf+768,act=gate+1408;
                if(mode==0){
                    chain.rms(x,w[0],normed);
                    chain.mm(normed,w[1],tmp,256,768);
                    chain.rms(tmp,w[2],out,4,64);
                    chain.rms(tmp+256,w[3],out+256,4,64);
                    chain.copy(out+512,tmp+512,256);
                }else{
                    chain.mm(y,w[4],tmp,256,256);
                    chain.plus(x,tmp,skip);
                    chain.rms(skip,w[5],normed);
                    chain.mm(normed,w[6],gate,256,1408);
                    chain.glu(gate,act);
                    chain.mm(act,w[7],tmp,704,256);
                    chain.plus(skip,tmp,out);
                    if(mode==2)chain.rms(out,w[8],out+256);
                }
                return 0;
            }catch(const std::exception &e){
                fprintf(stderr,"LedgerTail53: %s\n",e.what());return -1;
            }
        }).Run();
        return 0;
    }catch(const std::exception& e){fprintf(stderr,"queue53: %s\n",e.what());return -1;}
}
