// A single PyTorch NPU queue entry for the entire three-layer U4 SWA stack.
// The ACLNN kernels and the existing Ascend C local46 kernel share a stream.
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <aclnnop/aclnn_mm.h>
#include <aclnnop/aclnn_rms_norm.h>
#include <aclnnop/aclnn_add_rms_norm.h>
#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_swi_glu.h>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace {
using Launch=uint32_t(*)(uint32_t,aclrtStream,void*,void*,void*,uint32_t,uint32_t);
using Ptr=uint16_t*;
constexpr uint64_t capacity=20*1024*1024;
struct Tensor {
    aclTensor* p;
    Tensor(void* data,int64_t n,int64_t d,bool transpose=false,aclDataType type=ACL_BF16) {
        int64_t dims[]={n,d},storage[]={transpose?d:n,transpose?n:d};
        int64_t strides[]={transpose?1:d,transpose?n:1};
        int off=n==0;
        p=aclCreateTensor(dims+off,2-off,type,strides+off,0,ACL_FORMAT_ND,storage+off,2-off,data);
        if(!p)throw std::runtime_error("aclCreateTensor");
    }
    Tensor(const Tensor&)=delete;
    ~Tensor(){aclDestroyTensor(p);}
};
void check(int code,const char* name){
    if(code!=0)throw std::runtime_error(std::string(name)+" returned "+std::to_string(code));
}
struct Chain {
    aclrtStream stream;
    void* work;
    Ptr stat;
    aclScalar* alpha;
    Chain(aclrtStream s,void* ws,Ptr r):stream(s),work(ws),stat(r){
        float one=1.f;
        alpha=aclCreateScalar(&one,ACL_FLOAT);
        if(!alpha)throw std::runtime_error("aclCreateScalar");
    }
    ~Chain(){aclDestroyScalar(alpha);}
    template<typename Setup,typename Execute,typename... Args>
    void submit(const char* name, Setup prepare,Execute execute,Args... args){
        uint64_t bytes=0;
        aclOpExecutor* plan=nullptr;
        check(prepare(args...,&bytes,&plan),name);
        if(bytes>capacity)throw std::runtime_error(std::string(name)+" workspace too large: "+std::to_string(bytes));
        check(execute(work,bytes,plan,stream),name);
    }
    void mm(Ptr x,Ptr w,Ptr out,int n,int m){
        Tensor a(x,1,n),b(w,n,m,true),z(out,1,m);
        submit("mm",aclnnMmGetWorkspaceSize,aclnnMm,a.p,b.p,z.p,int8_t(0));
    }
    void rms(Ptr x,Ptr w,Ptr out,int n=1,int d=256){
        Tensor a(x,n,d),g(w,0,d),z(out,n,d),r(stat,n,1,false,ACL_FLOAT);
        submit("rms",aclnnRmsNormGetWorkspaceSize,aclnnRmsNorm,a.p,g.p,1.e-6,z.p,r.p);
    }
    void plus(Ptr x,Ptr y,Ptr out){
        Tensor a(x,1,256),b(y,1,256),z(out,1,256);
        submit("add",aclnnAddGetWorkspaceSize,aclnnAdd,a.p,b.p,alpha,z.p);
    }
    void addnorm(Ptr x,Ptr y,Ptr g,Ptr sum,Ptr normed){
        Tensor a(x,1,256),b(y,1,256),w(g,0,256),z(normed,1,256),r(stat,1,1,false,ACL_FLOAT),c(sum,1,256);
        submit("add_rms",aclnnAddRmsNormGetWorkspaceSize,aclnnAddRmsNorm,a.p,b.p,w.p,1.e-6,z.p,r.p,c.p);
    }
    void glu(Ptr x,Ptr y){
        Tensor a(x,1,1408),b(y,1,704);
        submit("swiglu",aclnnSwiGluGetWorkspaceSize,aclnnSwiGlu,a.p,int64_t(-1),b.p);
    }
    void copy(Ptr dst,Ptr src,size_t count){
        check(aclrtMemcpyAsync(dst,2*count,src,2*count,ACL_MEMCPY_DEVICE_TO_DEVICE,stream),"copy");
    }
};
struct Batch {
    Launch window;
    Ptr input,pos,scale,result,buf;
    void* workspace;
    // Each layer owns attn, qkv, q, k, out, ffn, gate, down and its mutable K/V.
    std::array<Ptr,27> layers;
    int fuse;
    int operator()(aclrtStream s)const{
        try{
            Chain op(s,workspace,buf+7936);
            auto normed=buf,qkv=buf+256,packed=buf+1024,read=buf+2304;
            auto tmp=buf+2560,skip=buf+2816,gate=buf+3072,act=buf+4608;
            op.copy(packed+768,pos,128);
            op.copy(packed+896,scale,320);
            Ptr x=input;
            op.rms(x,layers[0],normed);
            for(int i=0;i<3;i++){
                const auto w=layers.data()+9*i;
                op.mm(normed,w[1],qkv,256,768);
                op.rms(qkv,w[2],packed,4,64);
                op.rms(qkv+256,w[3],packed+256,4,64);
                op.copy(packed+512,qkv+512,256);
                check(window(4,s,packed,w[8],read,4,0),"local46");
                op.mm(read,w[4],tmp,256,256);
                if(fuse)op.addnorm(x,tmp,w[5],skip,normed);
                else{op.plus(x,tmp,skip);op.rms(skip,w[5],normed);}
                op.mm(normed,w[6],gate,256,1408);
                op.glu(gate,act);
                op.mm(act,w[7],tmp,704,256);
                x=i==2?result:buf+5632+256*i;
                if(i<2 && fuse)op.addnorm(skip,tmp,w[9],x,normed);
                else{
                    op.plus(skip,tmp,x);
                    if(i<2)op.rms(x,w[9],normed);
                }
            }
            return 0;
        }catch(const std::exception& e){fprintf(stderr,"stack47: %s\n",e.what());return -1;}
    }
};
}
extern "C" int stack47(Launch window,Ptr x,Ptr pos,Ptr scale,Ptr result,Ptr buf,void* workspace,Ptr* layers,int fuse){
    try{
        Batch batch{window,x,pos,scale,result,buf,workspace,{},fuse};
        std::copy(layers,layers+27,batch.layers.begin());
        auto s=c10_npu::getCurrentNPUStream().stream();
        at_npu::native::OpCommand cmd;
        cmd.Name("LedgerSWA47").SetCustomHandler([batch,s](){return batch(s);}).Run();
        return 0;
    }catch(const std::exception& e){fprintf(stderr,"queue47: %s\n",e.what());return -1;}
}
