#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <cstdint>
using Launch = uint32_t(*)(uint32_t,aclrtStream,void*,void*,void*,void*,void*,void*,void*,void*,uint32_t,uint32_t);

extern "C" int enqueue67(Launch fn, void* q,void* hot,void* cold,void* ids,void* conf,
                         void* params,void* out,void* remote,uint32_t n,uint32_t start) {
    try {
        auto stream=c10_npu::getCurrentNPUStream().stream();
        at_npu::native::OpCommand cmd;
        cmd.Name("FolioPrefill67").SetCustomHandler([=]()->int {
            return fn(40,stream,q,hot,cold,ids,conf,params,out,remote,n,start);
        }).Run();
        return 0;
    } catch (const std::exception& ex) {
        fprintf(stderr,"FolioPrefill67: %s\n",ex.what());
        return -1;
    }
}
