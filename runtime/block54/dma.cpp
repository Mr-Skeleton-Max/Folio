#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <acl/acl.h>
#include <vector>
#include <cstdint>
#include <cstdio>
// Enqueue a collection of exact byte copies in the PyTorch NPU submission queue.
// Lifetime is provided by record_stream and the caller's pinned arena.
extern "C" int copy54(const uintptr_t *triples, int count, int direction) {
    try {
        std::vector<uintptr_t> args(triples,triples+count*3);
        auto stream=c10_npu::getCurrentNPUStream().stream(false);
        auto kind=direction?ACL_MEMCPY_DEVICE_TO_HOST:ACL_MEMCPY_HOST_TO_DEVICE;
        at_npu::native::OpCommand op;
        op.Name("LedgerCopy54").SetCustomHandler([=]()->int{
            for(int i=0;i<count;i++){
                void *dst=(void*)args[i*3],*src=(void*)args[i*3+1];
                size_t n=args[i*3+2];
                auto status=aclrtMemcpyAsync(dst,n,src,n,kind,stream);
                if(status!=ACL_SUCCESS) return status;
            }
            return 0;
        }).Run();
        return 0;
    } catch(const std::exception &e) {fprintf(stderr,"copy54: %s\n",e.what());return -1;}
}
