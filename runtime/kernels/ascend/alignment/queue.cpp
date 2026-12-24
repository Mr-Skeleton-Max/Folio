#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <cstdint>
using Launch = uint32_t(*)(uint32_t, aclrtStream, void*, void*, void*, uint32_t, uint32_t);

// Schedule on the same task queue as the ATen operations producing inputs
// and consuming outputs. No device-wide synchronization or host tensor copies.
extern "C" int enqueue35(Launch fn, uint32_t blocks, void* a, void* b, void* out,
                          uint32_t tiles, uint32_t perBatch) {
    try {
        auto stream = c10_npu::getCurrentNPUStream().stream();
        auto kernel = [=]()->int {
            return fn(blocks, stream, a,b,out,tiles,perBatch);
        };
        at_npu::native::OpCommand cmd;
        cmd.Name("LedgerAlign35").SetCustomHandler(kernel).Run();
        return 0;
    } catch (const std::exception& ex) {
        fprintf(stderr, "enqueue35: %s\n", ex.what());
        return -1;
    }
}

// One framework dispatch for the complete parallel prefix tree. The two
// storage tensors are private scratch buffers and swap roles at each level.
extern "C" int enqueue_scan35(Launch fn, uint32_t blocks, void* first, void* second,
                              uint32_t rows, uint32_t heads, uint32_t levels) {
    try {
        auto stream = c10_npu::getCurrentNPUStream().stream();
        auto kernel = [=]()->int {
            void* src=first;
            void* dst=second;
            for (uint32_t i=0;i<levels;i++) {
                int status=fn(blocks,stream,src,src,dst,rows,heads<<i);
                if (status!=0) return status;
                std::swap(src,dst);
            }
            return 0;
        };
        at_npu::native::OpCommand cmd;
        cmd.Name("LedgerScan35").SetCustomHandler(kernel).Run();
        return 0;
    } catch (const std::exception& ex) {
        fprintf(stderr, "enqueue_scan35: %s\n", ex.what());
        return -1;
    }
}
