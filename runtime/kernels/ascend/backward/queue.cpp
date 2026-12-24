#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <cstdint>
using Launch = uint32_t(*)(uint32_t, aclrtStream, void*, void*, void*, void*, void*, uint32_t, uint32_t);

// Schedule on the same task queue as the ATen operations producing inputs
// and consuming outputs. No device-wide synchronization or host tensor copies.
extern "C" int enqueue57(Launch fn, uint32_t blocks, void* a, void* b, void* c, void* d, void* out,
                          uint32_t tiles, uint32_t perBatch) {
    try {
        auto stream = c10_npu::getCurrentNPUStream().stream();
        auto kernel = [=]()->int {
            return fn(blocks, stream, a,b,c,d,out,tiles,perBatch);
        };
        at_npu::native::OpCommand cmd;
        cmd.Name("LedgerScatter57").SetCustomHandler(kernel).Run();
        return 0;
    } catch (const std::exception& ex) {
        fprintf(stderr, "enqueue57: %s\n", ex.what());
        return -1;
    }
}

