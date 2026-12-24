"""Run the original uninterrupted PG-19 stream with separate prefill peaks."""

import sys

import prefill66
import prefill69
import serve

original = prefill66.Stream66.prefill


def measured(self, ids):
    original(self, ids)
    if self.t + 256 in [2**i for i in range(13, 21)]:
        serve.emit(
            prefill=self.t,
            allocated=serve.torch.npu.max_memory_allocated() / 2**20,
            reserved=serve.torch.npu.max_memory_reserved() / 2**20,
        )


if __name__ == "__main__":
    prefill66.Stream66.prefill = measured
    serve.disk_engine = prefill69.disk_engine
    serve.run(0, "folio", "speed", int(sys.argv[1]))
