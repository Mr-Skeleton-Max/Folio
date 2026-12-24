import sys
import serve, prefill66, measure69, engine71

close = prefill66.Stream66.close


def finish(self):
    try:
        if self.t > 2048:
            serve.emit(
                sessions=[
                    dict(
                        t=u.directory.t,
                        issued=u.directory.read_batches,
                        queries=u.directory.read_slots,
                        io=u.store.io,
                    )
                    for u in (self.a, self.b)
                ]
            )
    finally:
        close(self)


def bench(factory, k):
    prefill66.Stream66.prefill = measure69.measured
    prefill66.Stream66.close = finish
    serve.disk_engine = factory
    serve.run(0, "folio", "speed", k)


if __name__ == "__main__":
    bench(engine71.disk_engine, int(sys.argv[1]))
