"""Post gradient copies to a private stream while the next upper graph is built."""

import torch


def finish(tape, event, pending):
    torch.npu.set_device(tape.tau.device)
    event.synchronize()
    tape.merge(pending)


def send(tape, loss, scale):
    if not hasattr(tape, "send_stream"):
        tape.send_stream = torch.npu.Stream()
    gradients = [g.to(x.device, non_blocking=True) for x, g in tape.outputs]
    tape.received += sum(g.nbytes for g in gradients)
    torch.autograd.backward(
        [loss] + [x for x, _ in tape.outputs],
        [torch.full_like(loss, scale)] + gradients,
    )
    tx = tape.send_stream
    tx.wait_stream(torch.npu.current_stream())
    pending = []
    with torch.npu.stream(tx):
        for y, d, sel, key in tape.inputs:
            if y.grad is None:
                continue
            cpu = torch.empty(y.shape, dtype=y.dtype, pin_memory=True)
            y.grad.record_stream(tx)
            cpu.copy_(y.grad, non_blocking=True)
            pending.append((cpu, d, sel, key))
            tape.sent += cpu.nbytes
        event = tx.record_event()
    tape.inputs.clear()
    tape.outputs.clear()
    tape.common.clear()
    if pending:
        tape.wait = tape.worker.submit(finish, tape, event, pending)
    if not tape.s:
        tape.worker.shutdown()
        if tape.wait:
            tape.wait.result()
        tx.synchronize()
