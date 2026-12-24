import sys, os
from functools import partial
from stack import setup
from task import corpus
import scale55
from engine57 import backward_stream
from engine55 import BALANCED
from replay import log

setup(int(sys.argv[1]))
tr = corpus("../train")
for task in sys.argv[2:]:
    mode, n, c, steps, offset, *tail = task.split("/")
    policy = (*BALANCED[:-1], int(tail[0]) if tail else 1)
    log(plan=mode, offset=int(offset))
    scale55.backward_stream = partial(backward_stream, mode=mode)

    if os.environ.get("LEDGER_PAIR"):
        from pair56 import pair

        scale55.backward_stream = pair(scale55.backward_stream)
    scale55.test(
        tr, int(n), int(c), int(steps), "_".join(map(str, policy)), int(offset)
    )
log(done=True)
