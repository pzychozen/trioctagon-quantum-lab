"""OS-released single-controller lock; process death cannot leave a live lock."""

import inspect
import os
import time
from contextlib import contextmanager
from functools import wraps
from pathlib import Path


@contextmanager
def output_lock(output, blocking=False):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Sibling lock permits the existing exclusive output-directory creation.
    path = output.with_name(output.name + ".controller.lock")
    with path.open("a+b") as f:
        if f.tell() == 0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        deadline = time.monotonic() + 120
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if not blocking or time.monotonic() >= deadline:
                    raise ValueError(
                        "Another controller is using this campaign output (or quota lock timed out)."
                    ) from exc
                time.sleep(0.01)
        try:
            yield
        finally:
            f.seek(0)
            if os.name == "nt":
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def single_controller(fn):
    signature = inspect.signature(fn)

    @wraps(fn)
    def locked(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        with output_lock(bound.arguments["output"]):
            return fn(*args, **kwargs)

    return locked
