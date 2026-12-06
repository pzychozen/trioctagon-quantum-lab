"""Extended executions, real child-process death, corrupt writes and bounded pressure."""

import argparse
import csv
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from lab.computing.campaign import run_campaign
from lab.computing.resources import (
    Budget,
    ResourceError,
    estimate,
    gpu_devices,
    process_memory,
)
from lab.computing.runner import run_sequence, verify_stream
from lab.computing.state import StateVector
from lab.computing.storage import (
    DiskBudget,
    Journal,
    atomic_json,
    load_checkpoint,
    read_json,
    recover_index,
    save_checkpoint,
)
from lab.engine import rt
from lab.program_examples import blank
from lab.research_examples import architecture


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gpu", action="store_true")
    a = p.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    checks = []

    def check(name, condition=True, **detail):
        assert condition, name
        checks.append(dict(name=name, passed=True, **detail))
        atomic_json(out / "CHECKS.json", checks)
        print("PASS", name, flush=True)

    def reject(name, fn):
        try:
            fn()
        except (ValueError, OSError):
            check(name)
            return
        raise AssertionError(name + " unexpectedly accepted")

    with (out / "long.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["signal"])
        for i in range(10000):
            writer.writerow([0.2 * np.sin(i * 0.13)])
    source = dict(kind="csv", path="long.csv", input_columns={"signal": "signal"})
    doc = architecture("Interacting reservoir")
    c = dict(
        profile="Training",
        budget=dict(
            checkpoint_every=256, progress_every=128, record_chunk_bytes=262144
        ),
    )
    plan = estimate(doc, 10000, c)
    start = time.perf_counter()
    full = run_sequence(doc, source, out / "long", c, out)
    check(
        "10000-row persistent sequence / 50000 editor operations",
        full["status"] == "completed"
        and full["completed_operations"] == 50000
        and full["last_response"]["invocations"] == 10000,
        estimate=plan,
        resources=full["resources"],
        recording=full["recording"],
        wall_seconds=time.perf_counter() - start,
    )
    # Kill only the child interpreter launched by this test, never an existing application.
    crash_c = {
        **c,
        "budget": {**c["budget"], "checkpoint_every": 32, "progress_every": 16},
    }
    job = out / "crash-job.json"
    atomic_json(
        job,
        dict(
            schema="trioctagon-computing-job",
            version=1,
            action="sequence",
            architecture=doc.external(),
            source=source,
            configuration=crash_c,
        ),
    )
    with (
        (out / "child.stdout.txt").open("w") as stdout,
        (out / "child.stderr.txt").open("w") as stderr,
    ):
        child = subprocess.Popen(
            [
                sys.executable,
                "-B",
                str(ROOT / "computing_cli.py"),
                "execute",
                str(job),
                "--output",
                str(out / "crashed"),
                "--quiet",
            ],
            cwd=ROOT,
            stdout=stdout,
            stderr=stderr,
        )
        deadline = time.monotonic() + 60
        observed = None
        while time.monotonic() < deadline and child.poll() is None:
            try:
                progress = read_json(out / "crashed/progress.json")
                if (
                    progress["completed"] >= 64
                    and (out / "crashed/checkpoint/latest.json").exists()
                ):
                    observed = progress
                    break
            except (OSError, ValueError):
                pass
            time.sleep(0.02)
        if child.poll() is None:
            child.kill()
        child.wait(timeout=20)
    check(
        "Actual abrupt process death after a committed checkpoint",
        observed is not None and child.returncode != 0,
        progress_rows=None if observed is None else observed["completed"],
        exit_code=child.returncode,
    )
    interrupted = recover_index(out / "crashed/records")
    check(
        "Committed journal recovers after process death",
        interrupted["events"] > 0,
        recovery=interrupted,
    )
    # Multiple cancellations preserve exact continuation and immutable parent attempts.
    previous = out / "crashed"
    attempts = []
    for attempt in range(2):
        stop = threading.Event()
        checkpoint, _ = load_checkpoint(previous / "checkpoint")
        threshold = checkpoint["metadata"]["cursor"] + 48

        def progress(event, threshold=threshold):
            if event["completed"] >= threshold:
                stop.set()

        path = out / f"resume-{attempt}"
        part = run_sequence(doc, source, path, crash_c, out, stop, progress, previous)
        check(f"Repeated resume cancellation {attempt}", part["status"] == "cancelled")
        attempts.append(part["completed_rows"])
        previous = path
    final = run_sequence(doc, source, out / "recovered", crash_c, out, resume=previous)
    check(
        "Recovered sequence completes without resetting shared state",
        final["status"] == "completed"
        and final["last_response"] == full["last_response"],
        attempt_rows=attempts,
        resources=final["resources"],
    )
    replay = verify_stream(out / "recovered", out / "recovery-replay", out)
    check(
        "Recovered complete chronological evidence replays",
        replay["passed"],
        replay=replay,
    )
    # Interrupted state writes leave the previous latest pointer intact and are not overwritten.
    checkpoint_dir = out / "write-failure"
    checkpoint_dir.mkdir()
    disk = DiskBudget(checkpoint_dir, Budget())
    state = StateVector(4)
    state.initialize(blank(4, "checkpoint"))
    receipt = save_checkpoint(
        checkpoint_dir / "checkpoint", state, {"position": 0}, disk
    )
    original_export = state.export

    def broken(path):
        Path(path).write_bytes(b"interrupted")
        raise OSError("Injected interruption during vector write")

    state.export = broken
    reject(
        "Interrupted checkpoint save rejects",
        lambda: save_checkpoint(
            checkpoint_dir / "checkpoint", state, {"position": 1}, disk
        ),
    )
    metadata, _ = load_checkpoint(checkpoint_dir / "checkpoint")
    check(
        "Previous committed checkpoint survives a torn write",
        metadata["metadata"]["position"] == 0,
    )
    state.export = original_export
    new = save_checkpoint(checkpoint_dir / "checkpoint", state, {"position": 2}, disk)
    check(
        "Subsequent checkpoint skips and preserves the orphan",
        new["generation"] == 2
        and (checkpoint_dir / "checkpoint/state-00000001.bin").read_bytes()
        == b"interrupted",
    )
    state.close()
    # Shared quota accounts other workers/attempts before a chunk can commit.
    shared = out / "quota"
    shared.mkdir()
    j = Journal(shared / "run/records", Budget())
    j.disk.root = shared / "run"
    j.disk.shared_scope = {"root": str(shared), "bytes": 100000}
    (shared / "retained.bin").write_bytes(b"X" * 50000)
    j.append({"kind": "test", "data": "x" * 30000})
    reject("Aggregate quota rejects another committed chunk", j.flush)
    try:
        j.close()
    except ResourceError:
        pass
    check(
        "Quota exhaustion leaves no false completion marker",
        not (shared / "run/result.json").exists(),
    )
    # Modest actual pressure plus hard preallocation rejection, without exhausting owner hardware.
    pressure = np.ones(32 * 1024**2, dtype=np.float64)
    state = StateVector(18)
    state.initialize(blank(18, "CPU pressure"))
    state.primitive(rt.Operation("Y", (0,), 0.2))
    check(
        "Actual bounded CPU pressure retains a normalized joint state",
        abs(state.norm() - 1) < 1e-12,
        pressure_bytes=pressure.nbytes,
        process_memory=process_memory(),
    )
    state.close()
    del pressure
    reject(
        "RAM pressure budget rejects before allocating a large state",
        lambda: estimate(
            blank(24, "reject"), 1, {"budget": {"ram_bytes": 128 * 1024**2}}
        ),
    )
    # Independent worker control uses a shorter slice but real streams and complete states.
    short = dict(
        kind="inline",
        rows=[
            dict(
                sequence="worker", inputs={"signal": float(0.1 * np.cos(i))}, targets={}
            )
            for i in range(1200)
        ],
    )
    c2 = {
        "profile": "Training",
        "workers": 2,
        "budget": {"checkpoint_every": 256, "record_chunk_bytes": 262144},
    }
    workers = run_campaign(doc, short, out / "cpu-workers", c2, jobs=[{}, {}, {}, {}])
    check(
        "Four independent CPU jobs / two processes",
        workers["status"] == "completed",
        summary=workers,
    )
    if a.gpu:
        import cupy as cp

        before = gpu_devices()
        reservation = cp.ones(32 * 1024**2, dtype=cp.float64)
        cp.cuda.get_current_stream().synchronize()
        during = gpu_devices()
        state = StateVector(20, "GPU")
        state.initialize(blank(20, "GPU pressure"))
        state.primitive(rt.Operation("Y", (0,), 0.6))
        state.primitive(rt.Operation("entangle", (0, 19), 0.4))
        check(
            "Actual RTX 4090 pressure and gate execution",
            abs(state.norm() - 1) < 2e-12,
            pressure_bytes=reservation.nbytes,
            before=before,
            during=during,
            state=state.metrics(),
        )
        state.close()
        del reservation
        cp.get_default_memory_pool().free_all_blocks()
        reject(
            "VRAM budget rejects before oversized execution",
            lambda: estimate(
                blank(24, "reject GPU"),
                1,
                {"device": "GPU", "budget": {"vram_bytes": 128 * 1024**2}},
            ),
        )
        gpu_config = {**c2, "device": "GPU", "gpu_ids": [0]}
        jobs = run_campaign(doc, short, out / "gpu-workers", gpu_config, jobs=[{}, {}])
        check(
            "Two concurrent actual GPU workers on the RTX 4090",
            jobs["status"] == "completed",
            summary=jobs,
        )
    atomic_json(
        out / "SUMMARY.json",
        dict(
            passed=True,
            checks=checks,
            gpu=a.gpu,
            scope="Windows; one physical RTX 4090 when --gpu. Bounded pressure, not intentional system/VRAM exhaustion. No Linux or multi-device claim.",
        ),
    )
    print("PRODUCTION STRESS PASSED", len(checks), flush=True)


if __name__ == "__main__":
    main()
