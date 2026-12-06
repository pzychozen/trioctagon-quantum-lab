"""Regression of the independently reported QK26-C integrity defects."""

import argparse
import shutil
import sys
from unittest.mock import patch
from types import SimpleNamespace
import stat
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from computing_cli import execute_job, load_job
from lab.computing.distribution import distribution_files
from lab.computing.host_resources import linux_effective
from lab.computing.locking import output_lock
from lab.computing.runner import run_sequence, verify_stream
from lab.computing.storage import (
    atomic_json,
    read_json,
    recover_index,
    directory_bytes,
)
from lab.research_examples import architecture


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    checks = []

    def check(name, condition=True):
        assert condition, name
        checks.append(name)
        print("PASS", name, flush=True)

    def reject(name, fn):
        try:
            fn()
        except (ValueError, OSError):
            check(name)
            return
        raise AssertionError(name + " unexpectedly accepted")

    class Transient:
        def stat(self):
            raise FileNotFoundError('SQLite removed its temporary journal')
    class Retained:
        def stat(self):
            return SimpleNamespace(st_mode=stat.S_IFREG, st_size=123)
    with patch.object(Path, 'rglob', return_value=iter([Transient(), Retained()])):
        check('Quota scan tolerates a deleted SQLite journal', directory_bytes(out)==123)

    data = out / "data.csv"
    data.write_text("signal\n0.2\n0.4\n", encoding="utf-8")
    spec = dict(kind="csv", path="data.csv", input_columns={"signal": "signal"})
    doc = architecture("Interacting reservoir")
    cfg = {"profile": "Streaming", "budget": {"record_chunk_bytes": 4096}}
    r = run_sequence(doc, spec, out / "original", cfg, out)
    check("Original completes", r["status"] == "completed")
    check(
        "Exact-source replay",
        verify_stream(out / "original", out / "replay", out)["exact_source_bytes"],
    )
    data.write_bytes(data.read_bytes() + b"\n")
    reject(
        "Changed CSV bytes rejected even with identical rows",
        lambda: verify_stream(out / "original", out / "bad-replay", out),
    )
    check(
        "Explicit numerical-equivalence mode labels changed bytes",
        not verify_stream(
            out / "original", out / "equivalent", out, numerical_equivalence=True
        )["exact_source_bytes"],
    )
    data.write_bytes(data.read_bytes()[:-1])
    for field in ("architecture", "configuration"):
        dst = out / ("tamper-" + field)
        shutil.copytree(out / "original", dst)
        job = read_json(dst / "job.json")
        if field == "architecture":
            job[field]["execution"]["seed"] += 1
        else:
            job[field]["repetitions"] = 2
        atomic_json(dst / "job.json", job)
        reject(
            field + " tampering rejected",
            lambda: verify_stream(dst, out / ("replay-" + field), out),
        )
    for kind in ("head", "middle", "tail"):
        dst = out / ("missing-" + kind)
        shutil.copytree(out / "original", dst)
        chunks = sorted((dst / "records").glob("*.meta.json"))
        index = {"head": 0, "middle": len(chunks) // 2, "tail": -1}[kind]
        chunks[index].unlink()
        reject(
            "Missing " + kind + " chunk rejected",
            lambda: verify_stream(dst, out / ("replay-missing-" + kind), out),
        )
    dst = out / "rolled-back"
    shutil.copytree(out / "original", dst)
    commit = read_json(dst / "records/commit.json")
    commit.update(chunks=0, events=0, tail_sha256="")
    atomic_json(dst / "records/commit.json", commit)
    reject(
        "Rolled-back commit cannot pass completion replay",
        lambda: verify_stream(dst, out / "rollback-replay", out),
    )
    dst = out / "torn-tail"
    shutil.copytree(out / "original/records", dst)
    (dst / "chunk-99999999.jsonl").write_text("unfinished\n")
    (dst / "chunk-99999999.pending").write_text("partial")
    rec = recover_index(dst)
    check(
        "Uncommitted tails explicitly reported and preserved",
        len(rec["uncommitted_files_preserved"]) == 2
        and rec["events"] == r["recording"]["events"],
    )
    duplicate = out / "duplicate.json"
    duplicate.write_text('{"x":1,"x":2}')
    reject("Duplicate JSON keys rejected", lambda: read_json(duplicate))
    configuration = {
        "profile": "Training",
        "budget": {"authorize": True, "warning_bytes": 1},
    }
    job = out / "untrusted.json"
    atomic_json(
        job,
        dict(
            schema="trioctagon-computing-job",
            version=1,
            action="sequence",
            architecture=doc.external(),
            source=spec,
            configuration=configuration,
        ),
    )
    check(
        "Imported authorization stripped",
        not load_job(job)["configuration"]["budget"]["authorize"],
    )
    reject(
        "Imported authorization cannot suppress local warning",
        lambda: execute_job(job, out / "unauthorized"),
    )
    check(
        "Explicit current-user authorization works",
        execute_job(job, out / "authorized", authorize=True)["status"] == "completed",
    )
    with output_lock(out / "locked"):
        reject(
            "Concurrent controller rejected",
            lambda: output_lock_attempt(out / "locked"),
        )
    output_lock_attempt(out / "locked")
    check("Released controller can restart")
    files = distribution_files(ROOT)
    check(
        "Extensionless original Apache license included",
        files["legacy/authorities/native/LICENSE"]
        == (ROOT / "legacy/authorities/native/LICENSE").read_bytes(),
    )
    fake = out / "linux"

    def put(name, value):
        p = fake / name.lstrip("/")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(value), encoding="utf-8")

    put("/proc/self/cgroup", "0::/team/job\n")
    put("/proc/self/mountinfo", "1 0 0:1 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n")
    for name, value in {
        "team/memory.max": 1024**3,
        "team/memory.current": 768 * 1024**2,
        "team/job/memory.max": "max",
        "team/cpu.max": "150000 100000",
        "team/job/cpu.max": "max 100000",
        "team/cpuset.cpus.effective": "0-3",
    }.items():
        put("/sys/fs/cgroup/" + name, value)
    host = dict(total=64 * 1024**3, available=48 * 1024**3)
    eff = linux_effective(host, fake, affinity=[0, 1, 2, 3, 4, 5])
    check(
        "Cgroup v2 ancestor capacity and fractional CPU quota",
        eff["total"] == 1024**3
        and eff["available"] == 256 * 1024**2
        and eff["effective_cpu_cores"] == 1.5
        and eff["affinity_cpus"] == [0, 1, 2, 3],
    )
    put("/proc/self/cgroup", "3:memory:/container\n2:cpu,cpuacct:/container\n")
    put(
        "/proc/self/mountinfo",
        "1 0 0:1 / /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n2 0 0:2 / /sys/fs/cgroup/cpu rw - cgroup cgroup rw,cpu,cpuacct\n",
    )
    put("/sys/fs/cgroup/memory/container/memory.limit_in_bytes", 512 * 1024**2)
    put("/sys/fs/cgroup/memory/container/memory.usage_in_bytes", 400 * 1024**2)
    put("/sys/fs/cgroup/cpu/container/cpu.cfs_quota_us", 50000)
    put("/sys/fs/cgroup/cpu/container/cpu.cfs_period_us", 100000)
    eff = linux_effective(host, fake, affinity=[0, 1])
    check(
        "Cgroup v1 capacity",
        eff["available"] == 112 * 1024**2 and eff["effective_cpu_cores"] == 0.5,
    )
    eff = linux_effective(
        host,
        fake,
        affinity=[0],
        address_limit=128 * 1024**2,
        virtual_bytes=100 * 1024**2,
    )
    check(
        "Address/data limits and affinity further constrain capacity",
        eff["available"] == 28 * 1024**2 and eff["effective_cpu_cores"] == 0.5,
    )
    atomic_json(
        out / "SUMMARY.json",
        dict(
            passed=True,
            checks=checks,
            scope="Windows execution plus Linux cgroup fixtures; not a live Linux-server claim.",
        ),
    )


def output_lock_attempt(path):
    with output_lock(path):
        pass


if __name__ == "__main__":
    main()
