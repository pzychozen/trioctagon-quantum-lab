"""Portable bounded computational-parameter optimization; optional frameworks unnecessary."""

import argparse
import json
import signal
import threading
from pathlib import Path

from lab.computing.optimization import optimize, output_jacobian
from lab.computing.runner import configuration
from lab.computing.storage import atomic_json, read_json
from lab.program import ProgramDocument


def main():
    p = argparse.ArgumentParser()
    p.add_argument("job", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--authorize", action="store_true")
    p.add_argument("--gradient-check", action="store_true")
    args = p.parse_args()
    cancel = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: cancel.set())
    try:
        job = read_json(args.job)
        allowed = {
            "schema",
            "version",
            "architecture",
            "sources",
            "variables",
            "configuration",
            "optimizer",
        }
        if (
            set(job) - allowed
            or job.get("schema") != "trioctagon-kernel-training-job"
            or job.get("version") != 1
        ):
            raise ValueError("Unknown kernel training job.")
        doc = ProgramDocument.from_external(job["architecture"])
        config = configuration(job.get("configuration"))
        config["budget"]["authorize"] = args.authorize
        if args.gradient_check:
            if args.output.exists():
                raise ValueError("Output exists.")
            result = output_jacobian(
                doc,
                job["sources"]["training"],
                config,
                job["variables"],
                [s["initial"] for s in job["variables"]],
                args.job.parent,
            )
            atomic_json(args.output, result)
        else:
            result = optimize(
                doc,
                job["sources"],
                job["variables"],
                args.output,
                config,
                args.job.parent,
                job.get("optimizer"),
                cancel,
                args.resume,
                lambda event: print(json.dumps(event), flush=True),
            )
        print(
            json.dumps(
                dict(status=result.get("status", "completed"), output=str(args.output))
            )
        )
        return 0 if result.get("status", "completed") == "completed" else 2
    except Exception as exc:
        print(json.dumps(dict(status="rejected", error=str(exc))))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
