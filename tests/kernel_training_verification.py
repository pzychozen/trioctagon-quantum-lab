"""Shared/repeated parameter gradients, bounded fitting and portable inference."""

import argparse
import copy
import subprocess
import sys
import threading
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from examples.kernel_training_jobs import make
from lab.computing.optimization import configured, optimize, output_jacobian, responses
from lab.computing.storage import atomic_json, read_json
from lab.computing.training import export_deployment, infer
from lab.network import NetworkGate
from lab.program_examples import blank
from lab.program_examples import spec as binding


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    checks = []

    def check(name, value=True, **details):
        assert value, name
        checks.append(dict(name=name, passed=True, **details))
        atomic_json(out / "CHECKS.json", checks)
        print("PASS", name, flush=True)

    d = blank(2, "Shared parameters and interactions")
    d.add_connection("Basic", *d.node_ids)
    d.gates = [
        NetworkGate("H", (1,)),
        NetworkGate("Ry", (0,)),
        NetworkGate("Rz", (0,)),
        NetworkGate("Ry", (0,)),
        NetworkGate("Phase", (0, 1)),
    ]
    d.validate()
    d.inputs = {
        "signal": binding(
            0, -1, 1, [dict(kind="angle", operation=d.gates[1].operation_id)]
        )
    }
    d.parameters_bindings = {
        "shared": binding(
            0.17,
            -1,
            1,
            [dict(kind="angle", operation=d.gates[k].operation_id) for k in (2, 3)],
        ),
        "interaction": binding(
            -0.12, -1, 1, [dict(kind="angle", operation=d.gates[4].operation_id)]
        ),
    }
    d.outputs = {
        "z": dict(kind="bloch", nodes=[d.node_ids[0]], axis="Z"),
        "xx": dict(kind="correlation", nodes=d.node_ids, axis="XX"),
    }
    d.validate()
    source = dict(
        kind="inline",
        rows=[
            dict(sequence="continuous", inputs={"signal": v}, targets={})
            for v in (0.08, -0.12, 0.2)
        ],
    )
    spec = [
        dict(kind=k, name=n, min=lo, max=hi, initial=x)
        for k, n, lo, hi, x in [
            ("parameter", "shared", -0.8, 0.8, 0.17),
            ("parameter", "interaction", -0.8, 0.8, -0.12),
            ("input_scale", "signal", 0.5, 1.5, 1.0),
        ]
    ]
    x = np.array([s["initial"] for s in spec])
    config = {"profile": "Training", "repetitions": 2}
    shift = output_jacobian(d, source, config, spec, x)
    numerical = np.zeros_like(shift["jacobian"])
    for j in range(len(x)):
        a = x.copy()
        b = x.copy()
        a[j] -= 1e-6
        b[j] += 1e-6

        def values(v):
            return np.array(
                [
                    [r[k] for k in d.outputs]
                    for _, r in responses(d, source, configured(config, spec, v))
                ]
            )

        numerical[:, :, j] = (values(b) - values(a)) / (2e-6)
    error = float(np.max(abs(numerical - shift["jacobian"])))
    check(
        "Occurrence shift matches independent finite differences across shared/repeated/persistent parameters",
        error < 2e-7,
        error=error,
        occurrences=shift["occurrences"],
        evaluations=shift["evaluations"],
    )
    naive = x.copy()
    naive[0] += 0.5
    plus = values(naive)
    naive[0] -= 1
    minus = values(naive)
    wrong = np.pi / 2 * (plus - minus)
    check(
        "Naive shared-binding shift is demonstrably wrong",
        np.max(abs(wrong - shift["jacobian"][:, :, 0])) > 0.1,
    )
    measured = copy.deepcopy(d)
    measured.gates.append(NetworkGate("Measure", (0,), key="m"))
    measured.validate()
    try:
        output_jacobian(measured, source, config, spec, x)
    except ValueError:
        check("Analytic shift rejects measurement-dependent objectives")
    else:
        raise AssertionError("Measurement gradient incorrectly accepted")
    data = out / "inputs"
    job = make(data)
    doc = __import__(
        "lab.program", fromlist=["ProgramDocument"]
    ).ProgramDocument.from_external(job["architecture"])
    stop = threading.Event()

    def cancel(event):
        if event["evaluations"] >= 4:
            stop.set()

    first = optimize(
        doc,
        job["sources"],
        job["variables"],
        out / "resumed",
        job["configuration"],
        data,
        job["optimizer"],
        stop,
        progress=cancel,
    )
    check(
        "Kernel fitting cancellation checkpoints completed evaluations",
        first["status"] == "cancelled",
    )
    result = optimize(
        doc,
        job["sources"],
        job["variables"],
        out / "resumed",
        job["configuration"],
        data,
        job["optimizer"],
        resume=True,
    )
    full = optimize(
        doc,
        job["sources"],
        job["variables"],
        out / "full",
        job["configuration"],
        data,
        job["optimizer"],
    )
    check(
        "Resumed optimization matches uninterrupted selection",
        result["best"] == full["best"] and result["held_out"] == full["held_out"],
        best=result["best"],
        held_out=result["held_out"]["metrics"],
    )
    import json
    import sqlite3

    db = sqlite3.connect(out / "full/evaluations.sqlite3")
    initial = json.loads(
        db.execute("SELECT result FROM evaluations ORDER BY rowid LIMIT 1").fetchone()[
            0
        ]
    )
    db.close()
    check(
        "Bounded multi-parameter fitting improves this constructed task",
        full["best"]["validation_mse"] < initial["validation"]["metrics"]["mse"],
        initial_validation=initial["validation"]["metrics"]["mse"],
        selected_validation=full["best"]["validation_mse"],
    )
    fd = {
        **job["optimizer"],
        "method": "finite-difference",
        "iterations": 4,
        "max_evaluations": 32,
        "fit_readout": False,
        "objective": {"output": "z", "target": "target"},
        "step": 0.1,
    }
    f = optimize(
        doc,
        job["sources"],
        job["variables"],
        out / "finite-difference",
        job["configuration"],
        data,
        fd,
    )
    check(
        "Finite-difference optimization executes with bounds",
        f["status"] == "completed"
        and all(
            s["min"] <= v <= s["max"] for s, v in zip(job["variables"], f["best"]["x"])
        ),
        result=f["best"],
    )
    deployment = out / "deployment.zip"
    receipt = export_deployment(out / "full/model.json", deployment)
    with zipfile.ZipFile(deployment) as z:
        z.extractall(out / "deployment")
    testsource = {
        "kind": "inline",
        "rows": [{"sequence": "new", "inputs": {"signal": 0.13}, "targets": {}}],
    }
    atomic_json(out / "new-input.json", testsource)
    expected = infer(out / "full/model.json", testsource, out / "expected")
    data.rename(out / "hidden-training-data")
    (out / "full").rename(out / "hidden-training-campaign")
    process = subprocess.run(
        [
            sys.executable,
            "-B",
            "computing_cli.py",
            "infer",
            "model.json",
            str(out / "new-input.json"),
            "--output",
            str(out / "detached-inference"),
        ],
        cwd=out / "deployment",
        capture_output=True,
        text=True,
    )
    (out / "deployment.stdout.txt").write_text(process.stdout, encoding="utf-8")
    (out / "deployment.stderr.txt").write_text(process.stderr, encoding="utf-8")
    assert process.returncode == 0, process.stderr + process.stdout
    actual = read_json(out / "detached-inference/result.json")
    check(
        "Encoded trained model infers without original data or training campaign",
        np.allclose(
            actual["last_response"]["readout"]["effective"],
            expected["last_response"]["readout"]["effective"],
            atol=1e-12,
        ),
        deployment=receipt,
    )
    atomic_json(
        out / "SUMMARY.json",
        dict(
            passed=True,
            checks=checks,
            qualification="Constructed engineering task and derivative verification, not learning superiority. Existing negative benchmarks remain inherited.",
        ),
    )


if __name__ == "__main__":
    main()
