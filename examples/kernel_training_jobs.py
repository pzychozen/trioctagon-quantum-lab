"""Reproducible small engineering task, separate train/validation/held-out inputs."""

import argparse
import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from lab.computing.storage import atomic_json
from lab.program_examples import example


def make(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(262606)
    sources = {}
    for name, size in [("training", 24), ("validation", 13), ("held_out", 17)]:
        with (out / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["sequence", "signal", "target"])
            for i in range(size):
                x = float(rng.uniform(-0.24, 0.24))
                w.writerow([f"{name}-{i:04}", x, math.cos(math.pi * (1.3 * x + 0.28))])
        sources[name] = dict(
            kind="csv",
            path=name + ".csv",
            input_columns={"signal": "signal"},
            target_columns={"target": "target"},
            sequence_column="sequence",
        )
    job = dict(
        schema="trioctagon-kernel-training-job",
        version=1,
        architecture=example("Trainable rotation").external(),
        sources=sources,
        variables=[
            dict(kind="parameter", name="rotation", min=-0.8, max=0.8, initial=-0.15),
            dict(kind="input_scale", name="signal", min=0.5, max=1.7, initial=0.7),
        ],
        configuration=dict(
            profile="Training",
            features=["z"],
            budget=dict(max_candidates=64, max_operations=1000000),
        ),
        optimizer=dict(
            method="pattern",
            iterations=8,
            max_evaluations=48,
            step=0.2,
            fit_readout=True,
            ridge=0.001,
        ),
    )
    atomic_json(out / "kernel-job.json", job)
    return job


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    make(a.output)
