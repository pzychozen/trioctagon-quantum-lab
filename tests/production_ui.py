"""Actual Tk worker/dialog authorization behavior, without enormous allocations."""

import argparse
import json
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab.computing.storage import atomic_json, read_json
from lab.ui_computing import ComputingLab


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    root = tk.Tk()
    root.withdraw()
    app = ComputingLab(root)
    checks = {}
    owner = threading.get_ident()

    def ready():
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            root.update()
            time.sleep(0.004)
            if not any(
                (
                    app.compute_future,
                    app.research_future,
                    app.future,
                    app.pending_init,
                    app.trace_future,
                )
            ):
                return
        raise TimeoutError(app.compute_status.get())

    def check(name, test):
        checks[name] = bool(test)
        assert test, name

    try:
        ready()
        app.load_research_architecture()
        ready()
        b = json.loads(app.compute_budget.get("1.0", "end"))
        b["warning_bytes"] = 1
        b["authorize"] = True
        app.compute_budget.delete("1.0", "end")
        app.compute_budget.insert("1.0", json.dumps(b))
        app.compute_authorize.set(False)
        app.compute_storage.set(str(out / "declined"))
        calls = []

        def decline(title, text, **kwargs):
            calls.append(
                dict(title=title, text=text, main_thread=threading.get_ident() == owner)
            )
            return False

        with patch("lab.ui_computing.messagebox.askyesno", decline):
            app.run_compute()
            ready()
        check(
            "Imported budget flag cannot replace local authorization",
            len(calls) == 1 and "RAM" in calls[0]["text"],
        )
        check("Warning dialog runs on Tk main thread", calls[0]["main_thread"])
        check(
            "Declining allocates no experiment",
            not app.compute_last.exists() and "declined" in app.compute_status.get(),
        )
        app.compute_storage.set(str(out / "authorized"))
        with patch("lab.ui_computing.messagebox.askyesno", return_value=True) as ask:
            app.run_compute()
            ready()
        check(
            "Current-user confirmation retries the declared workload",
            ask.call_count == 1 and app.compute_result["status"] == "completed",
        )
        job = out / "saved.json"
        app.compute_authorize.set(True)
        with patch(
            "lab.ui_computing.filedialog.asksaveasfilename", return_value=str(job)
        ):
            app.save_compute_job()
        check(
            "Saved job does not carry warning authorization",
            not read_json(job)["configuration"]["budget"]["authorize"],
        )
        b["ram_bytes"] = 1024 * 1024
        b["chunk_bytes"] = 4096
        b["record_chunk_bytes"] = 4096
        app.compute_budget.delete("1.0", "end")
        app.compute_budget.insert("1.0", json.dumps(b))
        app.compute_storage.set(str(out / "impossible"))
        with patch("lab.ui_computing.messagebox.askyesno", return_value=True) as ask:
            app.run_compute()
            ready()
        check(
            "Impossible allocation rejects despite authorization",
            ask.call_count == 0
            and "RAM" in app.compute_status.get()
            and not app.compute_last.exists(),
        )
        atomic_json(
            out / "SUMMARY.json",
            dict(
                passed=True,
                checks=checks,
                scope="Real Tk callbacks/worker with controlled responses to the actual dialog API; native pointer confirmation is separate.",
            ),
        )
    finally:
        app.close()


if __name__ == "__main__":
    main()
