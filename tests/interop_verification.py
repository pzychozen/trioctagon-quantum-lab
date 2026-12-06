"""Actual OpenQASM import/Aer comparison, including branch and MPS controls."""

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from qiskit import qasm3, transpile
from qiskit_aer import AerSimulator

from lab.computing.interop import circuit, export_qasm
from lab.computing.mps import AerMPS
from lab.computing.state import StateVector
from lab.computing.storage import atomic_json
from lab.engine import example as circuit_example
from lab.network import NetworkGate
from lab.program_examples import blank


def document(n, gates, name):
    d = blank(n, name)
    d.recording_profile = "Selected"
    d.max_operations = 512
    for i in range(n):
        for j in range(i + 1, n):
            d.add_connection("Basic", d.node_ids[i], d.node_ids[j])
    d.gates = [NetworkGate(**asdict(g)) for g in gates]
    return d.validate()


def aligned(a, b):
    overlap = np.vdot(a, b)
    phase = overlap / abs(overlap) if abs(overlap) > 1e-14 else 1
    return float(np.max(np.abs(a - b / phase)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    backend = AerSimulator(method="statevector", max_parallel_threads=1)
    rng = np.random.default_rng(2606)
    cases = []
    for name in ("Bell", "GHZ", "Entanglement reversal", "Grover 00", "Grover 11"):
        d = circuit_example(name)
        cases.append(document(d.qubits, d.gates, name))
    for n in range(1, 6):
        for sample in range(12):
            gates = []
            for _ in range(16):
                if n > 1 and rng.random() < 0.4:
                    q = tuple(map(int, rng.choice(n, 2, replace=False)))
                    gates.append(
                        NetworkGate("Phase", q, angle=float(rng.uniform(-1, 1)))
                    )
                else:
                    gates.append(
                        NetworkGate(
                            str(rng.choice(["Rx", "Ry", "Rz"])),
                            (int(rng.integers(n)),),
                            angle=float(rng.uniform(-1, 1)),
                        )
                    )
            d = document(n, gates, f"random-{n}-{sample}")
            d.initial_states = {
                node: dict(
                    theta_pi=float(rng.uniform(0, 1)), phi_pi=float(rng.uniform(-1, 1))
                )
                for node in d.node_ids
            }
            cases.append(d)
    rows = []
    for i, d in enumerate(cases):
        path = out / f"circuit-{i:03}.qasm"
        export_qasm(d, path, logical_only=True)
        qc = qasm3.loads(path.read_text())
        qc.save_statevector()
        result = backend.run(transpile(qc, backend), seed_simulator=11).result()
        actual = np.asarray(result.get_statevector())
        s = StateVector(d.qubits)
        s.initialize(d)
        for g in d.gates:
            for op in g.compile(d.qubits):
                s.primitive(op)
        reference = s.read(0, s.size)
        error = aligned(reference, actual)
        assert error < 3e-11, (d.name, error)
        np.testing.assert_allclose(abs(actual) ** 2, abs(reference) ** 2, atol=3e-11)
        m = AerMPS(d)
        for g in d.gates:
            for op in g.compile(d.qubits):
                m.primitive(op)
        pairs = [(0,)] if d.qubits == 1 else [(0,), (d.qubits - 1,), (0, d.qubits - 1)]
        errors = [float(np.max(abs(m.reduced(q) - s.reduced(q)))) for q in pairs]
        assert max(errors) < 3e-10, (d.name, errors)
        rows.append(
            dict(
                name=d.name,
                qubits=d.qubits,
                state_error=error,
                mps_reduction_error=max(errors),
                max_bond=max(m.metrics()["bond_dimensions"] or [1]),
            )
        )
        s.close()
        m.close()
    d = document(
        1,
        [
            NetworkGate("H", (0,)),
            NetworkGate("Measure", (0,), key="m"),
            NetworkGate("X", (0,), condition_key="m"),
        ],
        "conditional reset",
    )
    path = out / "conditional.qasm"
    export_qasm(d, path, logical_only=True)
    qc = qasm3.loads(path.read_text())
    qc.save_statevector(pershot=True)
    result = backend.run(
        transpile(qc, backend), shots=2048, memory=True, seed_simulator=222
    ).result()
    counts = result.get_counts()
    assert set(counts) == {"0", "1"} and abs(counts["1"] / 2048 - 0.5) < 0.06
    for state in result.data(0)["statevector"]:
        assert abs(np.asarray(state)[1]) < 2e-12
    from lab.computing.session import ScalableSession

    for value in ("0", "1"):
        d.forced_outcomes = {"m": value}
        s = ScalableSession(d, {"profile": "Training"})
        s.queue()
        while s.position < len(s.current["gates"]):
            s.step()
        assert (
            abs(s.state.reduced((0,))[0, 0] - 1) < 1e-12
            and abs(s.branch_probability - 0.5) < 1e-12
        )
        s.close()
    d.forced_outcomes = {}
    m = AerMPS(d)
    m.primitive(d.gates[0].compile(1)[0])
    m.primitive(d.gates[0].compile(1)[1])
    outcome, weights = m.measure(0)
    if outcome == "1":
        m.primitive(d.gates[2].compile(1)[0])
    assert abs(m.reduced((0,))[0, 0] - 1) < 1e-12
    m.close()
    # 32-qubit GHZ demonstrates only low-bond structured capacity.
    large = blank(32, "Structured 32-qubit GHZ")
    large.recording_profile = "Selected"
    large.max_operations = 512
    large.selected_modules = [0, 31]
    for q in range(31):
        large.add_connection("Basic", large.node_ids[q], large.node_ids[q + 1])
    large.gates = [NetworkGate("H", (0,))] + [
        NetworkGate("CX", (q, q + 1)) for q in range(31)
    ]
    large.validate()
    m = AerMPS(large)
    for g in large.gates:
        for op in g.compile(32):
            m.primitive(op)
    rho = m.reduced((0, 31))
    np.testing.assert_allclose(np.diag(rho), [0.5, 0, 0, 0.5], atol=2e-10)
    structured = m.metrics()
    assert max(structured["bond_dimensions"]) <= 2
    for g in reversed(large.gates):
        for op in reversed(g.compile(32)):
            from lab.engine import rt

            m.primitive(rt.Operation(op.kind, op.targets, -op.angle, op.duration))
    assert abs(m.reduced((0,))[0, 0] - 1) < 2e-10
    m.close()
    # Stronger entanglement control: shallow random local layers on eight qubits.
    d = blank(8, "Entangled MPS control")
    d.recording_profile = "Selected"
    d.max_operations = 512
    d.gates = []
    for layer in range(10):
        d.gates.extend(
            NetworkGate("Ry", (q,), angle=float(rng.uniform(-1, 1))) for q in range(8)
        )
        d.gates.extend(
            NetworkGate("Phase", (q, q + 1), angle=float(rng.uniform(0.2, 0.8)))
            for q in range(layer % 2, 7, 2)
        )
    s = StateVector(8)
    s.initialize(d)
    exact = AerMPS(d)
    approx = AerMPS(d, threshold=1e-8, max_bond=2)
    for g in d.gates:
        for op in g.compile(8):
            s.primitive(op)
            exact.primitive(op)
            approx.primitive(op)
    exact_error = float(np.max(abs(exact.reduced((2, 5)) - s.reduced((2, 5)))))
    approx_error = float(np.max(abs(approx.reduced((2, 5)) - s.reduced((2, 5)))))
    assert exact_error < 1e-9 and approx_error > 1e-5
    controls = dict(
        exact=exact.metrics(),
        approximate=approx.metrics(),
        selected_pair_error_exact=exact_error,
        selected_pair_error_approximate=approx_error,
    )
    s.close()
    exact.close()
    approx.close()
    reject = 0
    for gate in (NetworkGate("Wait", ()), NetworkGate("Disturb", (0,))):
        bad = document(1, [gate], "unsupported")
        try:
            circuit(bad, logical_only=True)
        except ValueError:
            reject += 1
    assert reject == 2
    atomic_json(
        out / "SUMMARY.json",
        dict(
            passed=True,
            unitary_cases=rows,
            measurement_counts=counts,
            forced_native_branches=2,
            conditional_mps=True,
            structured_32_qubit=structured,
            entangled_control=controls,
            unsupported_rejections=reject,
            scope="Independent Aer execution of actual exported/imported OpenQASM 3; native accepted executor comparison. Persistent MPS exact/approximate scope explicit. No physical hardware or arbitrary 32-qubit capacity claim.",
        ),
    )
    print(
        "INTEROP PASSED",
        len(rows),
        "unitary cases plus measurement, persistent MPS and truncation controls",
        flush=True,
    )


if __name__ == "__main__":
    main()
