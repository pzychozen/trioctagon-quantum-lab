"""Explicit logical-circuit projection to OpenQASM 3; optional Qiskit imports."""

import math
from pathlib import Path

from ..connections import RoutingState
from ..program import ProgramDocument, bind, initial_angles
from .storage import atomic_json, hash_file


def append_primitive(circuit, op, n):
    """Native Q0 is the most significant bit; Qiskit wire n-1 is its image."""
    qs = [n - 1 - q for q in op.targets]
    if op.kind in ("X", "Y", "Z"):
        getattr(circuit, "r" + op.kind.lower())(op.angle, qs[0])
    elif op.kind == "entangle":
        # diag(1,e^-it,e^-it,1) = exp(-it/2) RZZ(-t).
        # Classical conditional branches may have separate irrelevant global phases.
        circuit.cx(qs[0], qs[1])
        circuit.rz(-op.angle, qs[1])
        circuit.cx(qs[0], qs[1])
    elif op.kind == "dwell":
        raise ValueError(
            "Model dwell/timing is not represented by this logical export."
        )
    else:
        raise ValueError("Unsupported accepted primitive: " + op.kind)


def circuit(document, inputs=None, parameters=None, logical_only=False):
    if not logical_only:
        raise ValueError(
            "Explicit logical_only selection is required; native geometry, timing and persistent histories remain authoritative in the architecture JSON."
        )
    doc, _, _ = bind(ProgramDocument.from_network(document), inputs, parameters)
    if doc.noise != "Off" or doc.forced_outcomes or doc.disconnected_control:
        raise ValueError(
            "Noise, forced postselection and disconnected controls are unsupported in OpenQASM export."
        )
    if any(g.kind in ("Wait", "Send", "Await", "Disturb") for g in doc.gates):
        raise ValueError(
            "Timing, communication and disturbance semantics require the native runtime."
        )
    from qiskit import QuantumCircuit

    keys = [g.key for g in doc.gates if g.kind == "Measure"]
    qc = QuantumCircuit(doc.qubits, len(keys))
    key_index = {key: i for i, key in enumerate(keys)}
    measured = {}
    for q, node in enumerate(doc.node_ids):
        angles = initial_angles(doc, node)
        qc.ry(math.pi * angles["theta_pi"], doc.qubits - 1 - q)
        qc.p(math.pi * angles["phi_pi"], doc.qubits - 1 - q)
    routing = RoutingState(doc)
    for i, g in enumerate(doc.gates):
        if g.kind in ("CX", "CZ", "Phase"):
            route = routing.resolve(g, i + 1, float(i))
            routing.completed(route, i + 1, float(i + 1))
        if g.kind == "Measure":
            qc.measure(doc.qubits - 1 - g.targets[0], key_index[g.key])
            measured[g.key] = g.targets[0]
        elif g.condition_key:
            if g.condition_key not in measured or any(
                q != measured[g.condition_key] for q in g.targets
            ):
                raise ValueError(
                    "Export supports same-module feed-forward only; remote classical communication must remain native."
                )
            with qc.if_test((qc.clbits[key_index[g.condition_key]], g.condition_value)):
                for op in g.compile(doc.qubits):
                    append_primitive(qc, op, doc.qubits)
        else:
            for op in g.compile(doc.qubits):
                append_primitive(qc, op, doc.qubits)
    receipt = dict(
        schema="trioctagon-logical-export/1",
        architecture=doc.external(),
        architecture_sha256=doc.identity(),
        wire_mapping={f"Q{q}": f"q[{doc.qubits - 1 - q}]" for q in range(doc.qubits)},
        measurement_bits=key_index,
        scope="One explicitly bound ideal logical invocation. Classical per-branch global phase is unobservable. Layout, routes, model duration, costs, auxiliary state and persistent history remain native metadata; not physical gate availability.",
        restrictions=[
            "No waits, communication, disturbance, noise or forced branches.",
            "Only same-module classical feed-forward.",
            "No persistence across exported invocations.",
        ],
    )
    return qc, receipt


def export_qasm(document, destination, **kwargs):
    from qiskit import qasm3

    path = Path(destination)
    meta = path.with_suffix(path.suffix + ".native.json")
    if path.exists() or meta.exists():
        raise ValueError("Export destination exists.")
    qc, receipt = circuit(document, **kwargs)
    text = qasm3.dumps(qc)
    # Import the actual interchange representation, not a second hand transcript.
    qasm3.loads(text)
    path.write_text(text, encoding="utf-8")
    receipt["qasm_sha256"] = hash_file(path)
    atomic_json(meta, receipt)
    return receipt
