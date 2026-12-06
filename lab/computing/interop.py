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
        circuit.global_phase -= op.angle / 2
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

    keys = [g.key for g in doc.gates if g.kind in ("Measure","Reset")]
    qc = QuantumCircuit(doc.qubits, len(keys))
    key_index = {key: i for i, key in enumerate(keys)}
    measured = {}
    for q, node in enumerate(doc.node_ids):
        angles = initial_angles(doc, node)
        qc.ry(math.pi * angles["theta_pi"], doc.qubits - 1 - q)
        qc.p(math.pi * angles["phi_pi"], doc.qubits - 1 - q)
    routing = RoutingState(doc)
    for i, g in enumerate(doc.gates):
        from ..composite import preflight
        from ..gate_catalog import custom_matrix
        _,routing,_=preflight(doc,g,routing,i+1,float(i))
        def append_gate():
            if g.kind=='Custom':qc.unitary(custom_matrix(g),[doc.qubits-1-q for q in reversed(g.targets)])
            else:
                for op in g.compile(doc.qubits):append_primitive(qc,op,doc.qubits)
        if g.kind in ("Measure","Reset"):
            qc.measure(doc.qubits - 1 - g.targets[0], key_index[g.key])
            measured[g.key] = g.targets[0]
            if g.kind=='Reset':
                with qc.if_test((qc.clbits[key_index[g.key]],1)):qc.x(doc.qubits-1-g.targets[0])
        elif g.condition_key:
            if g.condition_key not in measured or any(
                q != measured[g.condition_key] for q in g.targets
            ):
                raise ValueError(
                    "Export supports same-module feed-forward only; remote classical communication must remain native."
                )
            with qc.if_test((qc.clbits[key_index[g.condition_key]], g.condition_value)):
                append_gate()
        else:
            append_gate()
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
    if any(g.kind=='Custom' for g in document.gates):
        from qiskit import transpile
        qc=transpile(qc,basis_gates=['u','cx'],optimization_level=0)
    text = qasm3.dumps(qc)
    # Import the actual interchange representation, not a second hand transcript.
    qasm3.loads(text)
    path.write_text(text, encoding="utf-8")
    receipt["qasm_sha256"] = hash_file(path)
    atomic_json(meta, receipt)
    return receipt


def import_qasm(source):
    """Explicit bounded logical-only import. No network layout is inferred.

    Reject measurement/control flow/timing: their distributed communication
    semantics cannot be reconstructed from a standalone QASM circuit.
    """
    from qiskit import qasm3
    from ..network import NetworkGate as G
    from ..program_examples import blank
    if not isinstance(source,str) or len(source.encode('utf-8'))>65536:raise ValueError('QASM import is bounded to 64 KiB.')
    # Exclude repetition and external definitions before the optional parser allocates.
    import re
    clean=re.sub(r'//[^\n]*|/\*.*?\*/','',source,flags=re.S)
    if re.search(r'\b(for|while|defcal|extern|array|gate|def|if|switch|bit|int|uint|float|bool|measure|reset)\b',clean):raise ValueError('QASM import accepts bounded flat ideal gate statements only.')
    if re.search(r'include\s+"(?!stdgates\.inc")',clean):raise ValueError('Only the standard gate include is supported.')
    declarations=re.findall(r'qubit\s*\[\s*(\d+)\s*\]',clean)
    if len(declarations)!=1 or len(re.findall(r'\bqubit\b',clean))!=1 or not 1<=int(declarations[0])<=20:raise ValueError('Use one explicit qubit register with 1–20 wires.')
    if clean.count(';')>1024:raise ValueError('QASM statement budget exceeded.')
    qc=qasm3.loads(source)
    if qc.num_clbits or len(qc.data)>512:raise ValueError('Only up to 512 ideal unitary statements; no classical bits.')
    mapping={'h':'H','x':'X','y':'Y','z':'Z','s':'S','sdg':'Sdg','t':'T','tdg':'Tdg','p':'P','rx':'Rx','ry':'Ry','rz':'Rz','cx':'CX','cz':'CZ','swap':'SWAP','ch':'CH','crx':'CRx','cry':'CRy','crz':'CRz','cp':'CP','ccx':'CCX','ccz':'CCZ','cswap':'CSWAP','U':'U','u':'U'}
    d=blank(qc.num_qubits,'Imported logical QASM');d.recording_profile='Selected' if d.qubits>6 else 'Full';d.max_operations=512 if d.qubits>6 else 160
    for item in qc.data:
        op=item.operation
        if op.name not in mapping:raise ValueError('Unsupported QASM operation: '+op.name)
        params=[float(x)/math.pi for x in op.params];kind=mapping[op.name];g=G(kind,tuple(qc.num_qubits-1-qc.find_bit(q).index for q in item.qubits),angle=params[0] if params else .5)
        if kind=='U':g.phi,g.lam=params[1:]
        d.gates.append(g)
    d.notes='Imported logical-only circuit; all quantum links remain absent. Explicitly configure topology before execution. QASM global phase may differ by an unobservable scalar.'
    return d.validate()
