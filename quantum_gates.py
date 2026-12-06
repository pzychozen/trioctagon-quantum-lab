"""QK32 public API: declarative gates, editable templates and bounded interop."""
from lab.network import NetworkGate as Gate
from lab.gate_catalog import CATEGORIES,adjoint,describe,custom_matrix
from lab.circuit_library import gates,example,insert,duplicate_or_reverse,qft
from lab.computing.interop import import_qasm,export_qasm

def apply_mps(adapter,document,gate,routing=None,number=1):
    """Explicit ideal MPS projection with all primitive routes checked first.

    Returned routing must be passed to the next call. This small projection does
    not replace the distributed runtime: no messages, conditions or forced branches.
    """
    from lab.composite import preflight
    from lab.connections import RoutingState
    if gate.kind in ('Custom','Send','Await','Wait','Disturb') or gate.condition_key or document.forced_outcomes:raise ValueError('MPS gate projection excludes custom matrices, communication, timing, conditions and forced branches.')
    ops,trial,records=preflight(document,gate,routing or RoutingState(document),number,0.)
    outcome=None
    if gate.kind in ('Reset','Measure'):
        outcome,probabilities=adapter.measure(gate.targets[0])
        if gate.kind=='Reset' and outcome=='1':ops=Gate('X',gate.targets).compile(document.qubits)
    for op in ops:adapter.primitive(op)
    return trial,dict(outcome=outcome,routes=records,primitives=len(ops),scope='Ideal MPS projection; no distributed communication or model timing.')
