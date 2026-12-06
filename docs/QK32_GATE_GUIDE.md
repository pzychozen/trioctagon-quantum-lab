# Quantum gates and circuit components — v0.2-beta.2

The owner authorized publication of this QK32 implementation on 2026-12-06. The starting release is v0.2-beta.1, commit `1e80cde158aa5c902cbb1b397f7d239c632eafde`.

## Start and play

Use the existing **Launch Quantum Lab.cmd**, then open **Circuit**. The circuit editor now has categories, a third target, U parameters, adjoints, a numerical matrix dialog and reusable components. The preserved Observer and qutrit applications remain separate legacy views with their original smaller selectors.

1. Choose **Phase estimation**, targets `0,1,2`, phase turns `.25`, and **Load example**. Run. Q0/Q1 encode `01`; Q2 is the prepared eigenstate `1`.
2. Choose **QFT** and **Load example**. Select all rows, **Duplicate selected**, select the copied rows, and **Inverse selected sequence**. Run the round trip. Q0 is the most significant bit.
3. Load **Bell** with targets `0,1`. Add **Reset** on Q0 with a unique key. Run and inspect the timeline and full export. Reset measures a branch and corrects Q0, while retaining the partner's conditional state and the branch probability.
4. In Native Lab, load **H6 Chiral circuit components**. Positive native chirality selects GHZ on three logical qubits, negative selects Bell on Q0/Q1, and zero selects identity. These are classical software decisions over an actual shared quantum simulation.

**Load example** creates an initialized circuit and its declared connections. **Insert component** adds editable operations after the selected row (or at the end), using your ordered target list. It preserves existing topology and preparation. Teleportation needs directed classical links as well as quantum links; use its complete example to start. Every insertion remains bounded by the existing architecture limits.

## Conventions

Angles in gates and U parameters are multiples of pi. The QPE template parameter alone is an eigenphase in **turns**. U(theta,phi,lambda) is `Rz(phi) Ry(theta) Rz(lambda)` in matrix multiplication order, equivalent to textbook U up to one scalar phase. Chronological execution is lambda, theta, phi. Target order is controls first, then target; CSWAP uses control, exchange A, exchange B. Custom matrices use the first listed target as their most significant matrix bit, even for nonadjacent/reversed targets.

`R_axis(theta)=exp(-i theta sigma_axis/2)`. Existing H, CX and CZ compile to `-i H`, `i CX` and `-i CZ`. S/Sdg are P(+/-pi/2), T/Tdg are P(+/-pi/4), and P(theta) is diag(1,exp(i theta)) up to a whole-register scalar. CP(theta) is diag(1,1,1,exp(i theta)); it is **not** controlled Rz. All new controlled gates were checked against their complete controlled matrices, including complex coherent control inputs. We do not turn a scalar-equivalent standalone decomposition into a controlled operation without correcting the relative phase.

Adjoints reverse and negate the actual compiled primitives. Inverse sequence also reverses their chronological order. Only unconditional unitary sequences can be duplicated/inverted by these tools. Measurement, reset, communication, idle and disturbance records cannot receive an adjoint. Duplicating bound rotations duplicates their binding targets; inverse sequence rejects bound rotations until bindings are explicitly removed. Existing branch/message dependencies must remain valid when editing.

Primary convention references: [IBM CPhaseGate](https://quantum.cloud.ibm.com/docs/en/api/qiskit/1.0/qiskit.circuit.library.CPhaseGate) and [IBM circuit library](https://quantum.cloud.ibm.com/docs/en/api/qiskit/circuit_library). Local independent dense matrices and actual Qiskit/Aer executions supply the verification, rather than relying on the documentation alone.

## Costs and routes

Inspect primitives shows exact rotations, interactions, duration, control action and required pairs. Duration is **per primitive**, not per editor row. A compiled gate is capped at 256 primitives. Runtime recordings include every executed primitive and every primitive route. Existing operation budgets count editor rows; decomposition expansion is separately included in resource/storage estimates. This is modeled software cost, not physical pulse availability.

Each two-target primitive resolves exactly one declared Basic, Core or Gap route. A three-target gate uses Auto for each pair, or a route map such as `{"0-1":"c0","0-2":"c1","1-2":"c2"}`. The keys are slots in this gate's ordered target list, not global qubit numbers. CCX and CCZ require all three pairs in the delivered decomposition; CSWAP inherits those pairs. No implicit nonlocal link is created.

All routes are preflighted against a disposable policy state before the composite gate mutates its quantum state. Cyclic Gap policies advance per actual entangling primitive. An explicit fixed Gap may therefore be unsuitable for a multi-interaction gate after its first primitive; use a valid route sequence/Auto under existing policies. Missing, disabled, incompatible or ambiguous routes reject. Classical chirality routing remains policy bookkeeping, not physical rotation. Conditional false branches do not advance routes.

Reset uses an ideal Z instrument and X only for outcome 1. It retains outcome/probabilities and key for communication, including Born-sampled trajectories. A code-erasure outcome is retained, never silently repaired. Reset costs one declared instrument duration plus one X duration in the corrected branch. Reset with continuous geometric noise is explicitly unsupported; no noisy detector/instrument has been invented.

## Components and limits

QFT/inverse QFT support 1–6 ordered qubits. QPE supports 1–4 counting qubits plus a known P eigenstate, not a general arbitrary-oracle QPE compiler. Grover provides 2/3-qubit all-ones marked-state circuits, with 1/2 rounds. GHZ supports 2–20 qubits within the selected-recording/state limits. Bell, teleportation, sequential teleportation and swapping reuse existing operations and communication semantics. Arithmetic is a two-bit modular increment, reversible half adder and reversible Boolean AND. Half adder/AND require their carry/target initially zero. These are editable demonstrations, not a general arithmetic compiler.

## Custom unitary

Experimental one/two-qubit numerical matrices work on verified ideal CPU network/scalable execution. Enter JSON entries as `[real, imaginary]`; no expressions or executable code. The UI bounds imports to 32 KiB; matrices must be 2x2 or 4x4, finite and unitary with fixed infinity-norm residual at most 1e-10. Ordered targets must be distinct. Two-qubit matrices still require a declared route and advance the existing policy once. Direct CPU application is bounded to 20 qubits. GPU, Disk, MPS and encoded geometry reject Custom explicitly. No geometric control action is assigned to an arbitrary matrix. Qiskit logical export can decompose it for interchange; that does not establish a native implementation.

## Python and interchange

```python
from quantum_gates import Gate, example, describe, adjoint
from quantum_network import Architecture
from lab.network import PURE

d = example('QFT', 3)
d.gates += [adjoint(g) for g in reversed(d.gates)]
for g in d.gates: g.operation_id = ''
d.validate()
s = Architecture(d).session(backend=PURE)
s.queue()
while s.index < len(s.doc.gates): s.step()
print(s.read())
```

`quantum_gates` also exports `gates`, `insert`, `duplicate_or_reverse`, `qft`, `import_qasm`, `export_qasm` and route-aware `apply_mps`. `lab.computing.session.ScalableSession` retains existing CPU/GPU/Disk interfaces. Matrices use `matrix` real/imaginary pairs; U uses `phi` and `lam`; `adjoint` is boolean; `routes` is a pair-to-connection map. Schemas use architecture version 5 only when expanded data is present; old version 4 identities retain their original canonical form. Data-only older state checkpoints are accepted with default new gate fields. Source-bound job resumes/replays keep their strict source identity checks: run old jobs with their preserved release, or make an explicit new experiment, rather than disabling provenance validation.

Install optional `requirements-interop.txt` in the isolated environment. `interop_cli.py export architecture.json circuit.qasm --logical-only` preserves one bound ideal logical invocation, with explicit same-module feed-forward, ideal reset and measurement. Layout, timing, distributed classical communication, noise and forced branches remain authoritative only in native JSON and are rejected by this projection. Custom exports decompose to standard U/CX gates.

`interop_cli.py import circuit.qasm architecture.json` is a deliberately narrower, bounded flat-unitary import: one explicit 1–20-wire register, at most 64 KiB and 512 instructions, standard numerical gates only. Classical control, loops, custom definitions, external includes and timing are rejected before execution. It creates no links; configure topology explicitly. Not every valid OpenQASM3 program or exporter-generated custom definition is importable into the network architecture. Actual exported text is separately imported and verified through the optional Qiskit parser.

The optional MPS CLI supports compiled unitary gates, measurements, ideal reset and its existing same-module conditions. It validates executed routes and retains a joint MPS. Its own RNG, truncation settings and logical-only scope remain explicit. `apply_mps` is a small gate-level projection without distributed conditions/messages or timing; pass its returned routing state to the next call.

See [capabilities](QK32_CAPABILITIES.md) and [verification](QK32_VERIFICATION.md).
