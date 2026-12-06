# Optional logical circuit interoperability

QK26-D exports an explicitly selected **ideal logical circuit projection**. The native architecture JSON remains the authority for geometry, positions, routing, timing, auxiliary states, costs and persistent histories. An export produces both OpenQASM 3 and a `.qasm.native.json` companion containing the bound native architecture, wire mapping, restrictions and QASM checksum. It is not a hardware compilation.

Install in a separate environment with `requirements-interop.txt`; the lightweight CPU application does not require Qiskit. This candidate tested Qiskit 2.6.3, Aer 0.18.4 and the QASM3 importer 0.6.0 on Windows.

```bat
python -B interop_cli.py export my-architecture.json circuit.qasm --logical-only
python -B tests/interop_verification.py --output ../interop-proof
```

Native Q0 is the most significant bit and maps to Qiskit wire `n-1`. Native rotations are compiled through the accepted gate implementation. The odd-parity phase has the same logical action, up to global phase, as `RZZ(-angle)`. The exporter uses standard CX/Rz/CX operations. Preparations preserve relative phase. Global phase is compared correctly for each conditional classical branch.

Supported: bound local rotations, compiled H/X/Y/Z, Phase, CX/CZ, Born measurements and same-module classical feed-forward. Each export contains one invocation. Missing/invalid required routes reject. Waits, Send/Await, disturbances, noise, forced postselection, disconnected controls and remote classical feed-forward reject explicitly. Model durations and geometry are retained in the companion, not implemented by QASM. No automatic export of a continuing session is claimed.

The independent verifier imports the emitted text with Qiskit's OpenQASM 3 importer before executing Aer. It compares 65 unitary cases against the actual accepted executor, including Bell, GHZ, reversal, Grover and random circuits, with states up to global phase and probabilities. Separate tests cover measurement frequencies, conditional reset and both native forced branches.

## Persistent matrix-product-state adapter

```bat
python -B interop_cli.py mps my-architecture.json --output mps-result.json --logical-only --repetitions 4 --ram-bytes 1073741824
python -B interop_cli.py mps my-architecture.json --output approximate.json --logical-only --threshold 0.00000001 --max-bond 8
```

This separate optional adapter retains the **complete joint MPS** between gates and invocations using Aer `save_matrix_product_state` / `set_matrix_product_state`. Local marginals do not replace entanglement. Selected one/two-module reductions and sampled measurements are supported. Observations do not require a full state vector. It is a logical projection with the same export restrictions, not a replacement for Program, geometric execution or the scalable recorder.

With threshold zero and no maximum bond, no deliberate truncation is configured; roundoff remains. A positive threshold or bond cap is explicitly marked approximate. Returned metadata includes bond dimensions, tensor bytes, the declared RAM bound, process memory, timings and Aer diagnostics. A conservative next-step estimate can reject further growth before execution. This estimate is not an OS reservation, and Aer may allocate implementation-dependent temporaries.

The test includes a 32-qubit GHZ and its reversal with bond dimension two, plus more entangled small controls and a deliberately truncated comparison against the exact CPU result. Low-bond structured capacity is not general 32-qubit capacity. Truncation can produce material error. No certified accumulated error bound is supplied; use an exact small-system reference when comparing approximations.

The optional adapter does not support the native live-checkpoint format, routing/communication timelines, forced branches, native NumPy RNG replay, geometric noise or distributed joint states. MPS sampling uses explicit Aer seeds. For an auditable full experiment, retain the native architecture and use the accepted CPU/GPU recorder. Distributed execution remains unavailable on this one-GPU machine.

Primary references: [Qiskit OpenQASM 3](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qasm3), [Aer simulation options](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.AerSimulator.html), [Aer state instructions](https://qiskit.github.io/qiskit-aer/apidocs/aer_library.html). These libraries are installed separately under their own licenses; no new application license is granted here.
