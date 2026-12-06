# QK26-D production-readiness report

Prepared 2026-12-06 for GPT review and owner testing. The isolated production-oriented research candidate implements the required reliability fixes and optional interoperability extensions. It is not a production security certification or a publication authorization.

## Preserved authority and changes

Accepted QK26-C archive SHA-256: `a8a6165be0cf147a6305d22db11dbb22b669e4341a152d53f8eeda042012df65`. All 220 baseline members and 27 scientific source identities were checked. The original archive/extraction, earlier launchers, repositories and torment package environment remain unchanged. Candidate-specific engineering edits are listed in `provenance/PRODUCTION_BASELINE.json`. No Git writes, cloud provisioning, kernel mathematics or Brainvision integration occurred.

Compact deployment now uses a reviewed explicit inventory and independently verifies every archive member, including `legacy/authorities/native/LICENSE`. No new license grant was applied. The lightweight distribution contains source and compact evidence; optional dependencies, private diagnostics, environments and original development archives are separate.

Exact replay binds original source bytes, architecture/configuration, initialization and deterministic events. A changed CSV newline now rejects unless explicitly requesting numerical equivalence; that option cannot relax architecture/configuration checks. Version-2 committed journals detect missing heads/middles/tails, completion rollback and checkpoint-lineage changes. Torn uncommitted files remain evidence. Historical version-1 recordings keep their QK26-C runtime.

Linux detection accounts for cgroup v1/v2 hierarchy, CPU quota/cpuset, affinity and address/data limits. Shared campaign quota writes serialize; retained resume attempts and checkpoint temporaries count toward storage. Independent campaign controllers reject conflicts. Resource estimates remain estimates, not operating-system reservations. Current-user GUI confirmation and CLI `--authorize` are required above the configurable threshold (default 16 GiB); imported flags cannot grant permission. Impossible allocations still reject.

## Trainable computation and interchange

Bounded pattern search and finite differences tune accepted rotations/interactions and input scale/offset, optionally refitting the existing train-only QR readout. Validation selects candidates and held-out data is evaluated after selection. Continuous fitting is separate from existing discrete routing/architecture searches. Cancellation/resume retains completed objective values; an interrupted individual objective reruns.

The occurrence-wise parameter-shift output Jacobian agrees with independent finite differences to 3.34e-10, across 24 shared/repeated/persistent occurrences (49 evaluations). A naive single shift of a shared parameter is demonstrably wrong. Measurement-dependent analytic gradients reject; finite differences remain sample-path estimates, not an unbiased stochastic-gradient claim. A constructed calibration task improves validation MSE from 0.02847 to 0.00008169; this is not learning superiority. The conventional delayed-XOR negative result remains preserved.

Actual OpenQASM 3 export/import and Qiskit Aer comparison passed 65 ideal unitary cases: local rotations, interactions, Bell/GHZ, reversal and 60 random circuits with one to five qubits. Maximum phase-aligned state error was 7.42e-14. Conditional measurement/reset was compared through 2,048 shots, native forced branches and MPS collapse. Unsupported noise, delays and communication reject. Every export requires explicit logical projection and retains a bound native sidecar; geometry, timing and persistent sessions remain native authorities.

The optional Aer MPS adapter retains the complete joint MPS across operations/invocations and observes local/pair states without replacing entanglement by marginals. A 32-qubit GHZ/reversal required bond dimension two. An eight-qubit entangled control had exact selected-pair error 1.36e-11; a deliberately capped approximation had error 0.1583. This materially incorrect truncated result is retained. No arbitrary 32-qubit capacity or certified accumulated truncation bound is claimed. MPS is separate from native checkpoint/recorder, timing/routing and geometric noise. PyTorch/PennyLane bridges are documented patterns, not supplied or executed framework plugins.

## Verification

All required final tests passed from disposable extractions:

| Suite | Result |
|---|---:|
| Inherited application tests | 105 passed, sockets denied |
| Complete accepted UI, research, replay, demos and external examples | Passed |
| CPU/Disk/GPU adapter comparisons | 42 passed |
| Computing jobs / CLI / boundary recovery | 33 / 17 / 5 passed |
| Computing Tk / resource-confirmation Tk | 13 / 6 passed |
| New integrity/resource regressions | 22 passed |
| Training/gradient/deployment workflows | 8 passed |
| Production stress | 18 passed |
| Native Windows confirmation + RTX 4090 execution | 48 rows / 96 operations passed |
| Preserved scientific source hashes | 27 exact |

The inherited tiny disk-exhaustion fixture was changed from 13,000 to 65,536 bytes because complete SQLite/commit/temporary accounting cannot fit a first commit in the old allowance. Its exhaustion/recovery intent remains; this fixture adjustment is not represented as an unchanged test. Only the final concise UI dialog changed between fresh01 and fresh02; both relevant UI suites were rerun on fresh02. All final Python bytes match fresh02; computational bytes match all final stress/interoperability runs. The external receipt records final archive, manifest and launcher checks.

The extended persistent stream processed 10,000 inputs / 50,000 editor operations / 80,002 retained events in 39.32 s. Execution: 4.257 s; diagnostic observation: 2.027 s; chunk writes: 7.054 s; checkpoints: 1.295 s. These are separately scoped, partly nested measurements, not additive wall-time components. Peak process RAM was 45.74 MiB versus a 92.04 MiB estimate; retained files were about 68.95 MiB versus a 137.72 MiB planning bound. Encoding, hashing, orchestration and filesystem scanning account for additional wall time; many-small-file quota scans can become expensive.

Stress includes actual child-process termination, committed recovery, two cancelled resumes, complete chronological replay, interrupted checkpoint preservation, missing/corrupt chunks, aggregate quota rejection without false completion, four CPU jobs/two processes and two actual GPU workers on one RTX 4090. CPU and VRAM pressure tests hold 256 MiB allocations and verify bounded work plus impossible-budget rejection; they do not deliberately exhaust the owner's machine. Repeated train/infer and detached deployment inference run with original training data/campaign hidden.

## Performance snapshot

Warm synchronized medians from independent processes, complex128, same gate batch. Raw samples, cold-start times, memory, transfer and disk I/O are in `verification/PRODUCTION_BENCHMARK.json`.

| Qubits | Accepted CPU batch | CPU adapter batch | RTX 4090 batch | CPU pair read | GPU pair read |
|---:|---:|---:|---:|---:|---:|
| 12 | 0.281 ms | 0.288 ms | 0.417 ms | 0.017 ms | 0.138 ms |
| 18 | 23.766 ms | 24.600 ms | 0.476 ms | 1.885 ms | 0.393 ms |
| 22 | 440.523 ms | 447.331 ms | 1.479 ms | 35.333 ms | 4.949 ms |

GPU overhead loses at 12 qubits. Larger resident gate batches benefit strongly, while pair observations and end-to-end training have different costs. The 16-qubit bounded disk case passed but is not a large out-of-core capacity demonstration; OS cache affects timings. No physical quantum advantage, multi-GPU scaling or general workload speedup follows from these measurements.

## Audit and release boundaries

Ruff's selected programming-error check is clean. 775 quality findings remain with individual recorded dispositions; Bandit reports 120 low findings and one medium false positive (`dict(shell=q,...)`, not process execution). No accepted scientific source was automatically reformatted. Separate optional/GPU dependency audits report no known vulnerabilities after upgrading their setuptools to 84.1.0. See `QK26D_CODE_AUDIT_REPORT.md`; this is an advisory snapshot, not proof of absence of vulnerabilities.

Failed intermediate attempts are retained privately: initial disk-quota fixture mismatch, nonblocking shared-writer conflict, a SQLite transient-file scan race, certificate/service audit failures and a native-test harness page-name typo. The shared-writer and transient-file defects were fixed and their complete final campaigns rerun; final required tests have no unresolved failure. The final dialog was shortened after visual inspection. No failed attempt is presented as acceptance evidence.

Live Linux/containers, multiple physical GPUs, distributed joint states, native MPS live-checkpoint integration and PyTorch/PennyLane execution remain untested or unsupported as documented. Owner workflow testing, GPT review and licensing/publication decisions remain pending. Start with `INSTALL.md`, `PRODUCTION_CAPABILITIES.md`, `TRAINING_TUTORIAL.md`, `INTEROPERABILITY.md`, `PRODUCTION_RELIABILITY.md` and `VERIFY.md`. Stop here for review.
