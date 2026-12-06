# QK26-C scalability release candidate

Date: 2026-12-06. Status: ready for GPT review and owner testing; **not published**.

The accepted QK26-B application now has an optional Computing & Resources workspace, real complex128 GPU execution, bounded incremental recording/training, resumable jobs, independent workers and compact deployments. Program remains the initial workspace. Observer, Research, the original Qutrit application and protected geometric execution remain available. New scalable adapters execute ideal logical states; they do not extend geometric noise models or physical control claims.

## Start and navigate

Use `Launch Scalable Lab.cmd` after the isolated CPU installation in [INSTALL.md](INSTALL.md). The owner receives a separate local launcher targeting the new GPU environment. Existing launchers and the torment environment were preserved. See [Computing guide](COMPUTING_GUIDE.md), [GPU/server guide](GPU_SERVER_GUIDE.md), [formats](COMPUTING_FORMAT.md) and [reproduction commands](VERIFY.md). The CPU source ZIP includes no environments, CuPy binaries, training histories or nested delivery archives.

## Delivered behavior

- Resource plans separate exact state sizes from RAM/VRAM working allowances, temporary/permanent disk, observations, operations and candidates. Defaults are conservative and advanced JSON budgets are exposed. Configurable warnings default to 16 GiB; explicit GUI/CLI authorization is required for warning-level work. Impossible allocations reject. Runtime estimates remain unknown without a matching calibration. Planning is not an OS memory reservation.
- Full retains the accepted complete recorder. Streaming writes selected detailed states and causal events to immutable, hashed chunks; Training retains input/features/causal evidence without unnecessary intermediate densities. Both bound in-memory history. SQLite indexes are reconstructible. Historical chunks are preserved; two live checkpoint generations are retained explicitly. Arbitrary historical branching remains in Full.
- CSV inputs are incremental and continuous unless an explicit sequence boundary resets them. Training uses stable incremental QR and train-only normalization, with disjoint training/validation/held-out identities, classical comparators and a fresh-reset control. No target enters the quantum state evolution. Compact rankings and bounded worker queues replace all-candidate RAM accumulation.
- CPU gates reuse the actual accepted executor. GPU gates, entangling phases, collapse/measurement and selected reductions run on the detected NVIDIA device. Full vectors remain resident during normal gate/reduction loops. Explicit initialization/checkpoints transfer chunks; selected density matrices transfer only their small outputs. GPU selection has no silent CPU fallback. Small QR fits remain on CPU.
- Independent architecture/parameter/sequence workers each own a complete joint state. Device IDs and concurrency budgets are explicit. A genuinely entangled continuous sequence is never split into unrelated states. Linux instructions are prepared; remote infrastructure was not used.
- Experimental disk state uses bounded explicit reads/writes, including gates, entanglement, reductions and measurement. It is distinct from streaming history. No mmap/full-vector temporary is used in this adapter. Disk caching and Python/runtime RAM remain additional resources.
- Exports distinguish compact model, deployment, resumable training, live state and complete research evidence. Models retain architecture, encoding, parameters, quantization, normalization, weights, configuration and source identities. Checkpoints preserve the joint vector, RNG, messages, routing and execution position. No pickle or executable deserialization is used.

## Verification actually executed

All final Python files match the second disposable extraction. The full inherited campaign, adapter comparisons and CLI tests used the first disposable extraction; relevant computational adapters and all inherited feature implementations are unchanged between those extractions. The final jobs, GUI callbacks and recovery suites ran on the second extraction. The final archive is separately checked against its manifest and scientific catalog.

| Verification | Result |
|---|---:|
| Accepted automated application tests, socket creation denied | 105 passed |
| Accepted interface predicates across eight suites | 209 passed |
| Adapter cases, CPU/Disk/GPU versus actual accepted sessions | 42 passed |
| Streaming/training/resource/recovery/deployment checks | 33 passed |
| New actual-Tk interface/worker workflows | 13 passed |
| Portable CLI and five export modes | 17 passed |
| Additional causal/failure/resume/22-qubit boundary checks | 5 passed |
| Accepted scientific source files | 27 byte-identical |

The inherited campaign includes its native geometry/chirality check, 30 demonstration/control cases, Qutrit/offline checks, 160/512-operation endurance, 20-qubit GHZ, eight Research demonstration areas, 259 ordinary recording replays and two branch replays. Historical scientific optimization and timing campaigns outside the accepted application suites were not rerun.

CPU/Disk/GPU case comparisons include entangled states, all four forced teleportation branches, repeated invocations, actual routing and delayed messages. Maximum state-entry discrepancy was **1.57e-15**. Incremental QR differed from the accepted batch fit by **7.74e-16**; resumed training agreed with its batch calculation to **5.33e-15**.

The long-sequence check executed **600 continuous rows / 3,000 operations** with one initialization boundary. A separate 600-invocation measurement/message run kept at most six live causal items. Fivefold history growth (300 to 1,500 rows) changed traced peak Python allocations from 1,206,084 to 1,253,712 bytes; OS RSS was 525,504,512 to 526,561,280 bytes. That process had previously loaded CuPy: these RSS figures are not CPU-only installation overhead. A separate CPU-only 600-row run peaked at 47,656,960 bytes RSS. File storage grows with retained evidence even though working history does not.

Twenty architecture candidates ran with two CPU workers. Two independent GPU processes ran on the one RTX 4090. Cancellation/resume preserved continuity, messages and routing; completed candidates were not rerun. Tests rejected checksum damage, malformed/nonfinite input, unavailable GPU, unsupported memory, overlapping evaluation IDs and disk quota exhaustion. An injected unexpected device exception cannot claim completion or overwrite the preceding valid checkpoint. Before any state exists, cancellation requires restarting the unchanged job.

A compact deployment inferred successfully in a separate extraction while the original training CSVs and campaign were inaccessible. Its tested ZIP was 264,671 bytes; this is a particular example, not a universal model-size limit. A complete **22-qubit GHZ** circuit executed under an explicit 1 GiB RAM plan and verified local probabilities and distant correlation. The state itself is 64 MiB. No larger tested-capacity claim is made.

Real Windows pointer/dialog interaction detected the RTX 4090, completed a 48-row/480-operation GPU experiment and saved a portable job. Screenshots are in `verification/`. The final Tk test's maximum heartbeat gap was 0.032 seconds. These checks do not replace owner usability testing.

## Measured performance

Python 3.11.15, NumPy 2.4.4, CuPy 14.2.0; Windows, one RTX 4090 (24 GiB), NVIDIA driver 621.47. CPU BLAS/thread settings were one thread. Each backend ran in an isolated process. Five synchronized warm batches each contained twelve accepted primitives; selected-pair reduction was timed separately. Initialization and first-gate/JIT costs are retained in the raw JSON and CSV. These are microbenchmarks, not complete training speedups.

| Qubits | Accepted CPU, 12 gates | GPU, 12 gates | CPU/GPU ratio | CPU/GPU selected-pair reduction |
|---:|---:|---:|---:|---:|
| 12 | 0.2967 ms | 0.3984 ms | 0.74× | 0.0143 / 0.1304 ms |
| 18 | 24.9295 ms | 0.5897 ms | 42.27× | 1.8692 / 0.4012 ms |
| 22 | 436.6078 ms | 1.8836 ms | 231.79× | 35.6270 / 4.9563 ms |

At 12 qubits GPU overhead loses to CPU. At 22 qubits the warmed gate batch is about 232× faster, while pair reduction is about 7.2× faster. Conventional state-vector simulation benefits; no native-specific or physical quantum advantage follows. The new CPU adapter agrees with and performs comparably to the accepted optimized CPU implementation.

At 22 qubits the GPU process used about 492 MiB RSS and its memory pool reserved 193 MiB during the measured stage, for a 64 MiB state. Five selected-pair outputs transferred 1,280 bytes to the host during the loop; initialization and explicit checkpoint transfers are separate. Timing synchronization, selected observations, host overhead and memory accounting are retained per sample.

The disk test used a 16-qubit/1 MiB state, 4 KiB chunks and a 32 KiB explicit array bound. Median 12-gate batch time was 30.43 ms, pair reduction 67.82 ms, and logical read/write throughput about 598 MB/s including OS caching. This is not cold physical-drive bandwidth and does not demonstrate multi-terabyte feasibility. The working process was about 37 MiB; bounded adapter buffers are not total process memory.

See [raw benchmark summary](verification/RESOURCE_BENCHMARKS.json), [CSV](verification/RESOURCE_BENCHMARKS.csv) and [verification details](verification/SCALABILITY_VERIFICATION.json). The original timing source identities are preserved; subsequent runner error-handling, GUI status and reporting changes did not alter the timed adapter or benchmark script.

## Negative results and limits

The 600-row delayed-XOR training example has held-out network MSE **0.2485006761**, versus **6.98e-13** for the conventional one-lag interaction predictor. This application does not establish a superior learning architecture. The independent evaluation and reset controls remain in the evidence.

Only one physical GPU and Windows were tested. Multiple physical GPUs, Linux servers and distributed joint-state execution remain unverified; distributed execution is not exposed. NVIDIA cuStateVec was evaluated as an extension boundary, not integrated or claimed. Disk state is experimental. No 40-qubit run, arbitrary noisy network, new protected native controls, hardware superiority or new mathematics is asserted.

Full recording retains its accepted bounded envelope; large workloads use Streaming/Training. Construction/index ranges are not tested computational capacity. Advanced budgets do not make unsupported operations valid. Resume requires matching source/configuration/data and one controller per campaign. A complete research export deliberately includes the selected directory; review it for private data before sharing.

## Preservation and release status

Authority ZIP SHA-256: `8c1158daf798051ec3d071e74da1bf6b704c93f0d43f08a86839d3fdd6d5acd0`.

The 186-file accepted archive and the 27 distributed scientific authorities remain unchanged. Among inherited Python files, only `quantum_lab.py` changes its default import to the new UI subclass. New engineering code is separate. Modified navigation/metadata are candidate editions. Existing repositories, accepted kernels, owner launchers and torment packages were not modified; no Git writes, external uploads, cloud allocation or publication occurred.

Development failures are retained in the private review evidence: the initial optional installer attempt, early fixture/feature-order errors, the first CPU performance implementation and later corrected results. They are not counted as passing tests. No failed required check remains open. Licenses and public redistribution remain owner decisions; no blanket grant was added.

Recommended next step: GPT review of the source, proof and resource behavior, followed by owner testing through the new launcher. Defer multi-GPU/distributed-state work until matching hardware is available. Stop at this release candidate.
