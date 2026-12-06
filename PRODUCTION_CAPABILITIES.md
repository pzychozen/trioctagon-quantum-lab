# Current capability matrix — QK26-D

| Facility | Available behavior | Boundary |
|---|---|---|
| Program / Observer / Research | Accepted circuit, network, geometry, measurement, histories and examples | Existing limits and hypothetical controls remain unchanged |
| Computing CPU | Complete complex128 joint logical state, persistent inputs, measurements and routes | Budgeted state vector; complete 22-qubit GHZ verified, not arbitrary capacity |
| Computing GPU | Actual resident CuPy gates, measurements and selected reductions | One RTX 4090 tested; no fallback, physical hardware claim or distributed state |
| Disk state | Exact bounded-buffer gate/reduction/measurement adapter | Small out-of-core proof; no 40-qubit or multi-terabyte capacity claim |
| Full recording | Accepted full scientific history and branching | Existing small-system envelope |
| Streaming / Training | Incremental version-2 journal, anchors, checksums, resume and quotas | Selected evidence only; no arbitrary historical GUI branching |
| Readout fitting | Incremental train-only QR ridge and classical/reset controls | No learning superiority; conventional delayed-XOR control wins |
| Kernel fitting | Bounded rotations/interactions/input encoding and fitted readouts | Classical pattern/finite-difference search; validation selection, held-out evaluation |
| Parameter shift | Occurrence-wise deterministic unitary output Jacobian | No measurement, quantization or preparation-binding analytic gradients |
| Discrete architecture search | Accepted connections, selectors, routes and bounded independent candidates | Separate from continuous differentiation |
| OpenQASM 3 | Explicit ideal logical projection with native sidecar | Unsupported timing/noise/communication rejects; one invocation |
| Aer MPS | Persistent complete MPS, local/pair observations and sampled measurements | Optional separate adapter; 32-qubit low-bond GHZ is a structured test |
| Approximate MPS | Explicit threshold/bond cap and observed reference error | No certified accumulated error bound or silent truncation |
| Linux/server | Relative job paths, CLI, cgroup/affinity/rlimit detection | Detection fixtures passed; live QK26-D Linux deployment untested |
| Parallel workers | Independent complete CPU/GPU states, explicit IDs and aggregate checks | One physical GPU only; no division of an entangled state |
| Export | Model, deployment, training, live state and research archive | Explicit license inventory and checksum verification; review private data before sharing |
| PyTorch/PennyLane | Documented external integration boundaries | No installed native plugin, higher-order autograd or framework execution claim |

Construction/layout is not an execution-capacity promise. Moving modules does not create physical propagation. General noisy networks, QPU deployment, distributed states, Brainvision integration and new geometry are outside this release.
