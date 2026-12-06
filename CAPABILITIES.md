# Supported execution and assumptions

| Mode | Maximum execution size | Recording | Meaning |
|---|---:|---|---|
| Pure-state logical | 20 qubits | Full ≤6; Selected ≤20 | Exact conditional joint vector, not independent local approximations |
| Logical network | 6 qubits | Full | Existing joint density implementation |
| Geometric network | 3 ideal shells | Full | Existing 18-site protected encoding with auxiliary states; hypothetical direct controls |
| Workspace construction | 64 modules | Definitions/layout | Larger-than-executable architectures may be edited/saved |

Selected recording permits at most eight local modules and eight pairs. Full histories allow at most 160 editor operations; Selected at most 512. Invocations are bounded at 64 (32 by default); each pending call reserves operation capacity before execution. Batches/sweeps contain at most 64 independent cases. No unbounded executor, rolling history, state approximation or silent entanglement discard is supplied.

Twenty logical qubits use a 16 MiB complex128 vector. Temporary working arrays, observations and exported history add memory. The accepted QK25 measurements supported this engineering cap; QK26 checks complete 20-qubit GHZ and sessions at both history limits. Performance depends on gate decomposition, observations, machine load and exports. Pause/Stop latency is bounded by one editor operation and its observation, not a single physical pulse. Small-system full geometric evolution has different costs.

Logical P(E)=0 means the ideal logical model has no erasure sector. The network modes do not add general stochastic/decohering noisy networks. Disturb is the accepted coherent logical Rz kick. The preserved Observer retains its supported small-system noise/erasure instruments and limitations; three-shell Observer noise remains unsupported. A direct geometric Hamiltonian is a mathematical hypothesis, not evidence of available native physical control.

The layout is the original unresized 18-site TriOctagon, with existing mesh, gap and section relationships. Rendering is data-driven observation, not invented physical motion. Moving a module does not alter its state. Explicit classical distance/speed rules are the only existing distance rule; no continuous quantum propagation or geometry-dependent coupling law is inferred.

Temporal history effects, reusable components and external optimization provide tools for feedback/AI research. They do not demonstrate trained memory, superior learning, general error correction, hardware realization or quantum advantage. No new geometry, mathematical operators, neural framework or Brainvision integration is included.
# Optional Research workspace

QK26-B adds persistent numerical sequences, NumPy ridge readouts, explicit grids, replayed future branches and bounded architecture comparison. Research collections are capped at six logical modules/two geometric shells, 256 rows, 32 sequences and 4096 planned editor operations; comparisons allow at most 16 candidates/8192 operations. The normal Program capabilities below remain unchanged. See RESEARCH_MANUAL.md for complete bounds and unsupported edits.

Training changes an external classical readout, not the accepted kernel. The supplied temporal tasks favor the conventional one-lag/product baseline. Hypothetical geometric controls retain their existing status. Information/timing quantization is an explicit software configuration, not a physical law.

# QK26-C additional execution scope

The preserved Program/Observer/Research limits below still apply to those tools. Computing & Resources adds resource-budgeted ideal logical CPU/GPU/Disk execution, Streaming/Training recording, incremental CSV/readout fitting, checkpoint resume and independent workers. Its measured envelope and unsupported cases are in COMPUTING_GUIDE.md and GPU_SERVER_GUIDE.md. Construction is not a guarantee of allocation feasibility. No new geometric/noisy-network or physical-control capability is added.

QK26-D adds the separately scoped facilities in [PRODUCTION_CAPABILITIES.md](PRODUCTION_CAPABILITIES.md). The earlier workspace descriptions above remain historical/existing limits, not limits on the new optional APIs.

