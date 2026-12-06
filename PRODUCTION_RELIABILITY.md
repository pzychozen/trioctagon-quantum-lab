# Reliability and resource contract — QK26-D

This is the accepted v0.1 experimental software release. Resource estimates and tested envelopes do not guarantee arbitrary production capacity.

## Source and recording integrity

Exact-source replay now checks the original CSV/inline source checksum, architecture and configuration identity, software hashes, the completion receipt, initialization and retained deterministic events. Adding a blank line to a CSV invalidates exact-source replay. `computing_cli.py replay ... --numerical-equivalence` deliberately permits different data bytes while still comparing the deterministic numerical/causal records. Its result identifies that mode and whether source bytes match.

Journal version 2 has an atomic commit pointer with chunk count, event count, header hash and chain tail. Checkpoints anchor the exact committed prefix; final receipts anchor the completed journal and job file. Missing head/middle/tail chunks, rolled-back commit pointers and mismatched lineage reject. Torn uncommitted files remain intact and recovery reports them explicitly; they are not counted as completed results. QK26-C version-1 journals remain readable with their preserved QK26-C runtime, not silently upgraded.

Checkpoint writes preserve the previous committed pointer. A subsequent save skips interrupted orphan names rather than overwriting them. The previous two committed generations are retained; older committed generations follow the documented retention policy. Orphan files are retained and count against storage. Resume into a new sibling preserves original evidence. SHA-256 establishes byte identity and detects accidental/recorded tampering; it is not a signature against an adversary rewriting every file and its hashes.

## Resource permissions and capacity

The GUI displays a confirmation dialog containing the workload estimate when a warning threshold is exceeded. A current user's explicit checkbox/confirmation or CLI `--authorize` authorizes warning-level work within declared budgets. Imported jobs and exported models do not carry effective authorization. Impossible allocations still reject. Use Advanced configuration for RAM, VRAM, disk, operation, row, worker and checkpoint budgets. Thresholds default to 16 GiB per category.

Linux detection reads process cgroup membership and mount roots, cgroup v1/v2 memory use/limits, ancestor CPU quotas, cpusets, process affinity and applicable address/data rlimits. Effective capacity is limited by the tightest detected restriction, with fractional CPU quotas reported. Fixtures cover v1/v2 and ancestor limits. No installed Linux runtime was available on this machine, so live Linux/container execution remains untested here. The accepted QK26-C review's Linux results are historical evidence, not a new QK26-D run. See the [Linux kernel cgroup reference](https://docs.kernel.org/admin-guide/cgroup-v2.html).

Cooperating campaign writers serialize quota-sensitive chunks/checkpoints and count existing files, including previous attempts. Sequence resume counts its retained lineage. Plans include temporary checkpoint generations and buffers. Controller locks are released by the OS when a process dies; a retained lock file alone does not block recovery. Working estimates do not reserve RAM, VRAM, CPU time or filesystem space against unrelated applications. Small metadata/OS filesystem overhead and competing processes remain outside a hard quota guarantee.

GPU memory pools may retain reusable blocks while a process is alive. Pool used/reserved bytes and device free memory are reported separately; free-capacity checks include already reserved CUDA memory. Independent workers retain complete states and release their context when their processes finish. This delivery does not expose distributed entangled-state execution. Device selection never silently falls back to CPU.

Chunk-write and checkpoint-write timings are separate from gate execution and selected-state observation. Whole-job wall time additionally includes parsing, validation, checksums, orchestration and serialization. OS RSS/peak and VRAM are distinct from Python allocation tracing. Disk-state files, records, checkpoint generations and retained attempts contribute to actual storage growth.

## Deployment and audit boundaries

`provenance/DEPLOYMENT_INVENTORY.json` is the explicit distribution list. The extensionless native Apache `LICENSE` and scope notices are mandatory. Each generated deployment is reread independently to verify exact membership, manifest hashes and matching source bytes. The approved file-scoped licenses and notices are included; see LICENSE_SCOPE.md. Optional Qiskit, GPU and audit dependencies are installed separately, not included as binaries in the source ZIP.

JSON metadata has finite-number/duplicate-key validation and size bounds. CSV paths remain within the declared job root. Export rejects paths escaping the selected root, archive-name traversal and conflicting manifest/scope names. Checkpoints use data-only JSON/raw complex128; no pickle is loaded. Do not import unreviewed Python scripts as though they were data files.

Ruff, Bandit and pip-audit results and per-finding dispositions accompany the release. Accepted scientific source bytes are not rewritten to satisfy formatting or static heuristics. Dependency scans describe the recorded versions and advisory service/date, not a permanent absence-of-vulnerabilities guarantee. Update tools in a new environment and repeat verification before changing deployed dependencies.
