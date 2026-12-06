# Computing formats — version 1

Finite UTF-8 JSON is used throughout. `trioctagon-computing-job/1` requires an accepted embedded Program `architecture`, action (`sequence`, `train`, `campaign`), configuration and declared sources. Unknown fields/actions/devices reject. Configuration contains device/profile, mode/repetitions, parameters/quantization, features/observations, budgets and independent worker/device IDs. No source code or dynamic plugins are loaded from JSON.

Sequence uses `source`; training uses separate `sources.training`, optional `validation`, and `held_out`, plus ridge/reset_control. Campaign uses `axes` (lazy Cartesian variation of the accepted variant fields) or `jobs` (independent source/architecture/configuration records), with optional objective output/target MSE ranking. Search rankings are dataset-specific engineering evidence.

CSV sources specify `kind="csv"`, relative path, input_columns/target_columns (binding name to column), optional sequence_column, score_column, sequence_prefix or boundary_every. One contiguous sequence is the default. Use one boundary rule; scored flags accept 0/1/false/true. Training/evaluation sequence IDs must be disjoint. Only input values enter computation. Inline sources are small lists of rows with sequence, inputs, targets and score. Metadata JSON is bounded to 16 MiB; large datasets belong in CSV. Do not change data bytes during execution.

`trioctagon-scalable-sequence/1` (`job.json`) freezes architecture, source hash/spec, configuration, resource plan and runtime identities. `trioctagon-scalable-result/1` stores status, counters, last response, metrics and checkpoint receipt, without embedding the complete history.

`trioctagon-stream-journal/1` declares relative parent-prefix lineage. Immutable `chunk-NNNNNNNN.jsonl` lines contain `{index,event}`. `trioctagon-stream-chunk/1` sidecars contain index range, byte count, SHA-256 and prior-chunk hash. SQLite indexes those chunks. Events include initialize, sequence_boundary, invocation, operation, invocation_end, response, resume and rejected_operation. Operations retain compiled editor operation, routes/selectors, causal deltas, model time and branch weight/log-weight. Streaming adds selected local/pair density matrices and diagnostics, using the existing real/imaginary array encoding. Timing is excluded from deterministic replay.

`trioctagon-live-state/1` contains metadata plus hashed little-endian complex128 vector bytes, Q0 most significant. `latest.json` hashes generation metadata, which hashes the vector. The runtime validates execution position, compiled invocation, norm, RNG, messages and selectors. Two generations are retained. These are integrity records, not authenticated signatures; keep trusted source manifests separately.

`trioctagon-training-campaign/1` retains compact run pointers, frozen readouts, metrics and status. Incremental QR retains train-only count/mean/variance and a bounded triangular compression of augmented design/targets. Evaluation never fits or renormalizes. `trioctagon-independent-campaign/1` stores an on-disk ranking table, loading only the best ten into its summary; candidate evidence remains on disk.

`trioctagon-deployment-model/1` contains architecture, parameters, feature/target order, input/quantization configuration, normalization, weights, execution identities and training data hashes. Training rows, live state and historical records are separate resources. See COMPUTING_GUIDE.md for export and resume scopes. No arbitrary object deserialization is supported.
# QK26-D journal edition

Current incremental journals declare version 2 and include `commit.json`: a bounded atomic commitment to the header hash, event/chunk counts and tail hash. Completion receipts and live checkpoints retain anchors. Recovery validates the committed prefix; missing committed files reject, while uncommitted orphan tails are preserved and reported. Historical version-1 recordings require the retained QK26-C runtime. See [production reliability](PRODUCTION_RELIABILITY.md).

