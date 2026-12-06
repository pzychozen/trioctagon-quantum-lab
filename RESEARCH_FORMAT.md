# Research formats and headless API (version 1)

All formats are UTF-8 JSON, with finite numerical values and explicit `schema`/`version`. They are data, never Python code. Unknown format versions are rejected. Paths below are relative to the application root. Existing Program architecture/recording formats remain unchanged; see QK25_FORMAT.md.

| Schema | Contents |
| --- | --- |
| `trioctagon-sequence-data` | name, contiguous rows `{sequence, inputs, targets, score}`, CSV mapping, canonical SHA-256 of normalized rows |
| `trioctagon-sequence-experiment` | architecture/hash, dataset, configuration, selected features, responses with requested/raw/effective values, full Program sessions, completed/planned operations, status/error and separated timing |
| `trioctagon-learning-experiment` | training/held-out/reset runs, fitted readout artifact, models, metrics, raw/effective readout predictions, wall time |
| `trioctagon-readout` | frozen Program architecture/hash, parameters, sequence/input configuration, CSV mapping, features/targets, train-only mean/scale/weights, ridge and source dataset hashes |
| `trioctagon-readout-evaluation` | frozen-configuration run, raw/effective predictions and optional target metrics |
| `trioctagon-architecture-comparison` | shared dataset/objective, exact candidates/hashes/selections, runs, statuses, ranked scored candidates and operation budget |
| `trioctagon-research-branch` | embedded parent/hash, completed boundary, requested/effective future changes, child, completed/requested end, status/error, side-by-side observations and first divergence |
| `trioctagon-research-job` | CLI kind and inline arguments, described below |

Hashes identify content; they are not signatures or proof of scientific correctness. Metadata is not loaded as an executable checkpoint. Program/branch replay executes the accepted operations afresh and checks deterministic evidence. Cancellation results can contain a partial last session with no final row response; the session still retains its completed operations.

## Python

`quantum_research` exports `dataset`, `import_csv`, `run_sequences`, `export_result`, `train_readout`, `save_readout`, `load_readout`, `evaluate_readout`, `variant`, `candidate_grid`, `compare_architectures`, `make_branch`, `verify_branch`, `record_session`, `verify_record`. These use NumPy and the accepted Python runtime, not Tk or an online service. Functions returning experiment results accept an optional `threading.Event` cancellation token and `progress(event_dict)` callback. Callbacks must be fast; the app coalesces rendering updates without dropping recorded data.

Architecture arguments are accepted ProgramDocument instances. `Architecture.document` exposes one when loading through `quantum_network`; see the actual examples and PYTHON_TUTORIAL.md. Artifacts embed the serialized Program architecture. A readout transforms scored rows only; warm-up rows still execute. Standardization and ridge fitting use training rows exclusively. Predictions are real valued, not automatically clipped to a probability interval; binary accuracy uses a declared 0.5 threshold.

## CLI

```bat
python -B research_cli.py examples/research/sequence_job.json --output sequence.json
python -B research_cli.py examples/research/delayed_xor_job.json --output training.json
python -B research_cli.py examples/research/comparison_job.json --output comparison.json
```

Every job has `schema: "trioctagon-research-job"`, `version: 1` and `kind`:

- `sequence`: architecture, data, optional configuration.
- `train`: architecture, training, evaluation, configuration `{sequence, ridge, targets, controls}`.
- `compare`: architecture, axes, data, objective `{output,target}`, optional configuration and selection `{mode,count,seed}`.
- `branch`: parent, boundary, changes.
- `evaluate`: artifact, data.

Architecture and datasets are inline JSON objects, so jobs are self-contained. Files are limited to 128 MiB; records/readouts/CSVs have their documented smaller limits. A completed job exits 0. Invalid, rejected or cancelled jobs exit 2; executed cancelled/rejected results are exported. Ctrl+C requests a stop at the next operation boundary. JSON includes full precision and every session; CSV is a compact graphing view, not a standalone replay source. Export CSV columns are `run,row,sequence,operation,model_time,output,raw,effective,targets_json`.

## External structured training trace

Each newline-terminated line is:

```json
{"schema":"trioctagon-training-trace","version":1,"index":0,"event":{"kind":"metric","completed":1,"total":3,"parameters":{"turn":0.23},"training_mse":0.12,"validation_mse":0.18}}
```

Indices start at zero and increase by one. Use `lab.research_trace.TraceWriter(path)` as a callback/writer; it refuses to overwrite an existing trace. The reader accepts at most 2,048 events and 16 MiB. Invalid complete lines, NaN/infinity and nonsequential indices are rejected. An unfinished last line is ignored until completed. Events may include named `outputs`, backend `observations` (modules/pairs), actual `routes`, `parameters` and `readout_weights`; these are labeled data, not inferred importance. External metrics are supplied by the external program, not independently certified by viewing them. The display keeps at most 200 chart points.

## Replay comparison scope

Ordinary Program replay compares successful and rejected routes, policy transitions, operation/invocation IDs, inputs/parameters, messages, outcomes, joint recorded states and exact RNG state. Identifiers, booleans and integers are exact; finite floats use absolute/relative tolerance 2e-10. Measured performance durations are excluded. Computational source identities must match; host versions and added interface files are not archival equality requirements. Existing supported QK25/QK26 Program version-1 recordings remain supported.

For a branch, verify the whole envelope with `verify_branch`. A deliberately overridden child schedule is not an unchanged Program definition. No general mutable-state deserializer, arbitrary live topology branch, automatic differentiation, GPU training or unbounded search is supplied.
