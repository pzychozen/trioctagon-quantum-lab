# Experimental Research Lab

This optional workspace extends Program with sequential numerical inputs, external readouts, explicit quantization, bounded comparisons and replay-based branches. It reuses the accepted joint-state executor. No new physical controls or quantum dynamics are introduced.

## A first training experiment

1. Launch Quantum Lab normally. Open **Research → Run & train**.
2. Select **Interacting reservoir** and **Load architecture into Program**. This two-module example uses established Ry, Rz, Rx, Phase and CX operations. Preparation is fixed; named `signal` changes an angle each invocation. The `turn` parameter controls a fixed intervening rotation.
3. Select **Delayed XOR**, then **Load example data**. Training and held-out sets have different seeds and sequence IDs. Each first input is warm-up, retained in the state but excluded from scoring.
4. Click **Train + controls**. Computation runs on the worker. Results show training and held-out mean squared error (MSE), with current-input-only, reset-between-inputs and classical one-lag/product controls.
5. **Save readout** saves the architecture, input configuration, kernel parameters, selected features, normalization and ridge weights. **Load readout**, then **Evaluate loaded readout**, uses that frozen configuration, regardless of later Program edits.
6. **Export result** writes complete JSON and a compact response CSV. **Inspect last sequence in Timeline** reconstructs the final recorded sequence using the existing Timeline, Pair inspector and Messages. Export the current Program first if you want to preserve it before replacing that inspection view.

The built-in delayed recall and temporal pattern tasks work the same way. The classical one-lag/product control performs better on the supplied tasks. The external readout can overfit; low training error does not establish useful generalization. These are small reproducible examples, not a benchmark claim.

## Inputs and boundaries

The CSV header names are explicit. Example files live in `examples/research/`. Default mapping:

```json
{"input_columns":{"signal":"signal"},"target_columns":{"target":"target"},"sequence_column":"sequence","score_column":"score"}
```

Input names must match Program bindings. Targets are used after execution for scoring/training and never passed to the executor. `score` optionally accepts `0`, `1`, `false`, `true`; omitted means every row is scored. Targets and input columns must be distinct. Values must be finite. Sequence IDs occupy contiguous blocks and cannot reappear. Instead of `sequence_column`, use `boundary_every: 8`; omit both only for an explicitly continuous stream. Different training/held-out sequence IDs are required.

**Persistent** retains the full shared state and history between inputs in one sequence. **Fresh** initializes each input independently. A change of sequence ID always initializes independently. Repetitions repeat the accepted operation list for the same input before reading outputs. Targets and future rows cannot influence preceding reads.

Settings are small editable JSON:

```json
{"mode":"Persistent","repetitions":1,"parameters":{"turn":0.23},"features":["q0_X","q0_Y","q0_Z"],"quantization":{}}
```

Omit `features` for all declared outputs; the backend defaults to the selected execution backend. Angles bound through Program inputs/parameters use the existing multiples-of-pi convention. Choose the **Order-sensitive memory** example to see why Ry(signal) followed by Rz(turn) responds differently to reversed input order. **Circular memory control** remains permutation-insensitive at the final accumulated response.

Binary measurement tokens `0`/`1` become numeric 0/1 in effective readouts; the raw tokens remain recorded. An unavailable measurement or erasure token is rejected with its executed prefix retained. Use explicit probability/erasure diagnostic outputs instead of assigning an invented number to an erasure.

## Quantization is optional engineering configuration

Supported domains: `inputs`, `parameters`, `angles`, `outputs`, `durations`, `delays`, `speeds`. Each uses `{"step":0.25}` (optional `origin`) or `{"values":[-0.5,0,0.5]}`. Optional `min` and `max` default to -1,000,000 and +1,000,000; the original binding/adapter bounds still apply.

Nearest values are selected using decimal representations. Exact ties go toward the larger number: -0.25 at step 0.5 becomes 0; +0.25 becomes +0.5. Values outside declared bounds, grids with no legal point, or rounded results outside bounds are rejected, never clipped. Raw requested/effective bindings, gate angles, timing values and observed outputs remain in JSON. Trained predictions also preserve raw and effective values, with all models scored using the same output rule. A restrictive output grid can reject a prediction outside its bounds.

```json
{"mode":"Persistent","repetitions":1,"quantization":{"inputs":{"step":0.25},"angles":{"step":0.125},"outputs":{"step":0.01},"durations":{"step":0.5}}}
```

Internal amplitudes and entanglement are never rounded. A fixed-angle ideal gate keeps its mathematical action when only its duration changes. Classical delays/speeds can change message arrival and the availability of a conditional operation; this is existing scheduling behavior, not fictitious propagation or extra quantum evolution. Scheduling frequency can be varied explicitly through operation lists/repetition counts. The examples compare unquantized, information-only, timing-only and combined configurations.

## Compare architectures

In **Compare & branch**, axes give explicit alternatives for parameters, existing connection arrangements/enabled routes, operation lists, gap/chirality policies, repetitions, quantization, duration or classical interval. Existing stable operation IDs must remain compatible with bindings. Program/Connections remains the graphical editor; the advanced axes are JSON.

```json
{"parameters":[{"turn":0.1},{"turn":0.23},{"turn":0.4}],"repetitions":[1,2]}
```

Declare one named output and one target. Ranking minimizes MSE on the same supplied dataset; it does not train a separate readout for every candidate. Treat any dataset used to select a candidate as a validation set, and reserve a new independent set for a final performance claim. Explicit grids execute at most 16 candidates; random mode deterministically samples at most eight in the UI (16 through the API), using the displayed seed. Ranking records hashes, configurations, resource counts and failed routes. Basic/Core/Gap alternatives with the same effective action are retained as an equivalence control; different route labels do not imply better computation.

## Branch an experiment

Run two Program invocations, pause, select an earlier **completed** Timeline boundary, then open **Research → Compare & branch**. The one-click two-call demonstration provides a ready example.

```json
[{"kind":"input","call":"call-2","name":"signal","value":-0.3}]
```

Alternatively change a future operation with `{"kind":"operation","operation":6,"fields":{"angle":0.7}}`. Operation indices are one-based; the selected boundary counts already completed operations. Supported fields are angle, duration, route, or switching among Rx/Ry/Rz kinds. Fixed gates do not acquire an angle effect. Input/parameter changes must refer to future angle bindings. No topology, preparation, completed-prefix, insertion or new-invocation edits are supported in a branch.

The entire parent is verified, then its joint state is reconstructed from preparation and the executed prefix. Measurements, RNG, messages, selectors and entanglement are retained. The parent stays unchanged; the child runs independently. Results display parent/branch Q0 P(1) side by side and the first divergence of the full recorded observations and causal metadata. The branch JSON embeds its parent, hash, boundary, exact edits and full child recording. Verify this **branch envelope** with `verify_branch`; its child contains intentional future overrides and is not an ordinary unchanged Program recording. Branching is replay, not reverse physical evolution or reconstruction from local density matrices.

## Live observation and external software

The bounded chart follows actual named output samples; rows may be coalesced visually, while exports retain them all. Fit results show training/held-out statistics, parameters and readout weights. Local state summaries and route IDs come from the backend. Full pair matrices are available through the existing inspector. No per-node importance score is invented.

External software can write a local version-1 JSONL trace and use **Open / follow external trace**. The reader polls on a worker every 500 ms, ignores an unfinished trailing line and displays bounded updates. Format and limits are in [RESEARCH_FORMAT.md](RESEARCH_FORMAT.md). `examples/external_research.py` demonstrates a small parameter search, readout fit, live trace and reload. It selects by training MSE only; held-out performance is reported separately and can be poor.

## Limits and timing

Research collections support up to six logical modules or two geometric shells, 256 input rows, 32 independent sequences, 1–8 repetitions and 1–16 selected outputs. Each sequence also obeys its Program invocation/history cap. A collection permits at most 4,096 planned editor operations; a comparison permits 8,192 across at most 16 candidates. Invalid oversized requests are rejected before execution. There is no silent history truncation, disentangling, or persistent-state reset. The normal Program still supports its accepted 20-qubit selected-observation mode.

Cancel takes effect at an operation boundary and exports the completed prefix. Current Program and research jobs do not execute simultaneously. Model time, computational execution, observations, serialization and wall time are separate fields. Wall time includes bookkeeping and the other categories; do not add cumulative per-row counters as if they were independent timings. Research is intentionally for small bounded histories; large campaigns should use externally managed independent jobs. Direct geometric controls remain hypothetical.
