# Computing and Resources — QK26-C

Program, Observer, Research, the Qutrit Lab and their scientific sources remain available. Computing adds larger **ideal logical** jobs in an isolated copy. It does not add geometric noise, erasure channels, physical direct controls or a quantum advantage. The existing geometric backend remains in Program/Research.

## First run

1. In Research, load **Interacting reservoir** and a task.
2. Open **Computing & Resources**. Leave **CPU / Training / Sequence / Research data**, and choose an output folder.
3. Click **Estimate**, review memory/storage, then **Run**. Progress separates execution, observations, process RAM and free disk.
4. Choose **Train readout** for incremental fitting with classical/reset controls and separate evaluation. Choose **Compare candidates** to use the Research axes with independent worker processes.
5. For large datasets select **CSV sources**, choose their root folder and supply the column mapping. Inputs stream from CSV without loading all rows. Only explicit sequence boundaries reset the state.

Program's selected modules/pairs determine Streaming observations; Research settings determine features, parameters, repetitions and quantization. **Full** opens the established Research recorder. Advanced budget JSON, worker/GPU IDs and checkpoint cadence are optional. **Cancel safely** preserves completed chunks/checkpoints. **Resume** creates a sibling sequence attempt; training/campaign resume uses the headless interface. **Save job** writes a portable job; save it beside the declared relative CSV paths. **Inspect retained events** displays a bounded tail, with full precision in the chunk files.

## Headless example

Use an isolated Python environment (INSTALL.md), then:

```bat
python -B examples/scalable_jobs.py --output my-job
python -B computing_cli.py estimate my-job/sequence.json
python -B computing_cli.py execute my-job/sequence.json --output my-job/sequence-run
python -B computing_cli.py execute my-job/training.json --output my-job/trained
python -B computing_cli.py execute my-job/search.json --output my-job/search
python -B computing_cli.py execute my-job/independent.json --output my-job/independent
```

These create 600 continuous training rows, disjoint validation/held-out data and 20 parameter candidates. Targets never enter the quantum executor. QR fitting and normalization use training rows only. Conventional current-input and one-lag interaction predictors and a separately fitted reset-each-row control stay visible. The lag predictor remains stronger on delayed XOR. A search ranks its explicitly designated dataset/output; validation-selected scores are not untouched held-out performance.

Each worker owns a **complete joint state**. Workers handle independent architectures, parameter variants or independent input sequences. A continuous entangled sequence stays on one worker; it is never factored for speed. Parallel independent training jobs may also use separate CLI processes with explicit device IDs and budgets. Automatic distributed joint-state execution and multi-candidate readout optimization are not implemented.

## Resource contract

Budgets expose RAM/VRAM/disk bytes, warning threshold, free-disk reserve, rows, operations, candidates, pending messages, chunk sizes and checkpoint/progress cadence. Defaults: 16 GiB RAM/VRAM/disk and warning threshold, 100,000 rows per partition, 1,000,000 editor operations and 64 candidates. Raise supported budgets explicitly. Warnings also require the GUI authorization checkbox or CLI `--authorize`; authorization never overrides an impossible allocation. GPU selection never silently falls back to CPU.

The complex128 state size is exactly `16 * 2**qubits` bytes. Estimates additionally count CPU tensor temporaries (up to four states), GPU reductions (four states plus context allowance), host runtime overhead, pending messages, records, observations and checkpoint generations. Hardware free capacity is checked. Disk quota/free reserve are monitored during records/checkpoints. Actual OS RSS/peak, GPU pool usage, state size, I/O, transfers and timings are recorded separately. Estimates are planning figures, not OS reservations or guarantees against competing applications. Runtime estimates remain null without matching calibration.

Full retains accepted limits: six complete logical densities, 256 Research rows and 16 candidates. The established Program selected mode retains its 20-qubit limit. Computing replaces that limit with allocation budgets; verification includes 22-qubit gate execution. Construction supports 64 modules, while adapter integer indexing stops at 62: **indexing is not tested capacity**. A 40-qubit complex128 state alone is 16 TiB. No 40-qubit execution is advertised.

Disk-backed state execution differs from streaming records. Explicit bounded reads/writes perform gates, entanglement, reductions and measurement without mmap or whole-vector temporaries. Proof uses a 1 MiB 16-qubit state and 4 KiB I/O chunks (32 KiB explicit array working bound). Python/library RAM and OS cache are additional. I/O throughput includes OS caching; it is not cold-drive throughput. This experimental executor does not make enormous simulations practical automatically.

## Recording and recovery

| Profile | Retained evidence | Supported inspection |
|---|---|---|
| Full | Existing complete small-system history | Timeline, pairs, messages, JSON/CSV and established branching |
| Streaming | Operation/causal deltas, RNG boundaries, routes, branch weights, selected densities/pairs and responses | Chunk inspection, retained-evidence replay, checkpoint resume |
| Training | Operations/causal deltas, features, objectives, requested/effective inputs, parameters, predictions | Feature/causal replay, checkpoint resume; intermediate densities intentionally absent |

Chunks are immutable SHA-256-chained JSONL with a derived SQLite index. `computing_cli.py recover-index RUN/records` rebuilds an index from intact chunks. Uncommitted `.pending` files are ignored by replay. No historical chunks are silently dropped. Only **two committed live-state checkpoint generations** are retained, an explicit storage policy. A failed operation does not replace a good checkpoint with a possibly partially applied state.

```bat
python -B computing_cli.py execute my-job/sequence.json --output my-job/resumed --resume my-job/sequence-run
python -B computing_cli.py execute my-job/training.json --output my-job/trained --resume
python -B computing_cli.py execute my-job/search.json --output my-job/search --resume
python -B computing_cli.py replay my-job/resumed --output my-job/replay --root my-job
```

Ctrl+C requests cancellation at an operation boundary. Resume checks source/data/configuration hashes, vector integrity/normalization, joint state, RNG, messages, routing, execution position and readout statistics. New sibling attempts retain parent bytes and explicitly supersede any suffix after the checkpoint. Keep sibling attempts together. A cancellation before state creation has no checkpoint; restart from the unchanged job. Replay explicitly executes CPU and compares retained numerical/causal evidence, excluding timing and optional readout predictions. Arbitrary historical branching remains a Full-only UI feature.

## Five export scopes

```bat
python -B computing_cli.py export model my-job/trained/model.json compact-model.json
python -B computing_cli.py export deployment my-job/trained/model.json deployment.zip
python -B computing_cli.py export training my-job/trained training-checkpoint.zip --job my-job/training.json
python -B computing_cli.py export live my-job/sequence-run live-state.zip
python -B computing_cli.py export research my-job complete-research.zip
python -B computing_cli.py infer compact-model.json my-job/inference-source.json --output predictions
```

Compact models contain architecture, parameters, feature order, input/quantization settings, train-only normalization/weights and source identities, without training rows/history. Deployment adds lightweight matching source and instructions, not GPU binaries. Working memory is still necessary. Verification hides the original training data/campaign and executes inference from a separate deployment extraction.

Training export includes declared CSV data, job, campaign and checkpoints; keep output under the job root. Live export contains joint state/execution metadata, not full datasets or journal lineage. Research export includes every file under the selected directory; choose the campaign parent for resumed histories. Nothing uploads automatically. Formats are data-only JSON, raw complex128, CSV, SQLite and ZIP; no pickle or executable JSON hooks.

QK26-D uses committed version-2 journals and exact-source replay. Changed source bytes require the explicit `--numerical-equivalence` replay option; this cannot relax architecture/configuration identity. Imported authorization is ignored: use current GUI confirmation or CLI `--authorize`. Historical version-1 sessions retain their QK26-C runtime. See [production reliability](PRODUCTION_RELIABILITY.md) for recovery and shared-storage accounting.

See [GPU/server setup](GPU_SERVER_GUIDE.md), [formats](COMPUTING_FORMAT.md), [verification](VERIFY.md) and the QK26-D production-readiness report. Stop at GPT review and owner testing; no publication or new license grant.
