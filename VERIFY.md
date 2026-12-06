# Verify the release

Before creating `.venv` or running tests, verify the receipt's ZIP hash and the included `MANIFEST.sha256` using `python -B verify_manifest.py`. The manifest excludes only itself. Scientific runtime identity is separately checked at import and in the suites. The public source catalog covers the 27 unchanged accepted files actually distributed; the private archive preserves the complete 659-file authority set.

Use a **disposable extraction** with the verification dependencies from INSTALL.md. Inherited tests write generated evidence beneath that extraction; this is not a modification of the retained release archive. Do not include `.venv` or generated private logs in a redistributed source ZIP.

```bat
.venv\Scripts\python.exe -B tools/verify_research.py --output ..\extended-release-checks
```

The wrapper runs the complete inherited release campaign: 90 inherited/QK25 automated checks plus 15 Research checks with socket creation disabled, 177 existing Tk workflow predicates, native geometry/chirality audit, 30 demonstration/control cases, preserved Qutrit validation/offline execution, old architecture migrations, CLI replay, external optimization and reload, 15 release UI checks and long sessions at 160/512 operations. It then runs 17 Research interface predicates, all eight demonstration areas (including 259 ordinary session replays and two branch replays), eight Research CLI checks and external training/reload. It retains stdout/stderr on failure and stops, rather than calling a timed-out combined campaign a pass. A graphical desktop and Tkinter are required for interface checks. Native Windows dialog/button smoke tests are separate evidence, not simulated by this wrapper. `tools/verify_release.py` remains available for the inherited campaign alone.

The final public verification summary omits owner paths and duplicated full recordings. Full raw development/verification logs, source mapping, installation logs and failed attempts remain in the separate private review package. CPU times are observations on the test machine, not portable performance promises. Tracemalloc measures Python/NumPy allocations and changes timing; it is not total process memory.

## Replay a recorded program

```bat
.venv\Scripts\python.exe -B tools/replay_experiment.py my-experiment.json
```

Supported input is `trioctagon-program-experiment`, version 1, exported by QK25/QK26. It reconstructs the declared state with the recorded seed/backend, queues the actual scoped inputs/parameters/components/continuation operations, executes the completed prefix, and compares raw local/pair/full recorded numerical states, branch records, messages, selector states and RNG. Completed, partial, explicitly stopped and route-rejected recordings are tested. A recorded failed route is retried and must reject identically. Unexecuted operations remain planned, not treated as completed.

The verifier does **not** load an arbitrary live-state checkpoint or compare wall-clock timings. It does not accept older Observer comparison schemas, compact CLI outputs, malformed/truncated files, unknown future control events or files over 256 MiB. Older version-1/2/3 architecture migration and deterministic full-network replay are tested by the inherited CLI suites. For non-route failures, the exported completed prefix is reconstructible; this utility does not certify arbitrary failed Python exceptions or side effects before an unsuccessful operation. Use an architecture plus its original settings to rerun older Observer experiments through that mode.

Raw numeric comparisons use explicit `2e-10` absolute/relative tolerance to allow ordinary floating-point variation. RNG and classical identities must agree exactly. For different Python/NumPy/platform versions, retain the original export and investigate any rejected replay rather than rewriting its values. A hash certifies file identity, not mathematical truth.

The exact-membership manifest intentionally detects added files, including a locally created environment. Reverify an untouched extraction; keep local installations and test outputs separate from the frozen ZIP.

QK26-B additionally verifies every successful route, policy transition, operation/invocation identifier and deterministic execution diagnostic. Tamper tests reject forged connection IDs and causal records. Host versions and added GUI files may differ for historical recordings; unchanged computational source hashes are still required. For a Research branch use `quantum_research.verify_branch(path)`, which verifies the parent, exact reconstructed prefix, permitted future overrides and child. Raw/quantized readout reload, delayed/speed settings, binary measurement feature encoding and explicit sequence boundaries are covered by the focused tests. See RESEARCH_FORMAT.md for the comparison scope.
# QK26-C additional verification

Run on a disposable extraction, using output directories outside the source payload:

```bat
python -B tools/verify_research.py --output inherited-proof
python -B tests/computing_jobs.py --output scalable-cpu-proof
python -B tests/computing_adapters.py --output adapter-cpu-proof
python -B tests/workflows_computing.py --output computing-ui-proof
python -B tests/computing_cli_workflows.py --output computing-cli-proof
python -B tests/computing_boundaries.py --output computing-boundary-proof
```

In a separately installed GPU environment, add `--gpu` to computing_jobs.py and computing_adapters.py. Run `tools/benchmark_computing.py --gpu --output resource-benchmark` for isolated-process warm timings, with no concurrent compute campaigns. Tk workflow checks need a graphical desktop. GPU tests reject unavailable hardware; they do not silently skip or fall back. The released benchmark is one Windows RTX 4090, not a multi-GPU/Linux result. Preserve logs from failures as well as passes.

## QK26-D reliability, interoperability and stress

On a disposable extraction, after verifying its manifest:

```bat
python -B tests/production_reliability.py --output ../reliability-proof
python -B tests/production_ui.py --output ../resource-dialog-proof
python -B tests/kernel_training_verification.py --output ../kernel-training-proof
python -B tests/interop_verification.py --output ../interop-proof
python -B tests/production_stress.py --gpu --output ../production-stress-proof
```

The interoperability test needs the optional Qiskit environment. The stress campaign with `--gpu` needs actual CuPy/NVIDIA execution; omit that flag for its CPU portion. UI checks require Tk and a desktop. The stress test deliberately terminates only a child process it creates, retains interrupted output, and tests recovery and bounded memory/VRAM pressure. It does not exhaust the owner's machine. The tiny inherited disk-exhaustion fixture now uses 65,536 bytes instead of 13,000 because version-2 accounting includes SQLite/commit metadata and temporary writes; the original fixture is retained in the accepted archive.

Run audits in the optional audit environment and retain nonzero reports for review:

```bat
python -m ruff check . --output-format json --output-file ../ruff.json
python -m ruff check --isolated --select F821,F822,F823,E9 .
python -m bandit -r . -f json -o ../bandit.json
python -m pip_audit --vulnerability-service osv -f json -o ../dependency-audit.json
```

Default Ruff findings depend on configuration; the report records actual versions/settings and individual dispositions. Broad exception catches at UI/CLI/failure boundaries intentionally produce explicit rejected/cancelled receipts. Do not automatically rewrite the 27 accepted scientific source files. Dependency audits are advisory snapshots; repeat them for a new environment. See the QK26-D audit report for retained findings, certificate-trust handling and installer remediation.



The original campaign descriptions above remain reproducible procedures, not a claim that every optional campaign was repeated at publication. See RELEASE_VERIFICATION.md for the final release checks. Licensing changes are recorded in RELEASE_STATUS.md; historical evidence remains unchanged.

For Git checkouts, run exact-membership verification on an exported tree or the release ZIP, before creating an environment. The unchanged verifier treats `.git` and locally generated files as extra members. For example, `git archive --format=zip --output=../source-check.zip v0.1` exports the tracked tree without Git internals.
