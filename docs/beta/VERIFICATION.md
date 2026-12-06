# Release verification

The beta is prepared from a fresh clone and a new isolated Windows Python 3.11
environment. The original development environments and accepted research archives
were not modified. The public archive contains no dependency on those folders.

| Check | Local result |
|---|---|
| Preserved quantum regression suite | 105 tests passed, socket networking denied |
| Native/hybrid acceptance | 605 checks, 313,400 numerical comparisons; maximum CPU/GPU difference 1.535e-14 |
| GPU infrastructure | 16 checks, 37,750 comparisons through 512 connected kernels; maximum difference 1.033e-14 |
| Adaptive teleportation | All four branches, corrected/uncorrected weighted ensembles and disconnected control passed |
| Checkpoint recovery | Pending messages, buffered observations, interrupted writes, commit boundaries and disk-budget exhaustion passed |
| Scanner | Pause/resume and interrupted continuation match uninterrupted outcomes |
| Offline CPU integration | Original native engine, compact observers, eight integration scenarios and native source identity passed |
| Readout portability | 216 saved-fit Windows audit; 27 public SVD fixtures; scientific decisions/metrics agree, coefficient limitations retained |
| Windows UI | 18 automated real-Tk workflows, real GPU, independent inspection and 512-kernel view; separate launch of all three Windows launchers verified |

These are executed engineering checks, not an owner manual usability sign-off.
The Windows GPU was an NVIDIA GeForce RTX 4090. A harmless CuPy CUDA_PATH discovery
warning was present; actual CUDA computations passed. The source-only release
does not include CUDA or promise compatibility with every driver/GPU combination.

The public CI workflow independently installs the CPU dependencies on Windows and
Linux and runs the preserved 105-test suite, CPU integration, the 27 portability
fixtures and checkpoint commit-boundary tests. Its result is recorded separately
in the final release receipt and [repository Actions](https://github.com/pzychozen/trioctagon-quantum-lab/actions).
The local Windows receipt does not itself certify Linux. Linux GUI and Linux CUDA
were not independently tested; macOS was not tested.

## Replay

From a clean extracted source archive after dependency installation:

```text
python verify_manifest.py
python tests/beta_cpu.py
python tests/beta_portability.py
python tests/beta_commit_boundaries.py
```

For the stable suite first create an `evidence` directory, then run
`python tests/run_checks.py`. GPU checks are explicit scripts:
`tests/beta_acceptance.py`, `tests/beta_hybrid_controls.py`,
`tests/beta_infrastructure.py`, `tests/beta_runner_recovery.py`.
The Windows-only `tests/beta_dashboard_workflows.py` opens actual windows and
regenerates screenshots. Test-generated `results`/`evidence` are not release inputs.
Check the manifest before running writing tests or use a disposable extraction.
The unchanged legacy manifest verifier expects an archive without `.git`.

`provenance/NATIVE_SOURCES.json` checks all 35 original vendored files and notices;
`provenance/STABLE_RUNTIME.json` records 129 unchanged stable runtime/test/launcher
files against the v0.1 main commit. File licensing is explicit in
`LICENSING_FILE_INVENTORY.json`. The published ZIP has its own SHA-256 sidecar;
the final release receipt verifies downloaded Git and release-asset bytes.

No full new native research campaign, historical timing campaign, Stage D,
hardware test or new scientific investigation is part of this release.
