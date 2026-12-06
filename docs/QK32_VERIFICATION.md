> Historical preparation/release record. Current beta.2 publication authority is documented in [QK32 release status](../QK32_REVIEW_STATUS.md). Original findings and limitations below remain unchanged.

# QK32 verification — v0.2-beta.2 review candidate

Prepared 2026-12-06. The gate catalogue, editable circuit library, route-aware execution, numerical custom-unitary interface and Native Lab component selector are implemented in an isolated copy of accepted commit `1e80cde158aa5c902cbb1b397f7d239c632eafde`. This is a software engineering update, not a new scientific result. No Git writes or publication occurred.

## Executed verification

| Check | Result |
|---|---|
| Existing and new offline unit suite | 116/116 passed, including 105 inherited tests |
| New unitary types | 15, independently checked on basis columns, complex superpositions, inverses and controlled relative phases |
| CPU / RTX 4090 GPU / Disk / Qiskit / actual QASM / MPS / encoded geometry | Passed; maximum phase-aligned new-gate comparison error 6.21e-16 |
| QFT / inverse QFT, QPE, Grover, arithmetic, Boolean logic | Passed independent expected matrices/results |
| Entangled reset | Both forced branches, sampled channel (8,192 Aer shots), branch weights and conditional partner states checked |
| Routes | Basic/Core/Gap; all three-target pairs; cyclic progression; missing/disabled/ambiguous rejection; retained prior/rejected route history |
| Custom U | CPU and QASM verified; nonnumeric/nonfinite/nonunitary/wrong-size rejected; GPU/Disk/MPS/geometric restrictions explicit |
| Old accepted checkpoints | Actual beta.1 scalable and hybrid checkpoints resumed to bitwise-identical final vectors |
| Native acceptance regression | 605 checks, 313,400 numerical comparisons; maximum CPU/GPU difference 1.53e-14 |
| GPU infrastructure | 16 checks and 37,750 comparisons passed, including 512-kernel bounded regression |
| Hybrid controls | 31 inherited controls plus new positive/negative/zero/manual component selection and U-parameter feedback |
| Inherited interop | 65 unitary cases plus measurement/MPS/truncation controls |
| Reliability and resource UI | 22 reliability checks and 6 real Tk resource/authorization checks passed |
| Main Windows app | 14 new GUI workflows; inherited Program workflows passed |
| Clean relocated replay | Offline suite, native CPU integration, frozen readout replay, all optional new-gate adapters and Windows GUI passed again |

Structured receipts and input checkpoint fixtures are in `verification/qk32/`. Existing historical scientific/research evidence is retained separately and unedited. Public receipts normalize local path prefixes only where necessary; complete original local logs remain in the isolated work directory. No numerical values were rounded or repaired for publication.

The final routing-record check found and fixed an engineering error: adopting a composite gate's disposable routing state could discard older decisions. Tests now cover consecutive composites and rejected attempts. Gate phases, native mathematics and accepted scientific results were unaffected. The clean-copy verification was repeated after this fix.

## Preservation and limits

All **150 protected files** under accepted_qk20, legacy, native_lab, data, survey and historical verification match beta.1 byte-for-byte. The accepted source catalog verifies 27 files, and the native authority verifies 35 original sources. Imported native sources are checked by the existing authority loader. `provenance/QK32_STARTING_RELEASE.json` preserves all 417 starting-release hashes; the candidate manifest and redistribution inventory define the new payload.

Backend support is deliberately bounded: Custom is ideal CPU only; geometry stays at the accepted one-to-three-shell ideal boundary; symmetric-noise unitary tests use the original one/two-shell model. No noisy reset instrument or noisy-network extension is supplied. MPS/QASM have explicit projection restrictions. Source-bound job replay retains its strict source-identity rule. Mathematical direct controls remain hypothetical; no new efficiency or hardware claim.

Windows Tk workflows exercised real widgets, worker execution, files and rendering. Screenshots are actual application windows. File-dialog pointer selection and the owner's exploratory usability review remain separate. Linux QK32 GUI and additional GPU hardware were not tested. Existing beta.1 Linux evidence is historical, not a new beta.2 run.

## Reproduce

Use a disposable extraction because verification creates result files and GUI captures. Create an isolated Python 3.11 environment using INSTALL.md. Verify the untouched extraction first with `python verify_manifest.py`. Then run:

```
python tools/verify_qk32.py --output ../qk32-checks
python tests/qk32_legacy_checkpoint.py
```

After optional GPU/Aer dependencies are installed, add `--optional-backends`. On Windows add `--windows-ui` for actual GUI workflows. Core installation does not require those optional dependencies. Per-test source files and complete numerical receipts accompany the candidate.

**Recommendation:** submit this bounded functionality update for GPT review, then use the new circuit editor for experimentation. No publication, integration into accepted installations, or additional research campaign is proposed before that review.
