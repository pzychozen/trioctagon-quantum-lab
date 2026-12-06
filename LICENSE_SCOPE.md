# Licensing scope — TriOctagon Quantum Lab v0.1

Authorized by the owner on 2026-12-06. This scope applies only to the approved
QK26-D source distribution and its explicit file inventory. It does not license
the historical quantum-kernel repository, private TORMENT sources, research
archives, unrelated papers, or the separate QK27, neural-unit and QK28 campaigns.

## Apache-2.0

Owner-controlled application and runtime software, adapters, verification tools,
tests, synthetic examples, software-use documentation, application screenshots,
release metadata and engineering verification reports are licensed under the
unmodified [Apache License 2.0](LICENSE). Copyright 2026 Hilmir Frímann Halldórsson /
pzychozen, to the extent those rights are held by the owner. Existing inline
notices remain effective. No additional rights in third-party material are granted.

The preserved native `legacy/authorities/native/kernel_physics/geometry.py` keeps
its existing Apache-2.0 status and the exact, unchanged
[native scope](legacy/authorities/native/LICENSE_SCOPE.md). The new application
grant does not broaden that native scope to historical research.

## CC BY 4.0

The following approved research-derived support data, including associated
engineering result datasets under `verification/`, is licensed under the
unmodified [Creative Commons Attribution 4.0 International license](LICENSES/CC-BY-4.0.txt):

- `accepted_qk20/authority/CONNECTION_LEDGER.json`
- `accepted_qk20/qk20/data/geometry.json`
- `lab/coordinates.json`
- `legacy/research/QK3/evidence/run_03/ENTANGLEMENT.json`
- `legacy/runtime/data/shell_graph.json`
- JSON/CSV numerical and verification datasets in `verification/`, except
  `EXECUTION_SOURCE_HASHES.json`, which is Apache-2.0 release metadata.

Attribution: Hilmir Frímann Halldórsson / pzychozen, **TriOctagon Quantum Lab v0.1**,
accepted QK26-D scientific support data (2026), with the contribution credits in
[NOTICE](NOTICE). Retain original source and scientific attribution, link the
license and identify changes when adapting the data. Where available, include
the distribution/release URL from which you obtained it. Licensing is not
independent scientific validation.

## Remaining categories and exact membership

Owner-controlled provenance catalogs and hash inventories are Apache-2.0 release
metadata. Software engineering reports and screenshots are Apache-2.0 software
documentation. Numerical verification datasets are assigned CC BY 4.0 above.
License texts and original legal notices are preserved legal material; the
inventory does not purport to relicense them. Separately installed dependencies
retain their own terms: see [third-party notices](THIRD_PARTY_NOTICES.md).

`LICENSING_FILE_INVENTORY.json` explicitly assigns every source-distribution file.
Generated compact deployments carry this scope, both license texts, NOTICE,
credits and dependency notices. Their application-source subset inherits the
same assignments. A user's trained model, inputs and recordings require their
own rights review; this grant does not license arbitrary user data.

The licenses apply regardless of older preparatory wording in preserved reports
or the unchanged runtime's generated DEPLOYMENT.md. See [release status](RELEASE_STATUS.md).
