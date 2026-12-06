# Final release verification — 2026-12-06

All selected final release checks passed in a newly created isolated Windows
Python environment. QK26-D executable sources and the 27 scientific files are
unchanged. No original archive or existing owner environment was modified.

## Identity and installation

The accepted archive SHA-256 was exactly
`822f752c36134272f27e883561a76d7f4530f3b30a64a41d404799533738589c`.
CRC, 252-file membership and all 251 input manifest entries passed.
All **130 executable files**, **27 scientific files** and **23 historical
verification/report files** remain byte-identical. The final archive has a new
manifest and externally supplied checksum because licensing/docs changed.

Fresh installation used Python 3.11.15, NumPy
2.4.4, SymPy 1.14.0 and
mpmath 1.3.0; pip 26.3
and setuptools 84.1.0. `pip check` passed.
Installation used normal certificate verification and Windows trusted roots.
One wrapper invocation misquoted the setuptools requirement; it rejected before
installation and was corrected. Original failure and success logs were retained.

## Executed checks

`tools/verify_research.py` completed its full inherited release and Research
workflow. This included **105 tests with socket creation disabled**, geometric
and connection checks, actual Tk workflows, Qutrit validation, CLI replay,
external training/reload and endurance/history replay. No networking was needed
by the application during the offline unit suite.

| Additional final check | Result |
|---|---|
| adapters | 28 passed |
| jobs | 30 passed |
| reliability | 22 passed |
| computing_ui | 13 passed |
| resource_ui | 6 passed |
| cli | 17 passed |

The CPU adapter suite includes the existing bounded Disk adapter comparisons.
The jobs suite verified cancellation/resume, tamper rejection, resource quotas,
20 independent candidate executions, detached compact deployment and inference
without original training records. Numerical outcomes are test evidence, not a
new scientific or performance campaign.

The deployment ZIP was independently opened and its mandatory license/scope/
credit bytes compared against the release. The explicit deployment inventory
carries both license texts, native notices, NOTICE and current release status.
The accepted export implementation still emits historical pending-authorization
wording in DEPLOYMENT.md; RELEASE_STATUS.md and LICENSE_SCOPE.md supersede it.
No executable patch was made to remove this cosmetic legacy string.

Commands and aggregate results are recorded in
[the machine-readable receipt](provenance/FINAL_RELEASE_VERIFICATION.json).
Full stdout/stderr, regenerated experiment records and installation logs are
retained privately; their root log hashes are in that receipt. Runtime timings
there are observations of this verification run, not comparative benchmarks.

## Limits and unchanged evidence

GPU, optional Aer/MPS/OpenQASM comparisons, original optimization/timing
campaigns and vulnerability scans were **not rerun** for this documentation-only
release. Their accepted QK26-D evidence remains unedited and separately labeled.
The automated Tk checks use real callbacks and workers; a new native pointer/
dialog manual test was not performed. Live Linux/container and multi-GPU
execution remain unverified. Six existing application screenshots were inspected
for private content and retained unchanged.

The approved source inventory contains no private TORMENT source, historical
ZIP, QK27, neural-unit or QK28 material. A bounded privacy pattern screen found
no matches in the accepted application payload. Licensing and metadata changes
do not establish mathematical correctness, hardware availability or learning
superiority.

An initial local Git staging check detected that a newly added ignore rule also matched the retained QK3 fixture. It stopped before publication. The rule was scoped to root-generated output only; the failed local candidate and logs were preserved separately. All executable and scientific bytes remained unchanged. Final Git membership is checked against every release file before publication.
