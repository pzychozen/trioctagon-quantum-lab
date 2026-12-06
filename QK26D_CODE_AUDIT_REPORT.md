# QK26-D code and dependency audit

Executed 2026-12-06 in new isolated environments. Scientific authorities remain byte-for-byte unchanged. This report records findings and bounded review, not a security certification.

## Tools and results

Ruff 0.17.6: `F821,F822,F823,E9` produced zero programming errors. The separately selected quality rules produced 775 findings. Rules: `I001,F401,C408,RUF007,BLE001,RET501,PLR1711,PERF102,UP024,F841,TRY004,B023,FURB157,SIM102,PIE810,UP031,SIM117,PLW1510,RUF059,F811,C401`. This was a declared focused rule set, not all Ruff rules. Nonzero quality exit status is retained.

Bandit 1.9.4 recursively scanned Python: 121 findings, 120 low and one medium, zero high. `B604` at `lab/engine.py` is a data-dictionary keyword false positive. Assertions belong to tests/internal invariants; parser/resource authorization does not rely on running with assertions disabled. Subprocess sites use known local argument arrays and reviewed return-code handling. The Windows folder opener now requires a directory rather than accepting any existing path.

Each of the 896 emitted findings has its path, line, rule, source SHA-256 and disposition in private `AUDIT_DISPOSITIONS.json` (SHA-256 `18e813716e80898196483afd3ea2f213f7155eb62af5552b14098d437e2cbaeb`). Repeated reviewed patterns share a rationale. This includes import/style cleanup deferred to avoid unrelated accepted-source edits, synchronous loop closures, explicit error-reporting boundaries and intentional test subprocess failures. There is no clean-lint claim.

pip-audit 2.10.1 with OSV found two distinct advisories in the initially installed setuptools 79.0.1 (one duplicated service entry): PYSEC-2026-3447/CVE-2026-59890 and GHSA-xmj3-9gf7-h52w. Only the new optional/GPU environments were upgraded to 84.1.0. Both final complete dependency scans returned **No known vulnerabilities found**. Raw initial/final JSON, tool logs and package/version/license inventories are retained. The default certificate chain initially failed, and a subsequent PyPI service request stalled; the successful scan used OS trust via pip's bundled truststore with TLS verification enabled and the OSV service. No certificate bypass was used. No accepted environment was repaired in place.

## Reviewed boundaries and corrections

- JSON rejects duplicate keys, nonfinite values and oversized metadata. CSV is streamed with bounded fields; relative source paths are contained. Checkpoints are data-only complex128 and JSON, with dimensions, norm, bytes and hashes checked; no pickle loading.
- Archive members use explicit contained paths. Symlink escapes and generated manifest/name collisions reject. Deployment uses an exact reviewed inventory, includes the extensionless native Apache license, and independently rereads CRC, membership and hashes.
- Exact replay binds raw data bytes, architecture, configuration, initialization and deterministic events. Numerical equivalence is explicit and does not loosen computational identity. Journals/checkpoints/completion receipts anchor committed prefixes; a torn orphan is not a completed result.
- Imported job/model/budget authorization is stripped. Only current GUI confirmation or explicit CLI authorization can permit a threshold warning; impossible allocations still reject. Native Yes/No and callback tests both passed.
- Same-output controllers use OS locks. Cooperating quota writes serialize and account for retained attempts. A removed transient SQLite journal is tolerated during a directory-size snapshot; missing committed evidence is still a replay error.
- CPU/GPU budgets, worker aggregates, CUDA used/reserved pools, cgroup/affinity/rlimit fixtures, temporary checkpoint allowance and free-space reserve are covered. These estimates do not reserve resources or prevent an external process from consuming capacity.

## Remaining limits

User-edited source is executable Python, not a sandbox. Checksums establish byte identity, not signatures or trustworthiness. Raw directory exports can contain private data and must be reviewed before sharing. Dynamic hardware usage and filesystem snapshots can race external programs. Linux resource fixtures are not a live Linux test. Approximate MPS has no certified global error bound. Dependency advisories evolve; repeat audits on any rebuilt environment. No public redistribution license has been newly granted.

Public package inventories: `LICENSING_FILE_INVENTORY.json`, `provenance/DEPLOYMENT_INVENTORY.json`, `verification/PRODUCTION_DEPENDENCIES_OPTIONAL.json`, `verification/PRODUCTION_DEPENDENCIES_GPU.json`. Dependencies are not vendored. Existing native notices remain in their original scope.
