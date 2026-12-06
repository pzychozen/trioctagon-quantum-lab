"""Verify every distributed file against the frozen recovery-style manifest."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
entries={}
for line in (root/'MANIFEST.sha256').read_text(encoding='utf-8').splitlines():
    digest,name=line.split('  ',1);path=(root/name).resolve()
    if not path.is_relative_to(root) or name in entries:raise SystemExit('Invalid manifest entry: '+name)
    entries[name]=digest
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise SystemExit('Byte mismatch: '+name)
actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p!=root/'MANIFEST.sha256' and '__pycache__' not in p.parts}
if actual!=set(entries):raise SystemExit('Unexpected/missing files: '+str(sorted(actual^set(entries))))
print(f'{len(entries)} manifest entries verified; exact payload membership (ignoring Python caches).')
