"""Portable imports of accepted bytes. The archive is the independent anchor.

This adapter changes paths only; scientific implementations live in runtime/.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PIN = '83a7c0f5e21e1314a7fcf542dafebd2556433ff7'
ARCHIVE_SHA = '41281a2eb4fa5a0b1ad101ba75e733b76cda994b37003948d5152a7468d2b9af'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def catalog():
    data = json.loads((ROOT / 'provenance/ACCEPTED_FILES.json').read_bytes())
    if data['native_commit'] != PIN or data['native_repository'] != 'pzychozen/trioctagon-physics':
        raise RuntimeError('Wrong native scientific authority')
    return data


def configure():
    # Explicit paths take precedence over unrelated installed kernels.
    for folder in ['app', 'runtime', 'integration']:
        path = str(ROOT / folder)
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)


def checked(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise RuntimeError('Import is outside this repository')
    relative = path.relative_to(ROOT).as_posix()
    entries = [r for r in catalog()['files'] if r.get('path') == relative]
    if len(entries) != 1 or sha(path) != entries[0]['sha256']:
        raise RuntimeError('Accepted source bytes changed: ' + relative)
    return path


def verify_inputs():
    data = catalog()
    rows = [r for r in data['files'] if r['storage'] == 'exact-file']
    for row in rows:
        path = ROOT / row['path']
        if not path.resolve().is_relative_to(ROOT) or sha(path) != row['sha256']:
            raise RuntimeError('Accepted bytes changed: ' + row['path'])
    return len(rows)


def verify_archive():
    data = catalog()
    archive = ROOT / data['accepted_archive']['path']
    if sha(archive) != ARCHIVE_SHA or data['accepted_archive']['sha256'] != ARCHIVE_SHA:
        raise RuntimeError('Accepted delivery ZIP changed')
    rows = data['files']
    with zipfile.ZipFile(archive) as source:
        names = [i.filename for i in source.infolist() if not i.is_dir()]
        if len(names) != len(set(names)) or set(names) != {r['archive_member'] for r in rows}:
            raise RuntimeError('Archive membership mismatch')
        for row in rows:
            content = source.read(row['archive_member'])
            if len(content) != row['bytes'] or hashlib.sha256(content).hexdigest() != row['sha256']:
                raise RuntimeError('Archive member mismatch: ' + row['archive_member'])
        manifest = source.read('QK4/MANIFEST.sha256').decode('utf-8')
        expected = {line.split('  ', 1)[1]: line.split('  ', 1)[0] for line in manifest.splitlines()}
        if set(expected) != {n.removeprefix('QK4/') for n in names} - {'MANIFEST.sha256'}:
            raise RuntimeError('Original manifest membership mismatch')
        for name, digest in expected.items():
            if hashlib.sha256(source.read('QK4/' + name)).hexdigest() != digest:
                raise RuntimeError('Original manifest mismatch: ' + name)
    return {'archive_members': len(rows), 'original_manifest_entries': len(expected),
            'exact_accessible_files': verify_inputs(), 'archive_sha256': ARCHIVE_SHA}


def module(name, path):
    path = checked(path)
    if name in sys.modules:
        result = sys.modules[name]
        if Path(getattr(result, '__file__', '')).resolve() != path:
            raise RuntimeError('Imported module path collision: ' + name)
        return result
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    try:
        spec.loader.exec_module(result)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return result


def record(item):
    path = Path(item.__file__).resolve()
    return {'module': item.__name__, 'path': str(path), 'sha256': sha(path)}


configure()
