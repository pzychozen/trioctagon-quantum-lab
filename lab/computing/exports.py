"""Explicit export scopes; portable JSON, raw complex128 and immutable records."""
from pathlib import Path
import zipfile,hashlib
from .storage import read_json,hash_file,load_checkpoint
from .training import export_deployment
from pathlib import PurePosixPath

def bundle(files,destination,note):
    dest=Path(destination)
    if dest.exists():raise ValueError('Export destination exists.')
    if set(files)&{'EXPORT_SCOPE.md','MANIFEST.sha256'}:raise ValueError('Export root contains reserved manifest/scope names; select a containing directory to preserve them under a subdirectory.')
    hashes=[]
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for name,path in sorted(files.items()):
            if PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts or ':' in name or '\\' in name or Path(path).resolve()==dest.resolve():raise ValueError('Unsafe archive path.')
            z.write(path,name);hashes.append(f'{hash_file(path)}  {name}\n')
        data=note.encode('utf-8');z.writestr('EXPORT_SCOPE.md',data);hashes.append(f'{hashlib.sha256(data).hexdigest()}  EXPORT_SCOPE.md\n');z.writestr('MANIFEST.sha256',''.join(hashes))
    return dict(file=dest.name,bytes=dest.stat().st_size,sha256=hash_file(dest),files=len(hashes)+1)

def export_live(directory,destination):
    root=Path(directory).resolve();meta,_=load_checkpoint(root/'checkpoint');g=meta['generation']
    files={'job.json':root/'job.json','checkpoint/latest.json':root/'checkpoint/latest.json'}
    for suffix in ('json','bin'):files[f'checkpoint/state-{g:08}.{suffix}']=root/'checkpoint'/f'state-{g:08}.{suffix}'
    return bundle(files,destination,'# Live computational state\nComplete joint vector, RNG, routing, messages and execution position. This is not a research history or training dataset. Use the matching runtime and job architecture to restore a ScalableSession; continuation of the original CSV job additionally needs its verified data and journal lineage. No pickle or executable object deserialization.\n')

def export_research(directory,destination):
    root=Path(directory).resolve();dest=Path(destination).resolve()
    if dest.is_relative_to(root):raise ValueError('Archive destination must be outside the evidence directory.')
    if any(root.rglob('*.pending')):raise ValueError('Evidence has pending writes; finish/cancel the job before export.')
    if any(not p.resolve().is_relative_to(root) for p in root.rglob('*')):raise ValueError('Research export contains a symlink escaping its selected root.')
    return bundle({p.relative_to(root).as_posix():p for p in root.rglob('*') if p.is_file()},dest,'# Research archive\nAll selected directory bytes, including immutable records and completed attempts. For a resumed run select the campaign directory containing its parent attempts. External CSV sources are not implicitly copied; retain their bytes separately or use the resumable training export.\n')

def export_training(job,directory,destination):
    job=Path(job).resolve();root=job.parent;directory=Path(directory).resolve();data=read_json(job)
    if not directory.is_relative_to(root):raise ValueError('For portable training export keep campaign output under the job directory.')
    if data.get('action')!='train':raise ValueError('Training checkpoint export requires a training job.')
    files={job.name:job}
    for spec in data['sources'].values():
        if spec['kind']=='csv':
            p=(root/spec['path']).resolve()
            if not p.is_relative_to(root):raise ValueError('Dataset escapes the job root.')
            files[p.relative_to(root).as_posix()]=p
    for p in directory.rglob('*'):
        if not p.resolve().is_relative_to(root):raise ValueError('Training evidence contains a path escaping the job root.')
        if p.is_file():files[p.relative_to(root).as_posix()]=p
    return bundle(files,destination,'# Resumable training package\nIncludes the declared job, CSV inputs and all current campaign attempts, models, readout accumulators and joint-state checkpoints. Use the matching runtime: computing_cli.py execute JOB --output CAMPAIGN --resume. Paths are relative to this archive root. No application source or GPU libraries are included.\n')
