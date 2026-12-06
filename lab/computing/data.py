"""Incremental finite numerical inputs. Large CSV files never become a row list."""
from pathlib import Path
import csv,hashlib,sqlite3,tempfile,math,json
from ..program import number
from .storage import hash_file,digest
from .resources import Budget,ResourceError

class Source:
    def __init__(self,spec,root='.'):
        self.spec=spec;self.root=Path(root).resolve()
        if not isinstance(spec,dict) or spec.get('kind') not in ('csv','inline'):raise ValueError('Source kind must be csv or inline.')
        allowed={'kind','path','input_columns','target_columns','sequence_column','score_column','boundary_every','sequence_prefix'} if spec['kind']=='csv' else {'kind','rows','sequence_prefix'}
        if set(spec)-allowed:raise ValueError('Unknown data-source field.')
        if spec['kind']=='csv':
            if not isinstance(spec.get('path'),str) or ':' in spec['path'] or len(spec['path'])>4096:raise ValueError('CSV path must be a bounded portable relative path, not a drive or URL.')
            path=Path(spec['path'])
            if path.is_absolute() or '..' in path.parts:raise ValueError('Portable CSV path must be relative to the declared job root.')
            self.path=(self.root/path).resolve()
            if not self.path.is_relative_to(self.root):raise ValueError('CSV path escapes the job root.')
            self.sha256=hash_file(self.path)
        else:
            if not isinstance(spec.get('rows'),list):raise ValueError('Inline data needs rows; use CSV for large inputs.')
            self.sha256=digest(spec['rows'])
    def rows(self,start=0):
        if self.spec['kind']=='inline':
            for i,row in enumerate(self.spec['rows']):
                if i>=start:yield self.clean(row)
            return
        spec=self.spec;ins=spec.get('input_columns',{});targets=spec.get('target_columns',{});sequence=spec.get('sequence_column');boundary=spec.get('boundary_every');score=spec.get('score_column')
        if not ins or set(ins.values())&set(targets.values()):raise ValueError('Declare distinct numerical input and target columns.')
        if sequence and boundary or boundary is not None and (type(boundary)is not int or boundary<1):raise ValueError('Use one explicit positive boundary rule.')
        with self.path.open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f);columns=reader.fieldnames or []
            if len(columns)!=len(set(columns)) or (set(ins.values())|set(targets.values())|({sequence} if sequence else set())|({score} if score else set()))-set(columns):raise ValueError('Missing or duplicated CSV columns.')
            for i,row in enumerate(reader):
                if i<start:continue
                if None in row or any(v is None for v in row.values()):raise ValueError(f'Malformed CSV line {i+2}.')
                flag=True
                if score:
                    if row[score].lower() not in ('0','1','true','false'):raise ValueError('Score flag must be 0/1/false/true.')
                    flag=row[score].lower() in ('1','true')
                try:yield self.clean(dict(sequence=row[sequence] if sequence else f'seq-{i//boundary}' if boundary else 'stream',inputs={n:float(row[c]) for n,c in ins.items()},targets={n:float(row[c]) for n,c in targets.items()},score=flag))
                except (ValueError,TypeError) as exc:raise ValueError(f'Invalid numerical CSV line {i+2}: {exc}') from exc
    def clean(self,row):
        if set(row)-{'sequence','inputs','targets','score'}:raise ValueError('Unknown row field.')
        sequence=self.spec.get('sequence_prefix','')+row.get('sequence','stream');ins=row['inputs'];targets=row.get('targets',{});score=row.get('score',True)
        if not isinstance(sequence,str) or not 1<=len(sequence)<=256 or type(score)is not bool:raise ValueError('Invalid sequence/score metadata.')
        if not isinstance(ins,dict) or not isinstance(targets,dict) or len(ins)>32 or len(targets)>16 or any(not isinstance(k,str) or not k.isidentifier() for k in [*ins,*targets]):raise ValueError('Invalid input/target columns.')
        return dict(sequence=sequence,inputs={k:number(v) for k,v in ins.items()},targets={k:number(v) for k,v in targets.items()},score=score)
    def unchanged(self):
        if self.spec['kind']=='csv' and hash_file(self.path)!=self.sha256:raise ValueError('Input bytes changed during/resuming the experiment.')

def inspect_sources(sources,budget):
    """Disk-index sequence IDs; memory does not grow with rows or sequences."""
    b=Budget.parse(budget);out={}
    with tempfile.TemporaryDirectory() as temp:
        db=sqlite3.connect(Path(temp)/'sequences.sqlite3');db.execute('PRAGMA cache_size=-1024');db.execute('CREATE TABLE sequences (id TEXT PRIMARY KEY, partition TEXT)')
        for name,source in sources.items():
            count=0;scored=0;sequences=0;previous=None;inputs=None;targets=None
            for row in source.rows():
                count+=1
                if count>b.max_rows:raise ResourceError('Dataset exceeds its explicit row budget.')
                if inputs is None:inputs=list(row['inputs']);targets=list(row['targets'])
                if set(row['inputs'])!=set(inputs) or set(row['targets'])!=set(targets):raise ValueError('Data columns change within a partition.')
                if row['sequence']!=previous:
                    try:db.execute('INSERT INTO sequences VALUES (?,?)',(row['sequence'],name))
                    except sqlite3.IntegrityError:raise ValueError('Sequence ID repeats noncontiguously or overlaps training/validation/held-out partitions: '+row['sequence'])
                    previous=row['sequence'];sequences+=1
                scored+=row['score']
            if not count:raise ValueError('Empty dataset.')
            db.commit();out[name]=dict(rows=count,scored_rows=scored,sequences=sequences,input_names=inputs,target_names=targets,sha256=source.sha256,spec=source.spec)
        db.close()
    return out
