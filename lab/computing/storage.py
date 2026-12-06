"""Checksummed incremental records and safe data-only checkpoints."""
from pathlib import Path
import os,json,hashlib,sqlite3,math,time
import stat
from ..engine import jsonable
from .resources import Budget,ResourceError,disk_free
from contextlib import contextmanager

def encode(value):return json.dumps(jsonable(value),sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
def digest(value):return hashlib.sha256(encode(value)).hexdigest()
def hash_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()
def read_json(path,limit=16*1024**2):
    p=Path(path)
    if p.stat().st_size>limit:raise ValueError('JSON metadata exceeds configured parser bound.')
    return decode(p.read_text(encoding='utf-8'))

def decode(text):
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d:raise ValueError('Duplicate JSON object key: '+k)
            d[k]=v
        return d
    value=json.loads(text,object_pairs_hook=unique,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('Nonfinite JSON metadata')))
    def validate(x):
        if isinstance(x,float) and not math.isfinite(x):raise ValueError('Nonfinite JSON metadata')
        if isinstance(x,dict):
            for v in x.values():validate(v)
        elif isinstance(x,list):
            for v in x:validate(v)
    validate(value);return value
def atomic_json(path,value):
    p=Path(path);tmp=p.with_name(p.name+'.pending')
    with tmp.open('wb') as f:f.write(encode(value)+b'\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)

def directory_bytes(root):
    """Snapshot retained files; SQLite may remove a transient journal mid-scan."""
    total=0
    for path in Path(root).rglob('*'):
        try:info=path.stat()
        except FileNotFoundError:continue
        if stat.S_ISREG(info.st_mode):total+=info.st_size
    return total

class DiskBudget:
    def __init__(self,path,budget):
        self.root=Path(path).resolve();self.budget=Budget.parse(budget);self.used=directory_bytes(self.root)
    def check(self,additional):
        if self.used+additional>self.budget.disk_bytes:raise ResourceError('Disk budget exhausted; committed chunks/checkpoints remain recoverable.')
        if disk_free(self.root)<additional+self.budget.reserve_disk_bytes:raise ResourceError('Disk free-space reserve reached; committed chunks/checkpoints remain recoverable.')
    def add(self,count):self.used+=count
    def refresh(self):
        self.used=directory_bytes(self.root);self.check(0)
    @contextmanager
    def transaction(self,additional):
        """Serialize cooperating campaign writes and account retained resume attempts."""
        scope=getattr(self,'shared_scope',None)
        if scope:
            from .locking import output_lock
            root=Path(scope['root']).resolve()
            with output_lock(root/'disk-quota',blocking=True):
                used=directory_bytes(root)
                if used+additional>scope['bytes']:raise ResourceError('Aggregate campaign disk budget exhausted, including retained attempts.')
                self.check(additional)
                yield
        else:
            extra=getattr(self,'retained_roots',[])
            retained=sum(directory_bytes(r) for r in extra)
            self.refresh()
            if self.used+retained+additional>self.budget.disk_bytes:raise ResourceError('Sequence disk budget exhausted, including retained resume lineage.')
            self.check(additional)
            yield

class Journal:
    def __init__(self,path,budget,parent=None):
        self.root=Path(path);self.root.mkdir(parents=True,exist_ok=False);self.budget=Budget.parse(budget);self.disk=DiskBudget(self.root,self.budget)
        self.buffer=[];self.pending_bytes=0;self.events=0;self.chunks=0;self.previous='';self.peak_buffer_bytes=0;self.write_seconds=0.
        self.db=sqlite3.connect(self.root/'index.sqlite3');self.db.execute('PRAGMA cache_size=-2048');self.db.execute('CREATE TABLE chunks (id INTEGER PRIMARY KEY,file TEXT,sha256 TEXT,first_event INTEGER,last_event INTEGER,bytes INTEGER)');self.db.commit()
        atomic_json(self.root/'journal.json',dict(schema='trioctagon-stream-journal',version=2,parent=parent,record_chunk_bytes=self.budget.record_chunk_bytes))
        self._commit()
    def _commit(self):
        atomic_json(self.root/'commit.json',dict(schema='trioctagon-journal-commit/1',chunks=self.chunks,events=self.events,tail_sha256=self.previous,header_sha256=hash_file(self.root/'journal.json')))
    def append(self,event):
        line=encode(dict(index=self.events,event=event))+b'\n'
        if len(line)>16*1024**2:raise ResourceError('A single journal event exceeds the 16 MiB data-format parser bound.')
        if len(line)>self.budget.record_chunk_bytes:raise ResourceError('A single detailed event exceeds the explicit recording buffer. Increase record_chunk_bytes or reduce selected observations.')
        if self.pending_bytes+len(line)>self.budget.record_chunk_bytes:self.flush()
        self.disk.check(self.pending_bytes+len(line)+4096);self.buffer.append(line);self.pending_bytes+=len(line);self.events+=1;self.peak_buffer_bytes=max(self.peak_buffer_bytes,self.pending_bytes)
    def flush(self):
        if not self.buffer:return
        start=time.perf_counter()
        with self.disk.transaction(self.pending_bytes+32768):
            self._flush()
        self.write_seconds+=time.perf_counter()-start
    def _flush(self):
        if not self.buffer:return
        name=f'chunk-{self.chunks:08}.jsonl';path=self.root/name;data=b''.join(self.buffer);h=hashlib.sha256(data).hexdigest();first=self.events-len(self.buffer)
        self.disk.check(len(data)+4096)
        with path.with_suffix('.pending').open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        os.replace(path.with_suffix('.pending'),path)
        meta=dict(schema='trioctagon-stream-chunk',version=1,id=self.chunks,file=name,sha256=h,previous_sha256=self.previous,first_event=first,last_event=self.events-1,bytes=len(data))
        atomic_json(path.with_suffix('.meta.json'),meta)
        self.db.execute('INSERT INTO chunks VALUES (?,?,?,?,?,?)',(self.chunks,name,h,first,self.events-1,len(data)));self.db.commit()
        self.disk.add(len(data)+len(encode(meta))+128);self.chunks+=1;self.previous=h;self._commit();self.buffer=[];self.pending_bytes=0
    def close(self):
        try:self.flush()
        finally:self.db.close()
    def summary(self):return dict(events=self.events,chunks=self.chunks,buffer_peak_bytes=self.peak_buffer_bytes,committed_tail_sha256=self.previous,recorded_disk_bytes=self.disk.used,chunk_write_seconds=self.write_seconds)

def journal_anchor(path):
    root=Path(path);header=read_json(root/'journal.json');commit=read_json(root/'commit.json')
    if header.get('schema')!='trioctagon-stream-journal' or header.get('version')!=2:raise ValueError('Unknown journal format; historical version-1 uses its retained runtime.')
    if commit.get('schema')!='trioctagon-journal-commit/1' or commit.get('header_sha256')!=hash_file(root/'journal.json') or any(type(commit.get(k))is not int or commit[k]<0 for k in ('chunks','events')):raise ValueError('Invalid journal commit/header.')
    return commit

def check_anchor(path,anchor,prefix=False):
    root=Path(path);actual=journal_anchor(root)
    if anchor['header_sha256']!=actual['header_sha256']:raise ValueError('Journal lineage header changed.')
    if not prefix:
        if actual!=anchor:raise ValueError('Journal tail differs from the retained completion anchor.')
    else:
        if anchor['chunks']>actual['chunks'] or anchor['events']>actual['events']:raise ValueError('Checkpoint journal prefix is missing.')
        if anchor['chunks']:
            m=read_json(root/f"chunk-{anchor['chunks']-1:08}.meta.json")
            if m['sha256']!=anchor['tail_sha256'] or m['last_event']+1!=anchor['events']:raise ValueError('Checkpoint journal prefix changed.')
        elif anchor['events'] or anchor['tail_sha256']:raise ValueError('Invalid empty journal anchor.')
    return actual

def iter_events(path,through=None):
    """Validate the declared committed prefix; torn uncommitted tails are not results."""
    root=Path(path);commit=journal_anchor(root);header=read_json(root/'journal.json')
    if through is not None and (type(through)is not int or not 0<=through<=commit['events']):raise ValueError('Requested journal prefix is unavailable.')
    previous='';event=0
    for i in range(commit['chunks']):
        meta=read_json(root/f'chunk-{i:08}.meta.json');name=f'chunk-{i:08}.jsonl';p=root/name
        if meta.get('file')!=name or meta.get('id')!=i or meta.get('previous_sha256')!=previous or meta.get('first_event')!=event or p.stat().st_size!=meta['bytes'] or meta['bytes']>header['record_chunk_bytes'] or hash_file(p)!=meta['sha256']:raise ValueError('Journal checksum, index or chain mismatch.')
        with p.open('rb') as f:
            while True:
                line=f.readline(16*1024**2+1)
                if not line:break
                if len(line)>16*1024**2:raise ValueError('Journal event exceeds the bounded parser size.')
                row=decode(line.decode('utf-8'))
                if row['index']!=event:raise ValueError('Nonsequential journal event.')
                if through is None or event<through:yield row['event']
                event+=1
        if event-1!=meta['last_event']:raise ValueError('Journal event count mismatch.')
        previous=meta['sha256']
    if event!=commit['events'] or previous!=commit['tail_sha256']:raise ValueError('Journal committed tail/count mismatch.')

def recover_index(path):
    """Rebuild a derived SQLite index from intact immutable chunk sidecars."""
    root=Path(path);events=sum(1 for _ in iter_events(root));target=root/'recovered-index.sqlite3'
    if target.exists():raise ValueError('Recovery output already exists; no evidence overwritten.')
    db=sqlite3.connect(target);db.execute('CREATE TABLE chunks (id INTEGER PRIMARY KEY,file TEXT,sha256 TEXT,first_event INTEGER,last_event INTEGER,bytes INTEGER)');i=0
    while i<journal_anchor(root)['chunks']:
        m=read_json(root/f'chunk-{i:08}.meta.json');db.execute('INSERT INTO chunks VALUES (?,?,?,?,?,?)',tuple(m[k] for k in ('id','file','sha256','first_event','last_event','bytes')));i+=1
    db.commit();db.close()
    committed={f'chunk-{n:08}.{suffix}' for n in range(i) for suffix in ('jsonl','meta.json')}
    uncommitted=sorted(p.name for p in root.glob('chunk-*') if p.name not in committed)
    return dict(completed_chunks=i,events=events,index=target.name,uncommitted_files_preserved=uncommitted)

def save_checkpoint(directory,state,metadata,disk):
    """Two-generation retention is explicit. The previous committed state survives a failed save."""
    with disk.transaction(state.nbytes+len(encode(metadata))+65536):
        return _save_checkpoint(directory,state,metadata,disk)

def _save_checkpoint(directory,state,metadata,disk):
    root=Path(directory);root.mkdir(parents=True,exist_ok=True);disk.refresh();latest=root/'latest.json';old=read_json(latest) if latest.exists() else None;generation=0 if old is None else old['generation']+1
    while (root/f'state-{generation:08}.bin').exists() or (root/f'state-{generation:08}.json').exists():generation+=1
    vector=root/f'state-{generation:08}.bin';meta=root/f'state-{generation:08}.json';disk.check(state.nbytes+len(encode(metadata))+4096)
    vector_meta=state.export(vector);payload=dict(schema='trioctagon-live-state',version=1,generation=generation,vector=vector_meta,metadata=metadata)
    atomic_json(meta,payload);disk.add(vector.stat().st_size+meta.stat().st_size)
    atomic_json(latest,dict(generation=generation,file=meta.name,sha256=hash_file(meta),previous_generation=None if old is None else old['generation']))
    retired=None if old is None else old.get('previous_generation')
    if retired is not None:
        for suffix in ('bin','json'):
            obsolete=root/f'state-{retired:08}.{suffix}'
            if obsolete.exists():disk.used-=obsolete.stat().st_size;obsolete.unlink()
    return dict(directory=root.name,generation=generation,metadata_sha256=hash_file(meta),vector_sha256=vector_meta['sha256'])

def load_checkpoint(directory):
    root=Path(directory);pointer=read_json(root/'latest.json');g=pointer['generation'];name=f'state-{g:08}.json'
    if type(g)is not int or g<0 or pointer['file']!=name or hash_file(root/name)!=pointer['sha256']:raise ValueError('Checkpoint pointer or metadata checksum mismatch.')
    data=read_json(root/name);v=data['vector'];vector=root/f'state-{g:08}.bin'
    if data.get('schema')!='trioctagon-live-state' or data.get('version')!=1 or data.get('generation')!=g or v['file']!=vector.name or v['dtype']!='complex128-le' or type(v['qubits'])is not int or not 1<=v['qubits']<=62 or v['bytes']!=16*(1<<v['qubits']) or vector.stat().st_size!=v['bytes'] or hash_file(vector)!=v['sha256']:raise ValueError('Invalid checkpoint vector/metadata.')
    return data,vector
