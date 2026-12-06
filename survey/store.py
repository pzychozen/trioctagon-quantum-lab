"""Bounded append-only evidence, two checkpoint slots and explicit disk recovery.

The SQLite journal stores chunk metadata, never an accumulating Python metric
list. A checkpoint names a committed journal tip. Later orphaned branches remain
on disk for audit but are excluded from that continuation's canonical history.
"""
from . import bootstrap
from observatory.storage import save_pack,load_pack,digest,plain
from pathlib import Path
import io,json,zipfile,os,sqlite3,shutil,time
import numpy as np

class DiskBudgetError(RuntimeError): pass

def pack_bytes(data):
    arrays = {}
    def encode(v):
        if isinstance(v,np.ndarray):
            if v.dtype.hasobject: raise ValueError('Object arrays forbidden')
            key=f'a{len(arrays):06}';arrays[key]=v;return {'__array__':key}
        if isinstance(v,np.generic): return encode(v.item())
        if isinstance(v,complex): return {'__complex__':[v.real,v.imag]}
        if isinstance(v,dict): return {str(k):encode(x) for k,x in v.items()}
        if isinstance(v,(tuple,list)): return [encode(x) for x in v]
        return v
    meta={'format':'qk30-array-pack','version':1,'data':encode(data)}
    result=io.BytesIO()
    with zipfile.ZipFile(result,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        z.writestr('metadata.json',json.dumps(meta,separators=(',',':'),allow_nan=False))
        for k,a in arrays.items():
            b=io.BytesIO();np.save(b,a,allow_pickle=False);z.writestr(k+'.npy',b.getvalue())
    return result.getvalue()

class Store:
    def __init__(self,path,limit_mb=2048,reserve_mb=32,free_reserve_mb=512,checkpoint_limit_mb=16,create=False,fault=None):
        self.path=Path(path).resolve();self.path.mkdir(parents=True,exist_ok=True)
        self.limit=int(limit_mb*1024**2);self.reserve_bytes=int(reserve_mb*1024**2);self.free_reserve=int(free_reserve_mb*1024**2);self.checkpoint_limit=int(checkpoint_limit_mb*1024**2);self.fault=fault;self.tip=0;self.generation=0;self.io_seconds=0.;self.checkpoint_seconds=0.;self.bytes_written=0;self.checkpoint_writes=0;self.chunk_writes=0
        if self.limit<self.reserve_bytes+2*self.checkpoint_limit+1024**2: raise ValueError('Disk budget must cover reserve, both checkpoint slots and metadata')
        self.db=sqlite3.connect(self.path/'journal.sqlite')
        self.db.execute('PRAGMA journal_mode=DELETE');self.db.execute('PRAGMA synchronous=FULL');self.db.execute('PRAGMA temp_store=FILE');self.db.execute('PRAGMA cache_size=-2048')
        self.db.execute('CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY AUTOINCREMENT,parent INTEGER,path TEXT,sha256 TEXT,bytes INTEGER,first_tick INTEGER,last_tick INTEGER,kind TEXT)');self.db.commit()
        self.db.execute('CREATE TABLE IF NOT EXISTS resources(id INTEGER PRIMARY KEY AUTOINCREMENT,payload TEXT)');self.db.commit()
        if create and (self.path/'CURRENT.json').exists(): raise FileExistsError('Existing survey requires explicit resume')
        reserve=self.path/'RECOVERY_RESERVE.bin'
        if create and not reserve.exists():
            self.ensure(self.reserve_bytes)
            with reserve.open('xb') as f:
                block=b'\0'*1024**2
                for _ in range(self.reserve_bytes//len(block)): f.write(block)
                f.flush();os.fsync(f.fileno())
    def usage(self):
        return sum(p.stat().st_size for p in self.path.rglob('*') if p.is_file())
    def ensure(self,new_bytes):
        if self.usage()+new_bytes+65536>self.limit: raise DiskBudgetError('Complete stage disk budget would be exceeded, including reserves and temporary writes')
        if shutil.disk_usage(self.path).free<new_bytes+self.free_reserve: raise DiskBudgetError('Filesystem free-space reserve would be violated')
    def _hook(self,stage):
        if self.fault:self.fault(stage)
    def atomic(self,name,payload):
        p=(self.path/name).resolve()
        if not p.is_relative_to(self.path): raise ValueError('Output leaves the survey directory')
        self.ensure(len(payload));p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.pending')
        self._hook('before_write')
        with tmp.open('wb') as f:
            f.write(payload);f.flush();os.fsync(f.fileno())
        self._hook('after_fsync');os.replace(tmp,p);self._hook('after_replace');self.bytes_written+=len(payload)
        return p
    def json(self,name,data):
        return self.atomic(name,json.dumps(plain(data),indent=2,allow_nan=False).encode('utf-8'))
    def stream(self,name,blocks):
        p=(self.path/name).resolve()
        if not p.is_relative_to(self.path):raise ValueError('Output leaves stage directory')
        p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.pending')
        with tmp.open('wb') as f:
            for block in blocks:
                if isinstance(block,str):block=block.encode('utf-8')
                self.ensure(len(block));f.write(block);self.bytes_written+=len(block)
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,p);return p
    def rearm(self):
        p=self.path/'RECOVERY_RESERVE.bin'
        if not p.exists():
            self.ensure(self.reserve_bytes)
            with p.open('xb') as f:
                for _ in range(self.reserve_bytes//1024**2):f.write(b'\0'*1024**2)
                f.flush();os.fsync(f.fileno())
    def log_resource(self,data):
        payload=json.dumps(plain(data),separators=(',',':'),allow_nan=False);self.ensure(len(payload)+16384);self.db.execute('INSERT INTO resources(payload) VALUES(?)',(payload,));self.db.commit()
    def chunk(self,frames,kind='observations'):
        if not frames:return
        start=time.perf_counter();payload=pack_bytes({'frames':frames});next_id=int(self.db.execute('SELECT COALESCE(MAX(id),0)+1 FROM chunks').fetchone()[0])
        # A crash after the immutable file rename but before SQLite commit can
        # leave an unindexed chunk. Preserve its bytes on every later branch.
        while (self.path/f'chunks/{next_id:08}.qka').exists():next_id+=1
        name=f'chunks/{next_id:08}.qka';p=self.atomic(name,payload)
        self.ensure(65536)
        cursor=self.db.execute('INSERT INTO chunks(parent,path,sha256,bytes,first_tick,last_tick,kind) VALUES(?,?,?,?,?,?,?)',(self.tip,name,digest(p),len(payload),int(frames[0].get('tick',0)),int(frames[-1].get('tick',0)),kind));self.db.commit();self.tip=cursor.lastrowid;self.chunk_writes+=1;self.io_seconds+=time.perf_counter()-start
    def checkpoint(self,state):
        start=time.perf_counter();data={'schema':'qk31-checkpoint','version':1,'journal_tip':self.tip,'generation':self.generation+1,'state':state};payload=pack_bytes(data)
        if len(payload)>self.checkpoint_limit: raise DiskBudgetError('Checkpoint exceeds its independently reserved maximum; previous complete checkpoint remains valid')
        slot='CHECKPOINT_A.qka' if self.generation%2==0 else 'CHECKPOINT_B.qka';p=self.atomic(slot,payload);self._hook('before_current');self.json('CURRENT.json',{'schema':'qk31-current','version':1,'slot':slot,'sha256':digest(p),'generation':self.generation+1,'journal_tip':self.tip});self.generation+=1;self.checkpoint_writes+=1;self.checkpoint_seconds+=time.perf_counter()-start
    def restore(self):
        current=json.loads((self.path/'CURRENT.json').read_text());p=self.path/current['slot']
        if digest(p)!=current['sha256']:raise ValueError('Committed checkpoint checksum mismatch')
        d=load_pack(p,max_bytes=max(64*1024**2,self.checkpoint_limit*20))
        if d.get('schema')!='qk31-checkpoint' or d['generation']!=current['generation'] or d['journal_tip']!=current['journal_tip']:raise ValueError('Checkpoint commit identity mismatch')
        self.tip=d['journal_tip'];self.generation=d['generation']
        for row in self.chunks():
            if digest(self.path/row['path'])!=row['sha256']:raise ValueError('Committed evidence changed')
        return d['state']
    def chunks(self):
        sql='WITH RECURSIVE chain(id,parent,path,sha256,bytes,first_tick,last_tick,kind) AS (SELECT * FROM chunks WHERE id=? UNION ALL SELECT c.* FROM chunks c JOIN chain p ON c.id=p.parent) SELECT * FROM chain ORDER BY id'
        names=('id','parent','path','sha256','bytes','first_tick','last_tick','kind')
        for r in self.db.execute(sql,(self.tip,)):yield dict(zip(names,r))
    def frames(self):
        for c in self.chunks():
            if digest(self.path/c['path'])!=c['sha256']:raise ValueError('Corrupt scientific evidence chunk')
            yield from load_pack(self.path/c['path'])['frames']
    def emergency(self,reason,attempted_tick=None):
        # The last CURRENT commit is the recovery authority. Pending in-memory
        # observations will be recomputed; no partial state is called complete.
        reserve=(self.path/'RECOVERY_RESERVE.bin').resolve()
        if reserve.is_relative_to(self.path) and reserve.is_file():reserve.unlink()
        data={'status':'resource_or_io_boundary','reason':str(reason),'attempted_tick':attempted_tick,'recovery':'Restore CURRENT.json and recompute uncommitted work; orphaned chunks remain auditable','used_bytes':self.usage()}
        try:
            # A bounded emergency receipt needs no large checkpoint rewrite.
            p=self.path/'EMERGENCY.json';raw=json.dumps(data,indent=2).encode();
            with p.open('wb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
        except OSError:pass
        return data
    def close(self):self.db.close()
