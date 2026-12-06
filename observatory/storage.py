"""Atomic, hashed, non-pickle records. Histories are bounded chunks, never one JSON tree."""
import json,hashlib,os,time,zipfile,io
from pathlib import Path
import numpy as np
FORMAT='qk30-array-pack';VERSION=1

def digest(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for block in iter(lambda:f.read(1024**2),b''):h.update(block)
 return h.hexdigest()
def plain(v):
 if isinstance(v,np.ndarray):return {'complex_pairs':np.stack([v.real,v.imag],-1).tolist()} if np.iscomplexobj(v) else v.tolist()
 if isinstance(v,np.generic):return plain(v.item())
 if isinstance(v,complex):return {'real':v.real,'imag':v.imag}
 if isinstance(v,dict):return {str(k):plain(x) for k,x in v.items()}
 if isinstance(v,(tuple,list)):return [plain(x) for x in v]
 return v
def json_write(path,data):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(plain(data),indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,path)
def save_pack(path,data):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);arrays={}
 def encode(v):
  if isinstance(v,np.ndarray):
   if v.dtype.hasobject:raise ValueError('Object arrays forbidden')
   key=f'a{len(arrays):06}';arrays[key]=v;return {'__array__':key}
  if isinstance(v,np.generic):return encode(v.item())
  if isinstance(v,complex):return {'__complex__':[v.real,v.imag]}
  if isinstance(v,dict):return {str(k):encode(x) for k,x in v.items()}
  if isinstance(v,(tuple,list)):return [encode(x) for x in v]
  return v
 meta=dict(format=FORMAT,version=VERSION,data=encode(data));tmp=path.with_name(path.name+'.tmp')
 with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
  z.writestr('metadata.json',json.dumps(meta,separators=(',',':'),allow_nan=False))
  for k,a in arrays.items():
   b=io.BytesIO();np.save(b,a,allow_pickle=False);z.writestr(k+'.npy',b.getvalue())
 os.replace(tmp,path);return dict(file=path.name,sha256=digest(path),bytes=path.stat().st_size)
def load_pack(path,max_bytes=2*1024**3):
 with zipfile.ZipFile(path) as z:
  if sum(i.file_size for i in z.infolist())>max_bytes:raise ValueError('Record exceeds decompression budget')
  if len(z.namelist())!=len(set(z.namelist())):raise ValueError('Duplicate archive members')
  m=json.loads(z.read('metadata.json'))
  if (m.get('format'),m.get('version'))!=(FORMAT,VERSION):raise ValueError('Unsupported record version')
  def decode(v):
   if isinstance(v,dict):
    if set(v)=={'__array__'}:return np.load(io.BytesIO(z.read(v['__array__']+'.npy')),allow_pickle=False)
    if set(v)=={'__complex__'}:return complex(*v['__complex__'])
    return {k:decode(x) for k,x in v.items()}
   if isinstance(v,list):return [decode(x) for x in v]
   return v
  return decode(m['data'])

class Recorder:
 def __init__(self,path,mode='summary',chunk_records=32,selected=None,disk_mb=512,resume=False):
  self.path=Path(path);self.path.mkdir(parents=True,exist_ok=True);self.mode=mode;self.chunk_records=chunk_records;self.selected=selected;self.limit=int(disk_mb*1024**2);self.buffer=[];self.seconds=0.
  if mode not in ('architecture','checkpoint','summary','selected','full'):raise ValueError('Unknown recording mode')
  self.manifest=dict(schema='qk30-stream',version=1,mode=mode,chunks=[],records=0)
  index=self.path/'index.json'
  if resume and index.exists():
   self.manifest=json.loads(index.read_text());
   if self.manifest['mode']!=mode:raise ValueError('Recording mode changed on resume')
   for c in self.manifest['chunks']:
    if digest(self.path/c['file'])!=c['sha256']:raise ValueError('Committed recording chunk changed')
  elif index.exists():raise FileExistsError('Use a fresh recording directory or explicit resume')
  json_write(index,self.manifest)
 def append(self,engine,metrics,hybrid=None):
  if self.mode in ('architecture','checkpoint'):return
  start=time.perf_counter();record={'tick':engine.tick,'metrics':metrics}
  if hybrid is not None:record['hybrid']=hybrid
  if self.mode=='full':record['state']=engine.snapshot()
  elif self.mode=='selected':
   s=engine.snapshot();indices=self.selected if self.selected is not None else list(range(min(engine.n,8)));record['selection']=indices;record['state']={k:v[indices] if isinstance(v,np.ndarray) and v.ndim and len(v)==engine.n else v for k,v in s.items()}
  self.buffer.append(record)
  if len(self.buffer)>=self.chunk_records:self.flush()
  self.seconds+=time.perf_counter()-start
 def flush(self):
  if not self.buffer:return
  size=sum(c['bytes'] for c in self.manifest['chunks']);payload={'records':self.buffer};raw_est=sum(a.nbytes for r in self.buffer for a in r.get('state',{}).values() if isinstance(a,np.ndarray))+len(self.buffer)*16384
  if size+raw_est>self.limit:raise RuntimeError('Recording disk budget reached; pending records remain in memory until checkpoint or explicit budget change')
  receipt=save_pack(self.path/f'chunk-{len(self.manifest["chunks"]):06}.qka',payload);self.manifest['chunks'].append(receipt);self.manifest['records']+=len(self.buffer);json_write(self.path/'index.json',self.manifest);self.buffer=[]
 def records(self):
  for c in self.manifest['chunks']:
   if digest(self.path/c['file'])!=c['sha256']:raise ValueError('Recording integrity mismatch')
   yield from load_pack(self.path/c['file'])['records']
