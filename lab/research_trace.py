"""Versioned local training traces: data only, bounded and externally writable."""
from pathlib import Path
import json,time,math
from .engine import jsonable
MAX_EVENTS=2048;MAX_BYTES=16*1024**2
class TraceWriter:
    def __init__(self,path):
        self.path=Path(path)
        with self.path.open('x',encoding='utf-8'):pass
        self.count=0;self.bytes=0
    def __call__(self,event):
        row=dict(schema='trioctagon-training-trace',version=1,index=self.count,event=jsonable(event))
        line=json.dumps(row,allow_nan=False,separators=(',',':'))+'\n';size=len(line.encode('utf-8'))
        if self.count>=MAX_EVENTS or self.bytes+size>MAX_BYTES:raise ValueError('Training trace budget exceeded; no silent overwrite.')
        with self.path.open('a',encoding='utf-8') as f:f.write(line)
        self.count+=1;self.bytes+=size
def read_trace(path):
    path=Path(path)
    if path.stat().st_size>MAX_BYTES:raise ValueError('Trace exceeds 16 MiB.')
    text=path.read_text(encoding='utf-8');lines=text.splitlines()
    if text and not text.endswith('\n'):lines=lines[:-1] # active writer's incomplete last line
    if len(lines)>MAX_EVENTS:raise ValueError('Trace exceeds 2048 events.')
    rows=[]
    for i,line in enumerate(lines):
        row=json.loads(line,parse_constant=lambda s:(_ for _ in ()).throw(ValueError('Nonfinite trace value')))
        if set(row)!={'schema','version','index','event'} or row['schema']!='trioctagon-training-trace' or row['version']!=1 or type(row['index'])is not int or row['index']!=i or not isinstance(row['event'],dict):raise ValueError('Invalid structured training trace.')
        def finite(x):
            if isinstance(x,float) and not math.isfinite(x):raise ValueError('Nonfinite trace value.')
            if isinstance(x,dict):
                for v in x.values():finite(v)
            elif isinstance(x,list):
                for v in x:finite(v)
        finite(row)
        rows.append(row)
    return rows
