"""Calculated allocation bounds and explicit authorization, independent of the GUI."""
from dataclasses import dataclass,asdict,fields
from pathlib import Path
import os,shutil,ctypes,math
from .host_resources import effective
GiB=1024**3

class ResourceError(ValueError):pass
class AuthorizationRequired(ResourceError):
    def __init__(self,estimate):
        self.estimate=estimate;super().__init__('Explicit resource authorization required: '+'; '.join(estimate['warnings']))

def memory():
    if os.name=='nt':
        class MemoryStatus(ctypes.Structure):
            _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
        s=MemoryStatus();s.length=ctypes.sizeof(s)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):return effective(dict(total=s.total,available=s.available))
    try:return effective(dict(total=os.sysconf('SC_PHYS_PAGES')*os.sysconf('SC_PAGE_SIZE'),available=os.sysconf('SC_AVPHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')))
    except (ValueError,OSError,AttributeError):return effective(dict(total=None,available=None))

def gpu_devices():
    try:
        import cupy as cp
        devices=[]
        for i in range(cp.cuda.runtime.getDeviceCount()):
            with cp.cuda.Device(i):
                free,total=cp.cuda.runtime.memGetInfo();p=cp.cuda.runtime.getDeviceProperties(i)
                devices.append(dict(id=i,name=p['name'].decode() if isinstance(p['name'],bytes) else p['name'],free_bytes=int(free),total_bytes=int(total),compute_capability=f"{p['major']}.{p['minor']}"))
        return dict(available=bool(devices),devices=devices,cupy_version=cp.__version__)
    except Exception as exc:return dict(available=False,devices=[],error=str(exc))

def process_memory():
    """OS process working set, including libraries; not Python allocations alone."""
    if os.name=='nt':
        class Counters(ctypes.Structure):
            _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ('peak','rss','pp','p','np','n','page','peakpage')]
        c=Counters();c.cb=ctypes.sizeof(c);k=ctypes.windll.kernel32;k.GetCurrentProcess.restype=ctypes.c_void_p
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(k.GetCurrentProcess()),ctypes.byref(c),c.cb):return dict(rss_bytes=c.rss,peak_rss_bytes=c.peak)
    try:
        data=Path('/proc/self/status').read_text();v={line.split(':')[0]:line.split(':')[1].strip() for line in data.splitlines() if ':' in line}
        return dict(rss_bytes=int(v['VmRSS'].split()[0])*1024,peak_rss_bytes=int(v['VmHWM'].split()[0])*1024)
    except (OSError,KeyError,ValueError):return dict(rss_bytes=None,peak_rss_bytes=None)

@dataclass
class Budget:
    ram_bytes:int=16*GiB
    vram_bytes:int=16*GiB
    disk_bytes:int=16*GiB
    warning_bytes:int=16*GiB
    reserve_disk_bytes:int=256*1024**2
    max_rows:int=100000
    max_operations:int=1000000
    max_candidates:int=64
    max_pending_messages:int=10000
    chunk_bytes:int=1024**2
    record_chunk_bytes:int=1024**2
    checkpoint_every:int=128
    progress_every:int=16
    authorize:bool=False

    @classmethod
    def parse(cls,value=None):
        if isinstance(value,cls):return value
        value=value or {}
        if not isinstance(value,dict) or set(value)-{f.name for f in fields(cls)}:raise ResourceError('Unknown resource budget field.')
        b=cls(**value)
        for f in fields(cls):
            v=getattr(b,f.name)
            if f.name=='authorize':
                if type(v)is not bool:raise ResourceError('authorize must be explicit boolean.')
            elif type(v)is not int or not 0<v<=2**60:raise ResourceError('Budgets must be positive bounded integers: '+f.name)
        if b.chunk_bytes<4096 or b.record_chunk_bytes<4096:raise ResourceError('Chunk buffers need at least 4096 bytes.')
        if b.chunk_bytes>b.ram_bytes//8 or b.record_chunk_bytes>b.ram_bytes//8:raise ResourceError('Chunk buffer exceeds the declared RAM working budget.')
        return b

def disk_free(path):
    p=Path(path).resolve()
    while not p.exists():p=p.parent
    return shutil.disk_usage(p).free

def estimate(doc,rows,config=None,candidates=1,calibration=None):
    config=config or {};b=Budget.parse(config.get('budget'));device=config.get('device','CPU');profile=config.get('profile','Training');workers=config.get('workers',1)
    if device not in ('CPU','GPU','Disk') or profile not in ('Full','Streaming','Training'):raise ResourceError('Choose CPU/GPU/Disk and Full/Streaming/Training.')
    if type(rows)is not int or not 1<=rows<=b.max_rows:raise ResourceError('Rows exceed the explicit max_rows budget.')
    if type(candidates)is not int or not 1<=candidates<=b.max_candidates:raise ResourceError('Candidates exceed the explicit campaign budget.')
    if type(workers)is not int or not 1<=workers<=min(candidates,os.cpu_count() or 1):raise ResourceError('Worker count exceeds candidate or host CPU capacity.')
    repeat=config.get('repetitions',1)
    if type(repeat)is not int or repeat<1:raise ResourceError('Positive repetition count required.')
    operations=rows*len(doc.gates)*repeat*candidates
    from ..gate_catalog import extended
    expanded_primitives=sum(len(g.compile(doc.qubits))+(1 if g.kind=='Reset' else 0) for g in doc.gates)*rows*repeat*candidates
    expanded_events=sum((len(g.compile(doc.qubits))*2048+4096) for g in doc.gates if extended(g))*rows*repeat*candidates
    if operations>b.max_operations:raise ResourceError('Planned operations exceed the explicit max_operations budget.')
    if not 1<=doc.qubits<=62:raise ResourceError('State adapter supports integer indexing through 62 bits; allocation feasibility is checked separately.')
    if device!='CPU' and profile=='Full':raise ResourceError('Full compatibility recording uses the accepted CPU executor. Select Streaming/Training for GPU or Disk.')
    if profile=='Full' and (rows>256 or candidates>16):raise ResourceError('Full keeps the accepted in-memory recording envelope. Use Streaming or Training for larger workloads.')
    obs=config.get('observations',{});modules=obs.get('modules',doc.selected_modules);pairs=obs.get('pairs',doc.selected_pairs)
    if len(set(modules))!=len(modules) or any(type(q)is not int or not 0<=q<doc.qubits for q in modules) or any(len(p)!=2 or p[0]==p[1] or any(type(q)is not int or not 0<=q<doc.qubits for q in p) for p in pairs):raise ResourceError('Invalid selected observations.')
    state=16*(1<<doc.qubits);observation=1024*len(modules)+4096*len(pairs)
    buffers=64*1024**2+b.chunk_bytes*8+b.record_chunk_bytes*2+observation*4+2048*min(b.max_pending_messages,operations)
    ram=buffers+(4*state if device=='CPU' else GiB if device=='GPU' else 0);vram=4*state+512*1024**2 if device=='GPU' else 0
    detail=(4096+observation)*operations if profile=='Streaming' else 2048*operations+4096*rows*candidates
    detail+=expanded_events
    # Two alternating checkpoint generations, one live disk state and bounded chunks.
    temporary=(4*state if device=='Disk' else 3*state)*workers+2*b.record_chunk_bytes*workers
    permanent=detail+2*state*workers+1024**2
    if profile=='Full':ram+=max(4096,16*(4**doc.qubits))*operations+512*operations**2
    estimates=dict(ram_bytes=ram*workers,vram_bytes=vram*workers,temporary_disk_bytes=temporary,permanent_disk_bytes=permanent,state_bytes=state,selected_observation_bytes=observation,operations=operations,rows=rows,experiments=candidates,workers=workers,device=device,profile=profile)
    estimates['compiled_primitive_upper_bound']=expanded_primitives
    estimates['expanded_event_bytes']=expanded_events
    estimates['runtime_seconds']=None if calibration is None else operations*calibration['seconds_per_operation']
    estimates['runtime_scope']='Not predicted without matching calibration; recorded timings are hardware/workload dependent.' if calibration is None else 'Calibrated approximation, not a completion guarantee.'
    host=memory();free=disk_free(config.get('storage','.'));gpu=gpu_devices() if device=='GPU' else None;warnings=[]
    if estimates['ram_bytes']>b.ram_bytes:raise ResourceError('Estimated peak RAM exceeds the explicit RAM budget.')
    if estimates['vram_bytes']>b.vram_bytes:raise ResourceError('Estimated aggregate VRAM exceeds the explicit VRAM budget.')
    if temporary+permanent>b.disk_bytes:raise ResourceError('Estimated temporary/permanent storage exceeds the explicit disk budget.')
    if host['available'] is not None and estimates['ram_bytes']>.9*host['available']:raise ResourceError('Unsupported allocation: estimated peak RAM exceeds 90% of currently available RAM.')
    if temporary+permanent+b.reserve_disk_bytes>free:raise ResourceError('Insufficient currently available storage including reserve.')
    if device=='GPU':
        ids=config.get('gpu_ids',[config.get('gpu_id',0)])
        if not gpu['available']:raise ResourceError('GPU selected but unavailable; CPU fallback is disabled: '+gpu.get('error','no CUDA device'))
        if not isinstance(ids,list) or not ids or any(type(i)is not int or i not in [d['id'] for d in gpu['devices']] for i in ids):raise ResourceError('Invalid explicit GPU device selection.')
        for i in set(ids):
            assigned=math.ceil(workers/len(set(ids)));d=next(d for d in gpu['devices'] if d['id']==i)
            if vram*assigned>.9*d['free_bytes']:raise ResourceError('Estimated per-device allocation exceeds 90% of available VRAM.')
        estimates['gpu']=gpu
    for category,value in [('RAM',estimates['ram_bytes']),('VRAM',estimates['vram_bytes']),('temporary disk',temporary),('permanent disk',permanent)]:
        if value>=b.warning_bytes:warnings.append(f'{category} estimate {value/GiB:.3g} GiB exceeds warning threshold')
    if host['available'] and estimates['ram_bytes']>.5*host['available']:warnings.append('RAM estimate exceeds half currently available memory')
    if permanent+temporary>.5*free:warnings.append('Storage estimate exceeds half currently available disk')
    if workers>max(1,host.get('effective_cpu_cores',1)):warnings.append('Worker count exceeds effective CPU affinity/quota capacity')
    estimates.update(warnings=warnings,hardware=dict(memory=host,disk_free_bytes=free),budget=asdict(b),estimate_scope='State size is exact complex128 arithmetic. Working buffers, Python/CUDA overhead and record bytes are conservative planning estimates, not hard OS RSS guarantees.')
    if warnings and not b.authorize:raise AuthorizationRequired(estimates)
    return estimates
