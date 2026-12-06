"""Actual device campaign: isolated processes, warm timings, no speed promises."""
from pathlib import Path
import sys,os,argparse,time,json,subprocess,statistics
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from lab.computing.state import StateVector
from lab.computing.resources import process_memory,gpu_devices,memory
from lab.computing.storage import atomic_json
from lab.engine import rt
from lab.program_examples import blank
from lab.scalable import reduced

def child(device,n,out):
    doc=blank(n,'Device benchmark');doc.initial_states={node:dict(theta_pi=.21+.01*(i%4),phi_pi=.13*(i%3)) for i,node in enumerate(doc.node_ids)}
    ops=[rt.Operation('Y',(0,),.31),rt.Operation('X',(n//2,),-.17),rt.Operation('entangle',(0,n-1),.43)]*4
    chunk=4096 if device=='Disk' else 1024**2
    start=time.perf_counter();s=StateVector(n,'CPU' if device=='Accepted CPU' else device,chunk_bytes=chunk,path=out/'live.bin');s.initialize(doc);initialization=time.perf_counter()-start
    t=time.perf_counter()
    if device=='Accepted CPU':s.a=rt.ideal_step(s.a,ops[0],n,logical=True)
    else:s.primitive(ops[0])
    cold=time.perf_counter()-t;s.initialize(doc)
    initial=s.read(0,s.size);transfer_before=s.host_transfer_bytes;io_before=(s.io_read,s.io_write);times=[];observation=[];startmemory=process_memory()
    for repeat in range(5 if device!='Disk' else 2):
        t=time.perf_counter()
        for op in ops:
            if device=='Accepted CPU':s.a=rt.ideal_step(s.a,op,n,logical=True)
            else:s.primitive(op)
        s.sync()
        if s.file:os.fsync(s.file.fileno())
        times.append(time.perf_counter()-t);t=time.perf_counter()
        if device=='Accepted CPU':rho=reduced(s.a,n,(0,n-1))
        else:rho=s.reduced((0,n-1))
        observation.append(time.perf_counter()-t)
    metrics=s.metrics();working_memory=process_memory();transfer_loop=s.host_transfer_bytes-transfer_before;io=(s.io_read-io_before[0],s.io_write-io_before[1]);ref=initial
    for _ in times:
        for op in ops:ref=rt.ideal_step(ref,op,n,logical=True)
    error=float(np.max(abs(s.read(0,s.size)-ref)));assert error<2e-11,(device,n,error);np.testing.assert_allclose(rho,reduced(ref,n,(0,n-1)),atol=2e-11)
    if device!='Accepted CPU':
        outcome,weights=s.measure(n//2,np.random.default_rng(91),'0');prob=reduced(ref,n,(n//2,))[0,0].real;mask=(np.arange(1<<n)&(1<<(n-1-n//2)))!=0;ref[mask]=0;ref/=np.sqrt(prob);np.testing.assert_allclose(s.read(0,s.size),ref,atol=2e-11)
    result=dict(device=device,qubits=n,state_bytes=16*(1<<n),precision='complex128',gate_batch_editor_primitives=len(ops),gate_batch_samples_seconds=times,selected_pair_samples_seconds=observation,median_gate_batch_seconds=statistics.median(times),median_pair_seconds=statistics.median(observation),initialization_seconds=initialization,cold_first_gate_seconds=cold,working_process_memory=working_memory,initial_process_memory=startmemory,resources=metrics,loop_host_transfer_bytes=transfer_loop,loop_logical_disk_read_write_bytes=io,logical_disk_io_bytes_per_second=sum(io)/(sum(times)+sum(observation)) if device=='Disk' else None,max_state_entry_error=error,scope='Warm synchronized sequential gates. Observation timed separately. CPU accepted path uses actual optimized tensor application. OS working set includes runtime/libraries. Disk I/O includes OS caching, not cold physical-drive throughput. Numerical reference validation occurs after the timing/working-memory interval.')
    if device=='GPU':result['hardware']=gpu_devices()
    s.close();atomic_json(out/'result.json',result)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',action='store_true');p.add_argument('--child',choices=('CPU','Accepted CPU','GPU','Disk'));p.add_argument('--qubits',type=int);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    if a.child:child(a.child,a.qubits,a.output);return
    results=[];tasks=[(n,d) for n in (12,18,22) for d in ['Accepted CPU','CPU']+(['GPU'] if a.gpu else [])]+[(16,'Disk')]
    for n,device in tasks:
        path=a.output/f'{device.replace(" ","-")}-{n}';r=subprocess.run([sys.executable,'-B',__file__,'--child',device,'--qubits',str(n),'--output',str(path)],cwd=ROOT,capture_output=True,text=True);(a.output/(path.name+'.log')).write_text(r.stdout+r.stderr)
        if r.returncode:raise RuntimeError('Benchmark failed: '+path.name+'\n'+r.stderr)
        results.append(json.loads((path/'result.json').read_text()));print(device,n,'passed',flush=True)
    from lab.computing.runner import source_identity
    atomic_json(a.output/'SUMMARY.json',dict(passed=True,source_identity=source_identity(),numpy_version=np.__version__,python=sys.version,hardware=dict(memory=memory(),gpu=gpu_devices() if a.gpu else None),results=results,limitations='One Windows host and one RTX 4090. No Linux, multiple physical GPUs, distributed joint state or 40-qubit verification. GPU speed depends on workload; readout fits remain small CPU QR operations.'))
if __name__=='__main__':main()
