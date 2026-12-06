from pathlib import Path
import copy,json,platform,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lab.scalable import observations
from lab.engine import rt,Gate,jsonable
out=ROOT/'evidence/qk25';rows=[]
for n in (6,10,14,16,18,20):
    psi=np.zeros(2**n,complex);psi[0]=psi[-1]=1/np.sqrt(2);modules=list(range(min(8,n)));pairs=[[0,i] for i in range(1,min(9,n))]
    times=[]
    for j in range(12):
        o=rt.Operation('Y',(j%n,),.31,1);start=time.perf_counter();psi=rt.ideal_step(psi[:,None],o,n,logical=True)[:,0];times.append(time.perf_counter()-start)
    obs=[]
    for _ in range(3):
        start=time.perf_counter();m,p=observations(psi,n,modules,pairs);obs.append(time.perf_counter()-start)
    start=time.perf_counter();history=[copy.deepcopy(dict(modules=m,pairs=p)) for _ in range(32)];copy_seconds=time.perf_counter()-start
    start=time.perf_counter();encoded=json.dumps(jsonable(history));encode_seconds=time.perf_counter()-start
    file=out/f'capacity_{n}_sample.json';start=time.perf_counter();file.write_text(encoded,encoding='utf-8');write_seconds=time.perf_counter()-start
    row=dict(modules=n,state_bytes=psi.nbytes,conservative_working_bytes=8*psi.nbytes,gate_seconds=times,gate_p95=float(np.quantile(times,.95)),selected_observation_seconds=obs,observation_max=max(obs),history_32_copy_seconds=copy_seconds,history_32_json_bytes=len(encoded.encode()),export_encode_seconds=encode_seconds,export_write_seconds=write_seconds,norm=float(np.vdot(psi,psi).real))
    row['within_envelope']=row['conservative_working_bytes']<=128*1024**2 and row['gate_p95']<=.1 and row['observation_max']<=.25
    rows.append(row);print(n,row['gate_p95'],row['observation_max'],flush=True)
limit=max(r['modules'] for r in rows if r['within_envelope'])
(out/'CAPACITY.json').write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,threads=1,selected_module_limit=8,selected_pair_limit=8,criteria='<=128 MiB conservative transient arrays, <=100 ms gate p95, <=250 ms selected observation; largest tested qualifying size, not a universal capacity claim',recommended_limit=limit,rows=rows),indent=2)+'\n')
print('Recommended limit',limit)
