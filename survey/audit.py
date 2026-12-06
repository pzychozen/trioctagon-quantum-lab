"""Tolerance-aware replay against original CPU NativeKernel, not a transcription."""
from . import bootstrap
from .evidence import Evidence
from .metrics import calculate,prepared_case
from .numerics import compare
from observatory.engine import BatchEngine,STATE_FIELDS
from observatory.resources import Budget
from observatory.storage import json_write
import numpy as np,time

def cpu_from_frame(document,state,a,b):
    cpu=BatchEngine([document],budget=Budget(seconds=3600,authorize_large=True))
    d=cpu.checkpoint();d['tick']=int(state['step_count'][a]);d['wire_bits']=0
    for k in STATE_FIELDS:d[k]=state[k][a:b].copy()
    d['previous_omega']=d['omega'].copy();d['older_omega']=d['omega'].copy()
    return BatchEngine.restore(d,budget=Budget(seconds=3600,authorize_large=True))

def audit_native(path):
    e=Evidence(path);plan=e.plan;receipt={'comparisons':0,'maximum_absolute_error':0.};metric={'comparisons':0,'maximum_absolute_error':0.};started=time.perf_counter()
    cases=plan['cases'];small=min(c['kernels'] for c in cases)
    full=[i for i,c in enumerate(cases) if c['kernels']==small and c['topology'] in ('ring','six_gap') and c['seed']==plan['seeds'][0] and c['alpha']==.15 and c['variant']=='reference']
    selected={};seen={};previous=None;lastbatch=None;framecount=0;rows=0;segments=[];final=[];cpu_runs={}
    # One late interval for each distinct topology/variant. This includes codecs,
    # disconnected, gap policies, coordinate payloads and disturbance controls.
    for i,c in enumerate(cases):
        key=(c['topology'],c['variant']);selected.setdefault(key,i)
        if c['variant']=='reference' and c['alpha']==.8 and c['kernels']==small and c['seed']==plan['seeds'][0]:selected[key]=i
    selected=set(selected.values())
    for f in e.frames():
        if f['kind']!='native_observation':continue
        framecount+=1
        if f['batch']!=lastbatch:previous=None;lastbatch=f['batch']
        cs=[cases[i] for i in f['case_indices']]
        recalculated=calculate(f['state'],f['offsets'],cs,previous)
        compare(recalculated,f['metrics'],metric=True,receipt=metric);rows+=len(cs)
        for local,index in enumerate(f['case_indices']):
            c=cases[index];a,b=f['offsets'][local:local+2];s=f['state'];failure=int(s['failed'][local])
            if index in full and failure==0:
                if index not in cpu_runs:cpu_runs[index]=BatchEngine([c['document']],budget=Budget(seconds=3600,authorize_large=True))
                cpu=cpu_runs[index];cpu.advance(f['tick']-cpu.tick)
                for k in STATE_FIELDS:compare(cpu.snapshot()[k],s[k][a:b],path=k,receipt=receipt)
            if index in selected and f['tick']==c['steps'] and failure==0:
                if previous is None:raise AssertionError('Missing segment anchor')
                cpu=cpu_from_frame(c['document'],previous,a,b);start=cpu.tick;cpu.advance(f['tick']-cpu.tick);ss=cpu.snapshot()
                for k in STATE_FIELDS:compare(ss[k],s[k][a:b],path=k,receipt=receipt)
                segments.append(dict(id=c['id'],start=start,end=f['tick'],kernels=c['kernels']))
            if f['tick']==c['steps']:final.append(f['metrics'][local])
        previous=f['state']
    compare(final,[{k:v for k,v in r.items() if k!='status'} for r in e.state['outcomes']],metric=True,receipt=metric)
    result=dict(passed=True,full_cpu_cases=[cases[i]['id'] for i in full],late_cpu_segments=segments,frames=framecount,metric_rows=rows,numerics=receipt,metrics=metric,seconds=time.perf_counter()-started,scope='All stored metrics and canonical chunks; two full original-CPU trajectories plus selected late intervals. Other trajectories are not claimed fully CPU-replayed. Discrete values exact; floats use declared tolerances.')
    json_write(e.path/'NATIVE_VERIFICATION.json',result);e.close();return result
