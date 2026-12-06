"""Explicit bounded architecture alternatives, evaluated on identical data/rules."""
import copy,itertools,math
from dataclasses import asdict
import numpy as np
from .program import ProgramDocument,number
from .network import NetworkGate
from .connections import GapPolicy
from .research_sequences import run_sequences,identity,check_data

def variant(document,changes):
    d=ProgramDocument.from_network(document);config={}
    if set(changes)-{'parameters','connections','operations','policies','repetitions','quantization','duration','classical_interval'}:raise ValueError('Unknown architecture variation.')
    for row in changes.get('connections',[]):
        c=next((c for c in d.connections if c.id==row['id']),None)
        if c is None or set(row)-{'id','kind','source','target','source_port','target_port','enabled'}:raise ValueError('Invalid connection variation.')
        for k,v in row.items():setattr(c,k,v)
    if 'operations' in changes:
        d.gates=[NetworkGate(**{**g,'targets':tuple(g['targets'])}) for g in changes['operations']]
        # Bindings must still reference retained stable operation IDs; validate below.
    if 'policies' in changes:d.gap_policies={n:{cap:GapPolicy(**p) for cap,p in caps.items()} for n,caps in changes['policies'].items()}
    if 'duration' in changes:
        for g in d.gates:g.duration=number(changes['duration'])
    if 'classical_interval' in changes:
        for link in d.classical_links:link.delay=number(changes['classical_interval'])
    for k in ('parameters','repetitions','quantization'):
        if k in changes:config[k]=changes[k]
    d.validate();return dict(name='candidate',architecture=d.external(),configuration=config,changes=copy.deepcopy(changes))
def candidate_grid(document,axes,mode='grid',count=8,seed=42):
    if not isinstance(axes,dict) or not axes or len(axes)>8 or any(not isinstance(v,list) or not 1<=len(v)<=32 for v in axes.values()):raise ValueError('Grid supports 1–8 axes, each with 1–32 explicit options.')
    total=math.prod(map(len,axes.values()))
    if total>1_000_000 or type(count)is not int or not 1<=count<=16:raise ValueError('Grid product capped at one million; execute at most sixteen candidates.')
    if mode=='grid':
        if total>16:raise ValueError('Explicit grid exceeds sixteen candidates; use seeded selection.')
        indices=list(range(total))
    elif mode=='random':indices=sorted(np.random.default_rng(seed).choice(total,min(count,total),replace=False).tolist())
    else:raise ValueError('Selection mode must be grid or random.')
    names=list(axes);sizes=[len(axes[k]) for k in names];candidates=[]
    for index in indices:
        n=index;choice={}
        for key,size in reversed(list(zip(names,sizes))):choice[key]=axes[key][n%size];n//=size
        c=variant(document,choice);c.update(name=f'candidate-{index}',selection=dict(mode=mode,seed=seed,index=index,product=total));candidates.append(c)
    return candidates
def compare_architectures(candidates,data,objective,config=None,cancel=None,progress=None):
    data=check_data(data)
    if not isinstance(candidates,list) or not 1<=len(candidates)<=16:raise ValueError('Compare 1–16 explicit candidates.')
    if set(objective)!={'output','target'} or objective['target'] not in data['rows'][0]['targets']:raise ValueError('Declare output and matching available target; ranking minimizes held dataset MSE.')
    # Aggregate budget is checked before any candidate executes.
    planned=sum(len(c['architecture']['schedule'])*len(data['rows'])*(c.get('configuration',{}).get('repetitions',(config or {}).get('repetitions',1))) for c in candidates)
    if planned>8192:raise ValueError('Architecture campaign exceeds 8192 planned editor operations.')
    rows=[];runs=[]
    for i,c in enumerate(candidates):
        if cancel and cancel.is_set():break
        doc=ProgramDocument.from_external(c['architecture']);settings={**(config or {}),**c.get('configuration',{})}
        if objective['output'] not in doc.outputs:raise ValueError('Objective output unavailable in candidate.')
        result=run_sequences(doc,data,settings,cancel,lambda e:progress({**e,'candidate':i,'candidates':len(candidates)}) if progress else None)
        mse=None
        if result['status']=='completed':
            errors=[(r['outputs'][objective['output']]-r['targets'][objective['target']])**2 for r in result['responses'] if r['score']]
            if not errors:raise ValueError('No scored comparison rows.')
            mse=float(np.mean(errors))
        row=dict(name=c.get('name',str(i)),candidate_sha256=identity(c),configuration=c,status=result['status'],mse=mse,operations=result['completed_operations'],dataset_sha256=data['sha256'])
        rows.append(row);runs.append(result)
        if progress:progress(dict(kind='ranking',completed=i+1,total=len(candidates),candidate=row))
        if result['status']=='cancelled':break
    ranked=sorted((r for r in rows if r['mse'] is not None),key=lambda r:(r['mse'],r['candidate_sha256']))
    return dict(schema='trioctagon-architecture-comparison',version=1,status='cancelled' if cancel and cancel.is_set() else 'completed',dataset=data,objective=objective,candidates=rows,ranking=ranked,runs=runs,planned_operations=planned,
        qualification='Ranking is dataset-specific engineering evidence. Effective-equivalent routes may have identical computation; labels and selector bookkeeping do not imply a quantum advantage.')
