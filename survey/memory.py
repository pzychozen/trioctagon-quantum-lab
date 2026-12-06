"""Grouped held-out AB/BA retrieval using accepted inputs and native updates.

The only fitted object is a regularized linear readout. No learned native
recurrence, observer feedback or invented physical noise law is introduced.
"""
from . import bootstrap
from .plans import architecture
from .device import SurveyEngine
from .numerics import compare
from .store import Store,pack_bytes
from observatory.engine import BatchEngine,STATE_FIELDS
from observatory.resources import Budget,telemetry
from native_lab.core import complex_pairs
import numpy as np,time,copy,json
from .ridge import solve
U=np.array([.7+.1j,-.2+.5j,.3-.4j]);V=np.array([-.3+.4j,.6-.2j,.1+.5j]);Q=np.array([.2+.3j,.4+.1j,-.1+.2j])
PRECISION=1e-10

def dataset(spec,topology,delay,disturbance):
    counts=[spec['pairs_train'],spec['pairs_validation'],spec['pairs_test']];docs=[];labels=[];splits=[];pairs=[];ema=[]
    for pair in range(sum(counts)):
        rng=np.random.default_rng(319000+pair);a=U+.03*(rng.normal(size=3)+1j*rng.normal(size=3));b=V+.03*(rng.normal(size=3)+1j*rng.normal(size=3));noise=rng.normal(size=3)+1j*rng.normal(size=3);noise/=np.linalg.norm(noise);query=9+delay
        for label in (0,1):
            d=architecture(7,topology,319000+pair,.15);first,second=(a,b) if label==0 else (b,a)
            events=[(4,first,.4),(8,second,.4)]
            if disturbance:events.append((query-1,noise,disturbance))
            events.append((query,Q,.4));events.sort(key=lambda x:x[0])
            d['native']['inputs']=[dict(tick=t,node='K0',endpoint='Omega',mode='direct',values=complex_pairs(v),strength=s) for t,v,s in events]
            o=np.array(d['native']['nodes'][0]['omega']);m=o[:,0]+1j*o[:,1];pre=None
            for t,v,s in events:
                if t==query:pre=m.copy()
                m=(1-s)*m+s*v
            ema.append([pre,m]);docs.append(d);labels.append(label);pairs.append(pair);splits.append(0 if pair<counts[0] else 1 if pair<sum(counts[:2]) else 2)
    return docs,np.array(labels),np.array(splits),np.array(pairs),np.array(ema)

def features(snapshots,count):
    result={};before=snapshots[0];o=before['omega'].reshape(count,7,3);gram=o[:,:,:,None]*o[:,:,None,:].conj()
    compact=lambda s:np.concatenate([s['z'].reshape(count,7),s['chiral'].reshape(count,21)],axis=1)
    reference=np.sum(o,axis=2);angle=np.angle(reference)
    result['passive_compact']=compact(before)
    result['active_compact']=np.concatenate([compact(s) for s in snapshots],axis=1)
    result['full_complex']=np.concatenate([o.real.reshape(count,-1),o.imag.reshape(count,-1)],axis=1)
    result['amplitudes']=abs(o).reshape(count,-1)
    result['phase_invariant']=np.concatenate([gram.real.reshape(count,-1),gram.imag.reshape(count,-1)],axis=1)
    result['common_phase_reference']=np.concatenate([np.cos(angle),np.sin(angle)],axis=1)
    return {k:np.round(v/PRECISION)*PRECISION for k,v in result.items()}

def train_readout(x,y,split,pair):
    train=split==0;val=split==1;test=split==2;mean=x[train].mean(0);scale=x[train].std(0);scale=np.where(scale>1e-8,scale,1.);z=(x-mean)/scale;z=np.c_[np.ones(len(z)),z];target=2*y-1;fits=[]
    for reg in (1e-4,.01,1.):
        penalty=np.eye(z.shape[1])*reg;penalty[0,0]=0
        w=solve(z[train],target[train],reg);score=z@w;pred=(score>=0).astype(int)
        fits.append((float(np.mean(pred[val]==y[val])),reg,w,score,pred))
    best=max(fits,key=lambda v:(v[0],v[1]));acc,reg,w,score,pred=best
    ids=np.unique(pair[test]);by_pair=np.array([np.mean(pred[(pair==p)&test]==y[(pair==p)&test]) for p in ids]);rng=np.random.default_rng(319999);boot=by_pair[rng.integers(len(ids),size=(2000,len(ids)))].mean(1)
    return dict(accuracy=float(np.mean(pred[test]==y[test])),validation_accuracy=acc,regularization=reg,test_examples=int(test.sum()),test_pairs=len(ids),pair_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),mean=mean,scale=scale,weights=w,scores=score,predictions=pred)

def run_memory(plan,path):
    store=Store(path,limit_mb=plan['budget']['disk_mb']);spec=plan['memory'];receipt={'comparisons':0,'maximum_absolute_error':0.};rows=[];started=time.perf_counter();budget=Budget(**plan['budget'])
    try:
        for topology in spec['configurations']:
            for delay in spec['delays']:
                for disturbance in spec['disturbance_strengths']:
                    name=f'{topology}_delay{delay}_disturb{disturbance:g}';print('memory',name,flush=True);clock=time.perf_counter()
                    docs,y,split,pair,ema=dataset(spec,topology,delay,disturbance);engine=SurveyEngine(docs,budget);snaps=[];query=9+delay
                    for tick in (query,query+1,query+2,query+4):
                        while engine.tick<tick:engine.advance_chunk(min(16,tick-engine.tick))
                        if np.any(engine.host(engine.failed)):raise RuntimeError('Memory numerical qualification failed; condition retained as failed, not filtered')
                        snaps.append(engine.snapshot())
                    x=features(snaps,len(docs));x['analytic_ema_passive']=np.c_[ema[:,0].real,ema[:,0].imag];x['analytic_ema_active']=np.c_[ema[:,1].real,ema[:,1].imag]
                    fits={k:train_readout(v,y,split,pair) for k,v in x.items()}
                    # Negative control uses a fixed training-label permutation,
                    # leaving validation and test labels untouched.
                    yp=y.copy();tr=np.flatnonzero(split==0);yp[tr]=np.random.default_rng(31888).permutation(yp[tr]);fits['permuted_training_control']=train_readout(x['active_compact'],yp,split,pair)
                    # Independent full original-CPU replay for a held-out pair.
                    indices=np.flatnonzero(pair==spec['pairs_train']+spec['pairs_validation'])
                    for index in indices:
                        cpu=BatchEngine([docs[index]],budget=budget)
                        for target,snap in zip((query,query+1,query+2,query+4),snaps):
                            cpu.advance(target-cpu.tick);actual=cpu.snapshot();a=index*7;b=a+7
                            for k in STATE_FIELDS:compare(actual[k],snap[k][a:b],path=k,receipt=receipt)
                    result=dict(schema='qk31-memory-condition',version=1,topology=topology,delay=delay,disturbance_strength=disturbance,query_tick=query,labels=y,splits=split,pairs=pair,ema=ema,features=x,fits=fits,snapshots=snaps,one_bit_last_symbol_accuracy=1.,chance_accuracy=.5,one_bit_memory_scope='Last input identity is a sufficient statistic for this known two-symbol AB/BA task. It is an explicit task-specific classical register, not a general neural memory.',resource=telemetry('GPU'),compute_wall_seconds=engine.execution_seconds,gpu_seconds=engine.gpu_seconds,elapsed=time.perf_counter()-clock,precision_floor=PRECISION)
                    store.atomic('memory/'+name+'.qka',pack_bytes(result))
                    row={k:result[k] for k in ('topology','delay','disturbance_strength','query_tick','one_bit_last_symbol_accuracy','compute_wall_seconds','gpu_seconds','elapsed')};row['readouts']={k:{q:f[q] for q in ('accuracy','validation_accuracy','regularization','test_examples','test_pairs','pair_bootstrap_95')} for k,f in fits.items()};rows.append(row)
                    store.json('MEMORY_PROGRESS.json',dict(completed=len(rows),last=name,elapsed=time.perf_counter()-started))
        report=dict(passed=True,conditions=rows,numerics=receipt,seconds=time.perf_counter()-started,split='Paired AB/BA histories stay together; 48 train, 16 validation and 64 held-out pairs. Same seeds and input realizations across topology, delay and disturbance. Test scores do not select a model.',scope='Known two-symbol order retrieval by a linear ridge readout. Passive z and chirality exactly represent the twelve-observer sufficient coordinates; active features include identical post-query observations. Phase-invariant features are per-kernel outer products; common-phase reference is arg(A+B+C), not an independent observable. No universal memory or hardware advantage follows.')
        store.json('MEMORY.json',report);return report
    except Exception as exc:
        store.json('MEMORY_FAILURE.json',dict(type=type(exc).__name__,message=str(exc),completed=rows));raise
    finally:store.close()
