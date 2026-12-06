"""Deterministic matched plans; later-stage refinements are frozen before execution."""
from . import bootstrap
from observatory.examples import network
from observatory.architecture import PORT_NAMES,fingerprint,validate
from native_lab.core import complex_pairs
import copy,json,math
import numpy as np

SEEDS=(31011,31029)
def architecture(n,topology,seed,alpha,variant='reference'):
    d=network(n,'ring' if topology=='six_gap' else topology,seed,alpha)
    if topology=='six_gap':
        d['native']['links']=[]
        for a in range(n):
            for port,offset in enumerate((1,2,3,-1,-2,-3)):
                b=(a+offset)%n
                if b==a:continue
                d['native']['links'].append(dict(id=f'L{len(d["native"]["links"])}',source=f'K{a}',target=f'K{b}',kind='Gap',source_endpoint='Omega',target_endpoint='Omega',source_port=PORT_NAMES[port],target_port=PORT_NAMES[(port+3)%6],codec='continuous',weight=1.,enabled=True))
    if variant in ('positive','negative','chirality','manual'):
        for node in d['native']['nodes']:node['policies']={c:dict(mode=variant,initial=c+'.g0',component=2,zero_tolerance=1e-10) for c in ('top','bottom')}
    if variant in ('phase12','relative12'):
        for e in d['native']['links']:e['codec']=variant
    if variant=='coordinate':
        for e in d['native']['links']:e.update(source_endpoint='A',target_endpoint='A')
    if variant=='equal_k':
        for node in d['native']['nodes']:node['parameters']['k_vals']=[1.,1.,1.]
    if variant=='moved':
        for i,node in enumerate(d['native']['nodes']):node.update(position=[i*.2,i%4,i%7],rotation=[i%90,i%45,i%60])
    if variant in ('pulse','cancel','reinforce'):
        u=np.array([.7+.1j,-.2+.5j,.3-.4j]);events=[(16,'K0',u)]
        if variant in ('cancel','reinforce'):events.append((16,f'K{n-1}',u*(-1 if variant=='cancel' else 1)))
        d['native']['inputs']=[dict(tick=t,node=k,endpoint='Omega',mode='direct',values=complex_pairs(v),strength=.4) for t,k,v in events]
    d['name']=f'{topology} n={n} alpha={alpha:g} {variant} seed={seed}';d['native']['name']=d['name']
    return d

def refinement(previous):
    """One preregistered coarse-to-fine rule; no handpicked attractive trajectories."""
    result={}
    for topology in ('ring','chain','star','six_gap'):
        rows=[r for r in previous if r['topology']==topology and r['variant']=='reference' and r['status']=='complete'];largest=max((r['kernels'] for r in rows),default=0);rows=[r for r in rows if r['kernels']==largest]
        alphas=sorted({r['alpha'] for r in rows});cross=None
        for a,b in zip(alphas,alphas[1:]):
            left=np.median([r['rms'] for r in rows if r['alpha']==a]);right=np.median([r['rms'] for r in rows if r['alpha']==b])
            if left>=.1 and right<.1:cross=(a,b);break
        if cross is None:cross=(.5,.8)
        a,b=cross;result[topology]=dict(bracket=[a,b],alphas=[round(a+(b-a)/3,8),round(a+2*(b-a)/3,8)],rule='First coarse bracket crossing median final RMS 0.1 at largest matched size; fallback [.5,.8] if absent. This diagnostic threshold is not a phase-transition theorem.')
    return result

def make_plan(stage='A',previous=None):
    if stage not in ('A','B','C','D'):raise ValueError('Unknown stage')
    if stage=='D':return dict(schema='qk31-review-only',stage='D',authorized=False,reason='Separate review required after A–C')
    sizes={'A':[7,16,32],'B':[64,128],'C':[256,512]}[stage];horizon={'A':256,'B':1024,'C':2048}[stage];long={'A':512,'B':2048,'C':8192}[stage];refine=refinement(previous or []) if stage!='A' else {};cases=[]
    for n in sizes:
        for topology in ('ring','chain','star','six_gap'):
            alphas=[0,.05,.15,.3,.5,.65,.8,.9,1.] if stage=='A' else sorted(set([0,.15,.5,.8,1.]+refine[topology]['alphas']))
            for seed in SEEDS:
                for alpha in alphas:
                    cases.append(dict(id=f'{stage}-{n}-{topology}-{seed}-a{alpha:g}',kernels=n,topology=topology,seed=seed,alpha=alpha,variant='reference',steps=horizon,document=architecture(n,topology,seed,alpha)))
    # Controls use identical initial states/seeds to their topology/alpha reference.
    control_n=sizes[-1]
    for seed in SEEDS:
        for variant in ('positive','negative','chirality','manual','phase12','relative12','coordinate','equal_k','moved','pulse','cancel','reinforce'):
            cases.append(dict(id=f'{stage}-control-{seed}-{variant}',kernels=control_n,topology='six_gap',seed=seed,alpha=.5,variant=variant,steps=horizon,document=architecture(control_n,'six_gap',seed,.5,variant)))
        cases.append(dict(id=f'{stage}-disconnected-{seed}',kernels=control_n,topology='disconnected',seed=seed,alpha=.5,variant='disconnected',steps=horizon,document=architecture(control_n,'disconnected',seed,.5)))
        for topology in ('ring','star','six_gap'):
            for alpha in (.15,.8):cases.append(dict(id=f'{stage}-long-{topology}-{seed}-{alpha:g}',kernels=control_n,topology=topology,seed=seed,alpha=alpha,variant='long_horizon',steps=long,document=architecture(control_n,topology,seed,alpha)))
    budget=dict(ram_mb=4096,vram_mb=4096,gpu_reserve_mb=4096,disk_mb=2048,seconds={'A':1200.,'B':1800.,'C':3600.}[stage],authorize_large=True)
    plan=dict(schema='qk31-survey-plan',version=1,stage=stage,device='GPU',precision='complex128/float64',seeds=list(SEEDS),cases=cases,refinement=refine,budget=budget,frequencies=dict(device_chunk=16,observation={'A':16,'B':64,'C':128}[stage],chunk_frames=8,checkpoint={'A':128,'B':512,'C':1024}[stage],dashboard_seconds=1.,telemetry_seconds=2.),batch_limits=dict(kernels=4096,estimated_scratch_mb=512),verification=dict(state_atol=1e-10,state_rtol=1e-9,metric_atol=1e-12,metric_rtol=1e-10,segment_steps=32,full_cpu_cases=2,minimum_healthy_fraction=.95),memory=dict(pairs_train=48,pairs_validation=16,pairs_test=64,delays={'A':[0,8,32],'B':[128,512],'C':[2048]}[stage],configurations=['disconnected','six_gap'],disturbance_strengths=[0.,.05]),notes='Matched topology seeds and states. Native tick counts are not physical time. A–C authorized conditionally; D is not authorized.')
    plan['sha256']=fingerprint(plan);return plan

def validate_plan(plan):
    p=copy.deepcopy(plan);h=p.pop('sha256',None)
    if p.get('schema')!='qk31-survey-plan' or p.get('version')!=1 or fingerprint(p)!=h:raise ValueError('Frozen plan identity mismatch')
    if p['stage'] not in ('A','B','C'):raise ValueError('Stage is outside current authorization')
    if len({c['id'] for c in p['cases']})!=len(p['cases']):raise ValueError('Case identities must be unique')
    f=p['frequencies']
    if not 1<=f['device_chunk']<=128 or f['observation']%f['device_chunk'] or f['checkpoint']%f['observation'] or not 1<=f['chunk_frames']<=32:raise ValueError('Invalid independent observation/write/checkpoint cadence')
    for c in p['cases']:
        if c['steps']%f['observation']:raise ValueError('Horizon must include a final observation')
    return plan

def batches(plan):
    """Group equal horizons and bounded indegree to avoid star-padding blowups."""
    from observatory.resources import estimate
    groups={}
    for index,c in enumerate(plan['cases']):groups.setdefault((c['steps'],c['topology']=='star'),[]).append(index)
    result=[];cap=plan['batch_limits']
    for _,indices in sorted(groups.items()):
        current=[];nodes=0;edges=0;degree=0
        for i in indices:
            c=plan['cases'][i];indegree={n['id']:0 for n in c['document']['native']['nodes']}
            for e in c['document']['native']['links']:indegree[e['target']]+=1
            deg=max(indegree.values(),default=0);new=estimate(nodes+c['kernels'],edges+len(c['document']['native']['links']),max(degree,deg))
            if current and (new['kernels']>cap['kernels'] or new['vram_bytes']>cap['estimated_scratch_mb']*1024**2):result.append(current);current=[];nodes=0;edges=0;degree=0
            current.append(i);nodes+=c['kernels'];edges+=len(c['document']['native']['links']);degree=max(degree,deg)
        if current:result.append(current)
    return result
