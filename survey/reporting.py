"""Stream complete distributions and produce bounded, explicitly scoped summaries."""
from . import bootstrap
from .evidence import Evidence
from .store import Store
from .numerics import compare
from observatory.storage import load_pack
import numpy as np,json,io,csv,time,collections
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def csv_blocks(rows):
    first=True
    for row in rows:
        b=io.StringIO(newline='');w=csv.DictWriter(b,fieldnames=list(row))
        if first:w.writeheader();first=False
        w.writerow(row);yield b.getvalue()

def linear_controls(plan,outcomes):
    rows=[];largest=max(c['kernels'] for c in plan['cases']);lookup={r['id']:r for r in outcomes}
    for case in plan['cases']:
        if case['kernels']!=largest or case['seed']!=plan['seeds'][0] or case['variant']!='reference' or case['alpha'] not in (.15,.8,1.):continue
        doc=case['document'];nodes=sorted(doc['native']['nodes'],key=lambda n:n['id']);ids={n['id']:i for i,n in enumerate(nodes)};o=np.array([n['omega'] for n in nodes]);o=o[:,:,0]+1j*o[:,:,1];initial=o.copy();edges=doc['native']['links'];src=np.array([ids[e['source']] for e in edges]);dst=np.array([ids[e['target']] for e in edges]);degree=np.bincount(dst,minlength=len(nodes));alpha=case['alpha'];mode=np.array([np.exp(2j*np.pi*int(n['id'][1:])/len(nodes)) for n in nodes]);m0=mode.copy();start=time.perf_counter()
        for _ in range(case['steps']):
            summed=np.zeros_like(o);np.add.at(summed,dst,o[src]);o=(1-alpha)*o+alpha*summed/degree[:,None]
            if case['topology']=='ring':
                summed1=np.zeros_like(mode);np.add.at(summed1,dst,mode[src]);mode=(1-alpha)*mode+alpha*summed1/degree
        rms=lambda a:float(np.sqrt(np.mean(abs(a-a.mean(axis=0))**2)))
        mu=1-alpha+alpha*np.cos(2*np.pi/len(nodes));error=float(np.max(abs(mode-m0*mu**case['steps']))) if case['topology']=='ring' else None
        if error is not None:assert error<1e-11
        rows.append(dict(id=case['id'],kernels=len(nodes),topology=case['topology'],alpha=alpha,steps=case['steps'],linear_rms=rms(o),native_rms=lookup[case['id']]['rms'],initial_rms=rms(initial),ring_first_mode_multiplier=float(mu) if error is not None else None,ring_first_mode_remaining=float(mu**case['steps']) if error is not None else None,ring_mode_check_error=error,seconds=time.perf_counter()-start))
    return dict(rows=rows,scope='Ordinary fixed all-route, full-Omega, un-clipped neighbor mixing without nonlinear native F, injection or quantization. The ring formula describes its first Fourier mode, not necessarily the largest-magnitude mode (even rings at alpha=1 also have eigenvalue -1). It is not an exact prediction of the complete native dynamics.')

def summarize(path):
    e=Evidence(path);plan=e.plan;outcomes=e.state['outcomes'];store=Store(path,limit_mb=plan['budget']['disk_mb']);started=time.perf_counter()
    try:
        store.json('OUTCOMES.json',outcomes)
        def rows():
            for f in e.frames():yield from f['metrics']
        store.stream('METRICS.csv',csv_blocks(rows()))
        store.stream('RESOURCES.csv',csv_blocks(e.resources()))
        distribution=[]
        groups=collections.defaultdict(list)
        for r in outcomes:groups[(r['kernels'],r['topology'],r['variant'],r['alpha'])].append(r)
        for key,items in groups.items():
            row=dict(kernels=key[0],topology=key[1],variant=key[2],alpha=key[3],count=len(items),failed=sum(r['failure']!=0 for r in items))
            for metric in ('rms','amplitude_rms','phase_alignment','chirality_magnitude','largest_subgroup_fraction','observed_delta'):
                a=np.array([r[metric] for r in items]);row.update({metric+'_min':float(a.min()),metric+'_median':float(np.median(a)),metric+'_max':float(a.max())})
            distribution.append(row)
        store.json('DISTRIBUTIONS.json',distribution);store.stream('DISTRIBUTIONS.csv',csv_blocks(distribution))
        failures=[r for r in outcomes if r['failure']];store.json('ANOMALIES.json',dict(failed_configurations=failures,all_retained=True,note='Failed trajectories are frozen at their last valid state and remain in outputs; no precision change or exclusion. Close RMS does not establish computation or learned memory.'))
        controls=linear_controls(plan,outcomes);store.json('ORDINARY_MIXING_CONTROLS.json',controls)
        final={};trajectories=collections.defaultdict(list);by_id={c['id']:c for c in plan['cases']}
        interesting=sorted(outcomes,key=lambda r:(abs(r['largest_subgroup_fraction']-.5),abs(r['rms']-.1)))[:4]
        interesting+=sorted(outcomes,key=lambda r:r['observed_delta'],reverse=True)[:2]
        interesting_ids={r['id'] for r in interesting}
        for f in e.frames():
            for i,row in enumerate(f['metrics']):
                if row['id'] in interesting_ids:trajectories[row['id']].append((row['tick'],row['rms'],row['chirality_magnitude'],row['observed_delta']))
                if row['tick']==by_id[row['id']]['steps']:
                    a,b=f['offsets'][i:i+2];final[row['id']]=f['state']['omega'][a:b].copy()
        matched=[]
        for row in outcomes:
            if row['variant'] in ('reference','long_horizon','disconnected'):continue
            ref=next(r for r in outcomes if r['variant']=='reference' and r['topology']=='six_gap' and r['seed']==row['seed'] and r['kernels']==row['kernels'] and r['alpha']==.5)
            a,b=final[row['id']],final[ref['id']];overlap=np.sum(b.conj()*a,axis=1);aligned=b*np.exp(1j*np.angle(overlap))[:,None]
            diff=dict(id=row['id'],reference=ref['id'],variant=row['variant'],full_distance=float(np.linalg.norm(a-b)),amplitude_distance=float(np.linalg.norm(abs(a)-abs(b))),phase_aligned_distance=float(np.linalg.norm(a-aligned)),wire_bits=row['wire_bits'],reference_wire_bits=ref['wire_bits'])
            if row['variant']=='moved':assert diff['full_distance']==0.
            matched.append(diff)
        store.json('MATCHED_CONTROLS.json',matched)
        for row in interesting:
            store.json('interesting/'+row['id']+'.json',by_id[row['id']]['document'])
        store.json('INTERESTING.json',dict(rule='Four closest to topology-connected largest subgroup fraction 0.5, then final RMS 0.1; two greatest last sampled changes. This is diagnostic selection, not a superiority claim.',cases=interesting,trajectories=trajectories))
        def figure(name,fig):
            b=io.BytesIO();fig.savefig(b,format='png',dpi=150,bbox_inches='tight');plt.close(fig);store.atomic('plots/'+name+'.png',b.getvalue())
        fig,axes=plt.subplots(2,2,figsize=(11,8))
        for ax,topo in zip(axes.flat,('ring','chain','star','six_gap')):
            for n in sorted({r['kernels'] for r in outcomes}):
                r=[d for d in distribution if d['topology']==topo and d['kernels']==n and d['variant']=='reference'];r.sort(key=lambda x:x['alpha']);ax.plot([v['alpha'] for v in r],[v['rms_median'] for v in r],'o-',label=f'{n} kernels');ax.fill_between([v['alpha'] for v in r],[v['rms_min'] for v in r],[v['rms_max'] for v in r],alpha=.15)
            ax.set(title=topo,xlabel='Declared coupling',ylabel='Final across-kernel RMS');ax.legend();ax.grid(alpha=.2)
        fig.suptitle('Stage '+plan['stage']+' · both seeds retained; bands are observed ranges');figure('coupling_response',fig)
        fig,axes=plt.subplots(1,2,figsize=(12,4));largest=max(r['kernels'] for r in outcomes);alphas=sorted({r['alpha'] for r in outcomes if r['variant']=='reference'});topos=('ring','chain','star','six_gap')
        for ax,metric,title in zip(axes,('rms_median','largest_subgroup_fraction_median'),('Remaining differences','Largest adjacent proximity component')):
            a=np.full((4,len(alphas)),np.nan)
            for i,t in enumerate(topos):
                for j,alpha in enumerate(alphas):
                    r=[v for v in distribution if v['kernels']==largest and v['topology']==t and v['alpha']==alpha and v['variant']=='reference']
                    if r:a[i,j]=r[0][metric]
            im=ax.imshow(a,aspect='auto',interpolation='nearest');ax.set(yticks=range(4),yticklabels=topos,xticks=range(len(alphas)),xticklabels=[f'{x:.3g}' for x in alphas],title=title,xlabel='Coupling; blank cells were not scheduled');fig.colorbar(im,ax=ax)
        figure('regime_map',fig)
        fig,ax=plt.subplots(figsize=(11,5))
        for key,values in trajectories.items():a=np.array(values);ax.plot(a[:,0],a[:,1],label=key)
        ax.set(xlabel='Native updates',ylabel='Across-kernel RMS',title='Declared diagnostic selections');ax.legend(fontsize=7);ax.grid(alpha=.2);figure('selected_trajectories',fig)
        resources=list(e.resources());resource=dict(peak_rss_bytes=max((r['ram_rss_bytes'] for r in resources),default=0),peak_pool_reserved_bytes=max((r.get('gpu_pool_reserved_bytes',0) for r in resources),default=0),gpu_utilization_percent=[r.get('gpu_utilization_percent') for r in resources],native_elapsed_seconds=e.state['elapsed'],native_gpu_seconds=e.state['gpu_seconds'],native_compute_wall_seconds=e.state['compute_wall_seconds'],observation_seconds=e.state['observation_seconds'],reporting_seconds=time.perf_counter()-started,disk_bytes=store.usage(),note='GPU event duration includes launch gaps inside a chunk; host and device durations overlap and are not additive. Utilization samples describe the shared device. File writing/checkpoint durations are recorded in LIVE.json; observation includes chunk flush and overlaps that I/O category.')
        store.json('RESOURCES.json',resource)
        return outcomes
    finally:e.close();store.close()
