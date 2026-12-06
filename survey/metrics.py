"""Operational diagnostics with explicit sampling and subgroup definitions."""
from . import bootstrap
import numpy as np

def prepared_case(case):
    nodes=sorted(case['document']['native']['nodes'],key=lambda x:x['id']);indices={n['id']:i for i,n in enumerate(nodes)}
    pairs=sorted({tuple(sorted((indices[e['source']],indices[e['target']]))) for e in case['document']['native']['links']})
    omega=np.array([n['omega'] for n in nodes]);omega=omega[:,:,0]+1j*omega[:,:,1]
    return dict(pairs=pairs,initial_rms=float(np.sqrt(np.mean(abs(omega-omega.mean(axis=0))**2))))

def subgroup_sizes(omega,pairs,tolerance=1e-3):
    parent=list(range(len(omega)));size=[1]*len(omega)
    def root(a):
        while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
        return a
    for a,b in pairs:
        if np.linalg.norm(omega[a]-omega[b])<=tolerance:
            ra,rb=root(a),root(b)
            if ra!=rb:parent[rb]=ra;size[ra]+=size[rb]
    return sorted((size[i] for i in range(len(omega)) if root(i)==i),reverse=True)

def calculate(snapshot,offsets,cases,previous=None,compiled=None):
    compiled=compiled or [prepared_case(c) for c in cases];rows=[]
    for i,case in enumerate(cases):
        a,b=offsets[i:i+2];o=snapshot['omega'][a:b];c=snapshot['chiral'][a:b,2];norm=np.linalg.norm(o,axis=1);phase=np.angle(o);rms=float(np.sqrt(np.mean(abs(o-o.mean(axis=0))**2)));groups=subgroup_sizes(o,compiled[i]['pairs']);old=None if previous is None else previous['omega'][a:b]
        row=dict(id=case['id'],seed=case['seed'],topology=case['topology'],variant=case['variant'],alpha=case['alpha'],kernels=len(o),tick=int(snapshot['tick']),native_tick=int(snapshot['step_count'][a]),failure=int(snapshot['failed'][i]),failure_tick=int(snapshot['failure_tick'][i]),rms=rms,initial_rms=compiled[i]['initial_rms'],normalized_rms=rms/max(compiled[i]['initial_rms'],1e-12),amplitude_rms=float(np.sqrt(np.mean((abs(o)-abs(o).mean(axis=0))**2))),phase_alignment=float(np.mean(abs(np.mean(np.exp(1j*phase),axis=0)))),harmonic3_coherence=float(np.mean(abs(np.mean(np.exp(3j*phase),axis=1)))),norm_max=float(norm.max()),norm_mean=float(norm.mean()),chirality_mean=float(c.mean()),chirality_magnitude=float(np.mean(abs(c))),chirality_positive=float(np.mean(c>1e-10)),chirality_negative=float(np.mean(c<-1e-10)),chirality_zero=float(np.mean(abs(c)<=1e-10)),sampled_sign_flips=0 if previous is None else int(np.sum(np.sign(c)!=np.sign(previous['chiral'][a:b,2]))),observed_delta=0. if old is None else float(np.linalg.norm(o-old)/np.sqrt(len(o))),subgroups=len(groups),largest_subgroup=groups[0],largest_subgroup_fraction=groups[0]/len(o),wire_bits=int(snapshot['case_wire'][i]))
        rows.append(row)
    return rows
