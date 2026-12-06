"""Diagnostics of recorded numerical states; no physical propagation law or retrieval claim."""
import time
import numpy as np

def metrics(engine):
 start=time.perf_counter();x=engine.xp;o=engine.omega;n=engine.n;mean=x.mean(o,axis=0);rms=x.sqrt(x.mean(x.abs(o-mean)**2));norms=x.linalg.norm(o,axis=1);phase=x.angle(o);common=x.mean(x.exp(1j*phase),axis=0);c=engine.chiral[:,2];tol=1e-10
 values=x.stack([rms,x.max(norms),x.mean(norms),x.mean(x.abs(x.mean(x.exp(3j*phase),axis=1))),x.mean(x.abs(common)),x.mean(c>tol),x.mean(c<-tol),x.mean(x.abs(c)<=tol),x.mean(x.abs(c)),x.linalg.norm(o-engine.previous_omega)/x.sqrt(n),x.linalg.norm(o-engine.older_omega)/x.sqrt(n),x.mean(x.abs(o-engine.initial_omega)),x.sum(engine.active) if hasattr(engine,'active') else x.asarray(0.),x.sum(engine.clipped) if hasattr(engine,'clipped') else x.asarray(0.),x.mean(engine.errors) if engine.e and hasattr(engine,'errors') else x.asarray(0.)])
 keys=('state_rms','norm_max','norm_mean','harmonic3_coherence','phase_alignment','chirality_positive','chirality_negative','chirality_zero','chirality_magnitude','delta1','delta2','initial_distance','active_links','clipped_links','decoder_error')
 out=dict(zip(keys,map(float,engine.host(values))));out.update(tick=engine.tick,kernels=n,wire_bits=int(engine.host(engine.wire_bits)),state_bytes=sum(getattr(engine,k).nbytes for k in ('omega','z','macro','chiral','orientation','phi','cycle','identity','time','step_count','routing')),execution_seconds=engine.execution_seconds,communication_seconds=engine.communication_seconds,native_seconds=engine.native_seconds,full_state_cycle=False,cycle_scope='delta2 concerns Omega only; clock, decaying readouts, inputs and routes are not omitted from continuation')
 engine.observation_seconds+=time.perf_counter()-start;return out

def distinguish(a,b):
 """History separation, not demonstrated information retrieval."""
 u=np.asarray(a['omega']);v=np.asarray(b['omega']);overlap=np.sum(np.conj(v)*u,axis=1);aligned=v*np.exp(1j*np.angle(overlap))[:,None]
 return dict(full_distance=float(np.linalg.norm(u-v)),amplitude_distance=float(np.linalg.norm(abs(u)-abs(v))),phase_aligned_distance=float(np.linalg.norm(u-aligned)),common_phase_difference=np.angle(overlap).tolist(),passive_chirality_distance=float(np.linalg.norm(a['chiral']-b['chiral'])),passive_orientation_distance=float(np.linalg.norm(a['orientation']-b['orientation'])))

def mixing_prediction(doc):
 """Fixed, un-clipped full-Omega communication linearization BEFORE native F."""
 from .architecture import attenuation
 nodes=sorted(doc['native']['nodes'],key=lambda n:n['id']);ids={n['id']:i for i,n in enumerate(nodes)};lookup={n['id']:n for n in nodes};n=len(nodes);w=np.zeros((n,n));base=np.zeros(n);qualifications=[]
 for e in doc['native']['links']:
  if not e.get('enabled',True):continue
  if e.get('source_endpoint','Omega')!='Omega' or e.get('target_endpoint','Omega')!='Omega':qualifications.append('coordinate-specific links excluded');continue
  a,effect,_=attenuation(e,lookup);v=e.get('weight',1.);i,j=ids[e['target']],ids[e['source']];w[i,j]+=v*a;base[i]+=v if effect=='strength' else v*a
  if e.get('codec','continuous')!='continuous':qualifications.append('quantization omitted')
  if e['kind']=='Gap' or e.get('schedule'):qualifications.append('all enabled routes held fixed')
 total=w.sum(axis=1);strength=doc['native']['settings']['coupling']*np.divide(total,base,out=np.zeros(n),where=base>0);p=np.divide(w,total[:,None],out=np.zeros_like(w),where=total[:,None]>0);m=np.diag(1-strength)+strength[:,None]*p;eigs=np.linalg.eigvals(m)
 return dict(operator=m,eigenvalues=eigs,qualifications=sorted(set(qualifications+['native nonlinear F, input injection and clipping excluded','eigenvalues alone do not establish native synchronization'])),row_sum_error=float(np.max(abs(m.sum(axis=1)-1))))
