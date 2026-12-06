"""Offline, independently testable application layer over immutable QK3."""
from fractions import Fraction
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from qk4_sources import load_qk3,AUTHORITY,sha,REPO_ROOT

QK3=load_qk3()
Circuit=QK3.Circuit
METHODS=('native_mixer','retained_fourier','fourier_without_global_correction')
MAX_BYTES=1024*1024
MAX_OPERATIONS=1000
MAX_ANGLE=10000
TOL=5e-12
PHASE_FLOOR=1e-12

def pairs(a):
    a=np.asarray(a); return np.stack((a.real,a.imag),axis=-1).tolist()

def from_pairs(value,dimension):
    try: data=np.asarray(value,dtype=float)
    except (ValueError,TypeError) as exc: raise ValueError('Invalid complex amplitude data') from exc
    if data.shape!=(dimension,2) or not np.all(np.isfinite(data)): raise ValueError('Amplitude array has wrong shape or nonfinite values')
    return data[:,0]+1j*data[:,1]

def integer(value,low,high,name):
    value=QK3.integer(value,name)
    if not low<=value<=high: raise ValueError(f'{name} must be between {low} and {high}')
    return value

def exact_iterations():
    a=b=Fraction(1,3); rows=[]
    for k in range(4):
        rows.append({'iteration':k,'marked_coefficient':str(a),'other_coefficient':str(b),
                     'marked_probability':str(a*a),'probability':float(a*a)})
        h=(-a+8*b)/9; a,b=-a-2*h,b-2*h
    return rows

def preparation(sim,method):
    if method=='native_mixer': return sim.hc(0,2*np.pi/3,0)+sim.hc(1,2*np.pi/3,0)
    if method=='retained_fourier': return sim.fourier(0)+sim.fourier(1)
    if method=='fourier_without_global_correction':
        local=sim.local_sim.fourier_sequence(include_global_phase=False)
        return sim.local(0,local)+sim.local(1,local)
    raise ValueError('Unknown preparation')

def build(demo='search',backend='logical',marked=(1,2),iterations=2,method='native_mixer'):
    if demo not in ('search','bell','ghz'): raise ValueError('Unknown demonstration')
    count=3 if demo=='ghz' else 2
    sim=QK3.RegisterSimulator(count,backend)
    if len(marked)!=2: raise ValueError('Marked item must contain two indices')
    marked=tuple(integer(i,0,2,'Marked index') for i in marked)
    iterations=integer(iterations,0,3,'Iterations')
    initial=sim.encode(np.eye(3**count,dtype=complex)[:,0])
    steps=[]; circuit=Circuit()
    def append(name,part):
        nonlocal circuit
        circuit+=part; steps.append({'label':name,'end':len(circuit.operations)})
    if demo=='search':
        prep=preparation(sim,method)
        diffuser=prep.inverse()+sim.interaction(0,1,np.pi)+prep
        oracle=sim.pair_phase(0,1,*marked,np.pi)
        append('Prepare equal probabilities',prep)
        for k in range(iterations):
            append(f'Oracle {k+1}: flip marked phase',oracle)
            append(f'Diffuser {k+1}: interfere',diffuser)
    else:
        append('Fourier on A',sim.fourier(0)); append('SUM A → B',sim.sum3(0,1))
        if demo=='ghz': append('SUM A → C',sim.sum3(0,2))
    return {'schema':'qk4.circuit/1','backend':backend,'registers':count,
            'initial_state_re_im':pairs(initial),'circuit':circuit.to_dict(),
            'description':{'demo':demo,'marked':list(marked),'iterations':iterations,'preparation':method,
                           'steps':steps,'phase_convention':'I - 2|s><s|; global phases retained'}}

def validate_document(document,backend=None,registers=None):
    if not isinstance(document,dict): raise ValueError('Circuit document must be an object')
    if document.get('schema')=='qk4.result/1':
        if 'experiment' not in document: raise ValueError('Missing circuit in result')
        document=document['experiment']
    if not isinstance(document,dict): raise ValueError('Invalid embedded circuit document')
    if document.get('schema')=='qk3.circuit/1':
        if backend is None or registers is None: raise ValueError('Raw QK3 circuits need an explicit backend and register count')
        sim=QK3.RegisterSimulator(registers,backend)
        document={'schema':'qk4.circuit/1','backend':backend,'registers':registers,
                  'initial_state_re_im':pairs(sim.encode(np.eye(3**registers)[:,0])),
                  'circuit':document,'description':{'demo':'imported'}}
    required={'schema','backend','registers','initial_state_re_im','circuit','description'}
    if set(document)!=required or document['schema']!='qk4.circuit/1': raise ValueError('Unsupported circuit document schema')
    if backend is not None and document['backend']!=backend: raise ValueError('Backend mismatch; select the document backend explicitly')
    if registers is not None and document['registers']!=registers: raise ValueError('Register count mismatch')
    sim=QK3.RegisterSimulator(document['registers'],document['backend'])
    circuit_data=document['circuit']
    if not isinstance(circuit_data,dict) or not isinstance(circuit_data.get('operations'),list): raise ValueError('Missing circuit operations')
    if len(circuit_data['operations'])>MAX_OPERATIONS: raise ValueError(f'Circuit exceeds {MAX_OPERATIONS} operations')
    circuit=Circuit.from_dict(circuit_data)
    for op in circuit.operations:
        for r in op.registers: sim.register(r)
        values=(op.angle,) if op.kind=='interaction' else (op.pulse.alpha,op.pulse.beta,op.pulse.delta)
        if max(abs(v) for v in values)>MAX_ANGLE: raise ValueError('Integrated angle exceeds preview limit')
    sim.initialize(from_pairs(document['initial_state_re_im'],sim.dimension))
    if not isinstance(document['description'],dict): raise ValueError('Description must be an object')
    return document,sim,circuit

def parse_json(text):
    if len(text.encode('utf-8'))>MAX_BYTES: raise ValueError('Import exceeds 1 MiB')
    def unique(items):
        result={}
        for key,value in items:
            if key in result: raise ValueError('Duplicate JSON key: '+key)
            result[key]=value
        return result
    def invalid(value): raise ValueError('Nonfinite JSON value: '+value)
    try: return json.loads(text,object_pairs_hook=unique,parse_constant=invalid)
    except (json.JSONDecodeError,RecursionError) as exc: raise ValueError('Malformed JSON document') from exc

def load(path,backend,registers):
    path=Path(path)
    if path.stat().st_size>MAX_BYTES: raise ValueError('Import exceeds 1 MiB')
    document=parse_json(path.read_text(encoding='utf-8'))
    validated,_,_=validate_document(document,backend,registers)
    # Imported descriptive metadata is untrusted; never turn it into predictions.
    validated=dict(validated); validated['description']={'demo':'imported'}
    return validated

def write_json(path,data):
    # Refuse writes into this delivery, including the immutable authority tree.
    path=Path(path).resolve()
    frozen=REPO_ROOT
    if path.is_relative_to(frozen): raise ValueError('Save outside the application folder to preserve its manifest')
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')

def sample(result,shots,seed,domain='logical'):
    shots=integer(shots,1,10000,'Shots'); seed=integer(seed,0,2**32-1,'Seed')
    if domain not in ('logical','sites'): raise ValueError('Measurement domain must be logical or sites')
    if domain=='sites' and result['backend']!='encoded': raise ValueError('Site measurement requires encoded mode')
    if domain=='logical':
        probabilities=list(result['logical_probabilities']); labels=list(result['logical_labels'])
        if result['backend']=='encoded': probabilities.append(result['complementary_weight']); labels.append('complement')
    else:
        probabilities=list(result['site_probabilities']); labels=[f'{a:02d},{b:02d}' for a in range(18) for b in range(18)]
    values=np.asarray(probabilities,dtype=float); mass=float(values.sum())
    if not np.all(np.isfinite(values)) or np.any(values<0) or abs(mass-1)>TOL:
        raise ValueError('Raw probability mass is invalid for sampling')
    counts=np.random.default_rng(seed).multinomial(shots,values/mass)
    return {'shots':shots,'seed':seed,'domain':domain,'raw_mass':mass,'sampler_divisor':mass,
            'conversion':'Only sampler probabilities are divided by raw_mass; state and displayed raw probabilities unchanged.',
            'counts':{label:int(n) for label,n in zip(labels,counts)},'kind':'simulated sampling'}

def run(document,*,end=None,inverse=False,shots=0,seed=0,domain='logical'):
    document,sim,circuit=validate_document(document)
    initial=from_pairs(document['initial_state_re_im'],sim.dimension)
    if end is not None: circuit=Circuit(circuit.operations[:integer(end,0,len(circuit.operations),'Step boundary')])
    start=perf_counter(); state=sim.apply(initial,circuit)
    if inverse: state=sim.apply(state,circuit.inverse())
    elapsed=perf_counter()-start
    decoded=sim.decode(state); logical=decoded['logical_amplitudes']
    labels=[''.join(map(str,np.unravel_index(j,(3,)*sim.registers))) for j in range(3**sim.registers)]
    reduced=[]
    for r in range(sim.registers):
        rho=sim.reduced_density(state,(r,)); eigen=np.linalg.eigvalsh(rho)
        reduced.append({'register':r,'dimension':sim.levels,'matrix_re_im':pairs(rho),'eigenvalues':eigen.tolist(),
                        'purity':float(np.trace(rho@rho).real),'entropy_bits':float(-sum(x*np.log2(x) for x in eigen if x>0))})
    result={'schema':'qk4.result/1','experiment':document,'backend':sim.mode,'registers':sim.registers,
            'executed_operations':len(circuit.operations),'inverse_replay':inverse,'seconds':elapsed,
            'state_re_im':pairs(state),'logical_amplitudes_re_im':pairs(logical),'logical_labels':labels,
            'logical_probabilities':(abs(logical)**2).tolist(),'logical_magnitudes':abs(logical).tolist(),
            'logical_phases':[None if abs(z)<=PHASE_FLOOR else float(np.angle(z)) for z in logical],
            'phase_display_floor':PHASE_FLOOR,'norm_squared':float(np.vdot(state,state).real),
            'raw_decoded_probability_mass':float(np.sum(abs(logical)**2)),
            'complementary_weight':decoded['complementary_weight'],'reduced_states':reduced,
            'cost':circuit.cost(),'actual_circuit':circuit.to_dict(),
            'source_identity':{'QK3_sha256':sha(AUTHORITY/'qk3.py'),'native_commit':'83a7c0f5e21e1314a7fcf542dafebd2556433ff7'}}
    if inverse:
        result['inverse_return_error']=float(np.max(abs(state-initial)))
        result['cost']= (circuit+circuit.inverse()).cost()
        result['actual_circuit']=(circuit+circuit.inverse()).to_dict()
    if sim.mode=='encoded':
        probabilities=abs(state.reshape(18,18))**2
        result['site_probabilities']=probabilities.ravel().tolist()
        result['site_marginals']=[probabilities.sum(axis=1).tolist(),probabilities.sum(axis=0).tolist()]
    executed=dict(document); executed['circuit']=result['actual_circuit']
    if inverse or end is not None and end<len(document['circuit']['operations']):
        executed['description']={'demo':'imported','origin_demo':document['description'].get('demo','imported')}
    result['experiment']=executed
    if shots: result['measurement']=sample(result,shots,seed,domain)
    return result

def compare(marked=(1,2),iterations=2):
    results=[]
    for method in METHODS:
        for backend in ('logical','encoded'):
            result=run(build('search',backend,marked,iterations,method))
            results.append({'method':method,'backend':backend,'marked_probability':result['logical_probabilities'][3*marked[0]+marked[1]],
                            'exact_probability':exact_iterations()[iterations]['marked_probability'],
                            'cost':result['cost'],'complementary_weight':result['complementary_weight'],
                            'norm_squared':result['norm_squared'],'seconds':result['seconds']})
    return results
