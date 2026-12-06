"""Route-checked execution of expanded gates; original kernels stay untouched."""
from dataclasses import asdict
import copy,math
import numpy as np
from .gate_catalog import custom_matrix,validate
from .engine import rt,Gate

def preflight(doc,g,routing,number,start):
    """Resolve EVERY primitive interaction on a disposable policy state first.

    Failure leaves quantum state and live routing policy unchanged. Cyclic gap
    policies advance once per entangling primitive, exactly as declared gates do.
    """
    from .network import NetworkGate
    from .connections import RoutingState,RouteError
    validate(g,doc.qubits);ops=g.compile(doc.qubits)
    if g.kind=='Custom' and len(g.targets)==2:checks=[(0,rt.Operation('entangle',tuple(g.targets),0,g.duration))]
    else:checks=list(enumerate(ops))
    trial=RoutingState(doc) if routing is not None else None
    if trial:
        trial.active=copy.deepcopy(routing.active)
        trial.decisions=copy.deepcopy(routing.decisions)
        trial.transitions=copy.deepcopy(routing.transitions)
        trial.last=copy.deepcopy(routing.last)
    records=[];when=start
    for index,op in checks:
        if op.kind=='entangle':
            slots=sorted(g.targets.index(q) for q in op.targets);key=f'{slots[0]}-{slots[1]}'
            requested=g.routes.get(key,getattr(g,'route',''))
            if trial:
                probe=NetworkGate('Phase',tuple(op.targets),op.angle/np.pi,op.duration,route=requested)
                try:chosen=trial.resolve(probe,number,when)
                except RouteError as exc:
                    # Retain the rejected attempt but never advance the live policy.
                    decision=copy.deepcopy(exc.decision);decision['composite_primitive']=index
                    routing.last=decision;routing.decisions.append(decision)
                    raise
                trial.completed(chosen,number,when+op.duration)
                records.append(dict(primitive=index,**copy.deepcopy(trial.last)))
            elif tuple(sorted(op.targets)) not in {tuple(sorted(edge)) for edge in doc.quantum_links}:
                raise ValueError('Missing quantum link for composite primitive '+str(op.targets))
        when+=op.duration
    return ops,trial,records

def logical_matrix_apply(a,u,targets,n):return rt.apply(a,u,tuple(targets),n,2)

def apply_network(s,ops):
    n=s.doc.qubits
    for index,op in enumerate(ops):
        if s.psi is not None:s.psi=rt.ideal_step(s.psi[:,None],op,n,logical=True)[:,0]
        elif s.state is None:
            left=rt.ideal_step(s.rho,op,n,logical=True);s.rho=rt.ideal_step(left.conj().T,op,n,logical=True).conj().T
        else:s.state,_=rt.execute(s.state,rt.Circuit(n,[op]))
        s._advance(s.model_time+op.duration)
        s._event('primitive',primitive_index=index,control=asdict(op))

def execute_network(s,g):
    if g.kind=='Custom' and s.state is not None:raise ValueError('Custom matrices have no verified encoded geometric implementation.')
    ops,trial,routes=preflight(s.doc,g,s.routing,s.index+1,s.model_time)
    if g.kind=='Reset':
        from .instruments import measure_logical,measure_physical
        q=g.targets[0];forced=s.doc.forced_outcomes.get(g.key)
        if s.psi is not None:
            from .scalable import measure
            s.psi,outcome,weights=measure(s.psi,q,s.doc.qubits,s.rng,forced)
        elif s.state is None:s.rho,outcome,weights=measure_logical(s.rho,q,s.doc.qubits,s.rng,forced)
        else:s.state,outcome,weights=measure_physical(s.state,q,s.rng,forced);s.rho=rt.decode(s.state)['logical']
        s.classical.record(g.key,outcome,weights,s.index+1,s.model_time,forced is not None);s.available[(q,g.key)]=outcome
        s._event('reset_measurement',module=q,key=g.key,outcome=outcome,probabilities=weights,erasure_recovered=False)
        s._advance(s.model_time+g.duration)
        if outcome=='1':apply_network(s,Gate('X',(q,),duration=g.duration).compile(s.doc.qubits))
        s._event('reset',module=q,corrected=outcome=='1',erasure_preserved=outcome=='E')
    elif g.kind=='Custom':
        u=custom_matrix(g)
        if s.psi is not None:s.psi=logical_matrix_apply(s.psi[:,None],u,g.targets,s.doc.qubits)[:,0]
        else:
            left=logical_matrix_apply(s.rho,u,g.targets,s.doc.qubits);s.rho=logical_matrix_apply(left.conj().T,u,g.targets,s.doc.qubits).conj().T
        s._advance(s.model_time+g.duration);s._event('custom_unitary',targets=list(g.targets),matrix_pairs=g.matrix,adjoint=g.adjoint,scope='ideal logical CPU only')
    else:apply_network(s,ops)
    if trial:
        s.routing=trial;s.route_decision=dict(status='executed',composite=True,primitive_routes=routes,policy_after=trial.snapshot())
    for route in routes:s._event('primitive_route',**{k:v for k,v in route.items() if k not in ('operation','model_time')})

def execute_scalable(s,g):
    if g.kind=='Custom' and s.state.device!='CPU':raise ValueError('Custom matrices are verified on ideal CPU only; GPU, Disk and MPS reject explicitly.')
    if g.kind=='Custom' and s.doc.qubits>20:raise ValueError('Custom CPU matrix application is bounded to 20 qubits.')
    ops,trial,routes=preflight(s.doc,g,s.routing,s.index+1,s.model_time)
    if g.kind=='Reset':
        outcome,weights=s.state.measure(g.targets[0],s.rng,s.current['forced'].get(g.key))
        s.available[(g.targets[0],g.key)]=outcome;s.branch_probability*=weights[outcome];s.branch_log_probability+=math.log(weights[outcome])
        s._event('reset_measurement',module=g.targets[0],key=g.key,outcome=outcome,probabilities=weights,conditional_probability=weights[outcome],branch_probability=s.branch_probability)
        s.advance(s.model_time+g.duration)
        if outcome=='1':ops=Gate('X',g.targets,duration=g.duration).compile(s.doc.qubits)
    elif g.kind=='Custom':
        s.state.a=logical_matrix_apply(s.state.a[:,None],custom_matrix(g),g.targets,s.doc.qubits)[:,0]
        s.advance(s.model_time+g.duration);s._event('custom_unitary',targets=list(g.targets),matrix_pairs=g.matrix,adjoint=g.adjoint,scope='ideal logical CPU only')
    for index,op in enumerate(ops):
        s.state.primitive(op);s.advance(s.model_time+op.duration);s._event('primitive',primitive_index=index,control=asdict(op))
    s.routing=trial
    for route in routes:s._event('primitive_route',**{k:v for k,v in route.items() if k not in ('operation','model_time')})
