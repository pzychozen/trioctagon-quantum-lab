"""QK32 declarative catalogue. Angles are multiples of pi; target 0 is MSB.

Legacy H/CX/CZ primitives retain their documented scalar phases. Controlled
decompositions below implement the textbook controlled matrix up to ONE scalar
on the entire register, never an omitted phase on the control-one branch.
"""
from dataclasses import asdict
import copy, math
import numpy as np

CATEGORIES={
 'Single qubit':('H','X','Y','Z','Rx','Ry','Rz','U'),
 'Phase':('S','Sdg','T','Tdg','P'),
 'Controlled / exchange':('CX','CZ','Phase','SWAP','CH','CRx','CRy','CRz','CP'),
 'Three qubit':('CCX','CSWAP','CCZ'),
 'State / communication':('Measure','Reset','Send','Await','Disturb','Wait'),
 'Experimental matrix':('Custom',)}
NEW=('S','Sdg','T','Tdg','P','SWAP','CH','CRx','CRy','CRz','CP','CCX','CSWAP','CCZ','U','Reset','Custom')
ANGLE_GATES=('Rx','Ry','Rz','Phase','P','CRx','CRy','CRz','CP','U','Disturb')
UNITARY=set(sum((list(v) for v in CATEGORIES.values()),[]))-{'Measure','Reset','Send','Await','Wait','Disturb'}
EXTRA_DEFAULTS=dict(phi=0.,lam=0.,adjoint=False,matrix=[],routes={})

def gate_dict(g):
    row=asdict(g)
    for key,default in EXTRA_DEFAULTS.items():
        if row.get(key)==default:row.pop(key,None)
    return row

def arity(kind):
    if kind=='Wait':return 0
    if kind in ('CCX','CSWAP','CCZ'):return 3
    if kind in ('CX','CZ','Phase','SWAP','CH','CRx','CRy','CRz','CP','Send'):return 2
    return 1

def extended(g):return g.kind in NEW or any(getattr(g,k,v)!=v for k,v in EXTRA_DEFAULTS.items())

def custom_matrix(g):
    if len(g.targets) not in (1,2):raise ValueError('Custom matrices support one or two ordered targets only.')
    d=1<<len(g.targets)
    if not isinstance(g.matrix,list) or len(g.matrix)!=d:raise ValueError('Custom matrix dimension must be 2^targets.')
    a=np.asarray(g.matrix)
    if a.dtype.kind not in 'fiu' or a.shape!=(d,d,2) or not np.all(np.isfinite(a)):
        raise ValueError('Use finite numeric [real, imaginary] pairs, a square matrix, and no expressions.')
    u=a[:,:,0]+1j*a[:,:,1]
    if np.linalg.norm(u.conj().T@u-np.eye(d),ord=np.inf)>1e-10:raise ValueError('Custom matrix is not unitary within fixed infinity-norm tolerance 1e-10.')
    return u.conj().T if g.adjoint else u

def validate(g,n):
    count=len(g.targets) if g.kind=='Custom' else arity(g.kind)
    if len(g.targets)!=count or len(set(g.targets))!=count or any(type(q)is not int or not 0<=q<n for q in g.targets):
        raise ValueError(f'{g.kind} needs {count} distinct valid targets; control(s) first, target last.')
    if type(g.adjoint)is not bool or g.adjoint and g.kind not in UNITARY:raise ValueError('Only supported unitary gates have adjoints; measurement/reset/communication are not invertible.')
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or abs(v)>1000 for v in (g.angle,g.phi,g.lam)):
        raise ValueError('Angles must be finite numbers within ±1000 pi.')
    if not isinstance(g.duration,(int,float)) or not np.isfinite(g.duration) or not 0<g.duration<=100:raise ValueError('Primitive duration must be in (0,100].')
    if g.kind!='U' and (g.phi!=0 or g.lam!=0):raise ValueError('phi and lambda apply only to U(theta,phi,lambda).')
    if g.kind!='Custom' and g.matrix:raise ValueError('Matrix data applies only to Custom.')
    if not isinstance(g.routes,dict):raise ValueError('Composite routes must be a pair-to-connection object.')
    legal={f'{i}-{j}' for i in range(count) for j in range(i+1,count)}
    if set(g.routes)-legal or any(not isinstance(v,str) or not v or len(v)>80 for v in g.routes.values()):raise ValueError('Route keys are ordered local target-slot pairs, e.g. 0-2; values are connection IDs.')
    if count<2 and (g.routes or getattr(g,'route','')):raise ValueError('Single-module gates do not accept routes.')
    if count==3 and getattr(g,'route',''):raise ValueError('Three-qubit gates use a routes map or Auto for each interaction, not a single route.')
    if g.kind=='Custom':custom_matrix(g)

def decomposition(g,n):
    """Flat accepted Gate objects in chronological application order."""
    from .engine import Gate
    validate(g,n);q=g.targets;a=g.angle
    def one(k,*t,angle=.5):return Gate(k,tuple(t),angle,g.duration)
    def expand(k,t,angle=.5):
        v=Gate(k,tuple(t),angle,g.duration)
        return decomposition(v,n) if k in NEW else [v]
    if g.kind in ('Reset','Custom'):return []
    if g.kind in ('S','Sdg','T','Tdg','P'):
        angle={'S':.5,'Sdg':-.5,'T':.25,'Tdg':-.25}.get(g.kind,a);out=[one('Rz',q[0],angle=angle)]
    elif g.kind=='U':out=[one('Rz',q[0],angle=g.lam),one('Ry',q[0],angle=a),one('Rz',q[0],angle=g.phi)]
    elif g.kind=='SWAP':out=[one('CX',q[0],q[1]),one('CX',q[1],q[0]),one('CX',q[0],q[1])]
    elif g.kind=='CP':out=[one('Phase',*q,angle=a/2),one('Rz',q[0],angle=a/2),one('Rz',q[1],angle=a/2)]
    elif g.kind in ('CRy','CRz'):
        axis='Ry' if g.kind=='CRy' else 'Rz';out=[one(axis,q[1],angle=a/2),one('CX',*q),one(axis,q[1],angle=-a/2),one('CX',*q)]
    elif g.kind=='CRx':out=[one('H',q[1])]+expand('CRz',q,a)+[one('H',q[1])]
    elif g.kind=='CH':out=[one('Ry',q[1],angle=-.25),one('CZ',*q),one('Ry',q[1],angle=.25)]
    elif g.kind=='CCX':
        c,b,t=q
        seq=[('H',(t,)),('CX',(b,t)),('Tdg',(t,)),('CX',(c,t)),('T',(t,)),('CX',(b,t)),('Tdg',(t,)),('CX',(c,t)),('T',(b,)),('T',(t,)),('H',(t,)),('CX',(c,b)),('T',(c,)),('Tdg',(b,)),('CX',(c,b))]
        out=[v for k,tg in seq for v in expand(k,tg)]
    elif g.kind=='CCZ':out=[one('H',q[2])]+expand('CCX',q)+[one('H',q[2])]
    elif g.kind=='CSWAP':out=[one('CX',q[2],q[1])]+expand('CCX',(q[0],q[1],q[2]))+[one('CX',q[2],q[1])]
    else:out=[one(g.kind,*q,angle=a)]
    return out

def compile_gate(g,n):
    out=[o for stage in decomposition(g,n) for o in stage.compile(n)]
    if len(out)>256:raise ValueError('Composite gate exceeds 256 primitive budget.')
    if g.adjoint:
        from .engine import rt
        out=[rt.Operation(o.kind,o.targets,-o.angle,o.duration) for o in reversed(out)]
    return out

def adjoint(g):
    if g.kind not in UNITARY:raise ValueError('Cannot reverse nonunitary operations or communication.')
    result=copy.deepcopy(g);result.adjoint=not g.adjoint
    if hasattr(result,'operation_id'):result.operation_id=''
    return result

def describe(g,n):
    ops=g.compile(n)
    return dict(name=g.label(),targets=list(g.targets),ordered_targets='controls first; Q0 most significant',angle_unit='pi',
                primitives=[asdict(o) for o in ops],primitive_count=len(ops),interactions=sum(o.kind=='entangle' for o in ops),
                model_duration=sum(o.duration for o in ops) if g.kind not in ('Reset','Custom') else g.duration,
                model_duration_upper_bound=2*g.duration if g.kind=='Reset' else sum(o.duration for o in ops) if g.kind!='Custom' else g.duration,
                control_action=None if g.kind=='Custom' else sum(abs(o.angle)/(1 if o.kind=='entangle' else 2) for o in ops),
                conditional_correction='X if outcome 1; no correction for 0 or erasure' if g.kind=='Reset' else None,
                required_pairs=sorted({tuple(sorted(o.targets)) for o in ops if o.kind=='entangle'}) if g.kind!='Custom' else [list(g.targets)] if len(g.targets)==2 else [],
                scope='Custom: ideal CPU only, no geometric implementation' if g.kind=='Custom' else 'Reset: recorded measurement and conditional X; not unitary' if g.kind=='Reset' else 'Compiled hypothetical protected controls; standalone scalar phase may differ from textbook matrix')
