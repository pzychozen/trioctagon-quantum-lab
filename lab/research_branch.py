"""Alternative futures reconstructed from verified preparation and whole prefix."""
import copy
from dataclasses import asdict
import numpy as np
from .program import number
from .research_sequences import identity
from .replay import read_record,verify_record,reconstruct,record_session,compare,deterministic

def apply_changes(s,boundary,changes):
    if not isinstance(changes,list) or not 1<=len(changes)<=32:raise ValueError('Branch requires 1–32 explicit future edits.')
    gates=copy.deepcopy(s.doc.gates);calls=copy.deepcopy(s.invocations);edits=[]
    for change in changes:
        kind=change.get('kind')
        if kind in ('input','parameter'):
            if set(change)!={'kind','call','name','value'}:raise ValueError('Binding edit needs kind/call/name/value.')
            call=next((x for x in calls if x['id']==change['call']),None)
            table=s.architecture.inputs if kind=='input' else s.architecture.parameters_bindings;name=change['name'];value=number(change['value'])
            if call is None or name not in table:raise ValueError('Unknown branch call/binding.')
            spec=table[name]
            if not spec['min']<=value<=spec['max'] or any(t['kind']!='angle' for t in spec['targets']):raise ValueError('Only future angle bindings within declared bounds can branch; preparation is frozen.')
            ids={f"{call['id']}/{t['operation']}" for t in spec['targets']};indices=[i for i,g in enumerate(gates) if g.operation_id in ids]
            if not indices or any(i<boundary for i in indices):raise ValueError('Binding edit touches completed prefix or absent component operation.')
            for i in indices:old=gates[i].angle;gates[i].angle=value;edits.append(dict(operation=i+1,field='angle',before=old,after=value))
            call['inputs' if kind=='input' else 'parameters'][name]=value
        elif kind=='operation':
            if set(change)!={'kind','operation','fields'} or type(change['operation'])is not int:raise ValueError('Operation edit needs a 1-based operation number and fields.')
            i=change['operation']-1;fields=change['fields']
            if not boundary<=i<len(gates) or not isinstance(fields,dict) or not fields or set(fields)-{'angle','duration','route','kind'}:raise ValueError('Only unexecuted angle/duration/route or rotation-axis edits are supported.')
            if 'kind' in fields and (gates[i].kind not in ('Rx','Ry','Rz') or fields['kind'] not in ('Rx','Ry','Rz')):raise ValueError('Gate-kind edits are restricted to established single-qubit rotation axes.')
            if 'angle' in fields and gates[i].kind not in ('Rx','Ry','Rz','Phase','Disturb'):raise ValueError('This fixed-action operation has no adjustable angle.')
            for key,value in fields.items():
                if key in ('angle','duration'):value=number(value)
                old=getattr(gates[i],key);setattr(gates[i],key,value);edits.append(dict(operation=i+1,field=key,before=old,after=value))
        else:raise ValueError('Unsupported branch edit; live topology, preparations and historical edits are not allowed.')
    candidate=copy.deepcopy(s.doc);candidate.gates=gates;candidate.validate();s.engine.doc=candidate;s.invocations=calls
    return edits
def make_branch(parent,boundary,changes,through=None,cancel=None,progress=None):
    data=read_record(parent);verify_record(data);parent_id=identity(data)
    if type(boundary)is not int or not 0<=boundary<=data['current']['completed_operations']:raise ValueError('Branch boundary must be an existing completed operation (zero is initialization).')
    s=reconstruct(data,boundary,finish_events=False);edits=apply_changes(s,boundary,changes);target=len(s.doc.gates) if through is None else through
    if type(target)is not int or not boundary<=target<=len(s.doc.gates):raise ValueError('Branch end must stay within the bounded existing future plan.')
    error=None;cancelled=False
    while s.index<target:
        if cancel and cancel.is_set():cancelled=True;break
        try:s.step()
        except ValueError as exc:error=str(exc);break
        if progress:progress(dict(kind='branch',completed=s.index,total=target,outputs=s.read()['outputs']))
    child=record_session(s);divergence=None;comparisons=[]
    for old,new in zip(data['current']['snapshots'],child['current']['snapshots']):
        same=True
        try:
            for field in ('logical','modules','pairs','classical','messages','gap_policy_state'):compare(old[field],new[field],field)
        except ValueError:same=False
        if not same and divergence is None:divergence=new['index']
        comparisons.append(dict(operation=new['index'],same_state_and_causal_observations=same,parent_model_time=old['model_time'],branch_model_time=new['model_time'],parent_modules=old['modules'],branch_modules=new['modules']))
    assert all(r['same_state_and_causal_observations'] for r in comparisons if r['operation']<=boundary)
    return dict(schema='trioctagon-research-branch',version=1,parent_sha256=parent_id,parent=data,boundary=boundary,changes=copy.deepcopy(changes),effective_edits=edits,
        requested_through=target,completed_through=s.index,status='rejected' if error else 'cancelled' if cancelled else 'completed',error=error,child=child,first_divergence=divergence,comparison=comparisons,
        semantics='The child is verified with this branch envelope, not as an unmodified program export. No local-density reconstruction, historical overwrite or live topology edit.')
def verify_branch(source):
    b=read_record(source)
    if b.get('schema')!='trioctagon-research-branch' or b.get('version')!=1 or identity(b['parent'])!=b['parent_sha256']:raise ValueError('Branch parent identity mismatch.')
    if b.get('status') not in ('completed','cancelled','rejected') or any(type(b.get(k))is not int for k in ('boundary','requested_through','completed_through')):raise ValueError('Invalid branch status/boundaries.')
    if not 0<=b['boundary']<=b['completed_through']<=b['requested_through']<=len(b['child']['execution_scene']['schedule']):raise ValueError('Inconsistent branch execution bounds.')
    if b['status']=='completed' and b['completed_through']!=b['requested_through']:raise ValueError('Completed branch has unexecuted requested operations.')
    # Replay exactly the executed boundary. A rejected attempt must be repeated.
    target=b['completed_through']+1 if b['status']=='rejected' else b['completed_through']
    actual=make_branch(b['parent'],b['boundary'],b['changes'],through=target)
    if b['status']=='rejected' and actual['status']!='rejected':raise ValueError('Recorded branch rejection did not recur.')
    for field in ('effective_edits','child','first_divergence','comparison','error'):
        a=actual[field];old=b[field]
        if field=='child':
            for key in ('current','execution_scene','network','initial_inputs','initial_parameters','control_events','invocations','routing_attempts','policy_transitions','execution_diagnostics','rng_state','named_outputs'):compare(deterministic(old[key]),deterministic(a[key]),'branch/'+key)
        else:compare(deterministic(old),deterministic(a),'branch/'+field)
    return dict(passed=True,boundary=b['boundary'],completed_operations=b['completed_through'],first_divergence=b['first_divergence'])
