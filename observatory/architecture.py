"""Versioned extensions around unchanged QK29 geometry and native parameters."""
import copy,json,hashlib,math
import numpy as np
from native_lab.network import validate as validate29,ENDPOINTS,TARGETS,canonical
from native_lab.core import NativeKernel,from_pairs,complex_pairs
from native_lab.geometry import VERTICES,CENTRE,PORTS,PORT_GEOMETRY,pose,FRAMES
from native_lab.authority import face_state
SCHEMA='trioctagon-observatory';VERSION=1
OUTPUTS=ENDPOINTS+tuple(f'{p}.{a}' for p in ('macro','orientation') for a in 'xyz')+('coherence','clock','cycle','identity')
PORT_NAMES=tuple(PORTS);SNAP_PRESETS=(10,30,60,90,100)
# Circumscribed-shell diameter: two balls just touch at 100%, any orientation.
REFERENCE_SPACING=float(2*np.max(np.linalg.norm(VERTICES-CENTRE,axis=1)))

def wrap(native,name=None):return dict(schema=SCHEMA,version=VERSION,name=name or native.get('name','Native architecture'),native=copy.deepcopy(native),groups=[],exclusive_ports=False,recording=dict(mode='summary',stride=8,chunk_records=32),hybrid=None)
def fingerprint(doc):return hashlib.sha256(canonical(doc).encode()).hexdigest()
def validate(doc):
    d=copy.deepcopy(doc)
    if d.get('schema')=='trioctagon-native-network':d=wrap(d)
    if d.get('schema')!=SCHEMA or d.get('version')!=1:raise ValueError('Not a QK30/QK29 architecture; no quantum-state conversion')
    if set(d)-{'schema','version','name','native','groups','exclusive_ports','recording','hybrid','notes'}:raise ValueError('Unknown QK30 architecture field')
    n=d['native'];nodes=n['nodes'];links=n['links'];ids=[x['id'] for x in nodes]
    if not nodes or len(set(ids))!=len(ids):raise ValueError('Native nodes require unique stable identities')
    if any(x.get('node') not in ids for x in n.get('inputs',[])):raise ValueError('Input refers to a missing native node')
    if len(set(x['id'] for x in links))!=len(links):raise ValueError('Connections require unique stable identities')
    settings=copy.deepcopy(n['settings']);settings.update(max_records=2,record_budget_bytes=64*1024**2,allow_large_recording=False)
    # Reuse every legacy structural/native-parameter rule without its prototype size cap.
    for node in nodes:
        one={**n,'nodes':[node],'links':[],'inputs':[x for x in n.get('inputs',[]) if x['node']==node['id']],'settings':settings};validate29(one);NativeKernel(from_pairs(node['omega']),node.get('parameters'),node.get('dt'))
    occupied={};lookup={x['id']:x for x in nodes}
    for e in links:
        if e['source'] not in lookup or e['target'] not in lookup:raise ValueError('Missing connection endpoint')
        clean={k:v for k,v in e.items() if k not in ('attenuation','transport','schedule')}
        if clean.get('source_endpoint','Omega') not in OUTPUTS:raise ValueError('Unknown numerical output')
        if clean.get('source_endpoint') not in ENDPOINTS:clean['source_endpoint']='z'
        validate29({**n,'nodes':[lookup[e['source']],lookup[e['target']]],'links':[clean],'inputs':[],'settings':settings})
        if e.get('transport','canonical') not in ('canonical','matched_face'):raise ValueError('No derived arbitrary spatial phase/coupling law')
        if e.get('transport')=='matched_face' and (e.get('source_endpoint') not in ('A','B','C') or e.get('target_endpoint') not in ('A','B','C')):raise ValueError('Matched face transport needs explicitly labelled scalar coordinates')
        policy=e.get('attenuation',{});mode=policy.get('mode','constant');effect=policy.get('effect','weights')
        if mode not in ('constant','distance','table') or effect not in ('weights','strength'):raise ValueError('Unknown explicit distance policy')
        if set(policy)-{'mode','effect','value','scale','power','points'}:raise ValueError('Unknown attenuation field')
        if mode=='constant' and not 0<=float(policy.get('value',1))<=1:raise ValueError('Attenuation must be bounded in [0,1]')
        if mode=='distance' and (not 0<float(policy.get('scale',1))<1e6 or not 0<float(policy.get('power',1))<=8):raise ValueError('Invalid distance attenuation')
        if mode=='table':
            a=np.asarray(policy['points'],float)
            if a.ndim!=2 or a.shape[1]!=2 or len(a)<2 or not np.all(np.isfinite(a)) or np.any(np.diff(a[:,0])<=0) or np.any(a[:,0]<0) or np.any((a[:,1]<0)|(a[:,1]>1)):raise ValueError('Use increasing nonnegative distances and bounded table values')
        schedule=e.get('schedule',{});
        if set(schedule)-{'start','stop','period','on'} or any(type(v)is not int or v<0 for v in schedule.values()):raise ValueError('Invalid activation schedule')
        if schedule.get('period',1)<1 or not 0<=schedule.get('on',schedule.get('period',1))<=schedule.get('period',1):raise ValueError('Invalid schedule duty cycle')
        if e['kind']=='Gap':
            # Reverse directed traffic on the same physical pair is one occupancy.
            pair=tuple(sorted(((e['source'],e['source_port']),(e['target'],e['target_port']))))
            for endpoint in pair:occupied.setdefault(endpoint,set()).add(pair)
    if d.get('exclusive_ports') and any(len(v)>1 for v in occupied.values()):raise ValueError('Exclusive port occupancy would be violated')
    groupids={g['id'] for g in d.get('groups',[])}
    if len(groupids)!=len(d.get('groups',[])):raise ValueError('Duplicate group ID')
    for g in d.get('groups',[]):
        if set(g.get('nodes',[]))-set(ids) or g.get('parent') not in groupids|{None}:raise ValueError('Invalid group membership/parent')
        seen={g['id']};parent=g.get('parent')
        while parent is not None:
            if parent in seen:raise ValueError('Group parent cycle')
            seen.add(parent);parent=next(x for x in d['groups'] if x['id']==parent).get('parent')
    rec=d.get('recording',{});
    if rec.get('mode','summary') not in ('architecture','checkpoint','summary','selected','full') or type(rec.get('stride',8))is not int or rec.get('stride',8)<1 or not 1<=rec.get('chunk_records',32)<=256:raise ValueError('Invalid compact recording settings')
    return d

def attenuation(e,nodes):
    p=e.get('attenuation',{});distance=float(np.linalg.norm(np.array(nodes[e['source']]['position'])-nodes[e['target']]['position']));mode=p.get('mode','constant')
    if mode=='constant':a=float(p.get('value',1))
    elif mode=='distance':a=1/(1+(distance/p.get('scale',1))**p.get('power',1))
    else:points=np.asarray(p['points']);a=float(np.interp(distance,points[:,0],points[:,1]))
    return a,p.get('effect','weights'),distance

def align_vectors(a,b):
    a=np.asarray(a,float);a/=np.linalg.norm(a);b=np.asarray(b,float);b/=np.linalg.norm(b);v=np.cross(a,b);c=float(a@b)
    if c>1-1e-12:return np.eye(3)
    if c<-1+1e-12:
        axis=np.cross(a,[1,0,0] if abs(a[0])<.8 else [0,1,0]);axis/=np.linalg.norm(axis);return 2*np.outer(axis,axis)-np.eye(3)
    skew=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]);return np.eye(3)+skew+skew@skew/(1+c)
def euler(r):
    b=np.arcsin(np.clip(-r[2,0],-1,1))
    if abs(np.cos(b))>1e-10:a=np.arctan2(r[2,1],r[2,2]);c=np.arctan2(r[1,0],r[0,0])
    else:a=0.;c=np.arctan2(-r[0,1],r[1,1])
    return np.degrees([a,b,c]).tolist()
def next_id(existing,prefix):
    i=0
    while f'{prefix}{i}' in existing:i+=1
    return f'{prefix}{i}'
def grow(doc,source,port,percent=100,target_port=None,align=True,reciprocal=True):
    d=copy.deepcopy(doc);native=d['native'];old=next(n for n in native['nodes'] if n['id']==source);target_port=target_port or (('bottom' if port.startswith('top') else 'top')+port[port.index('.'):])
    if port not in PORTS or target_port not in PORTS or not 0<float(percent)<=10000:raise ValueError('Invalid snap percentage or inherited port')
    n=copy.deepcopy(old);n['id']=next_id({x['id'] for x in native['nodes']},'K');direction=pose(old.get('rotation',[0,0,0]))@PORT_GEOMETRY['anchors'][port];direction/=np.linalg.norm(direction)
    n['position']=(np.array(old['position'])+direction*REFERENCE_SPACING*percent/100).tolist()
    if align:n['rotation']=euler(align_vectors(PORT_GEOMETRY['anchors'][target_port].copy(),-direction))
    n['policies']={};native['nodes'].append(n)
    for a,b,pa,pb in [(source,n['id'],port,target_port)]+([(n['id'],source,target_port,port)] if reciprocal else []):
        native['links'].append(dict(id=next_id({x['id'] for x in native['links']},'L'),source=a,target=b,kind='Gap',source_endpoint='Omega',target_endpoint='Omega',source_port=pa,target_port=pb,codec='continuous',weight=1.,enabled=True))
    return validate(d),n['id']
def duplicate_group(doc,selected,offset=(2,0,0)):
    d=copy.deepcopy(doc);native=d['native'];mapping={};new=[]
    for n in native['nodes']:
        if n['id'] in selected:
            item=copy.deepcopy(n);item['id']=next_id({x['id'] for x in native['nodes']+new},'K');mapping[n['id']]=item['id'];item['position']=(np.array(n['position'])+offset).tolist();new.append(item)
    native['nodes']+=new
    for e in list(native['links']):
        if e['source'] in mapping and e['target'] in mapping:
            x=copy.deepcopy(e);x.update(id=next_id({q['id'] for q in native['links']},'L'),source=mapping[e['source']],target=mapping[e['target']]);native['links'].append(x)
    d['groups'].append(dict(id=next_id({g['id'] for g in d['groups']},'group'),name='Duplicated group',nodes=list(mapping.values()),parent=None));return validate(d),mapping
def overlap_warnings(doc):
    nodes=doc['native']['nodes'];out=[]
    for i,n in enumerate(nodes):
        for m in nodes[i+1:]:
            distance=float(np.linalg.norm(np.array(n['position'])-m['position']))
            if distance<REFERENCE_SPACING-1e-10:out.append(dict(nodes=[n['id'],m['id']],distance=distance,scope='Circumscribed balls overlap; this is a conservative warning, not a proven mesh intersection'))
    return out
def verify_matched_face(value,source,target,source_rotation=(0,0,0),target_rotation=(0,0,0)):
    # Exact source T_ij transported through two explicitly declared rigid frames.
    vector=float(complex(value).real)*FRAMES.tangents[source]+float(complex(value).imag)*FRAMES.ez
    rs=pose(source_rotation);rt=pose(target_rotation);world=rs@vector;received=rt@face_state.transport(target,source)@rs.T@world;local=rt.T@received
    recovered=complex(local@FRAMES.tangents[target],local@FRAMES.ez)
    return recovered
