"""Versioned JSON persistence, exact trajectory replay and compact CSV views."""
import copy,csv,json,math
from pathlib import Path
from .network import NativeNetwork,validate,canonical,SCHEMA

def read(path):
    p=Path(path)
    if p.stat().st_size>128*1024**2:raise ValueError('Interactive file limit is 128 MiB')
    def reject(x):raise ValueError('Nonfinite JSON constant: '+x)
    return json.loads(p.read_text(encoding='utf-8-sig'),parse_constant=reject)

def load(path):
    value=read(path);schema=value.get('schema')
    if schema==SCHEMA:return NativeNetwork(value)
    if schema=='trioctagon-native-checkpoint':return NativeNetwork.restore(value)
    if schema=='trioctagon-native-experiment' and value.get('version')==1:return NativeNetwork.restore(value['checkpoint'])
    raise ValueError('Unsupported document; quantum states are not converted')

def save_network(net,path):Path(path).write_text(json.dumps(validate(net.doc),indent=2,allow_nan=False)+'\n',encoding='utf-8')

def csv_export(net,path):
    fields=['tick','node','native_time','native_step','clock','cycle','identity','z','coherence','norm','C_x','C_y','C_z','Z_x','Z_y','Z_z','A_re','A_im','B_re','B_im','C_re','C_im','messages','wire_bits','execution_seconds','observation_seconds']
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in net.records:
            for n,s in r['states'].items():
                d=r['diagnostics'][n];row=dict(tick=r['tick'],node=n,native_time=s['t'],native_step=s['step'],clock=s['phi_index'],cycle=s['cycle_stage'],identity=s['identity_state'],z=s['z'],coherence=d['triad_coherence'],norm=math.sqrt(sum(x*x+y*y for x,y in s['Omega'])),messages=len(r['messages']),wire_bits=r['cumulative_wire_bits'],execution_seconds=r['execution_seconds'],observation_seconds=r['observation_seconds'])
                for label,v in zip(('A','B','C'),s['Omega']):row[label+'_re'],row[label+'_im']=v
                for prefix,key in [('C','Z_chiral'),('Z','Z_vec')]:
                    for axis,v in zip('xyz',s[key]):row[prefix+'_'+axis]=v
                writer.writerow(row)

def replay(path):
    value=read(path)
    if value.get('schema')!='trioctagon-native-experiment' or value.get('version')!=1:raise ValueError('Expected full Native Lab experiment')
    initial=copy.deepcopy(value['segment_initial_checkpoint']);initial['architecture']=value['architecture'];net=NativeNetwork.restore(initial)
    keys=('tick','states','diagnostics','messages','routing_decisions','inputs','routing','cumulative_wire_bits')
    comparisons=0
    for i,record in enumerate(value['records']):
        got=net.records[-1] if i==0 else net.step()
        for k in keys:
            if canonical(got[k])!=canonical(record[k]):raise AssertionError(f'Replay differs at record {i}, field {k}')
            comparisons+=1
    if canonical(net.checkpoint()['nodes'])!=canonical(value['checkpoint']['nodes']):raise AssertionError('Final continuation differs')
    return dict(passed=True,records=len(net.records),exact_field_comparisons=comparisons,final_tick=net.tick,timing_replayed=False)
