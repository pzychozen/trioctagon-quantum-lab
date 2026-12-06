"""Bounded numerical sequences over the accepted joint-state executor."""
from pathlib import Path
import copy,csv,hashlib,json,time,math
from dataclasses import asdict
from quantum_network import Architecture
from .program import ProgramDocument,number
from .network import PURE
from .replay import record_session
from .research_quantization import prepare,grid,validate as validate_quantization

MAX_ROWS=256;MAX_SEQUENCES=32;MAX_OPERATIONS=4096
def identity(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def dataset(rows,name='dataset',mapping=None):
    if not isinstance(rows,list) or not 1<=len(rows)<=MAX_ROWS:raise ValueError('Dataset requires 1–256 rows.')
    clean=[];seen=set();previous=None
    for row in rows:
        if set(row)-{'sequence','inputs','targets','score'}:raise ValueError('Unknown dataset row field.')
        sid=row.get('sequence','stream')
        if not isinstance(sid,str) or not 1<=len(sid)<=80:raise ValueError('Sequence ID must be a nonempty bounded string.')
        if sid!=previous:
            if sid in seen:raise ValueError('Sequence IDs must occupy contiguous blocks; reappearing IDs are ambiguous.')
            seen.add(sid);previous=sid
        if len(seen)>MAX_SEQUENCES:raise ValueError('At most 32 independent sequences.')
        ins=row['inputs'];targets=row.get('targets',{})
        if not isinstance(ins,dict) or not isinstance(targets,dict) or len(ins)>32 or len(targets)>4:raise ValueError('Bounded named input and target dictionaries required.')
        if any(not isinstance(k,str) or not k.isidentifier() or len(k)>64 for k in [*ins,*targets]):raise ValueError('Input/target names must be identifiers.')
        score=row.get('score',True)
        if type(score)is not bool:raise ValueError('score must be boolean.')
        clean.append(dict(sequence=sid,inputs={k:number(v) for k,v in ins.items()},targets={k:number(v) for k,v in targets.items()},score=score))
    if any(set(r['inputs'])!=set(clean[0]['inputs']) or set(r['targets'])!=set(clean[0]['targets']) for r in clean):raise ValueError('Input and target names must be consistent across rows.')
    return dict(schema='trioctagon-sequence-data',version=1,name=name,rows=clean,mapping=mapping or {},sha256=identity(clean))
def import_csv(path,input_columns,target_columns=None,sequence_column=None,boundary_every=None,name=None,score_column=None):
    path=Path(path)
    if path.stat().st_size>2_000_000:raise ValueError('CSV exceeds 2 MB.')
    target_columns=target_columns or {}
    if not isinstance(input_columns,dict) or not input_columns:raise ValueError('Map architecture input names to CSV column names.')
    if set(input_columns.values())&set(target_columns.values()):raise ValueError('Target columns cannot also be input columns.')
    if sequence_column and boundary_every:raise ValueError('Choose explicit sequence column OR fixed boundary length.')
    if boundary_every is not None and (type(boundary_every)is not int or not 1<=boundary_every<=256):raise ValueError('Boundary length must be 1–256.')
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);columns=reader.fieldnames
        if not columns or len(columns)!=len(set(columns)):raise ValueError('CSV needs unique column headers.')
        required=set(input_columns.values())|set(target_columns.values())|({sequence_column} if sequence_column else set())|({score_column} if score_column else set())
        if required-set(columns):raise ValueError('Missing mapped CSV columns: '+str(required-set(columns)))
        rows=[]
        for i,row in enumerate(reader):
            if i>=MAX_ROWS:raise ValueError('CSV exceeds 256 rows; no partial import.')
            if None in row or any(v is None for v in row.values()):raise ValueError('Malformed CSV row.')
            try:
                score=True
                if score_column:
                    if row[score_column].lower() not in ('0','1','false','true'):raise ValueError('score must be 0/1/false/true.')
                    score=row[score_column].lower() in ('1','true')
                rows.append(dict(sequence=row[sequence_column] if sequence_column else f'seq-{i//boundary_every}' if boundary_every else 'stream',inputs={k:float(row[c]) for k,c in input_columns.items()},targets={k:float(row[c]) for k,c in target_columns.items()},score=score))
            except (ValueError,TypeError) as exc:raise ValueError(f'Invalid numerical CSV row {i+2}.') from exc
    return dataset(rows,name or path.stem,dict(input_columns=input_columns,target_columns=target_columns,sequence_column=sequence_column,boundary_every=boundary_every,score_column=score_column))
def check_data(data):
    if data.get('schema')!='trioctagon-sequence-data' or data.get('version')!=1:raise ValueError('Unsupported sequence dataset.')
    d=dataset(data['rows'],data.get('name','dataset'),data.get('mapping'))
    if data.get('sha256')!=d['sha256']:raise ValueError('Dataset content checksum mismatch.')
    return d
def run_sequences(document,data,config=None,cancel=None,progress=None):
    start=time.perf_counter();d=ProgramDocument.from_network(document);data=check_data(data);config=copy.deepcopy(config or {})
    if set(config)-{'mode','repetitions','parameters','quantization','features','backend','max_total_operations'}:raise ValueError('Unknown sequence configuration.')
    mode=config.get('mode','Persistent');repeat=config.get('repetitions',1);features=config.get('features',list(d.outputs));backend=config.get('backend',d.execution_backend)
    if mode not in ('Persistent','Fresh') or type(repeat)is not int or not 1<=repeat<=8:raise ValueError('Choose Fresh/Persistent and 1–8 interactions per input.')
    if not isinstance(features,list) or not 1<=len(features)<=16 or len(set(features))!=len(features) or set(features)-set(d.outputs):raise ValueError('Select 1–16 distinct named output features.')
    if d.qubits>6 or (backend=='TriOctagon geometric' and d.qubits>2):raise ValueError('Research collection is bounded to six logical modules / two geometric shells; Program retains its larger limits.')
    limit=config.get('max_total_operations',MAX_OPERATIONS)
    if type(limit)is not int or not 1<=limit<=MAX_OPERATIONS:raise ValueError('Research operation cap must be 1–4096.')
    quant=validate_quantization(config.get('quantization'));params=config.get('parameters',{});prepared=[];seq_calls={}
    for i,row in enumerate(data['rows']):
        bound,ins,par,changes=prepare(d,row['inputs'],params,quant);prepared.append((bound,ins,par,changes))
        sid=row['sequence'] if mode=='Persistent' else f'row-{i}';seq_calls[sid]=seq_calls.get(sid,0)+repeat
        if seq_calls[sid]>d.max_invocations or seq_calls[sid]*len(d.gates)>d.max_operations:raise ValueError(f'Sequence {sid} exceeds retained invocation/history capacity; choose explicit boundaries or smaller input. No reset performed.')
    total=len(data['rows'])*repeat*len(d.gates)
    if total>limit:raise ValueError('Research campaign exceeds total-operation cap before execution.')
    sessions=[];responses=[];s=None;previous=None;cancelled=False;export_seconds=0.;done=0;error=None
    for i,(row,(bound,ins,par,changes)) in enumerate(zip(data['rows'],prepared)):
        if cancel and cancel.is_set():cancelled=True;break
        sid=row['sequence'] if mode=='Persistent' else f'row-{i}'
        if sid!=previous:
            if s is not None:
                t=time.perf_counter();sessions.append(dict(sequence=previous,record=record_session(s)));export_seconds+=time.perf_counter()-t
            # Same validated architecture, with effective classical timing rules.
            base=copy.deepcopy(d);base.classical_links=copy.deepcopy(bound.classical_links)
            s=Architecture(base).session(ins,par,backend);previous=sid
        try:
            for _ in range(repeat):
                s.queue(ins,par,operations=bound.gates)
                while s.index<len(s.doc.gates):
                    if cancel and cancel.is_set():cancelled=True;break
                    s.step();done+=1
                if cancelled:break
        except ValueError as exc:error=str(exc);break
        if cancelled:break
        try:
            read=s.read(features);raw=read['outputs'];numeric={}
            for k,v in raw.items():
                if d.outputs[k]['kind']=='measurement' and v in ('0','1'):v=float(v)
                if not isinstance(v,(int,float)) or not math.isfinite(v):raise ValueError('Selected feature unavailable/non-numerical; schedule a binary measurement first or select a diagnostic output. Erasure tokens have no implicit numeric encoding.')
                numeric[k]=v
            effective={k:grid(v,quant.get('outputs')) for k,v in numeric.items()}
        except (ValueError,TypeError) as exc:error=str(exc);break
        response=dict(row=i,sequence=row['sequence'],score=row['score'],targets=row['targets'],raw_outputs=raw,outputs=effective,
            requested=row['inputs'],quantization=changes,operation=s.index,invocations=len(s.invocations),model_time=s.model_time,branch_weight=s.classical.branch_probability,
            execution_seconds=read['execution_seconds'],observation_seconds=read['observation_seconds'])
        responses.append(response)
        if progress:progress(dict(kind='sequence',completed=i+1,total=len(data['rows']),sequence=row['sequence'],outputs=effective,parameters=par,observations=dict(modules=s.history[-1]['modules'],pairs=s.history[-1]['pairs']),routes=copy.deepcopy(s.routing.decisions[-4:])))
    if s is not None:
        t=time.perf_counter();sessions.append(dict(sequence=previous,record=record_session(s)));export_seconds+=time.perf_counter()-t
    return dict(schema='trioctagon-sequence-experiment',version=1,status='rejected' if error else 'cancelled' if cancelled else 'completed',error=error,architecture=d.external(),architecture_sha256=d.identity(),dataset=data,configuration=config,
        features=features,responses=responses,sessions=sessions,completed_operations=done,planned_operations=total,wall_seconds=time.perf_counter()-start,record_export_seconds=export_seconds,
        semantics='Explicit sequence boundaries initialize independently. Persistent inputs retain one joint state and complete bounded history. Targets never enter the executor. Binary measurement tokens 0/1 map to numerical 0/1 only in effective readouts; raw tokens remain recorded. Erasure tokens require a separate diagnostic feature.')
def export_result(path,result):
    from .engine import jsonable
    path=Path(path);payload=jsonable(result);path.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    csvpath=path.with_suffix('.csv');rows=result.get('responses',[])
    with csvpath.open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(['run','row','sequence','operation','model_time','output','raw','effective','targets_json'])
        groups={'sequence':result} if 'responses' in result else result.get('runs',{'evaluation':result['run']} if 'run' in result else {})
        if isinstance(groups,list):groups={str(i):r for i,r in enumerate(groups)}
        for label,run in groups.items():
            for row in run.get('responses',[]):
                for name,value in row['outputs'].items():writer.writerow([label,row['row'],row['sequence'],row['operation'],row['model_time'],name,row['raw_outputs'][name],value,json.dumps(row['targets'],sort_keys=True)])
        for row in result.get('comparison',[]):
            for label in ('parent','branch'):
                for i,m in enumerate(row[label+'_modules']):writer.writerow([label,row['operation'],'branch',row['operation'],row[label+'_model_time'],f'Q{i}.p1',m['p1'],m['p1'],''])
        for i,row in enumerate(result.get('held_out_predictions',result.get('predictions',[]))):
            raw=result.get('raw_predictions',result.get('readout_predictions',{}).get('network_readout',{}).get('held_out',{}).get('raw',[]))
            targets=result.get('held_out_targets',[])
            writer.writerow(['readout',i,'held-out','','','predictions',json.dumps(raw[i] if raw else row),json.dumps(row),json.dumps(targets[i]) if targets else ''])
    return path,csvpath
