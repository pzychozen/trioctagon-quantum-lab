"""Incremental readout campaigns and compact deployment without training records."""
from pathlib import Path
import copy,math,json,zipfile,shutil
import numpy as np
from ..program import ProgramDocument
from ..research_learning import predict
from ..research_quantization import grid
from .readout import RidgeAccumulator,Metrics
from .data import Source,inspect_sources
from .resources import Budget,estimate,ResourceError,AuthorizationRequired
from .runner import configuration,run_sequence,iter_history,source_identity,portable_configuration
from .storage import atomic_json,read_json,digest,hash_file
from .locking import single_controller

class ReadoutConsumer:
    def __init__(self,features,targets,input_names,ridge=.001,models=None,output_grid=None):
        self.features=list(features);self.targets=list(targets);self.inputs=list(input_names);self.ridge=ridge;self.models=models;self.grid=output_grid;self.previous=None;self.sequence=None
        self.accumulators={name:RidgeAccumulator(n,len(targets)) for name,n in [('network_readout',len(features)),('current_input_only',len(input_names)),('classical_one_lag_interactions',3*len(input_names))]}
        self.metrics={n:Metrics() for n in self.accumulators}
    def values(self,row):
        x=np.array([row['effective_inputs'][n] for n in self.inputs]);previous=np.zeros_like(x) if self.sequence!=row['sequence'] else self.previous;self.previous=x;self.sequence=row['sequence']
        return dict(network_readout=np.array([row['outputs'][n] for n in self.features]),current_input_only=x,classical_one_lag_interactions=np.concatenate([x,previous,x*previous]))
    def add(self,row):
        xs=self.values(row);result={}
        if not row['score']:return result
        y=np.array([row['targets'][n] for n in self.targets])
        for name,x in xs.items():
            if self.models is None:self.accumulators[name].add(x[None,:],y[None,:])
            else:
                raw=predict(self.models[name],x[None,:])[0];effective=np.array([grid(float(v),self.grid) for v in raw]);self.metrics[name].add(y,effective);result[name]=dict(raw=raw.tolist(),effective=effective.tolist())
        return result
    def fitted(self):return {n:a.model(self.ridge) for n,a in self.accumulators.items()}
    def external(self):return dict(features=self.features,targets=self.targets,input_names=self.inputs,ridge=self.ridge,models=self.models,output_grid=self.grid,previous=None if self.previous is None else self.previous.tolist(),sequence=self.sequence,accumulators={n:a.external() for n,a in self.accumulators.items()},metrics={n:vars(m) for n,m in self.metrics.items()})
    def restore(self,data):
        if data is None or data['features']!=self.features or data['targets']!=self.targets or data['input_names']!=self.inputs or data['models']!=self.models:raise ValueError('Readout checkpoint configuration mismatch.')
        self.previous=None if data['previous'] is None else np.array(data['previous']);self.sequence=data['sequence'];self.accumulators={n:RidgeAccumulator.restore(v) for n,v in data['accumulators'].items()}
        for n,v in data['metrics'].items():self.metrics[n].__dict__.update(v)
    def progress(self):return {n:m.result() for n,m in self.metrics.items()} if self.models is not None else dict(scored_training_rows=self.accumulators['network_readout'].count)
    def intermediate(self,path):
        if self.models is None and self.accumulators['network_readout'].count>=2:atomic_json(Path(path)/'intermediate-readouts.json',self.fitted())

def score_history(path,consumer):
    for event in iter_history(Path(path)/'records'):
        if event['kind']=='response':consumer.add(event)
    return consumer.progress()

@single_controller
def train(document,sources,output,config=None,root='.',ridge=.001,cancel=None,progress=None,resume=False,reset_control=True):
    doc=ProgramDocument.from_network(document);config=configuration(config);b=Budget.parse(config['budget']);out=Path(output).resolve()
    if set(sources)-{'training','validation','held_out'} or not {'training','held_out'}<=set(sources):raise ValueError('Declare separate training and held_out sources; validation is optional.')
    inputs={name:Source(spec,root) for name,spec in sources.items()};info=inspect_sources(inputs,b);features=config.get('features',list(doc.outputs));targets=info['training']['target_names'];names=info['training']['input_names']
    if not targets or any(i['target_names']!=targets or i['input_names']!=names for i in info.values()):raise ValueError('Training/evaluation columns must agree and include targets.')
    if info['training']['scored_rows']<2 or any(i['scored_rows']<1 for i in info.values()):raise ValueError('Training needs two scored rows and evaluation needs one.')
    plans={k:estimate(doc,i['rows'],{**config,'storage':str(out)}) for k,i in info.items()}
    total_ops=sum(p['operations'] for p in plans.values());total_disk=sum(p['temporary_disk_bytes']+p['permanent_disk_bytes'] for p in plans.values())
    if reset_control:
        total_ops+=plans['training']['operations']+plans['held_out']['operations'];total_disk+=sum(plans[k]['temporary_disk_bytes']+plans[k]['permanent_disk_bytes'] for k in ('training','held_out'))
    if total_ops>b.max_operations or total_disk>b.disk_bytes or total_disk+b.reserve_disk_bytes>plans['training']['hardware']['disk_free_bytes']:raise ResourceError('Aggregate training and control campaign exceeds operation/storage capacity.')
    if total_disk>=b.warning_bytes and not b.authorize:raise AuthorizationRequired(dict(warnings=['Aggregate training/control storage exceeds the warning threshold'],disk_bytes=total_disk,operations=total_ops))
    identity=digest(dict(architecture=doc.external(),sources={n:s.sha256 for n,s in inputs.items()},source_specs=sources,configuration=portable_configuration(config),ridge=ridge,reset_control=reset_control));record=out/'campaign.json'
    if resume:
        campaign=read_json(record)
        if campaign['identity']!=identity or campaign['source_identity']!=source_identity():raise ValueError('Training campaign identity changed.')
    else:
        out.mkdir(parents=True,exist_ok=False);campaign=dict(schema='trioctagon-training-campaign',version=1,identity=identity,source_identity=source_identity(),runs={},models=None,metrics={},status='running');atomic_json(record,campaign)
    def execute(label,partition,settings,consumer):
        previous=campaign['runs'].get(label)
        if previous and previous['status']=='completed':
            consumer.restore(read_json(out/previous['directory']/'result.json')['consumer']);return out/previous['directory']
        suffix=0;path=out/label
        while path.exists():suffix+=1;path=out/f'{label}-{suffix:03}'
        resume_path=None if previous is None or not (out/previous['directory']/'checkpoint/latest.json').exists() else out/previous['directory']
        def emit(event):
            if progress:progress({**event,'phase':label})
            atomic_json(out/'progress.json',{**event,'phase':label})
        campaign['runs'][label]=dict(directory=path.name,status='running');atomic_json(record,campaign)
        result=run_sequence(doc,inputs[partition],path,settings,root,cancel,emit,resume_path,consumer,quota_scope={'root':str(out),'bytes':b.disk_bytes})
        campaign['runs'][label]=dict(directory=path.name,status=result['status']);campaign['status']=result['status'];atomic_json(record,campaign)
        if result['status']!='completed':return None
        return path
    rule=config.get('quantization',{}).get('outputs');fit=ReadoutConsumer(features,targets,names,ridge)
    path=execute('training','training',config,fit)
    if path is None:return campaign
    models=fit.fitted();campaign['models']=models
    campaign['metrics']['training']=score_history(path,ReadoutConsumer(features,targets,names,ridge,models,rule));atomic_json(record,campaign)
    for partition in ('validation','held_out'):
        if partition not in inputs:continue
        evaluator=ReadoutConsumer(features,targets,names,ridge,models,rule);path=execute(partition,partition,config,evaluator)
        if path is None:return campaign
        campaign['metrics'][partition]=evaluator.progress();atomic_json(record,campaign)
    if reset_control:
        fresh={**config,'mode':'Fresh'};reset=ReadoutConsumer(features,targets,names,ridge);path=execute('reset-training','training',fresh,reset)
        if path is None:return campaign
        reset_models=reset.fitted();campaign['metrics']['reset_training']=score_history(path,ReadoutConsumer(features,targets,names,ridge,reset_models,rule))
        evaluator=ReadoutConsumer(features,targets,names,ridge,reset_models,rule);path=execute('reset-held-out','held_out',fresh,evaluator)
        if path is None:return campaign
        campaign['metrics']['reset_held_out']=evaluator.progress()
    artifact=dict(schema='trioctagon-deployment-model',version=1,architecture=doc.external(),architecture_sha256=doc.identity(),parameters=config.get('parameters',{}),input_encoding={k:v for k,v in sources['training'].items() if k not in ('path','rows','kind')},features=features,targets=targets,readout=models['network_readout'],configuration={k:v for k,v in config.items() if k not in ('storage','workers','gpu_ids')},required_execution=dict(state='joint complex128 logical',device_overridable=True,physical_control='Hypothetical geometric interpretation; deployment is a logical simulator'),training_metadata=dict(ridge=ridge,scored_rows=fit.accumulators['network_readout'].count,dataset_sha256={n:s.sha256 for n,s in inputs.items()},selection='Readout fit on training only; validation/held-out never used to choose weights.'),source_identity=source_identity())
    artifact['configuration']['budget']['authorize']=False
    atomic_json(out/'model.json',artifact);campaign.update(status='completed',model='model.json',model_sha256=hash_file(out/'model.json'));atomic_json(record,campaign);return campaign

class InferenceConsumer:
    def __init__(self,artifact):self.artifact=artifact;self.rows=0;self.metrics=Metrics()
    def add(self,row):
        if not row['score']:return None
        a=self.artifact;raw=predict(a['readout'],np.array([[row['outputs'][n] for n in a['features']]]))[0];effective=[grid(float(v),a['configuration'].get('quantization',{}).get('outputs')) for v in raw];self.rows+=1
        if all(n in row['targets'] for n in a['targets']):self.metrics.add([row['targets'][n] for n in a['targets']],effective)
        return dict(raw=raw.tolist(),effective=effective)
    def external(self):return dict(rows=self.rows,metrics=vars(self.metrics))
    def restore(self,data):self.rows=data['rows'];self.metrics.__dict__.update(data['metrics'])
    def progress(self):return self.metrics.result()

def load_model(path):
    a=read_json(path);d=ProgramDocument.from_external(a['architecture'])
    if a.get('schema')!='trioctagon-deployment-model' or a.get('version')!=1 or d.identity()!=a['architecture_sha256'] or set(a['features'])-set(d.outputs):raise ValueError('Invalid deployment model identity/features.')
    if a['source_identity']!=source_identity():raise ValueError('Deployment execution source mismatch.')
    values=predict(a['readout'],np.zeros((1,len(a['features']))))
    if values.shape[1]!=len(a['targets']):raise ValueError('Deployment target shape mismatch.')
    return a
def infer(model,source,output,root='.',overrides=None,cancel=None,progress=None):
    a=load_model(model) if isinstance(model,(str,Path)) else model;allowed={'device','gpu_id','budget','observations'}
    if set(overrides or {})-allowed:raise ValueError('Inference may override execution resources/device, not trained input/parameter semantics.')
    config={**portable_configuration(a['configuration']),**(overrides or {})};consumer=InferenceConsumer(a)
    return run_sequence(ProgramDocument.from_external(a['architecture']),source,output,config,root,cancel,progress,consumer=consumer)

def export_deployment(model,destination):
    """A compact self-contained CPU source package, with no training history."""
    a=load_model(model);root=Path(__file__).resolve().parents[2];dest=Path(destination)
    if dest.exists():raise ValueError('Deployment destination exists.')
    from .distribution import distribution_files,verify_deployment
    files=distribution_files(root)
    files['model.json']=Path(model).read_bytes();files['DEPLOYMENT.md']=b'Install Python 3.11+ and requirements.txt in an isolated environment. Use computing_cli.py infer with model.json and a new input CSV. Optional GPU dependencies are separately installed. Training records are not included; working state memory is still required. Existing license scopes and pending owner authorization remain unchanged.\n'
    import hashlib
    manifest=''.join(f'{hashlib.sha256(v).hexdigest()}  {n}\n' for n,v in sorted(files.items()))
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for n,v in files.items():z.writestr(n,v)
        z.writestr('MANIFEST.sha256',manifest)
    verify_deployment(dest,root)
    return dict(file=dest.name,bytes=dest.stat().st_size,sha256=hash_file(dest),files=len(files)+1)
