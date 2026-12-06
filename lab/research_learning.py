"""A small external readout: standardized ridge regression using NumPy only."""
from pathlib import Path
import copy,json,time
import numpy as np
from .research_sequences import run_sequences,check_data,identity
from .program import ProgramDocument,number
from .research_quantization import grid

def matrix(result,names,field='outputs'):
    return np.asarray([[row[field][k] for k in names] for row in result['responses'] if row['score']],dtype=float)
def fit(x,y,ridge):
    ridge=number(ridge)
    if not 0<=ridge<=1e6 or len(x)<2 or x.ndim!=2 or y.ndim!=2 or len(x)!=len(y):raise ValueError('Ridge needs at least two scored rows and nonnegative bounded regularization.')
    mean=x.mean(axis=0);scale=x.std(axis=0);scale[scale<1e-12]=1
    design=np.column_stack([np.ones(len(x)),(x-mean)/scale]);penalty=np.eye(design.shape[1]);penalty[0,0]=0
    weights=np.linalg.lstsq(np.vstack([design,np.sqrt(ridge)*penalty]),np.vstack([y,np.zeros((design.shape[1],y.shape[1]))]),rcond=None)[0]
    return dict(mean=mean.tolist(),scale=scale.tolist(),weights=weights.tolist(),ridge=ridge)
def predict(model,x):
    x=np.asarray(x,float);mean=np.asarray(model['mean']);scale=np.asarray(model['scale']);w=np.asarray(model['weights'])
    if x.ndim!=2 or mean.shape!=(x.shape[1],) or scale.shape!=mean.shape or w.ndim!=2 or w.shape[0]!=x.shape[1]+1 or np.any(scale<=0) or not all(np.all(np.isfinite(a)) for a in (x,mean,scale,w)):raise ValueError('Invalid readout dimensions or values.')
    return np.column_stack([np.ones(len(x)),(x-mean)/scale])@w
def metric(y,p):
    if y.shape!=p.shape or not len(y):raise ValueError('Targets and predictions must be nonempty and aligned.')
    result=dict(mse=float(np.mean((y-p)**2)),mae=float(np.mean(abs(y-p))),rows=len(y))
    if np.all(np.isin(y,[0,1])):result['binary_accuracy_at_half']=float(np.mean((p>=.5)==y))
    return result
def quantized_predictions(raw,rule):
    return np.asarray([[grid(x,rule) for x in row] for row in raw],dtype=float)
def classical_features(result,lag=False):
    previous=None;sid=None;rows=[]
    for r in result['responses']:
        x=np.array(list(r['quantization']['effective_inputs'].values()))
        if sid!=r['sequence']:previous=np.zeros_like(x);sid=r['sequence']
        v=np.concatenate([x,previous,x*previous]) if lag else x
        if r['score']:rows.append(v)
        previous=x
    return np.asarray(rows)
def train_readout(document,training,evaluation,config=None,cancel=None,progress=None):
    start=time.perf_counter();config=copy.deepcopy(config or {})
    if set(config)-{'sequence','ridge','targets','controls'}:raise ValueError('Unknown training option.')
    training=check_data(training);evaluation=check_data(evaluation)
    if {r['sequence'] for r in training['rows']}&{r['sequence'] for r in evaluation['rows']}:raise ValueError('Training and held-out sequence IDs must be disjoint.')
    targets=config.get('targets',list(training['rows'][0]['targets']));seq=config.get('sequence',{});ridge=config.get('ridge',.001)
    if not targets or len(set(targets))!=len(targets) or set(targets)-set(training['rows'][0]['targets']) or set(targets)-set(evaluation['rows'][0]['targets']):raise ValueError('Select available target columns in both partitions.')
    runs={};metrics={};models={};predictions={}
    rule=seq.get('quantization',{}).get('outputs')
    def score(name,xt,xe,y,z):
        raw_train=predict(models[name],xt);raw_held=predict(models[name],xe)
        effective_train=quantized_predictions(raw_train,rule);effective_held=quantized_predictions(raw_held,rule)
        predictions[name]=dict(training=dict(raw=raw_train.tolist(),effective=effective_train.tolist()),held_out=dict(raw=raw_held.tolist(),effective=effective_held.tolist()))
        metrics[name]=dict(training=metric(y,effective_train),held_out=metric(z,effective_held))
        return effective_held
    def run(label,data,settings):
        def emit(event):
            if progress:progress({**event,'phase':label})
        r=run_sequences(document,data,settings,cancel,emit);runs[label]=r
        return r
    tr=run('training',training,seq)
    if tr['status']!='completed':return dict(schema='trioctagon-learning-experiment',version=1,status=tr['status'],runs=runs,error=tr['error'])
    ev=run('held_out',evaluation,seq)
    if ev['status']!='completed':return dict(schema='trioctagon-learning-experiment',version=1,status=ev['status'],runs=runs,error=ev['error'])
    features=tr['features'];x=matrix(tr,features);v=matrix(ev,features);y=matrix(tr,targets,'targets');z=matrix(ev,targets,'targets')
    if len(z)<1:raise ValueError('Held-out data needs scored rows.')
    models['network_readout']=fit(x,y,ridge);pred=score('network_readout',x,v,y,z)
    for name,lag in [('current_input_only',False),('classical_one_lag_interactions',True)]:
        xt=classical_features(tr,lag);xe=classical_features(ev,lag);models[name]=fit(xt,y,ridge)
        score(name,xt,xe,y,z)
    if config.get('controls',True):
        fresh={**seq,'mode':'Fresh'};ft=run('reset_training',training,fresh)
        if ft['status']!='completed':return dict(schema='trioctagon-learning-experiment',version=1,status=ft['status'],runs=runs,metrics=metrics)
        fe=run('reset_held_out',evaluation,fresh)
        if fe['status']!='completed':return dict(schema='trioctagon-learning-experiment',version=1,status=fe['status'],runs=runs,metrics=metrics)
        models['reset_between_inputs']=fit(matrix(ft,features),y,ridge)
        score('reset_between_inputs',matrix(ft,features),matrix(fe,features),y,z)
    artifact=dict(schema='trioctagon-readout',version=1,architecture=ProgramDocument.from_network(document).external(),architecture_sha256=ProgramDocument.from_network(document).identity(),
        sequence_configuration=seq,features=features,targets=targets,readout=models['network_readout'],training_configuration=config,
        training_sha256=training['sha256'],evaluation_sha256=evaluation['sha256'],parameters=seq.get('parameters',{}),csv_mapping=training.get('mapping',{}),input_encoding='Declared named inputs bind established angles in multiples of pi; optional quantization is recorded.')
    if progress:progress(dict(kind='fit',phase='complete',metrics=metrics,parameters=seq.get('parameters',{}),readout_weights=artifact['readout']['weights']))
    return dict(schema='trioctagon-learning-experiment',version=1,status='completed',artifact=artifact,runs=runs,metrics=metrics,controls=models,
        held_out_predictions=pred.tolist(),held_out_targets=z.tolist(),readout_predictions=predictions,wall_seconds=time.perf_counter()-start,
        qualifications='Readout normalization and weights fitted on training rows only. Held-out targets score predictions after execution. Classical one-lag products are a stronger task-specific conventional baseline; no superiority requirement.')
def save_readout(path,artifact):
    validate_artifact(artifact);Path(path).write_text(json.dumps(artifact,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def validate_artifact(a):
    if a.get('schema')!='trioctagon-readout' or a.get('version')!=1:raise ValueError('Unknown readout artifact.')
    d=ProgramDocument.from_external(a['architecture'])
    if d.identity()!=a['architecture_sha256'] or set(a['features'])-set(d.outputs) or not 1<=len(a['targets'])<=4:raise ValueError('Readout architecture/features mismatch.')
    if a['parameters']!=a['sequence_configuration'].get('parameters',{}):raise ValueError('Readout parameter records disagree.')
    p=predict(a['readout'],np.zeros((1,len(a['features']))))
    if p.shape[1]!=len(a['targets']):raise ValueError('Readout target dimensions differ.')
    return d
def load_readout(path):
    if Path(path).stat().st_size>2_000_000:raise ValueError('Readout exceeds 2 MB.')
    a=json.loads(Path(path).read_text(encoding='utf-8'));validate_artifact(a);return a
def evaluate_readout(artifact,data,cancel=None,progress=None):
    d=validate_artifact(artifact);r=run_sequences(d,data,artifact['sequence_configuration'],cancel,progress)
    if r['status']!='completed':return dict(schema='trioctagon-readout-evaluation',version=1,status=r['status'],run=r)
    predictions=predict(artifact['readout'],matrix(r,artifact['features']));rule=artifact['sequence_configuration'].get('quantization',{}).get('outputs')
    effective=quantized_predictions(predictions,rule)
    return dict(schema='trioctagon-readout-evaluation',version=1,status='completed',run=r,raw_predictions=predictions.tolist(),predictions=effective.tolist(),
        metrics=metric(matrix(r,artifact['targets'],'targets'),effective) if all(k in data['rows'][0]['targets'] for k in artifact['targets']) else None)
