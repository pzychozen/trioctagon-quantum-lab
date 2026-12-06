from pathlib import Path
import sys,json,argparse,copy
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lab.research_examples import architecture,task_data,TASKS
from lab.program_examples import example as old
from quantum_research import *
from quantum_network import Architecture
from lab.network import GEOMETRIC,LOGICAL
from lab.research_trace import TraceWriter

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False);summary={}
    def save(name,r):export_result(out/(name+'.json'),r)
    data=dataset([dict(sequence='order',inputs={'signal':v},targets={'target':0.}) for v in (.1,.3,-.2)])
    reverse=dataset(list(reversed(data['rows'])));d=architecture();a=run_sequences(d,data);b=run_sequences(d,reverse);save('order_forward',a);save('order_reverse',b)
    control1=run_sequences(old('Circular memory'),data);control2=run_sequences(old('Circular memory'),reverse);save('commuting_forward',control1);save('commuting_reverse',control2)
    summary['order']=dict(forward=a['responses'][-1]['outputs'],reverse=b['responses'][-1]['outputs'],control_forward=control1['responses'][-1]['outputs'],control_reverse=control2['responses'][-1]['outputs'])
    trace=TraceWriter(out/'training.jsonl');summary['learning']={}
    for task in TASKS:
        r=train_readout(architecture('Interacting reservoir'),task_data(task,710,'train'),task_data(task,711,'held',3),progress=trace);assert r['status']=='completed';save(task.lower().replace(' ','_'),r)
        save_readout(out/(task.replace(' ','_')+'_readout.json'),r['artifact']);again=evaluate_readout(load_readout(out/(task.replace(' ','_')+'_readout.json')),task_data(task,711,'held',3));error=float(np.max(abs(np.asarray(again['predictions'])-r['held_out_predictions'])));assert error<1e-12
        summary['learning'][task]=dict(metrics=r['metrics'],reload_error=error)
    summary['quantization']={}
    for name,q in [('none',{}),('information',dict(inputs={'step':.25},angles={'step':.125},outputs={'step':.1})),('timing',dict(durations={'step':.5})),('combined',dict(inputs={'step':.25},angles={'step':.125},outputs={'step':.1},durations={'step':.5}))]:
        qd=architecture();qd.gates[0].duration=.6;qd.gates[1].duration=.6;r=run_sequences(qd,data,dict(quantization=q));save('quantization_'+name,r);summary['quantization'][name]=dict(outputs=r['responses'][-1]['outputs'],raw_outputs=r['responses'][-1]['raw_outputs'],model_time=r['responses'][-1]['model_time'])
    np.testing.assert_allclose(list(summary['quantization']['none']['outputs'].values()),list(summary['quantization']['timing']['outputs'].values()),atol=1e-12)
    s=Architecture(architecture('Interacting reservoir')).session();s.invoke({'signal':.1});s.invoke({'signal':.3});parent=record_session(s);summary['branches']=[]
    for value in (-.3,.7):
        r=make_branch(parent,5,[dict(kind='input',call='call-2',name='signal',value=value)]);summary['branches'].append(verify_branch(r));save('branch_'+str(value),r)
    candidates=candidate_grid(architecture(),{'parameters':[{'turn':.1},{'turn':.23},{'turn':.4}],'repetitions':[1,2]});r=compare_architectures(candidates,data,{'output':'q0_Z','target':'target'});save('architecture_comparison',r);summary['ranking']=[dict(name=x['name'],mse=x['mse'],operations=x['operations']) for x in r['ranking']]
    geo=run_sequences(d,data,{'backend':GEOMETRIC});logical=run_sequences(d,data,{'backend':LOGICAL});save('geometric',geo);save('logical',logical)
    err=float(np.max(abs(np.array(list(geo['responses'][-1]['outputs'].values()))-list(logical['responses'][-1]['outputs'].values()))));assert err<1e-11;summary['geometric_logical_maximum_error']=err
    # Replay every ordinary sequence session, including training/control datasets.
    verified=0
    def visit(x):
        nonlocal verified
        if isinstance(x,dict):
            if x.get('schema')=='trioctagon-program-experiment':verify_record(x);verified+=1;return
            if x.get('schema')=='trioctagon-research-branch':return # separately reconstructed with its lineage
            for v in x.values():visit(v)
        elif isinstance(x,list):
            for v in x:visit(v)
    for path in out.glob('*.json'):visit(json.loads(path.read_text()))
    summary.update(passed=True,replayed_program_recordings=verified,scope='Engineering demonstrations, predefined small datasets and conventional controls. No mathematical or hardware superiority requirement.')
    (out/'SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
