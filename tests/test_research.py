from pathlib import Path
import sys,unittest,tempfile,copy,json,threading
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from quantum_network import Architecture
from quantum_research import *
from lab.research_examples import architecture,task_data
from lab.program_examples import example as old_example
from lab.research_quantization import grid,prepare,validate
from lab.replay import deterministic,compare
from lab.network import NetworkGate as G,GEOMETRIC,LOGICAL
from lab.research_trace import TraceWriter,read_trace

class ResearchTests(unittest.TestCase):
    def data(self,signals=(.1,.3,-.2),name='s'):
        return dataset([dict(sequence=name,inputs={'signal':x},targets={'target':0.}) for x in signals])
    def test_csv_validation_boundaries_and_target_separation(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'in.csv';p.write_text('group,x,y\na,0.1,0\na,0.2,1\nb,0.3,0\n')
            d=import_csv(p,{'signal':'x'},{'target':'y'},sequence_column='group');self.assertEqual([r['sequence'] for r in d['rows']],['a','a','b'])
            with self.assertRaises(ValueError):import_csv(p,{'signal':'x'},{'target':'x'})
            p.write_text('x,y\nnan,0\n')
            with self.assertRaises(ValueError):import_csv(p,{'signal':'x'})
        with self.assertRaises(ValueError):dataset([{'sequence':s,'inputs':{'signal':0}} for s in ['a','b','a']])
    def test_order_sensitive_independent_matrix_and_commuting_control(self):
        d=architecture();a=self.data((.1,.3));b=self.data((.3,.1));ra=run_sequences(d,a);rb=run_sequences(d,b)
        self.assertGreater(abs(ra['responses'][-1]['outputs']['q0_X']-rb['responses'][-1]['outputs']['q0_X']),.01)
        # Independently constructed 2x2 rotations, not two executor copies.
        v=np.array([1,0],complex)
        for angle in (.1,.3):
            t=np.pi*angle/2;c=np.cos(t);s=np.sin(t);v=np.diag(np.exp([-1j*np.pi*.23/2,1j*np.pi*.23/2]))@np.array([[c,-s],[s,c]])@v
        expected=float((v.conj()@np.array([[0,1],[1,0]])@v).real);self.assertAlmostEqual(expected,ra['responses'][-1]['outputs']['q0_X'])
        control=old_example('Circular memory');x=run_sequences(control,a);y=run_sequences(control,b)
        self.assertAlmostEqual(x['responses'][-1]['outputs']['response'],y['responses'][-1]['outputs']['response'])
    def test_grid_ties_bounds_and_no_amplitude_rounding(self):
        self.assertEqual(grid(-.25,{'step':.5}),0);self.assertEqual(grid(.25,{'step':.5}),.5)
        self.assertEqual(grid(.5,{'values':[0,1]}),1)
        with self.assertRaises(ValueError):grid(.1,{'step':.5,'min':.1,'max':1})
        r=run_sequences(architecture(),self.data(),{'quantization':{'inputs':{'step':.25},'angles':{'step':.125}}})
        self.assertEqual(r['responses'][0]['quantization']['effective_inputs']['signal'],0)
        self.assertAlmostEqual(r['sessions'][0]['record']['current']['snapshots'][-1]['norm'],1)
        verify_record(r['sessions'][0]['record'])
        self.assertEqual(validate({'inputs':{'step':.5,'min':.1,'max':1}})['inputs']['min'],.1)
        with self.assertRaises(ValueError):validate({'inputs':[]})
        with self.assertRaises(ValueError):validate({'inputs':{'step':2,'min':.1,'max':1}})
    def test_example_csv_preserves_warmup_and_mapping(self):
        p=ROOT/'examples/research/delayed_recall_train.csv'
        d=import_csv(p,{'signal':'signal'},{'target':'target'},sequence_column='sequence',score_column='score')
        expected=task_data('Delayed recall',710,'train')
        self.assertEqual(d['rows'],expected['rows']);self.assertEqual(d['mapping']['score_column'],'score')
    def test_timing_only_gate_invariance(self):
        d=architecture();data=self.data();a=run_sequences(d,data);d.gates[0].duration=.6;d.gates[1].duration=.6
        b=run_sequences(d,data,{'quantization':{'durations':{'step':.5}}})
        np.testing.assert_allclose(list(a['responses'][-1]['outputs'].values()),list(b['responses'][-1]['outputs'].values()),atol=1e-12)
        self.assertNotEqual(a['responses'][-1]['model_time'],b['responses'][-1]['model_time'])
        # Communication timing is classical and explicit; successful delivery is
        # revalidated by the actual accepted message scheduler, not a formula copy.
        feedback=old_example('Repeated measurement feedback');feedback.classical_links[0].delay=2.6;feedback.classical_links[0].speed=1.3
        rows=dataset([dict(sequence='feedback',inputs={},targets={})])
        c=run_sequences(feedback,rows,{'quantization':{'delays':{'step':.5},'speeds':{'step':.5}}})
        fields={x['field']:x for x in c['responses'][0]['quantization']['operation_values']}
        self.assertEqual(fields['classical-0.delay']['effective'],2.5);self.assertEqual(fields['classical-0.speed']['effective'],1.5)
        verify_record(c['sessions'][0]['record'])
    def test_sequence_reset_and_limits_no_silent_reset(self):
        d=architecture();rows=self.data((.1,.3))['rows'];rows+=copy.deepcopy(rows)
        for r in rows[2:]:r['sequence']='s2'
        out=run_sequences(d,dataset(rows));self.assertEqual(len(out['sessions']),2)
        self.assertEqual(out['responses'][1]['outputs'],out['responses'][3]['outputs'])
        d.max_invocations=1
        with self.assertRaises(ValueError):run_sequences(d,self.data())
    def test_targets_do_not_enter_computation(self):
        d=architecture();a=self.data();b=copy.deepcopy(a)
        for r in b['rows']:r['targets']['target']=987
        b=dataset(b['rows']);ra=run_sequences(d,a);rb=run_sequences(d,b)
        self.assertEqual([r['outputs'] for r in ra['responses']],[r['outputs'] for r in rb['responses']])
    def test_training_holdout_and_reload(self):
        d=architecture();tr=task_data(sequences=2,length=5);ev=task_data(seed=711,partition='held',sequences=2,length=5)
        r=train_readout(d,tr,ev);self.assertEqual(r['status'],'completed');self.assertIn('reset_between_inputs',r['metrics'])
        with self.assertRaises(ValueError):train_readout(d,tr,tr)
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'readout.json';save_readout(p,r['artifact']);loaded=load_readout(p);re=evaluate_readout(loaded,ev)
            np.testing.assert_allclose(re['predictions'],r['held_out_predictions'],atol=1e-12)
        changed=copy.deepcopy(ev['rows'])
        for row in changed:row['targets']['target']=10
        second=train_readout(d,tr,dataset(changed),{'controls':False})
        self.assertEqual(r['artifact']['readout'],second['artifact']['readout'])
    def test_replay_rejects_successful_route_and_causal_tampering(self):
        s=Architecture(old_example('Circular memory')).session();s.invoke();original=record_session(s);verify_record(original)
        mutations=[lambda d:d['routing_attempts'][0]['connection'].__setitem__('id','missing'),lambda d:d['invocations'][0]['operations'][0].__setitem__('execution','forged'),lambda d:d['execution_diagnostics'].__setitem__('completed_operations',999),lambda d:d['current']['snapshots'][-1]['operation'].__setitem__('number',999)]
        for mutate in mutations:
            bad=copy.deepcopy(original);mutate(bad)
            with self.assertRaises(ValueError):verify_record(bad)
        bad=copy.deepcopy(original);bad['policy_transitions'].append({'connection':'forged','state':7})
        with self.assertRaises(ValueError):verify_record(bad)
    def test_quantized_readout_reload_preserves_raw_and_effective(self):
        tr=task_data(sequences=2,length=5);ev=task_data(seed=711,partition='held',sequences=2,length=5)
        r=train_readout(architecture(),tr,ev,{'sequence':{'quantization':{'outputs':{'step':.1}}}})
        e=evaluate_readout(r['artifact'],ev)
        self.assertEqual(e['predictions'],r['held_out_predictions']);self.assertEqual(e['raw_predictions'],r['readout_predictions']['network_readout']['held_out']['raw'])
        self.assertEqual(e['metrics'],r['metrics']['network_readout']['held_out'])
    def test_branch_nonlocal_state_parent_unchanged_and_two_futures(self):
        s=Architecture(architecture('Interacting reservoir')).session();s.invoke({'signal':.1});s.invoke({'signal':.3});parent=record_session(s);before=json.dumps(parent,sort_keys=True)
        b=make_branch(parent,5,[dict(kind='input',call='call-2',name='signal',value=-.3)])
        self.assertEqual(before,json.dumps(parent,sort_keys=True));self.assertGreater(b['first_divergence'],5);verify_branch(b)
        self.assertTrue(all(r['same_state_and_causal_observations'] for r in b['comparison'][:6]))
        with self.assertRaises(ValueError):make_branch(parent,5,[dict(kind='input',call='call-1',name='signal',value=.2)])
        c=make_branch(parent,5,[dict(kind='operation',operation=6,fields={'angle':.7})]);verify_branch(c)
        bad=copy.deepcopy(c);bad['requested_through']=999
        with self.assertRaises(ValueError):verify_branch(bad)
        bad=copy.deepcopy(c);bad['child']['control_events'].append({'kind':'forged'})
        with self.assertRaises(ValueError):verify_branch(bad)
    def test_branch_measurement_pending_messages_and_rng(self):
        d=old_example('Repeated measurement feedback');s=Architecture(d).session();s.invoke();s.invoke();parent=record_session(s)
        # Boundary after Send: pending classical delivery must survive reconstruction.
        b=make_branch(parent,3,[dict(kind='operation',operation=5,fields={'duration':2.})]);verify_branch(b)
        self.assertEqual(b['child']['current']['snapshots'][3]['messages'],parent['current']['snapshots'][3]['messages'])
        self.assertEqual(b['child']['rng_state'],parent['rng_state'])
    def test_geometric_and_logical_agreement(self):
        d=architecture();data=self.data((.1,.2));a=run_sequences(d,data,{'backend':GEOMETRIC});b=run_sequences(d,data,{'backend':LOGICAL})
        np.testing.assert_allclose(list(a['responses'][-1]['outputs'].values()),list(b['responses'][-1]['outputs'].values()),atol=1e-11)
        self.assertLess(a['sessions'][0]['record']['current']['snapshots'][-1]['leakage'],1e-11)
    def test_seeded_comparison_and_effective_route_equivalence(self):
        d=architecture('Interacting reservoir');axis={'connections':[[dict(id=d.connections[0].id,kind=k,source_port='top.g0' if k=='Gap' else None,target_port='bottom.g1' if k=='Gap' else None)] for k in ('Basic','Core','Gap')]}
        candidates=candidate_grid(d,axis);data=self.data();r=compare_architectures(candidates,data,{'output':'q0_Z','target':'target'})
        scores=[row['mse'] for row in r['candidates']];np.testing.assert_allclose(scores,[scores[0]]*3,atol=1e-14)
        random1=candidate_grid(d,{'parameters':[{'turn':v/10} for v in range(10)],'repetitions':[1,2]},'random',4,91)
        self.assertEqual(random1,candidate_grid(d,{'parameters':[{'turn':v/10} for v in range(10)],'repetitions':[1,2]},'random',4,91))
        a=compare_architectures(random1[:2],data,{'output':'q0_Z','target':'target'});b=compare_architectures(random1[:2],data,{'output':'q0_Z','target':'target'})
        self.assertEqual(a['ranking'],b['ranking'])
        self.assertEqual([[r['outputs'] for r in run['responses']] for run in a['runs']],[[r['outputs'] for r in run['responses']] for run in b['runs']])
    def test_cancellation_retains_prefix_and_trace(self):
        event=threading.Event()
        def progress(e):event.set()
        r=run_sequences(architecture(),self.data(),cancel=event,progress=progress);self.assertEqual(r['status'],'cancelled');self.assertEqual(len(r['responses']),1);verify_record(r['sessions'][0]['record'])
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'trace.jsonl';w=TraceWriter(p);w(dict(kind='metric',mse=.3));w(dict(kind='metric',mse=.1));self.assertEqual(len(read_trace(p)),2)
            with self.assertRaises(FileExistsError):TraceWriter(p)
            with p.open('a') as f:f.write('{')
            self.assertEqual(len(read_trace(p)),2)

if __name__=='__main__':unittest.main(verbosity=2)
