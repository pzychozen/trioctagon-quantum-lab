"""Focused QK25 contracts, including independent expected states and failures."""
from pathlib import Path
import copy,json,math,sys,tempfile,unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from quantum_network import Architecture,load_architecture
from lab.program import ProgramDocument,bind
from lab.program_examples import example,blank,spec,EXAMPLES
from lab.network import NetworkGate as G,NetworkSession,LOGICAL,GEOMETRIC,PURE,Link
from lab.scalable import reduced
from lab.components import capture,instantiate,save_component,load_component
from lab.connections import GapPolicy
from lab.engine import rt
from lab.program_examples import blank as _blank
def blank(n):return _blank(n,'Test architecture')

def phase_match(actual,expected):
    overlap=np.vdot(expected,actual)
    np.testing.assert_allclose(actual,expected*overlap/abs(overlap),atol=2e-12)

class ProgramTests(unittest.TestCase):
    def test_examples_and_schema(self):
        for name in EXAMPLES:
            d=example(name);r=ProgramDocument.from_external(d.external());self.assertEqual(r.external(),d.external());s=Architecture(r).session();s.invoke();s.invoke();self.assertEqual(s.index,2*len(d.gates))
    def test_temporal_independent(self):
        a=Architecture(example('Circular memory'));responses=[]
        for history in ([.1,.2,.3],[-.2,.1,.3]):
            s=a.session();actual=[s.invoke({'signal':v})['outputs']['response'] for v in history]
            np.testing.assert_allclose(actual,[math.sin(math.pi*sum(history[:i+1])/2)**2 for i in range(3)],atol=1e-12)
            responses.append(actual[-1])
        self.assertGreater(abs(responses[0]-responses[1]),.1)
        self.assertAlmostEqual(a.evaluate({'signal':.3})['outputs']['response'],math.sin(.15*math.pi)**2)
    def test_persistent_equals_uninterrupted(self):
        a=Architecture(example('Circular memory'));s=a.session()
        for v in (.1,-.2,.33):s.invoke({'signal':v})
        direct=NetworkSession(s.doc,PURE)
        while direct.index<len(direct.doc.gates):direct.step()
        np.testing.assert_allclose(s.psi,direct.psi,atol=1e-13);self.assertEqual(s.rng.bit_generator.state,direct.rng.bit_generator.state)
    def test_density_agreement_all_sizes(self):
        rng=np.random.default_rng(92)
        for n in range(1,7):
            d=blank(n);d.initial='+'*n
            for q in range(n):d.gates += [G(k,(q,),angle=float(rng.uniform(-.6,.6))) for k in ('Rx','Ry','Rz')]
            if n>1:
                d.add_connection('Core',d.node_ids[0],d.node_ids[-1]);d.gates += [G('CX',(n-1,0)),G('Phase',(0,n-1),angle=.231)]
            d.gates.append(G('Measure',(n-1,),key='m'));d.validate()
            p=NetworkSession(d,PURE);r=NetworkSession(d,LOGICAL)
            for _ in d.gates:
                p.step();r.step();np.testing.assert_allclose(np.outer(p.psi,p.psi.conj()),r.rho,atol=2e-12)
            self.assertAlmostEqual(p.classical.branch_probability,r.classical.branch_probability)
    def test_forced_bell_branches(self):
        d=blank(2);d.add_connection('Basic',*d.node_ids);d.gates=[G('H',(0,)),G('CX',(0,1)),G('Measure',(0,),key='m')]
        for bit in ('0','1'):
            d.forced_outcomes={'m':bit};s=Architecture(d).session();s.invoke();expected=np.zeros(4);expected[0 if bit=='0' else 3]=1
            phase_match(s.psi,expected);self.assertAlmostEqual(s.classical.branch_probability,.5)
    def test_geometric_outputs_and_auxiliary(self):
        d=blank(2);d.add_connection('Basic',*d.node_ids);d.gates=[G('H',(0,)),G('CX',(0,1))];d.outputs={'p':dict(kind='p1',nodes=[d.node_ids[0]]),'x':dict(kind='bloch',nodes=[d.node_ids[0]],axis='X'),'e':dict(kind='erasure',nodes=[d.node_ids[0]]),'zz':dict(kind='correlation',nodes=d.node_ids,axis='ZZ')};d.auxiliary='Random pure'
        a=Architecture(d);p=a.evaluate(backend=PURE);g=a.evaluate(backend=GEOMETRIC)
        for name in d.outputs:self.assertAlmostEqual(p['outputs'][name],g['outputs'][name],places=11)
    def test_large_entanglement_no_density(self):
        d=example('Larger GHZ');original_outer=np.outer;original_eye=np.eye
        def safe_outer(a,b,*args,**kwargs):
            if np.size(a)>64:raise AssertionError('Full density allocation')
            return original_outer(a,b,*args,**kwargs)
        def safe_eye(n,*args,**kwargs):
            if n>324:raise AssertionError('Embedded identity allocation')
            return original_eye(n,*args,**kwargs)
        with patch('numpy.outer',safe_outer),patch('numpy.eye',safe_eye):s=Architecture(d).session();s.invoke()
        expected=np.zeros(2**d.qubits,complex);expected[0]=expected[-1]=1/np.sqrt(2);phase_match(s.psi,expected)
        self.assertIsNone(s.history[-1]['logical']);self.assertAlmostEqual(s.read()['outputs']['zz'],1)
        self.assertAlmostEqual(s.history[-1]['modules'][0]['purity'],.5)
    def test_validation_inputs_and_bounds(self):
        a=Architecture(example('Trainable rotation'))
        for inp in ({'bogus':0},{'signal':float('nan')},{'signal':True},{'signal':2},{'signal':'__import__(os)'}):
            with self.assertRaises(ValueError):a.evaluate(inp)
        d=copy.deepcopy(a.document);d.inputs['signal']['expression']='x+1'
        with self.assertRaises(ValueError):d.validate()
    def test_preparation_never_overwrites_live_state(self):
        d=blank(1);d.gates=[G('Z',(0,))];d.inputs={'prep':spec(.2,0,1,[dict(kind='preparation',node=d.node_ids[0],field='theta_pi')])};s=Architecture(d).session({'prep':.3});s.invoke({'prep':.3});saved=s.psi.copy()
        with self.assertRaises(ValueError):s.invoke({'prep':.4})
        np.testing.assert_array_equal(s.psi,saved);s.reset({'prep':.4});self.assertAlmostEqual(abs(s.psi[1])**2,math.sin(.2*math.pi)**2)
    def test_stop_reset_and_bounded_steps(self):
        s=Architecture(example('Circular memory')).session();s.queue();s.run(max_steps=2);self.assertEqual(s.index,2);s.stop();s.run();self.assertTrue(s.stopped);self.assertEqual(len(s.history),3);self.assertEqual(len(s.doc.gates),10)
        with self.assertRaises(ValueError):s.invoke()
        s.reset();self.assertEqual(s.index,0);self.assertEqual(len(s.history),1);self.assertFalse(s.stopped);s.invoke();self.assertEqual(s.index,10)
    def test_pause_boundary(self):
        s=Architecture(example('Circular memory')).session();s.queue();original=s.step
        def once():result=original();s.pause();return result
        with patch.object(s,'step',once):s.run()
        self.assertEqual(s.index,1);s.run();self.assertEqual(s.index,10)
    def test_budget_rejection_atomic(self):
        d=example('Circular memory');d.max_operations=12;d.max_invocations=2;s=Architecture(d).session();s.invoke();count=len(s.doc.gates)
        with self.assertRaises(ValueError):s.queue()
        self.assertEqual(len(s.doc.gates),count);self.assertEqual(len(s.invocations),1)
    def test_resource_rejection_before_state(self):
        d=blank(21);d.recording_profile='Selected';d.gates=[G('H',(0,))]
        with patch('numpy.zeros',side_effect=AssertionError('Allocation before guard')):
            with self.assertRaises(ValueError):Architecture(d).session()
        d=blank(7)
        with self.assertRaises(ValueError):Architecture(d).session()
        d.recording_profile='Selected';d.selected_modules=list(range(7));d.selected_pairs=[[0,0]]
        with self.assertRaises(ValueError):Architecture(d).session()
    def test_scoped_feedback_and_rng(self):
        a=Architecture(example('Repeated measurement feedback'));s=a.session();s.invoke();s.invoke()
        keys=[e['key'] for e in s.classical.events];self.assertEqual(len(keys),2);self.assertEqual(len(set(keys)),2)
        self.assertTrue(all(m['delivered'] for m in s.messages));self.assertGreaterEqual(s.model_time,6)
        r=a.session();r.invoke();r.invoke();np.testing.assert_array_equal(s.psi,r.psi);self.assertEqual(s.rng.bit_generator.state,r.rng.bit_generator.state)
    def test_previous_call_causality(self):
        d=blank(2);d.classical_links=[Link(0,1,5)];d.gates=[G('H',(0,)),G('Measure',(0,),key='m'),G('Send',(0,1),key='m')];d.forced_outcomes={'m':'1'};s=Architecture(d).session();s.invoke();self.assertFalse(s.messages[0]['delivered'])
        s.continue_operations([G('X',(1,),condition_key='previous.m',condition_value=1)])
        self.assertTrue(s.messages[0]['delivered']);self.assertGreater(s.history[-1]['wait_duration'],0);self.assertAlmostEqual(abs(s.psi[3])**2,1)
    def test_missing_communication_never_invents_bit(self):
        d=blank(2);d.gates=[G('H',(0,)),G('Measure',(0,),key='m')];s=Architecture(d).session();s.invoke();saved=s.psi.copy()
        with self.assertRaises(ValueError):s.continue_operations([G('X',(1,),condition_key='previous.m')])
        np.testing.assert_array_equal(saved,s.psi)
    def test_policy_progression_across_calls(self):
        d=blank(2)
        for i in range(3):d.add_connection('Gap',*d.node_ids,f'top.g{i}',f'top.g{i}')
        for n in d.node_ids:d.gap_policies[n]={'top':GapPolicy('Cyclic','top.g0','G')}
        d.gates=[G('CX',(0,1))];s=Architecture(d).session();states=[]
        for _ in range(3):s.invoke();states.append(s.routing.snapshot()[d.node_ids[0]]['top'])
        self.assertEqual(len(set(states)),3);self.assertEqual(states[-1],'top.g0');self.assertEqual(len(s.routing.transitions),6)
    def test_components_repeat_and_joint_interaction(self):
        d=example('Reusable Bell pairs');self.assertEqual(len(set(d.node_ids)),5);self.assertEqual(len(set(g.operation_id for g in d.gates)),4)
        s=Architecture(d).session();s.invoke(component='left');self.assertAlmostEqual(s.read()['outputs']['left_xx'],1);self.assertAlmostEqual(s.read()['outputs']['right_xx'],0);s.invoke(component='right');self.assertAlmostEqual(s.read()['outputs']['right_xx'],1)
        # Connect groups, then compare exact full state against the accepted operation adapter.
        d.add_connection('Core',d.node_ids[2],d.node_ids[3]);d.gates.append(G('Phase',(2,3),angle=.37));s=Architecture(d).session();s.invoke();rho=reduced(s.psi,5,(1,2));self.assertLess(float(np.trace(rho@rho).real),.99)
    def test_component_measurement_identity(self):
        c=capture(example('Repeated measurement feedback'),'feedback',example('Repeated measurement feedback').node_ids);d=instantiate(blank(1),c,'one');d=instantiate(d,c,'two');s=Architecture(d).session();s.invoke();self.assertEqual(len(set(e['key'] for e in s.classical.events)),2)
    def test_parameter_reload_fingerprint(self):
        a=Architecture(example('Trainable rotation'))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'params.json';a.save_parameters(path,{'rotation':.37});self.assertEqual(a.load_parameters(path),{'rotation':.37});d=copy.deepcopy(a.document);d.positions[0][0]+=2;self.assertEqual(Architecture(d).load_parameters(path),{'rotation':.37});d.seed+=1
            with self.assertRaises(ValueError):Architecture(d).load_parameters(path)
    def test_batch_sweep_bounds(self):
        from itertools import repeat
        a=Architecture(example('Trainable rotation'));b=a.batch([{'signal':x} for x in (.1,.2)]);self.assertEqual(len(b),2);self.assertEqual(len(a.sweep('rotation',[.1,.3])),2)
        for cases in ([],[{}]*65):
            with self.assertRaises(ValueError):a.batch(cases)
        with self.assertRaises(ValueError):a.batch(repeat({}))
        with self.assertRaises(ValueError):a.sweep('rotation',repeat(.1))
    def test_export_replay(self):
        s=Architecture(example('Circular memory')).session();s.invoke({'signal':.1});s.invoke({'signal':.3})
        with tempfile.TemporaryDirectory() as tmp:
            paths=s.export(Path(tmp)/'record.json');data=json.loads(paths[0].read_text());a=Architecture(ProgramDocument.from_external(data['program_definition']));r=a.session(data['initial_inputs'],data['initial_parameters'])
            for call in data['invocations']:r.invoke(call['inputs'],call['parameters'],call['component'])
            np.testing.assert_array_equal(s.psi,r.psi);self.assertEqual(s.rng.bit_generator.state,r.rng.bit_generator.state);self.assertTrue(paths[1].stat().st_size>0)
    def test_component_file_and_partial_capture(self):
        d=example('Reusable Bell pairs');c=capture(d,'leftonly',d.instances['left']['nodes'])
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'part.json';save_component(p,c);self.assertEqual(load_component(p),c)
        self.assertEqual(ProgramDocument.from_external(c['architecture']).qubits,2)

if __name__=='__main__':unittest.main(verbosity=2)
