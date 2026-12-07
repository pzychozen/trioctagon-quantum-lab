from pathlib import Path
import copy,json,sys,tempfile,unittest
import numpy as np
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
from lab import recovery as r
from lab.engine import rt,jsonable
from lab.network import NetworkGate as Gate,PURE,GEOMETRIC
from lab.program_examples import blank,spec
from lab.research_quantization import prepare,ANGLE_FIELDS
from lab.gate_catalog import ANGLE_GATES,arity
from quantum_network import Architecture
from lab.replay import verify_record,record_session,compare

class RecoveryTests(unittest.TestCase):
    def test_channel_and_comparator_across_angles_states_sites(self):
        for reference in (False,True):
            for i,theta in enumerate((-.7,0.,1e-12,.25,.5,1.)):
                for vertex in (0,5,17):
                    with self.subTest(reference=reference,angle_index=i,vertex=vertex):
                        s=r.Settings(theta_pi=theta,reference=reference,vertex=vertex,input_theta_pi=.37,input_phi_pi=.23)
                        result=r.run(s)
                        for case,data in result['cases'].items():
                            self.assertLess(data['max_entry_difference'],3e-13)
                            for backend in ('geometric','conventional'):
                                out=data[backend]
                                for snap in out['snapshots']:
                                    self.assertAlmostEqual(snap['norm'],1,places=12)
                                    self.assertGreaterEqual(np.linalg.eigvalsh(snap['logical_density']).min(),-1e-12)
                                    self.assertGreaterEqual(np.linalg.eigvalsh(snap['erasure_reference_density']).min(),-1e-12)
                                if out['branches']:
                                    self.assertAlmostEqual(sum(b['probability'] for b in out['branches']),1,places=12)
                                    np.testing.assert_allclose(sum(b['weighted']['logical_density'] for b in out['branches']),out['final']['logical_density'],atol=2e-13)
                        self.assertAlmostEqual(result['cases']['Correct record']['geometric']['final']['input_overlap'],1,places=12)
                        if reference:self.assertAlmostEqual(result['cases']['Ignored record']['geometric']['final']['input_overlap'],np.cos(theta*np.pi)**2,places=12)

    def test_wrong_measurement_destroys_shared_coherence_and_leakage_remains(self):
        for reference in (False,True):
            data=r.run(r.Settings(reference=reference))['cases']
            self.assertAlmostEqual(data['Wrong Y measurement']['geometric']['final']['input_overlap'],.5,places=12)
            self.assertAlmostEqual(data['Leakage control']['geometric']['final']['modules'][0]['p_erasure'],2/9 if reference else 4/9,places=12)
            self.assertLess(data['Leakage control']['geometric']['final']['input_overlap'],.8)
        # Independent analytic channel on a Bell state, not only populations.
        d=r.run(r.Settings(reference=True))['cases'];phi=np.eye(2).ravel()/np.sqrt(2)
        expected=np.diag([.5,0,0,.5]);np.testing.assert_allclose(d['Wrong Y measurement']['geometric']['final']['logical_density'],expected,atol=2e-13)
        np.testing.assert_allclose(d['Correct record']['geometric']['final']['logical_density'],np.outer(phi,phi),atol=2e-13)

    def test_leakage_control_zero_phase_and_unoccupied_site(self):
        a=r.run(r.Settings(leakage_pi=0))['cases']['Leakage control']['geometric']['final']
        self.assertAlmostEqual(a['input_overlap'],1,places=12)
        # A site outside the populated flag support does not cause leakage.
        E=rt.geometry().E;unused=next(i for i in range(18) if np.linalg.norm(E[i,[0,1,6,7]])==0)
        b=r.run(r.Settings(vertex=unused))['cases']['Leakage control']['geometric']['final']
        self.assertAlmostEqual(b['modules'][0]['p_erasure'],0,places=12)

    def test_save_export_replay_rejects_corruption_and_source_changes(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'settings.json';s=r.Settings(reference=True,input_phi_pi=.23)
            r.save_settings(p,s);self.assertEqual(r.load_settings(p),s)
            out=Path(t)/'record.json';_,csv=r.export(out,r.run(s));self.assertTrue(csv.exists());self.assertTrue(r.verify_record(out)['passed'])
            original=json.loads(out.read_text())
            self.assertIn('lab/replay.py',original['source_identity']);self.assertIn('lab/computing/storage.py',original['source_identity'])
            for modify in (lambda d:d['settings'].update(theta_pi=.17),lambda d:d['source_identity'].update({'lab/recovery.py':'0'*64}),lambda d:d['cases']['Correct record']['geometric']['branches'][0]['conditional'].update(input_overlap=.123)):
                d=copy.deepcopy(original);modify(d);out.write_text(json.dumps(d))
                with self.assertRaises(ValueError):r.verify_record(out)
            p.write_text('{"schema":0,"schema":1}')
            with self.assertRaises(ValueError):r.load_settings(p)
        for kwargs in ({'theta_pi':float('nan')},{'vertex':18},{'reference':1},{'input_theta_pi':-1}):
            with self.assertRaises(ValueError):r.Settings(**kwargs).validate()

class QuantizationTests(unittest.TestCase):
    def document(self,kind):
        n=max(1,arity(kind));d=blank(n,kind);d.initial='+'*n
        if n==2:d.add_connection('Basic',*d.node_ids)
        d.gates=[Gate(kind,tuple(range(n)),angle=.37,phi=.26 if kind=='U' else 0.,lam=-.18 if kind=='U' else 0.)];return d.validate()

    def test_all_declared_angles_rounded_before_compilation_and_replay(self):
        self.assertEqual(set(ANGLE_FIELDS),set(ANGLE_GATES))
        for kind in ANGLE_GATES:
            with self.subTest(gate=kind):
                d=self.document(kind);original=copy.deepcopy(d)
                q,_,_,meta=prepare(d,config={'angles':{'step':.25}})
                self.assertEqual(d,original);self.assertEqual(q.gates[0].angle,.25)
                if kind=='U':self.assertEqual((q.gates[0].phi,q.gates[0].lam),(.25,-.25))
                self.assertEqual(meta['contract'],'declared-gate-parameters-v2')
                angles=[v for v in meta['operation_values'] if v['domain']=='angles'];self.assertEqual(len(angles),3 if kind=='U' else 1)
                # Independent explicit rounded gate compared across logical/geometry.
                expected=copy.deepcopy(d);expected.gates[0].angle=.25
                if kind=='U':expected.gates[0].phi=.25;expected.gates[0].lam=-.25
                a=Architecture(q).session(backend=PURE);a.run();b=Architecture(expected).session(backend=GEOMETRIC);b.run()
                np.testing.assert_allclose(a.history[-1]['logical'],b.history[-1]['logical'],atol=2e-12)
                self.assertTrue(verify_record(record_session(a))['passed'])

    def test_fixed_gates_matrices_bindings_and_inverse_contract(self):
        for kind in ('H','S','T','CH'):
            d=self.document(kind);q,_,_,meta=prepare(d,config={'angles':{'step':.3}})
            self.assertFalse(any(v['domain']=='angles' for v in meta['operation_values']))
            self.assertEqual(q.gates[0],d.gates[0])
        d=self.document('U');op=d.gates[0].operation_id
        d.inputs={'x':spec(.37,-1,1,[dict(kind='angle',operation=op)])}
        q,_,_,m=prepare(d,{'x':.38},config={'inputs':{'step':.1},'angles':{'step':.25}})
        self.assertEqual(m['effective_inputs']['x'],.4);self.assertEqual(q.gates[0].angle,.5)
        q.gates[0].adjoint=True;u=np.eye(2,dtype=complex)
        for g in (prepare(d,{'x':.38},config={'inputs':{'step':.1},'angles':{'step':.25}})[0].gates[0],q.gates[0]):
            for op in g.compile(1):u=rt.ideal_step(u,op,1,logical=True)
        np.testing.assert_allclose(u,np.eye(2),atol=2e-13)
        d=blank(1,'Custom');d.gates=[Gate('Custom',(0,),matrix=[[[1,0],[0,0]],[[0,0],[0,1]]])];d.validate()
        q,_,_,_=prepare(d,config={'angles':{'step':.3}});self.assertEqual(q.gates[0].matrix,d.gates[0].matrix)

    def test_numerical_replay_tolerance_does_not_weaken_exact_metadata(self):
        compare({'sector':2,'sv':1e-4},{'sector':2,'sv':1e-4+8.67e-19})
        for changed in ({'sector':3,'sv':1e-4},{'sector':2,'sv':1e-3},{'sector':2,'sv':float('nan')}):
            with self.assertRaises(ValueError):compare({'sector':2,'sv':1e-4},changed)

if __name__=='__main__':unittest.main()
