import copy,tempfile,unittest
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose
from lab.engine import *
from lab.instruments import *

class QK22Tests(unittest.TestCase):
    def test_arbitrary_inputs_all_branches_both_backends(self):
        rng=np.random.default_rng(2201)
        inputs=[(0.,0.),(1.,0.),(.5,0.),(.5,1.),(.5,.5),(.5,-.5)]+[(float(rng.random()),float(rng.uniform(-2,2))) for _ in range(12)]
        for backend in BACKENDS:
            for theta,phi in inputs:
                d=example('Teleport corrected');d.input_theta=theta;d.input_phi=phi
                psi=np.array([np.cos(theta*np.pi/2),np.exp(1j*phi*np.pi)*np.sin(theta*np.pi/2)])
                for branch in ('00','01','10','11'):
                    d.branch=branch;s=Session(d,backend)
                    while s.index<len(d.gates):s.step()
                    assert_allclose(s.snapshot()['local_logical'][2],np.outer(psi,psi.conj()),atol=3e-12)
                    self.assertAlmostEqual(s.classical.branch_probability,.25,places=12)
                    self.assertEqual(len(s.classical.events),2)
    def test_external_reference_and_auxiliary_correlations(self):
        rng=np.random.default_rng(2202);c=np.zeros((8,216,2,2),complex)
        c[0]=rng.normal(size=(216,2,2))+1j*rng.normal(size=(216,2,2));c[4]=rng.normal(size=(216,2,2))+1j*rng.normal(size=(216,2,2));c/=np.linalg.norm(c)
        initial=rt.encode(c,3);expected=physical_reduction(initial,0)
        # Also a genuinely entangled external-reference Bell state with a fixed gauge.
        bell=np.zeros((8,216,2,1),complex);bell[0,0,0,0]=1/np.sqrt(2);bell[4,0,1,0]=1/np.sqrt(2)
        for state in (initial,rt.encode(bell,3)):
            expected=physical_reduction(state,0)
            for branch in ('00','01','10','11'):
                d=example('Teleport corrected');d.branch=branch;s=Session(d,encoded_state=state)
                while s.index<len(d.gates):s.step()
                assert_allclose(physical_reduction(s.state,2),expected,atol=4e-12)
                self.assertAlmostEqual(s.snapshot()['destination_fidelity'],1,places=10)
    def test_uncorrected_ensemble_and_branch_negative(self):
        outputs=[];fids=[]
        for branch in ('00','01','10','11'):
            d=example('Teleport uncorrected');d.branch=branch;r=run(d)
            outputs.append(r['local_logical'][2]*r['branch_probability']);fids.append(r['destination_fidelity'])
        assert_allclose(sum(outputs),np.eye(2)/2,atol=2e-12)
        self.assertLess(min(fids),.8);self.assertAlmostEqual(fids[0],1,places=12)
    def test_erasure_is_retained_and_corrections_do_not_guess(self):
        d=example('Teleport corrected');s=Session(d)
        tail=rt.initialize([1,0,0,0],2).amplitudes[:,0,0]
        outside=np.kron(rt.geometry().V[:,12],tail)[:,None,None]
        state=rt.State(np.concatenate([np.sqrt(.8)*s.state.amplitudes,np.sqrt(.2)*outside],axis=2),3)
        s=Session(d,encoded_state=state,forced_outcomes={'source':'E'})
        while s.index<len(d.gates):s.step()
        r=s.snapshot();self.assertTrue(r['erasure_event']);self.assertEqual(r['classical']['source'],'E')
        self.assertAlmostEqual(r['measurements'][0]['probabilities']['E'],.2,places=12)
        self.assertTrue(r['skipped']);self.assertAlmostEqual(r['local_erasure'][0],1,places=12)
        self.assertGreater(r['branch_probability'],0)
    def test_instrument_projectors_and_no_reference_signal(self):
        ps=projectors(True);assert_allclose(sum(ps.values()),np.eye(18),atol=1e-15)
        for a,p in ps.items():
            assert_allclose(p@p,p,atol=1e-15)
            for b,q in ps.items():
                if a!=b:assert_allclose(p@q,0,atol=1e-15)
        with self.assertRaises(ValueError):choose({'0':1.,'1':0.},np.random.default_rng(1),'1')
    def test_stable_erasure_and_raw_roundoff(self):
        s=Session(example('Bell'));r=s.snapshot()
        # Cancellation can have either sign (or be exactly zero) across BLAS platforms.
        self.assertTrue(all(np.isfinite(x) and abs(x)<1e-12 for x in r['raw_local_erasure']))
        assert_allclose(r['raw_local_erasure'],r['local_erasure'],atol=1e-12,rtol=0)
        self.assertTrue(all(0<=x<1e-28 for x in r['local_erasure']))
        self.assertLess(r['leakage'],1e-28)
    def test_mirrored_states_operations_and_noise(self):
        rng=np.random.default_rng(2203);d=Document(2,[Gate('Rx',(0,),.3),Gate('Ry',(1,),-.6),Gate('Rz',(0,),.43),Gate('Phase',(0,1),.7)],initial='++')
        a=Session(d).state;n=2;F=rt.geometry().F
        b=rt.State(rt.apply(rt.apply(a.amplitudes,F,(0,),n,18),F,(1,),n,18),n)
        mirror=copy.deepcopy(d)
        for g in mirror.gates:
            if g.kind in ('Ry','Rz'):g.angle=-g.angle
        sa=Session(d,encoded_state=a);sb=Session(mirror,encoded_state=b)
        # Arbitrary field and its physically reflected version, under broken symmetry.
        terms=noise_terms(Document(2,[],noise='Broken symmetry',strength=.2))
        sa.hnoise=rt.local_noise(terms,2);sb.hnoise=rt.local_noise([F@h@F for h in terms],2)
        sa.doc.noise=sb.doc.noise='Broken symmetry'
        while sa.index<len(d.gates):
            sa.step();sb.step();expected=rt.apply(rt.apply(sa.state.amplitudes,F,(0,),n,18),F,(1,),n,18)
            assert_allclose(sb.state.amplitudes,expected,atol=3e-12)
        matched=Session(Document(2,[],initial='++',auxiliary='Matched uniform')).snapshot()
        self.assertLess(max(matched['state_mirror_distance']),1e-12)
        assert_allclose(matched['sites'][0],matched['sites'][1],atol=1e-14)
    def test_noise_comparison_matches_inputs_and_actual_norms(self):
        d=storage_document(4,.3,'Symmetric');runs=compare_histories(d)
        for mode,h in runs.items():
            for a,b in zip(h[0]['sites'],runs['Off'][0]['sites']):assert_allclose(a,b,atol=0)
            if mode!='Off':
                for row in h[-1]['noise_fields']:self.assertAlmostEqual(row['applied_norm'],d.strength,places=12)
        for a,b in zip(runs['Symmetric'][-1]['noise_fields'],runs['Broken symmetry'][-1]['noise_fields']):
            self.assertEqual(a['raw_norm'],b['raw_norm']);self.assertEqual(a['averaged_norm'],b['averaged_norm'])
        self.assertLess(runs['Symmetric'][-1]['symmetry_breaking'],1e-12)
        self.assertGreater(runs['Broken symmetry'][-1]['symmetry_breaking'],.01)
    def test_pulse_then_freeze_has_no_artificial_recovery(self):
        d=storage_document(10,.7,'Broken symmetry',True);s=Session(d)
        while s.index<len(d.gates):s.step()
        for snap in s.history[2:]:
            assert_allclose(snap['sites'],s.history[1]['sites'],atol=1e-14)
            self.assertEqual(snap['noise_strength'],0)
        self.assertGreater(s.history[1]['leakage'],1e-5)
        self.assertEqual(s.history[-1]['index'],10);self.assertAlmostEqual(s.history[-1]['model_time'],7)
    def test_history_copy_and_adaptive_roundtrip(self):
        d=example('Teleport corrected');d.branch='10';s=Session(d);r=s.step();r['sites'][0][:]=0
        self.assertGreater(np.trace(s.history[1]['sites'][0]).real,.99)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'c.json';d.save(p);self.assertEqual(Document.load(p),d)
        with self.assertRaises(ValueError):d.circuit()
        bad=Document(gates=[Gate('X',(0,),condition_key='missing')])
        with self.assertRaises(ValueError):bad.validate()
