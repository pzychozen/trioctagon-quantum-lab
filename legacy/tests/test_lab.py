import copy,json,unittest
import numpy as np
from numpy.testing import assert_allclose
import lab_core as lab

class LabTests(unittest.TestCase):
    def test_exact_recurrence(self):
        self.assertEqual([r['marked_probability'] for r in lab.exact_iterations()],['1/9','529/729','58081/59049','2283121/4782969'])
    def test_repeated_run_reset_and_phase_flip(self):
        doc=lab.build(marked=(1,2)); a=lab.run(doc); b=lab.run(doc)
        self.assertEqual(a['state_re_im'],b['state_re_im'])
        reset=lab.run(doc,end=0); self.assertEqual(reset['logical_probabilities'],[1.0]+[0.0]*8)
        stages=doc['description']['steps']
        before=lab.run(doc,end=stages[0]['end']); after=lab.run(doc,end=stages[1]['end'])
        assert_allclose(before['logical_probabilities'],after['logical_probabilities'],atol=1e-14)
        self.assertGreater(np.linalg.norm(np.array(before['state_re_im'])-np.array(after['state_re_im'])),.5)
    def test_seeded_sampling(self):
        result=lab.run(lab.build()); original=copy.deepcopy(result)
        a=lab.sample(result,1000,42); b=lab.sample(result,1000,42)
        self.assertEqual(a,b); self.assertEqual(sum(a['counts'].values()),1000); self.assertEqual(original,result)
        self.assertIn('sampler_divisor',a)
    def test_invalid_sampling(self):
        r=lab.run(lab.build())
        for shots in [0,-1,10001,True,1.5,'10']:
            with self.assertRaises(ValueError): lab.sample(r,shots,1)
        for seed in [-1,2**32,True,1.2]:
            with self.assertRaises(ValueError): lab.sample(r,10,seed)
        for domain in ['sites','unknown']:
            with self.assertRaises(ValueError): lab.sample(r,10,1,domain)
        r['logical_probabilities'][0]=.5
        with self.assertRaises(ValueError): lab.sample(r,10,1)
    def test_encoded_complement_measurement(self):
        doc=lab.build(backend='encoded',iterations=0); sim=lab.QK3.RegisterSimulator(2,'encoded')
        x=np.zeros(324,complex); x[0]=1
        doc['initial_state_re_im']=lab.pairs(x); doc['circuit']=lab.Circuit().to_dict()
        r=lab.run(doc); measurement=lab.sample(r,1000,42)
        self.assertGreater(r['complementary_weight'],.9); self.assertGreater(measurement['counts']['complement'],800)
        self.assertAlmostEqual(sum(r['logical_probabilities'])+r['complementary_weight'],1)
        sites=lab.sample(r,1000,42,'sites'); self.assertEqual(sites['counts']['00,00'],1000)
    def test_document_roundtrip_full_partial_and_inverse(self):
        doc=lab.build(backend='encoded')
        for kwargs in [{},{'end':2},{'inverse':True}]:
            result=lab.run(doc,**kwargs)
            restored,_,_=lab.validate_document(lab.parse_json(json.dumps(result)))
            replay=lab.run(restored)
            assert_allclose(replay['state_re_im'],result['state_re_im'],atol=1e-13)
    def test_raw_qk3_schema_and_limits(self):
        doc=lab.build(); raw=doc['circuit']
        with self.assertRaises(ValueError): lab.validate_document(raw)
        validated,_,_=lab.validate_document(raw,'logical',2)
        assert_allclose(lab.run(validated)['state_re_im'],lab.run(doc)['state_re_im'])
        for change in ['count','angle','endpoint','kind']:
            invalid=copy.deepcopy(doc)
            if change=='count': invalid['circuit']['operations']*=1001
            if change=='angle': invalid['circuit']['operations'][0]['pulse']['alpha']=1e100
            if change=='endpoint': invalid['circuit']['operations'][0]['register']=7
            if change=='kind': invalid['circuit']['operations'][0]={'kind':'exec','code':'raise RuntimeError()'}
            with self.assertRaises(ValueError): lab.validate_document(invalid)
    def test_invalid_json_and_structures(self):
        for data in ['{"x":1,"x":2}','{"x":NaN}','{"x":Infinity}','[]'*100, '['*2000, ' '*lab.MAX_BYTES+'{}']:
            with self.assertRaises(ValueError): lab.parse_json(data)
        for doc in [None,{},[],{'schema':'qk4.result/1','experiment':None}]:
            with self.assertRaises(ValueError): lab.validate_document(doc)
    def test_backend_state_and_register_rejections(self):
        doc=lab.build()
        with self.assertRaises(ValueError): lab.validate_document(doc,'encoded',2)
        with self.assertRaises(ValueError): lab.validate_document(doc,'logical',3)
        with self.assertRaises(ValueError): lab.build('ghz','encoded')
        for state in [[[1,0]]*3,[[0,0]]*9,[[float('nan'),0]]+[[0,0]]*8,[[2,0]]+[[0,0]]*8]:
            bad=copy.deepcopy(doc); bad['initial_state_re_im']=state
            with self.assertRaises(ValueError): lab.validate_document(bad)
    def test_phase_zero_handling_preserves_values(self):
        r=lab.run(lab.build(),end=0)
        self.assertEqual(r['logical_phases'][1:], [None]*8)
        self.assertEqual(r['logical_amplitudes_re_im'][1:],[ [0.0,0.0] ]*8)
    def test_bell_ghz_reference_fixtures(self):
        from qk4_sources import REPO_ROOT
        old=json.loads((REPO_ROOT/'research/QK3/evidence/run_03/ENTANGLEMENT.json').read_bytes())
        for demo,mode,key in [('bell','logical','logical_pair'),('bell','encoded','encoded_pair'),('ghz','logical','logical_three')]:
            r=lab.run(lab.build(demo,mode)); assert_allclose(r['state_re_im'],old[key]['amplitudes_re_im'],atol=1e-10,rtol=0)
            self.assertLess(lab.run(lab.build(demo,mode),inverse=True)['inverse_return_error'],5e-12)
    def test_no_dense_gate_or_optional_runtime(self):
        from unittest.mock import patch
        with patch('numpy.kron',side_effect=AssertionError('Dense gate attempted')):
            r=lab.run(lab.build('bell','encoded'))
        self.assertAlmostEqual(r['norm_squared'],1)

if __name__=='__main__': unittest.main(verbosity=2)
