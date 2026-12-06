import copy,json,math,tempfile,unittest
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose
from lab.engine import *

class EngineTests(unittest.TestCase):
    def test_complete_examples_against_independent_answers(self):
        for name in ('Bell','GHZ','Entanglement reversal','Grover 00','Grover 01','Grover 10','Grover 11'):
            with self.subTest(name=name):
                d=example(name);c=compare(d);v=np.zeros(2**d.qubits)
                if name in ('Bell','GHZ'):v[[0,-1]]=1/np.sqrt(2)
                elif name.startswith('Grover'):v[int(name[-2:],2)]=1
                else:v[0]=1
                target=np.outer(v,v)
                for k in ('conventional','trioctagon'):assert_allclose(c[k]['logical'],target,atol=3e-12)
                self.assertLess(c['max_entry_error'],3e-12)
    def test_every_editor_gate_and_nonadjacent_targets(self):
        rng=np.random.default_rng(981)
        gates=[Gate(k,(2,0) if k in ('CX','CZ','Phase') else () if k=='Wait' else (1,),rng.uniform(-2,2),.7) for k in KINDS]
        d=Document(3,gates,initial='+++');c=compare(d)
        self.assertLess(c['max_entry_error'],2e-12)
    def test_symmetric_noise_and_mixed_auxiliary_whole_circuit(self):
        for aux in AUXILIARIES:
            d=example('Bell');d.auxiliary=aux;d.noise='Symmetric';d.strength=.7
            s=Session(d)
            while s.index<len(d.gates):
                r=s.step();self.assertGreater(r['fidelity'],1-2e-11);self.assertLess(abs(r['leakage']),2e-11)
            c=compare(d);self.assertLess(c['max_entry_error'],2e-11)
    def test_negative_noise_is_not_hidden(self):
        d=example('Bell');d.noise='Broken symmetry';d.strength=.8
        r=run(d);self.assertGreater(r['leakage'],.01);self.assertLess(r['fidelity'],.99)
        self.assertAlmostEqual(np.trace(r['logical']).real+r['leakage'],1,places=12)
    def test_correlated_reference_and_arbitrary_auxiliary(self):
        rng=np.random.default_rng(49);c=rng.normal(size=(4,36,2,3))+1j*rng.normal(size=(4,36,2,3));c/=np.linalg.norm(c)
        d=example('Bell');d.noise='Symmetric';d.strength=.4
        state=rt.encode(c,2);s=Session(d,encoded_state=state);start=rt.decode(state)['logical']
        while s.index<len(d.gates):s.step()
        assert_allclose(rt.decode(s.state)['logical'],rt.logical_execute(start,d.circuit()),atol=2e-12)
        gauge=rng.normal(size=36)+1j*rng.normal(size=36);gauge/=np.linalg.norm(gauge)
        self.assertGreater(run(d,gauge=np.outer(gauge,gauge.conj()))['fidelity'],1-2e-11)
    def test_initial_leakage_not_postselected(self):
        d=Document(1,[Gate('Rx',(0,),.3)],initial='0')
        code=rt.initialize([1,0],1);outside=rt.geometry().V[:,12,None,None]
        state=rt.State(np.concatenate([np.sqrt(.8)*code.amplitudes,np.sqrt(.2)*outside],axis=2),1)
        r=run(d,encoded_state=state);self.assertAlmostEqual(r['leakage'],.2,places=12)
        self.assertAlmostEqual(np.trace(r['logical']).real,.8,places=12)
        self.assertAlmostEqual(r['fidelity'],.8,places=12)
    def test_roundtrip_and_rejections(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'c.json';d=example('Grover 10');d.save(p)
            self.assertEqual(Document.load(p),d)
            p.write_text('{"schema":"foreign"}')
            with self.assertRaises(ValueError):Document.load(p)
        for gate in [Gate('H',(8,)),Gate('CX',(1,1)),Gate('Rx',(0,),float('nan')),Gate('Wait',(),0,0),Gate('unknown',(0,))]:
            with self.assertRaises(ValueError):gate.compile(2)
        d=example('GHZ');d.noise='Symmetric'
        with self.assertRaises(ValueError):run(d)
    def test_site_marginals_and_phase_semantics(self):
        r=run(example('Bell'))
        for m in r['sites']:
            self.assertAlmostEqual(np.trace(m).real,1,places=12);self.assertGreater(np.linalg.eigvalsh(m).min(),-1e-12)
        self.assertIsNone(r['physical_amplitudes'])
        d=Document(1,[Gate('H',(0,))],initial='0');self.assertIsNotNone(run(d)['physical_amplitudes'])
    def test_import_and_preserved_sources(self):
        # QK26 distributes a documented exact subset; all 659 remain private.
        catalog=json.loads((ROOT/'provenance/PRESERVED_INPUTS.json').read_text())
        self.assertEqual(verify_sources(True),len(catalog['files']))
        self.assertEqual(catalog['full_private_authority_count'],659)
        self.assertEqual(Path(rt.__file__).resolve(),SOURCE/'qk20/runtime.py')
        self.assertEqual(rt.geometry().data['source_commit'],'83a7c0f5e21e1314a7fcf542dafebd2556433ff7')
    def test_geometry_display_identity(self):
        record=json.loads((ROOT/'provenance/GEOMETRY_DISPLAY_VERIFICATION.json').read_text())
        coords=ROOT/'lab/coordinates.json'
        self.assertEqual(hashlib.sha256(coords.read_bytes()).hexdigest(),record['numeric_coordinate_sha256'])
        self.assertEqual(json.loads(coords.read_text())['labels'],list(range(18)))
        self.assertEqual(record['maximum_coordinate_error'],0)
        self.assertTrue(record['owner_gap_pairs_exact'])
    def test_conventional_is_explicit_ideal_reference(self):
        d=example('Bell');d.noise='Broken symmetry';d.strength=1.
        r=run(d,'Conventional');self.assertEqual(r['sites'],[]);self.assertEqual(r['noise_kind'],'Off');self.assertGreater(r['fidelity'],1-1e-12)

if __name__=='__main__':unittest.main()
