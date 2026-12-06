import copy,csv,json,tempfile,unittest
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose
from lab.engine import Document,Gate,Session,example,rt,BACKENDS
from lab.experiment import compare_teleportation,export_full,ensemble
from lab.observations import physical_pair,logical_subset


class ObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.comparisons={b:compare_teleportation(example('Teleport corrected'),b) for b in BACKENDS}

    def test_bell_pair_and_connected_correlations(self):
        for backend in BACKENDS:
            s=Session(example('Bell'),backend)
            while s.index<len(s.doc.gates):s.step()
            pair=s.history[-1]['pairs'][0];bell=np.array([1,0,0,1])/np.sqrt(2)
            assert_allclose(pair['logical_density'],np.outer(bell,bell),atol=3e-13)
            for key,expected in [('XX',1),('YY',-1),('ZZ',1),('XY',0)]:
                self.assertAlmostEqual(pair['correlations'][key],expected,places=12)
                self.assertAlmostEqual(pair['connected'][key],expected,places=12)
            initial=s.history[0]['pairs'][0]
            self.assertAlmostEqual(initial['correlations']['ZZ'],1,places=12)
            self.assertAlmostEqual(initial['connected']['ZZ'],0,places=12)

    def test_pair_trace_keeps_other_shell_erasure(self):
        # Q1 erased, Q0/Q2 Bell. A global-code-only reduction would incorrectly vanish.
        v=rt.geometry().V
        a=(np.einsum('i,j,k->ijk',v[:,0],v[:,12],v[:,0])+np.einsum('i,j,k->ijk',v[:,6],v[:,12],v[:,6]))/np.sqrt(2)
        state=rt.State(a.reshape(-1,1,1),3);s=Session(Document(3,[],initial='000'),encoded_state=state)
        pairs={tuple(p['modules']):p for p in s.history[0]['pairs']}
        bell=np.array([1,0,0,1])/np.sqrt(2)
        assert_allclose(pairs[(0,2)]['logical_density'],np.outer(bell,bell),atol=2e-14)
        assert_allclose(pairs[(0,1)]['logical_density'],0,atol=1e-28)
        expected=np.zeros((3,3));expected[0,2]=expected[1,2]=.5
        assert_allclose(pairs[(0,1)]['joint_outcome_probabilities'],expected,atol=2e-14)
        self.assertAlmostEqual(s.history[0]['modules'][1]['p_erasure'],1,places=12)
        self.assertIsNone(s.history[0]['modules'][1]['purity_given_code'])

    def test_pairs_with_arbitrary_reference_auxiliary_and_mixture(self):
        rng=np.random.default_rng(2217)
        c=rng.normal(size=(8,216,2,2))+1j*rng.normal(size=(8,216,2,2));c/=np.linalg.norm(c)
        state=rt.encode(c,3);logical=np.einsum('larm,karm->lk',c,c.conj())
        for targets in ((0,1),(0,2),(1,2)):
            actual,sectors=physical_pair(state,targets)
            assert_allclose(actual,logical_subset(logical,3,targets),atol=2e-14)
            self.assertAlmostEqual(sectors.sum(),1,places=12)

    def test_all_branches_and_unconditional_local_invariance(self):
        for result in self.comparisons.values():
            target=result['branches']['corrected']['00']['snapshots'][0]['modules'][0]['logical_density']
            for name in ('corrected','uncorrected'):
                for branch,record in result['branches'][name].items():
                    end=record['snapshots'][-1]
                    self.assertAlmostEqual(end['branch_probability'],.25,places=12)
                    if name=='corrected':assert_allclose(end['modules'][2]['logical_density'],target,atol=3e-12)
                    prefix=result['branches']['uncorrected'][branch]['snapshots']
                    for a,b in zip(record['snapshots'],prefix):
                        assert_allclose(a['logical'],b['logical'],atol=3e-12)
                        for x,y in zip(a['pairs'],b['pairs']):assert_allclose(x['logical_density'],y['logical_density'],atol=3e-12)
                for boundary in range(2,7):
                    assert_allclose(result['ensembles'][name][boundary]['modules'][2]['logical_density'],np.eye(2)/2,atol=3e-12)
            assert_allclose(result['final_ensembles']['corrected']['modules'][2]['logical_density'],target,atol=3e-12)
            assert_allclose(result['final_ensembles']['uncorrected']['modules'][2]['logical_density'],np.eye(2)/2,atol=3e-12)
        for name in ('corrected','uncorrected'):
            for branch in ('00','01','10','11'):
                a=self.comparisons['Conventional']['branches'][name][branch]['snapshots']
                b=self.comparisons['TriOctagon']['branches'][name][branch]['snapshots']
                for x,y in zip(a,b):
                    for p,q in zip(x['pairs'],y['pairs']):assert_allclose(p['logical_density'],q['logical_density'],atol=3e-12)

    def test_observed_x_retention_is_conditional(self):
        hist=self.comparisons['TriOctagon']['branches']['uncorrected']['11']['snapshots']
        source=hist[0]['modules'][0]['bloch']
        first=hist[5]['modules'][2];second=hist[6]['modules'][2]
        assert_allclose(list(first['bloch'].values()),[-source['X'],0,0],atol=3e-12)
        assert_allclose(list(second['bloch'].values()),[-source['X'],source['Y'],-source['Z']],atol=3e-12)
        self.assertAlmostEqual(first['purity'],(1+source['X']**2)/2,places=12)
        self.assertAlmostEqual(second['purity'],1,places=12)

    def test_export_precision_chronology_csv_and_messages(self):
        d=example('Teleport corrected');d.branch='11';s=Session(d)
        while s.index<len(d.gates):s.step()
        with tempfile.TemporaryDirectory() as tmp:
            jp,cp=export_full(Path(tmp)/'full.json',d,s.history,comparison=self.comparisons['TriOctagon'])
            data=json.loads(jp.read_text(encoding='utf-8'));snaps=data['current']['snapshots']
            self.assertEqual([s['operation']['number'] for s in snaps],list(range(9)))
            self.assertEqual(snaps[5]['new_measurements'][0]['module'],0)
            self.assertEqual(snaps[6]['new_measurements'][0]['module'],1)
            for index,source,key in ((7,1,'relay'),(8,0,'source')):
                comm=snaps[index]['classical_communication']
                self.assertEqual(comm['source_module'],source);self.assertEqual(comm['key'],key);self.assertTrue(comm['correction_applied'])
            for saved,original in zip(snaps,s.history):
                for a,b in zip(saved['modules'],original['modules']):
                    self.assertEqual(a['p0'],b['p0']);self.assertEqual(a['bloch'],b['bloch'])
                p=saved['pairs'][0]['logical_density'];assert_allclose(np.array(p['real'])+1j*np.array(p['imag']),original['pairs'][0]['logical_density'],atol=0,rtol=0)
                self.assertGreaterEqual(saved['operation']['execution_seconds'],0)
            rows=list(csv.DictReader(cp.open(encoding='utf-8',newline='')))
            row=next(r for r in rows if r['record']=='Current' and r['operation']=='6' and r['row_type']=='module' and r['modules']=='2')
            self.assertEqual(float(row['bloch_y']),s.history[6]['modules'][2]['bloch']['Y'])
            self.assertTrue(any(r['row_type']=='ensemble module' for r in rows))

    def test_skipped_corrections_and_partial_record(self):
        d=example('Teleport corrected');d.branch='00';s=Session(d)
        s.step()
        with tempfile.TemporaryDirectory() as tmp:
            jp,_=export_full(Path(tmp)/'partial.json',d,s.history)
            data=json.loads(jp.read_text());self.assertFalse(data['current']['complete']);self.assertEqual(len(data['current']['snapshots']),2)
        record=self.comparisons['TriOctagon']['branches']['corrected']['00']
        for snap in record['snapshots'][-2:]:
            self.assertFalse(snap['operation']['executed']);self.assertEqual(snap['operation']['model_duration'],0)
        with self.assertRaises(ValueError):ensemble([[self.comparisons['TriOctagon']['branches']['corrected']['00']['snapshots'][-1]]],0)

    def test_noise_fields_and_single_module_export(self):
        d=Document(1,[Gate('Wait',(),duration=.3)],initial='+',noise='Broken symmetry',strength=.3)
        s=Session(d);s.step()
        self.assertEqual(s.history[-1]['pairs'],[])
        m=s.history[-1]['modules'][0]
        self.assertGreater(m['p_erasure'],1e-6);self.assertAlmostEqual(m['code_mass']+m['p_erasure'],1,places=12)
        self.assertGreater(m['purity_given_code'],m['purity'])
        with tempfile.TemporaryDirectory() as tmp:
            jp,_=export_full(Path(tmp)/'noise.json',d,s.history)
            data=json.loads(jp.read_text());self.assertEqual(data['current']['initial_settings']['noise'],'Broken symmetry')
