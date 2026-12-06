import copy,csv,itertools,json,tempfile,unittest
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose
from lab.network import *
from lab.experiment import export_full


class NetworkTests(unittest.TestCase):
    def test_transfer_three_to_six_retains_joint_state(self):
        for n in range(3,7):
            d=demonstration(DEMO_NAMES[0],n=n);s=execute_network(d);r=s.history[-1]
            assert_allclose(r['modules'][-1]['logical_density'],s.source_reference,atol=4e-12)
            self.assertEqual(s.rho.shape,(2**n,2**n));self.assertIsNone(s.state)
            self.assertAlmostEqual(r['logical_purity'],1,places=11)
            for m in r['modules'][:-1]:self.assertAlmostEqual(m['p0'],1,places=11)
    def test_all_teleportation_branches_and_ensembles(self):
        for name,bits,target in [('Teleportation',2,2),('Sequential teleportation',4,4),('Entanglement swapping',2,3)]:
            ensemble=np.zeros((4,4) if name=='Entanglement swapping' else (2,2),complex)
            for branch in itertools.product('01',repeat=bits):
                d=demonstration(name);keys=[g.key for g in d.gates if g.kind=='Measure'];d.forced_outcomes=dict(zip(keys,branch))
                s=execute_network(d);r=s.history[-1]
                if name=='Entanglement swapping':
                    pair=next(p for p in r['pairs'] if p['modules']==[0,3]);bell=np.array([1,0,0,1])/np.sqrt(2)
                    assert_allclose(pair['logical_density'],np.outer(bell,bell),atol=4e-12)
                else:assert_allclose(r['modules'][target]['logical_density'],s.source_reference,atol=4e-12)
                self.assertAlmostEqual(r['branch_probability'],2.**-bits,places=11)
                u=demonstration(name,'Uncorrected');u.forced_outcomes=d.forced_outcomes;un=execute_network(u).history[-1]
                value=next(p['logical_density'] for p in un['pairs'] if p['modules']==[0,3]) if name=='Entanglement swapping' else un['modules'][target]['logical_density']
                ensemble+=un['branch_probability']*value
            assert_allclose(ensemble,np.eye(len(ensemble))/len(ensemble),atol=4e-12)
    def test_swapping_two_independent_pairs_before_bridge(self):
        d=demonstration('Entanglement swapping');s=NetworkSession(d)
        for _ in range(4):s.step()
        r=s.history[-1];pairs={tuple(p['modules']):p for p in r['pairs']}
        self.assertAlmostEqual(pairs[(0,1)]['correlations']['XX'],1,places=12)
        self.assertAlmostEqual(pairs[(2,3)]['correlations']['XX'],1,places=12)
        assert_allclose(pairs[(0,3)]['logical_density'],np.eye(4)/4,atol=2e-13)
    def test_geometric_matches_logical_for_supported_networks(self):
        for name in ('Teleportation','Localized phase disturbance'):
            for branch in ('00','01','10','11') if name=='Teleportation' else ('',):
                d=demonstration(name);d.auxiliary='Random pure';d.forced_outcomes=dict(zip(('az','ax'),branch))
                a=execute_network(d,LOGICAL);b=execute_network(d,GEOMETRIC)
                for x,y in zip(a.history,b.history):
                    assert_allclose(x['logical'],y['logical'],atol=5e-12)
                    self.assertAlmostEqual(x['model_time'],y['model_time'],places=12)
                    self.assertLess(y['leakage'],1e-26)
        with self.assertRaises(ValueError):NetworkSession(demonstration('Sequential teleportation'),GEOMETRIC)
    def test_message_delays_are_local_and_explicit(self):
        d=NetworkDocument(3,[NetworkGate('Measure',(0,),key='m'),NetworkGate('Send',(0,1),key='m'),NetworkGate('H',(2,)),NetworkGate('Send',(1,2),key='m'),NetworkGate('X',(2,),condition_key='m',condition_value=0)],classical_links=[Link(0,1,5),Link(1,2,7)])
        s=execute_network(d);self.assertEqual(s.history[2]['model_time'],0)
        self.assertEqual(s.history[3]['model_time'],2)
        self.assertEqual(s.history[4]['model_time'],5)
        self.assertEqual(s.history[-1]['model_time'],13)
        events=s.history[-1]['network_events'];self.assertEqual([e['model_time'] for e in events if e['kind']=='arrival'],[5,12])
        self.assertEqual(s.history[4]['wait_duration'],3);self.assertEqual(s.history[5]['wait_duration'],7)
        assert_allclose(s.history[3]['logical'],s.history[4]['logical'],atol=0,rtol=0)
        bad=copy.deepcopy(d);bad.gates=[bad.gates[0],bad.gates[-1]]
        s=NetworkSession(bad);s.step();before=s.rho.copy()
        with self.assertRaises(ValueError):s.step()
        assert_allclose(s.rho,before,atol=0,rtol=0);self.assertEqual(len(s.history),2)
    def test_disconnected_controls_and_wrong_direction(self):
        good=execute_network(demonstration('Transfer through intermediates')).history[-1]
        bad=execute_network(demonstration('Transfer through intermediates','Disconnected quantum')).history[-1]
        self.assertGreater(good['destination_fidelity'],1-1e-11);self.assertLess(bad['destination_fidelity'],.9)
        self.assertTrue(any(e['kind']=='disconnected_control_skip' for e in bad['network_events']))
        d=demonstration('Teleportation','Disconnected classical');d.forced_outcomes={'az':'1','ax':'1'}
        bad=execute_network(d).history[-1];self.assertLess(bad['destination_fidelity'],.9)
        self.assertFalse(any(e['kind']=='arrival' for e in bad['network_events']))
        d.disconnected_control=False;s=NetworkSession(d)
        with self.assertRaises(ValueError):
            while s.index<len(d.gates):s.step()
        self.assertEqual(s.index,6)
    def test_disturbance_interference_no_artificial_damping(self):
        a=execute_network(demonstration('Localized phase disturbance')).history[-1]
        b=execute_network(demonstration('Localized phase disturbance','No disturbance')).history[-1]
        self.assertAlmostEqual(a['modules'][2]['p0'],np.cos(.35*np.pi/2)**2,places=12)
        self.assertAlmostEqual(b['modules'][2]['p0'],1,places=12)
        self.assertAlmostEqual(a['logical_purity'],1,places=12)
    def test_six_module_ghz_entanglement_is_not_factorized(self):
        s=execute_network(demonstration('Six-module GHZ'));rho=s.history[-1]['logical']
        self.assertAlmostEqual(abs(rho[0,-1]),.5,places=12)
        for m in s.history[-1]['modules']:self.assertAlmostEqual(m['purity'],.5,places=12)
        self.assertAlmostEqual(float(np.trace(rho@rho).real),1,places=12)
        self.assertEqual(len(s.history[-1]['pairs']),15)
    def test_export_network_topology_events_and_roundtrip(self):
        d=demonstration('Sequential teleportation');s=execute_network(d)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'network.json';d.save(p);self.assertEqual(d,NetworkDocument.load(p))
            jp,cp=export_full(Path(tmp)/'record.json',d,s.history);saved=json.loads(jp.read_text())
            self.assertEqual(saved['network']['quantum_links'],d.quantum_links)
            self.assertIn('link delays',saved['definitions']['time'])
            rows=list(csv.DictReader(cp.open(encoding='utf-8',newline='')))
            self.assertEqual(len([r for r in rows if r['event_kind']=='arrival']),6)
            self.assertTrue(all(x['observation_elapsed']>=x['observation_seconds'] for x in saved['current']['snapshots']))
            self.assertEqual(saved['current']['snapshots'][-1]['pending_messages'],0)
    def test_layout_and_validation(self):
        for n in range(3,7):
            for kind in ('Linear','Triangular','Ring'):
                pos=layout(n,kind);self.assertEqual(len(pos),n);self.assertEqual(len({tuple(x) for x in pos}),n)
        d=NetworkDocument();d.noise='Symmetric'
        with self.assertRaises(ValueError):d.validate()
        d=NetworkDocument();d.quantum_links=[[0,1],[1,0]]
        with self.assertRaises(ValueError):d.validate()
