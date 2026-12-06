import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose
from lab.scene import SceneDocument,spatial_layout,rotation_matrix
from lab.network import NetworkDocument,NetworkGate,NetworkSession,demonstration,Link,LOGICAL
from lab.network_interfaces import communication_delay

class SceneTests(unittest.TestCase):
    def test_saved_ids_survive_middle_deletion_and_remap(self):
        d=SceneDocument.from_network(demonstration('Sequential teleportation'));d.delete_nodes([1])
        self.assertEqual(d.node_ids,['node-0','node-2','node-3','node-4']);d.validate()
        self.assertFalse(any(g.condition_key=='ax' or g.key=='ax' for g in d.gates if g.kind in ('Send','Await') or g.condition_key))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'scene.json';d.save(p);self.assertEqual(d,SceneDocument.load(p))
            data=json.loads(p.read_text());self.assertTrue(all(isinstance(t,str) for g in data['schedule'] for t in g['targets']))
    def test_duplicate_is_configuration_not_runtime_cloning(self):
        d=SceneDocument.from_network(NetworkDocument(initial='source'));d.positions[0]=[1,2,3];d.rotations[0]=[30,40,50]
        new=d.duplicate_node(0);d.validate()
        self.assertEqual(d.rotations[-1],d.rotations[0]);self.assertEqual(d.initial_states[new],dict(theta_pi=d.input_theta,phi_pi=d.input_phi))
        self.assertFalse(any(d.qubits-1 in x for x in d.quantum_links))
        self.assertEqual(d.gates,[])
    def test_poses_do_not_change_gate_dynamics(self):
        a=SceneDocument.from_network(demonstration('Teleportation'));a.forced_outcomes={'az':'1','ax':'0'}
        b=copy.deepcopy(a);b.positions=[[100,-30,8],[-5,12,29],[.1,55,-80]];b.rotations=[[15,16,17],[180,42,97],[77,88,12]]
        sa=NetworkSession(a);sb=NetworkSession(b)
        while sa.index<len(a.gates):sa.step();sb.step()
        for x,y in zip(sa.history,sb.history):assert_allclose(x['logical'],y['logical'],atol=0,rtol=0);self.assertEqual(x['model_time'],y['model_time'])
    def test_explicit_distance_rule_and_frozen_positions(self):
        d=SceneDocument.from_network(NetworkDocument(gates=[NetworkGate('Measure',(0,),key='m'),NetworkGate('Send',(0,1),key='m'),NetworkGate('Await',(1,),key='m')]))
        d.positions[0]=[0,0,0];d.positions[1]=[3,4,12];d.classical_links=[Link(0,1,999,'distance/speed',2)]
        self.assertAlmostEqual(communication_delay(d.classical_links[0],d.positions),6.5)
        s=NetworkSession(d);d.positions[1]=[0,0,0]
        while s.index<len(s.doc.gates):s.step()
        self.assertEqual(s.history[-1]['model_time'],6.5)
        d.classical_links[0].rule='fixed';self.assertEqual(communication_delay(d.classical_links[0],d.positions),999)
    def test_arbitrary_local_initial_state_and_full_purity(self):
        d=SceneDocument.from_network(NetworkDocument());d.initial_states={'node-1':dict(theta_pi=.5,phi_pi=.5)}
        s=NetworkSession(d);m=s.history[0]['modules'][1]
        assert_allclose(list(m['bloch'].values()),[0,1,0],atol=1e-14)
        self.assertAlmostEqual(s.history[0]['logical_purity'],1,places=12)
    def test_large_scene_saved_without_quantum_allocation(self):
        d=SceneDocument.from_network(NetworkDocument())
        while d.qubits<64:d.duplicate_node(0)
        d.validate()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'large.json';d.save(p);self.assertEqual(SceneDocument.load(p),d)
        with self.assertRaises(ValueError):NetworkSession(d)
        with self.assertRaises(ValueError):d.duplicate_node(0)
    def test_future_unit_and_rule_require_adapter(self):
        d=SceneDocument.from_network(NetworkDocument());d.node_types[0]='future.custom-unit';d.parameters={'node-0':{'trainable':False}}
        d.validate()
        with self.assertRaisesRegex(ValueError,'unregistered'):NetworkSession(d)
        d.node_types[0]='trioctagon.qubit';d.quantum_rule='future-distance-coupling'
        with self.assertRaisesRegex(ValueError,'Unsupported quantum'):NetworkSession(d)
    def test_groups_are_acyclic_and_rotation_is_display_rigid(self):
        d=SceneDocument.from_network(NetworkDocument());d.groups=[dict(id='a',name='A',parent=None,members=['node-0']),dict(id='b',name='B',parent='a',members=['node-1'])];d.validate()
        d.groups[0]['parent']='b'
        with self.assertRaises(ValueError):d.validate()
        r=rotation_matrix([21,-47,101]);assert_allclose(r@r.T,np.eye(3),atol=1e-15);self.assertAlmostEqual(np.linalg.det(r),1,places=12)
        for n in range(3,7):
            for kind in ('Linear','Triangular','Ring'):
                positions=spatial_layout(n,kind);self.assertEqual(np.shape(positions),(n,3));self.assertEqual(len({tuple(x) for x in positions}),n)
