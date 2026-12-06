import copy,csv,json,tempfile,unittest
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose
from lab.connections import ConnectionDocument,Connection,GapPolicy,RoutingState,RouteError,PORTS,port_geometry
from lab.connection_examples import example,two_nodes
from lab.network import NetworkSession,NetworkGate,NetworkDocument,execute_network,demonstration,GEOMETRIC
from lab.scene import SceneDocument,export_network
from lab.engine import ROOT

class ConnectionTests(unittest.TestCase):
    def test_port_orbits_and_cap_separation(self):
        geometry=port_geometry()
        self.assertEqual(set(geometry['anchors']),set(PORTS))
        for p in PORTS:
            g=geometry['traversal']['G'];dag=geometry['traversal']['Gdag']
            self.assertEqual(g[g[g[p]]],p);self.assertEqual(dag[g[p]],p)
            self.assertEqual(p.split('.')[0],g[p].split('.')[0])
            self.assertEqual(geometry['anchors'][p][2],.5 if p.startswith('top.') else -.5)
    def test_migration_same_entire_quantum_history(self):
        old=SceneDocument.load(ROOT/'examples/network/three_level_transfer.json');d=ConnectionDocument.from_network(old)
        self.assertTrue(all(c.kind=='Basic' for c in d.connections))
        a=execute_network(old);b=execute_network(d)
        for x,y in zip(a.history,b.history):assert_allclose(x['logical'],y['logical'],atol=0,rtol=0);self.assertEqual(x['model_time'],y['model_time'])
        ids=[c.id for c in d.connections]
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'network.json';d.save(p);self.assertEqual(d,ConnectionDocument.load(p));self.assertEqual(ids,[c.id for c in ConnectionDocument.load(p).connections])
    def test_first_intermediate_v1_migrates(self):
        old=demonstration('Teleportation');old.forced_outcomes={'az':'0','ax':'1'}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'old.json';old.save(p);d=ConnectionDocument.load(p)
            assert_allclose(execute_network(old).history[-1]['logical'],execute_network(d).history[-1]['logical'],atol=0,rtol=0)
    def test_coexist_and_exactly_once(self):
        d=example('Three connection types');s=execute_network(d)
        self.assertEqual(len(d.connections),3);self.assertEqual(len(s.routing.decisions),3)
        # Three CX gates after H give Bell, whereas accidentally applying each thrice
        # or all routes can be detected with a non-involutory Phase comparison below.
        bell=np.array([1,0,0,1])/np.sqrt(2);assert_allclose(s.history[-1]['logical'],np.outer(bell,bell),atol=1e-12)
        d.gates=[NetworkGate('H',(0,)),NetworkGate('Phase',(0,1),angle=.137,route=d.connections[1].id)]
        expected=copy.deepcopy(d);expected.connections=[expected.connections[1]]
        assert_allclose(execute_network(d).history[-1]['logical'],execute_network(expected).history[-1]['logical'],atol=0,rtol=0)
        self.assertEqual(len(execute_network(d).routing.decisions),1)
    def test_ambiguous_auto_rejects_before_gate(self):
        d=example('Three connection types');d.gates[1].route='';s=NetworkSession(d);s.step();before=s.rho.copy()
        with self.assertRaisesRegex(RouteError,'Ambiguous'):s.step()
        self.assertEqual(s.index,1);self.assertTrue(np.array_equal(before,s.rho));self.assertEqual(s.routing.transitions,[])
    def test_disabled_missing_incompatible_rejections(self):
        d=example('Disabled route control');s=NetworkSession(d);s.step();state=s.rho.copy()
        with self.assertRaisesRegex(RouteError,'disabled'):s.step()
        assert_allclose(s.rho,state,atol=0,rtol=0)
        for route in ('absent','wrong-pair'):
            x=ConnectionDocument.from_network(NetworkDocument())
            x.gates=[NetworkGate('CX',(0,1),route=route)]
            if route=='wrong-pair':x.connections[1].id=route
            with self.assertRaises(RouteError):NetworkSession(x).step()
    def test_reverse_duplicate_rejected_but_ports_reusable(self):
        d=two_nodes();d.add_connection('Gap','node-0','node-1','top.g0','bottom.g2')
        with self.assertRaises(ValueError):d.add_connection('Gap','node-1','node-0','bottom.g2','top.g0')
        for p in PORTS:
            if p!='bottom.g2':d.add_connection('Gap','node-0','node-1','top.g0',p)
        d.add_connection('Core','node-0','node-1');d.add_connection('Basic','node-0','node-1');d.validate()
        self.assertEqual(len(d.connections),8)
    def test_manual_selection_and_unaffected_basic_core(self):
        d=example('Manual alternate gap');s=execute_network(d)
        self.assertEqual(s.routing.transitions,[])
        self.assertTrue(all(x['connection']['source_port']=='top.g2' for x in s.routing.decisions))
        for kind in ('Basic','Core'):
            x=example('Three connection types');x.gap_policies={'node-0':{'top':GapPolicy('Cyclic','top.g2')}}
            c=next(c for c in x.connections if c.kind==kind);x.gates=[NetworkGate('CX',(0,1),route=c.id)]
            ss=execute_network(x);self.assertEqual(ss.routing.active['node-0']['top'],'top.g2');self.assertEqual(ss.routing.transitions,[])
    def test_cyclic_deterministic_progress_reset_and_direction(self):
        d=example('Opposite cyclic directions');a=execute_network(d);b=execute_network(d)
        self.assertEqual(a.routing.decisions,b.routing.decisions);self.assertEqual(a.routing.transitions,b.routing.transitions)
        self.assertEqual([r['connection']['source_port'] for r in a.routing.decisions],['top.g0','top.g1','top.g2']*2)
        self.assertEqual([r['connection']['target_port'] for r in a.routing.decisions],['top.g0','top.g2','top.g1']*2)
        self.assertEqual(NetworkSession(d).routing.active['node-0']['top'],'top.g0')
        self.assertEqual(len(a.routing.transitions),12)
    def test_cap_policies_independent(self):
        d=example('Bottom cyclic direction');d.gap_policies['node-0']['top']=GapPolicy('Cyclic','top.g1')
        s=execute_network(d);self.assertEqual(s.routing.active['node-0']['top'],'top.g1')
        self.assertTrue(all(t['cap']=='bottom' for t in s.routing.transitions))
    def test_skip_reject_and_unrelated_never_advance(self):
        d=example('Opposite cyclic directions')
        d.gates=[NetworkGate('Measure',(0,),key='m'),NetworkGate('Phase',(0,1),condition_key='m',condition_value=1),NetworkGate('Z',(0,))]
        # Both targets need this bit even when the condition is false.
        from lab.network import Link
        d.classical_links=[Link(0,1,0)];d.gates.insert(1,NetworkGate('Send',(0,1),key='m'));d.forced_outcomes={'m':'0'}
        s=execute_network(d);self.assertEqual(s.routing.transitions,[]);self.assertEqual(s.history[3]['route_decision']['status'],'skipped')
        d=example('Opposite cyclic directions');d.connections[0].enabled=False;s=NetworkSession(d);s.step()
        with self.assertRaises(RouteError):s.step()
        self.assertEqual(s.routing.transitions,[])
    def test_equivalent_routes_logical_and_geometric(self):
        for backend in ('Logical network',GEOMETRIC):
            runs=[execute_network(example('Equivalent '+kind),backend) for kind in ('Basic','Core','Gap')]
            for s in runs[1:]:
                for a,b in zip(runs[0].history,s.history):assert_allclose(a['logical'],b['logical'],atol=0,rtol=0);self.assertEqual(a['model_time'],b['model_time'])
    def test_classical_causality_preserved(self):
        d=ConnectionDocument.from_network(demonstration('Teleportation'));d.classical_links=[];d.disconnected_control=False
        s=NetworkSession(d)
        while s.index<6:s.step()
        with self.assertRaisesRegex(ValueError,'Missing classical link'):s.step()
        self.assertEqual(s.index,6)
    def test_unknown_types_rules_configs_policies_rejected(self):
        for field,value in [('kind','NewPhysics'),('rule','gravity'),('config',{'strength':1}),('enabled','yes')]:
            d=example('Equivalent Gap');setattr(d.connections[0],field,value)
            with self.assertRaises(ValueError):d.validate()
        d=example('Equivalent Gap');d.gap_policies={'node-0':{'top':GapPolicy('Cyclic','bottom.g0')}}
        with self.assertRaises(ValueError):d.validate()
    def test_topology_deletion_and_duplicate_stable_identity(self):
        d=example('Opposite cyclic directions');ids=[c.id for c in d.connections];new=d.duplicate_node(0)
        self.assertEqual(ids,[c.id for c in d.connections]);self.assertIn(new,d.gap_policies)
        d.delete_nodes([1]);self.assertEqual(d.connections,[]);self.assertNotIn('node-1',d.gap_policies);self.assertEqual(d.node_ids,['node-0','node-2'])
    def test_export_full_precision_route_history_and_replay(self):
        d=example('Opposite cyclic directions');s=execute_network(d)
        with tempfile.TemporaryDirectory() as tmp:
            jp,cp=export_network(Path(tmp)/'full.json',s);record=json.loads(jp.read_text())
            self.assertEqual(record['version'],3);self.assertEqual(record['routing_attempts'],s.routing.decisions)
            self.assertEqual(len(record['policy_transitions']),12)
            rows=list(csv.DictReader(cp.open(encoding='utf-8')));self.assertTrue(any(r['route_type']=='Gap' and r['source_port']=='top.g1' for r in rows))
            p=Path(tmp)/'scene.json';p.write_text(json.dumps(record['execution_scene']));replay=execute_network(ConnectionDocument.load(p))
            self.assertEqual(s.routing.decisions,replay.routing.decisions)
            assert_allclose(s.history[-1]['logical'],replay.history[-1]['logical'],atol=0,rtol=0)
    def test_rejections_exported_without_fabricated_gate_snapshot(self):
        s=NetworkSession(example('Disabled route control'));s.step()
        with self.assertRaises(RouteError):s.step()
        with tempfile.TemporaryDirectory() as tmp:
            jp,_=export_network(Path(tmp)/'rejected.json',s);r=json.loads(jp.read_text())
            self.assertFalse(r['current']['complete']);self.assertEqual(len(r['current']['snapshots']),2);self.assertEqual(r['routing_attempts'][-1]['status'],'rejected')
    def test_layout_and_camera_invariance(self):
        d=example('Opposite cyclic directions');other=copy.deepcopy(d);other.positions=[[0,0,99],[100,-99,0]];other.rotations=[[12,25,90],[90,130,270]];other.camera['yaw']=179
        a=execute_network(d);b=execute_network(other)
        for x,y in zip(a.history,b.history):assert_allclose(x['logical'],y['logical'],atol=0,rtol=0);self.assertEqual(x['gap_policy_state'],y['gap_policy_state'])
    def test_disabled_error_not_hidden_by_negative_control(self):
        d=example('Disabled route control');d.disconnected_control=True;s=NetworkSession(d);s.step()
        with self.assertRaises(RouteError):s.step()
        d=example('Disconnected control');s=execute_network(d);self.assertEqual(sum(x['skipped'] for x in s.history),2)
    def test_invalid_single_site_route_rejected(self):
        d=example('Equivalent Basic');d.gates[0].route=d.connections[0].id
        with self.assertRaises(ValueError):d.validate()
