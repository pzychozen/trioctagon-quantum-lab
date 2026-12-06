"""Actual Tk callbacks and numerical worker: QK24 engineering workflows."""
from pathlib import Path
import copy,json,sys,tempfile,time,traceback,tkinter as tk
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lab.ui_connections import ConnectionLab
from lab.connections import ConnectionDocument
from lab.connection_examples import example,two_nodes
root=tk.Tk();root.withdraw();app=ConnectionLab(root);root.withdraw();checks={};beats=[]
def ck(name,result):
    checks[name]=bool(result)
    if not result:raise AssertionError(name)
def pump(condition,seconds=40):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        root.update();time.sleep(.005)
        if condition():return
    raise TimeoutError(app.status.get())
def ready():pump(lambda:app.session is not None and app.future is None and not app.pending_init)
def done():pump(lambda:app.future is None and not app.running and app.session is not None and app.session.index==len(app.doc.gates))
def beat():
    beats.append(time.monotonic())
    if not app.closed:root.after(15,beat)
root.after(15,beat)
def form(**values):
    for k,v in values.items():app.connection_vars[k].set(v)
try:
    ready();app.delay_ms=5;ck('migrated_default_basic',all(c.kind=='Basic' for c in app.doc.connections))
    app.apply_document(two_nodes());ready()
    for kind in ('Basic','Core','Gap'):
        form(kind=kind,source='0',target='1',source_port='top.g0',target_port='bottom.g2');app.add_connection();ready()
    ck('three_types_coexist',len(app.doc.connections)==3 and {c.kind for c in app.doc.connections}=={'Basic','Core','Gap'})
    ident=app.doc.connections[-1].id;app.connection_selected=ident;app.toggle_connection();ready()
    ck('independent_disable',not app.doc.connections[-1].enabled and app.doc.connections[0].enabled)
    app.undo();ready();ck('undo_disable',app.doc.connections[-1].enabled)
    app.connection_selected=ident;app.delete_connection();ready();ck('delete_route',len(app.doc.connections)==2)
    app.undo();ready();ck('undo_route_identity',app.doc.connections[-1].id==ident)
    app.connection_selected=ident;form(kind='Gap',source_port='bottom.g1',target_port='top.g2');app.update_connection();ready()
    ck('arbitrary_ports_stable_id',app.doc.connections[-1].source_port=='bottom.g1' and app.doc.connections[-1].id==ident)
    app.matching_gaps();ready();ck('matching_six_added',sum(c.kind=='Gap' for c in app.doc.connections)==7)
    count=len(app.doc.connections);app.matching_gaps();ck('matching_idempotent',len(app.doc.connections)==count)
    for k,v in [('node','0'),('cap','top'),('mode','Manual'),('port','top.g2')]:app.policy_vars[k].set(v)
    app.apply_policy();ready();ck('manual_without_chirality',app.session.routing.active['node-0']['top']=='top.g2')
    app.read_policy();ck('policy_inspection',app.policy_vars['mode'].get()=='Manual')
    app.apply_document(example('Three connection types'));ready()
    app.circuit_tree.selection_set('1');app.select_gate();ck('explicit_route_in_editor',app.gate_route.get()==app.doc.connections[0].id)
    app.gate_route.set(app.doc.connections[1].id);app.replace_gate();ready()
    ck('schedule_route_replace',app.doc.gates[1].route==app.doc.connections[1].id)
    app.undo();ready();ck('schedule_undo',app.doc.gates[1].route==app.doc.connections[0].id)
    app.run();done();ck('coexisting_complete_once',len(app.session.routing.decisions)==3 and len(app.records)==5)
    state=app.session.rho.copy();index=app.session.index;policies=copy.deepcopy(app.session.routing.active)
    app.transform_vars['z'].set('3.5');app.transform_vars['rz'].set('45');app.apply_transform()
    app.camera_start(SimpleNamespace(x=0,y=0),3);app.camera_motion(SimpleNamespace(x=40,y=20));app.wheel(SimpleNamespace(delta=120))
    app.show_ports.set(True);app.show_labels.set(True);app.draw_network()
    ck('layout_camera_overlay_state_invariance',np.array_equal(state,app.session.rho) and index==app.session.index and policies==app.session.routing.active)
    ck('ports_and_core_rendered',len(app.canvas.find_withtag('gap_port'))==12 and len(app.canvas.find_withtag('core_anchor'))==2)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'scene.json';app.save_to(path);saved=ConnectionDocument.load(path);ck('save_version3',json.loads(path.read_text())['version']==3)
        jp,cp=app.export_to(Path(tmp)/'full.json');data=json.loads(jp.read_text());ck('export_route_fields',len(data['routing_attempts'])==3 and cp.exists())
        ck('export_current_vs_frozen',data['workspace_scene']['nodes'][0]['position']!=data['execution_scene']['nodes'][0]['position'])
        app.load_from(path);ready();ck('load_roundtrip',app.doc==saved)
        app.apply_document(example('Opposite cyclic directions'));ready();ck('loaded_policy_visible',app.policy_vars['mode'].get()=='Cyclic')
        app.run_export_to(Path(tmp)/'cycle.json')
        pump(lambda:app.run_export_path is None and (Path(tmp)/'cycle.json').exists() and app.future is None)
        result=json.loads((Path(tmp)/'cycle.json').read_text());ck('run_export_complete_cycles',result['current']['complete'] and len(result['policy_transitions'])==12)
    app.seek(2);ck('playback_route_and_policy',app.snapshot['route_decision']['connection']['source_port']=='top.g0' and app.snapshot['gap_policy_state']['node-0']['top']=='top.g1')
    live=app.session.rho.copy();app.pick_connection(app.doc.connections[1].id);root.update()
    ck('select_connection_preserves_state',np.array_equal(live,app.session.rho))
    app.reset();ready();ck('reset_initial_port',app.session.routing.active['node-0']['top']=='top.g0')
    app.step();pump(lambda:app.future is None and app.session.index==1);ck('unrelated_step_no_advance',not app.session.routing.transitions)
    app.step();pump(lambda:app.future is None and app.session.index==2);ck('eligible_step_advances_once',len(app.session.routing.transitions)==2)
    app.run();app.pause();pump(lambda:app.future is None);held=app.session.index
    root.update();ck('pause_does_not_advance',held==app.session.index)
    app.apply_document(example('Three connection types'));ready();app.doc.gates[1].route='';app.apply_settings();ready();app.run()
    pump(lambda:app.error is not None and app.future is None);ck('ambiguity_visible',app.session.index==1 and 'Ambiguous' in app.error)
    app.apply_document(example('Disabled route control'));ready();app.run();pump(lambda:app.error is not None and app.future is None)
    ck('disabled_visible_no_policy_advance','disabled' in app.error and not app.session.routing.transitions)
    with tempfile.TemporaryDirectory() as tmp:
        jp,_=app.export_to(Path(tmp)/'rejected.json');ck('partial_rejection_export',json.loads(jp.read_text())['routing_attempts'][-1]['status']=='rejected')
    app.apply_document(example('QK23 six-module transfer'));ready();app.run();done()
    ck('old_six_module_transfer',app.snapshot['destination_fidelity']>1-1e-11)
    app.apply_document(example('Equivalent Gap'));app.backend.set('TriOctagon geometric');app.apply_settings();ready();app.run();done()
    ck('geometric_route_executes',app.snapshot['backend']=='TriOctagon geometric' and len(app.session.routing.decisions)==2)
    app.connection_selected=app.doc.connections[0].id;app.toggle_connection();ready();ck('topology_edit_resets',app.session.index==0 and not app.session.routing.decisions)
    ck('responsive_worker',len(beats)>20 and max(np.diff(beats),default=0)<1.5)
    result=dict(passed=sum(checks.values()),checks=checks,heartbeat_max_gap_seconds=float(max(np.diff(beats),default=0)))
    (ROOT/'evidence/qk24/WORKFLOWS_CONNECTIONS.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
except Exception:
    print(json.dumps(dict(completed_checks=checks,error=traceback.format_exc()),indent=2));raise
finally:app.close()
