import copy,json,tempfile,time,sys,tkinter as tk
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lab.ui_scene import NetworkSceneLab
from lab.scene import SceneDocument
from lab.network import demonstration,NetworkDocument,GEOMETRIC,LOGICAL
root=tk.Tk();root.withdraw();app=NetworkSceneLab(root);root.withdraw();checks={};beats=[]
def ck(name,value):
    checks[name]=bool(value)
    if not value:raise AssertionError(name)
def pump(test,seconds=40):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        root.update();time.sleep(.004)
        if test():return
    raise TimeoutError(app.status.get())
def ready():pump(lambda:app.future is None and app.session is not None and not app.pending_init)
def done():pump(lambda:app.future is None and not app.running and app.session is not None and app.session.index==len(app.doc.gates))
def beat():
    beats.append(time.monotonic())
    if not app.closed:root.after(15,beat)
root.after(15,beat)
try:
    ready();app.delay_ms=5;ck('3D_scene_initialized',np.shape(app.doc.positions)==(5,3))
    app.run();done();ck('sequential_teleportation',app.snapshot['destination_fidelity']>1-1e-11)
    ck('messages_delivered',len(app.snapshot['messages'])==6 and app.snapshot['pending_messages']==0)
    live=app.session.rho.copy();idx=app.session.index;hist=len(app.records)
    app.transform_vars['z'].set('3.25');app.transform_vars['rx'].set('42');app.apply_transform()
    ck('spatial_edit_preserves_live_joint_state',np.array_equal(live,app.session.rho) and app.session.index==idx and len(app.records)==hist)
    ck('execution_scene_frozen',app.session.doc.positions[0][2]!=app.doc.positions[0][2])
    app.distance_target.set('1');app.distance_value.set('4.5');app.set_distance()
    ck('precise_distance',abs(np.linalg.norm(np.array(app.doc.positions[0])-app.doc.positions[1])-4.5)<1e-10)
    app.selection=[0,1];app.group_name.set('Data');app.assign_group();app.group_name.set('Children');app.group_parent.set('Data');app.assign_group()
    ck('nested_group_metadata',len(app.doc.groups)==2 and app.doc.groups[1]['parent']==app.doc.groups[0]['id'])
    ck('grouping_preserves_state',np.array_equal(live,app.session.rho))
    from types import SimpleNamespace
    camera=copy.deepcopy(app.doc.camera);app.camera_start(SimpleNamespace(x=10,y=10),3);app.camera_motion(SimpleNamespace(x=30,y=20))
    ck('camera_orbit',app.doc.camera['yaw']!=camera['yaw'])
    camera=copy.deepcopy(app.doc.camera);app.camera_start(SimpleNamespace(x=10,y=10),2);app.camera_motion(SimpleNamespace(x=30,y=20))
    ck('camera_pan',app.doc.camera['target']!=camera['target'])
    zoom=app.doc.camera['zoom'];app.wheel(SimpleNamespace(delta=120));ck('camera_zoom',app.doc.camera['zoom']>zoom)
    ck('camera_preserves_state',np.array_equal(live,app.session.rho))
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'scene.json';app.save_to(p);saved=SceneDocument.load(p);ck('versioned_scene_roundtrip',saved==app.doc)
        jp,cp=app.export_to(Path(tmp)/'experiment.json');data=json.loads(jp.read_text())
        ck('export_frozen_and_current_scene',data['execution_scene']['nodes'][0]['position']!=data['workspace_scene']['nodes'][0]['position'])
        ck('export_version_and_csv',data['version']==2 and cp.exists())
        app.seek(2);ck('history_seek_keeps_live_state',np.array_equal(live,app.session.rho) and app.snapshot['index']==2)
        app.pair_a.set('0');app.pair_b.set('4');app.draw_pair();app.trace_metric.set('Pair XX');app.draw_timeline();ck('distant_pair_inspection',len(app.pair_table.get_children())==9)
        app.load_from(p);ready();ck('load_scene_camera',app.doc.camera==saved.camera)
    app.selected=0;app.duplicate_selected();ready();ck('duplicate_configuration',app.doc.qubits==6 and len(set(app.doc.node_ids))==6)
    app.add_module();pump(lambda:app.future is None and not app.pending_init)
    ck('oversize_editable_no_allocation',app.doc.qubits==7 and app.session is None and 'six' in app.error)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'large.json';app.save_to(p);ck('oversize_saveable',len(json.loads(p.read_text())['nodes'])==7)
    app.selection=[6];app.delete_selected();ready();ck('delete_individual_module',app.doc.qubits==6)
    app.apply_document(SceneDocument.from_network(NetworkDocument()));ready()
    app.edit_mode.set('Toggle quantum');app.toggle_link(0,2);ready();ck('interactive_quantum_link_add',[0,2] in app.doc.quantum_links)
    app.toggle_link(0,2);ready();ck('interactive_quantum_link_remove',[0,2] not in app.doc.quantum_links)
    app.selection=[0,2];app.link_rule.set('distance/speed');app.speed.set('2');app.configure_selected_link();ready()
    ck('explicit_distance_rule',any(x.source==0 and x.target==2 and x.rule=='distance/speed' for x in app.doc.classical_links))
    for mode in ('Linear','Triangular','Ring'):
        app.arrangement.set(mode);state=app.session.rho.copy();app.arrange();ck('layout_'+mode,np.shape(app.doc.positions)==(3,3) and np.array_equal(state,app.session.rho))
    app.apply_document(demonstration('Teleportation'));ready();app.backend.set(GEOMETRIC);app.apply_settings();ready();app.run();done()
    ck('geometric_execution_retained',app.snapshot['backend']==GEOMETRIC and app.snapshot['destination_fidelity']>1-1e-11)
    app.apply_document(demonstration('Entanglement swapping'));ready()
    evidence=ROOT/'evidence/network';evidence.mkdir(exist_ok=True)
    app.run_export_to(evidence/'SWAPPING_EXPERIMENT.json');pump(lambda:app.run_export_path is None and (evidence/'SWAPPING_EXPERIMENT.json').exists() and app.future is None)
    ck('run_and_export',json.loads((evidence/'SWAPPING_EXPERIMENT.json').read_text())['current']['complete'])
    pair=next(p for p in app.snapshot['pairs'] if p['modules']==[0,3]);ck('swapped_entanglement',abs(pair['correlations']['XX']-1)<1e-11)
    app.apply_document(demonstration('Transfer through intermediates'));ready();app.run();app.pause();pump(lambda:app.future is None)
    index=app.session.index;root.update();ck('pause',app.session.index==index)
    app.step();pump(lambda:app.future is None and app.session.index==index+1);ck('step_single_operation',app.session.index==index+1)
    app.run();done();ck('six_module_transfer',app.snapshot['destination_fidelity']>1-1e-11)
    ck('worker_responsiveness',len(beats)>20 and max(np.diff(beats),default=0)<1)
    report=dict(checks=checks,passed=sum(checks.values()),heartbeat_max_gap_seconds=float(max(np.diff(beats),default=0)))
    (evidence/'WORKFLOWS_SCENE.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
finally:app.close()
