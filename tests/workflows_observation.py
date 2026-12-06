"""Actual Tk + worker workflows, including export from historical playback."""
import sys,time,json,csv,tempfile,tkinter as tk
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lab.ui_observe import ObservationLab
from lab.engine import Document
root=tk.Tk();root.withdraw();app=ObservationLab(root);root.withdraw();checks={};beats=[]
def ck(name,value):
    checks[name]=bool(value)
    if not value:raise AssertionError(name)
def pump(test,seconds=60):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        root.update();time.sleep(.005)
        if test():return
    raise TimeoutError(app.status.get())
def ready():pump(lambda:app.future is None and app.session is not None and not app.pending_init)
def done():pump(lambda:not app.running and app.future is None and app.snapshot['index']==len(app.doc.gates))
def beat():
    beats.append(time.monotonic())
    if not app.closed:root.after(15,beat)
root.after(15,beat)
try:
    ready();app.delay_ms=5
    app.tabs.select(app.pages['Circuit']);root.update()
    ck('original_editor_attached_to_circuit_tab',app.circuit_tree.master.master.pack_info()['in']==app.pages['Circuit'] and app.buttons['Add'].winfo_exists())
    ck('shared_initial_pair',len(app.correlation_table.get_children())==9)
    app.run();done();ck('existing_bell',app.snapshot['fidelity']>1-1e-11)
    app.seek(0);ck('shared_history_tracks_cursor','Operation 0' in app.shared_note.get())
    with tempfile.TemporaryDirectory() as tmp:
        jp,cp=app.export_experiment_to(Path(tmp)/'bell.json');data=json.loads(jp.read_text())
        ck('export_complete_live_history_from_old_cursor',len(data['current']['snapshots'])==3 and data['current']['complete'])
        ck('companion_csv',cp.exists())
    app.branch_var.set('11');app.theta.set('.37');app.phi.set('.23');app.load_teleport(True);ready()
    app.run();done();live=app.session.state.amplitudes.copy()
    app.start_branches();pump(lambda:app.branch_job is None and app.branch_result is not None)
    ck('eight_branches_plus_ensembles',len(app.branch_table.get_children())==10)
    ck('unconditional_milestones',len(app.ensemble_table.get_children())==3)
    ck('comparison_preserves_live_state',np.array_equal(live,app.session.state.amplitudes))
    ck('corrected_all_four',all(r['snapshots'][-1]['destination_fidelity']>1-1e-11 for r in app.branch_result['branches']['corrected'].values()))
    ck('worker_heartbeat',len(beats)>10 and max(np.diff(beats),default=0)<1)
    app.seek(5);ck('first_measurement_view',app.snapshot['branch_probability']>.49 and app.snapshot['branch_probability']<.51)
    app.seek(6);ck('second_measurement_view',abs(app.snapshot['branch_probability']-.25)<1e-11)
    evidence=ROOT/'evidence/observation';evidence.mkdir(exist_ok=True)
    jp,cp=app.export_experiment_to(evidence/'TELEPORT_ALL_BRANCHES.json');data=json.loads(jp.read_text())
    ck('single_json_contains_complete_comparison',len(data['teleportation_comparison']['branches']['corrected'])==4)
    ck('single_json_live_endpoint_retained',len(data['current']['snapshots'])==9)
    rows=list(csv.DictReader(cp.open(newline='',encoding='utf-8')))
    ck('csv_all_three_modules',{r['modules'] for r in rows if r['row_type']=='module'}=={'0','1','2'})
    ck('csv_all_pairs',{'0,1','0,2','1,2'}=={r['modules'] for r in rows if r['row_type']=='pair'})
    app.load_teleport(False);ready();ck('new_settings_discard_stale_comparison',app.branch_result is None and not app.branch_table.get_children())
    app.start_branches();app.apply_document(Document(1,[],initial='0'));ready();pump(lambda:app.branch_job is None)
    ck('stale_worker_result_discarded',app.branch_result is None)
    ck('one_module_shared_view','at least two' in app.shared_note.get())
    app.apply_document(Document(2,[],initial='++'));ready()
    app.intervals.set('3');app.vars['noise'].set('Broken symmetry');app.build_storage_experiment();ready();app.run();done();app.compare_noise()
    pump(lambda:app.extra_job is None and len(app.history_runs)==3)
    app.record_mode.set('Symmetric');app.choose_record();app.seek(1)
    with tempfile.TemporaryDirectory() as tmp:
        jp,_=app.export_experiment_to(Path(tmp)/'noise.json');data=json.loads(jp.read_text())
        ck('selected_noise_history_distinct_from_live',data['selected_history']=='Symmetric' and data['current']['initial_settings']['noise']=='Broken symmetry')
        ck('each_noise_record_has_correct_settings',{r['initial_settings']['noise'] for r in data['noise_comparisons']}=={'Off','Symmetric','Broken symmetry'})
    report=dict(passed=sum(checks.values()),checks=checks,heartbeat_max_gap_s=float(max(np.diff(beats),default=0)))
    (evidence/'WORKFLOWS_OBSERVATION.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
finally:app.close()
