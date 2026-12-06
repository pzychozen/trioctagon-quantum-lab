from pathlib import Path
import sys,json,time,tempfile,tkinter as tk
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lab.ui22 import InformationLab
root=tk.Tk();root.withdraw();app=InformationLab(root);root.withdraw();checks={};beats=[]
def ck(name,value):
    checks[name]=bool(value)
    if not value:raise AssertionError(name)
def pump(test,seconds=35):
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
    ready();app.delay_ms=5;app.step();app.seek(0);pump(lambda:app.future is None)
    ck('history_view_survives_inflight_completion',app.session.index==1 and app.snapshot['index']==0)
    app.run();done();ck('existing_Bell',app.snapshot['fidelity']>1-1e-11)
    ck('history_every_gate',len(app.records)==3)
    live=app.session.state.amplitudes.copy();app.seek(0);ck('seek_initial',app.snapshot['index']==0)
    ck('seek_does_not_evolve',np.array_equal(live,app.session.state.amplitudes));app.seek(2)
    ck('seek_forward',app.snapshot['index']==2)
    app.symmetric_input();ready();ck('symmetric_preset',app.doc.initial=='++' and max(app.snapshot['state_mirror_distance'])<1e-12)
    app.intervals.set('8');app.interval_duration.set('.4');app.vars['noise'].set('Broken symmetry');app.schedule.set('First gate only');app.build_storage_experiment();ready();app.run();done()
    ck('storage_builder',len(app.records)==9 and abs(app.records[-1]['model_time']-3.2)<1e-12)
    ck('single_disturbance_then_off',app.records[1]['noise_strength']>0 and app.records[-1]['noise_strength']==0)
    app.compare_noise();pump(lambda:app.extra_job is None and len(app.history_runs)==3)
    ck('three_histories',all(len(v)==9 for v in app.history_runs.values()))
    app.seek(3);ck('comparison_seek',app.snapshot['index']==3)
    app.record_mode.set('Broken symmetry');app.choose_record();ck('inspect_comparison_state',app.records is app.history_runs['Broken symmetry'] and app.snapshot['index']==3 and app.snapshot['leakage']>1e-6)
    for metric in ('Fidelity','Local erasure','Site probability','Coherence magnitude','Coherence phase','Noise norm','Field symmetry breaking'):
        app.metric.set(metric);app.draw_history();root.update();ck('plot_'+metric,len(app.history_canvas.find_all())>0)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'history.json';app.export_history_to(p);data=json.loads(p.read_text());ck('history_export',len(data['comparison'])==3)
    app.theta.set('.41');app.phi.set('-.27');app.branch_var.set('11');app.load_teleport(True);ready();app.run();done()
    ck('teleport_corrected_workflow',app.snapshot['destination_fidelity']>1-1e-11)
    ck('measurement_history',len(app.event_table.get_children())==2 and app.snapshot['classical']=={'source':'1','relay':'1'})
    ck('branch_weight_retained',abs(app.snapshot['branch_probability']-.25)<1e-12)
    app.seek(6);ck('rewind_measurements',len(app.snapshot['measurements'])==2);app.seek(2);ck('rewind_before_measurement',not app.snapshot['measurements'])
    app.load_teleport(False);ready();app.run();done();ck('uncorrected_negative',app.snapshot['destination_fidelity']<.99)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'adaptive.json';app.save_to(p);app.load_from(p);ready();ck('adaptive_roundtrip',len(app.doc.gates)==6)
    # Invalid edits must leave the existing adaptive circuit intact.
    before=len(app.doc.gates);app.editor_vars['kind'].set('Measure');app.editor_vars['q1'].set('0');app.measure_key.set('source');app.condition_key.set('');app.add()
    ck('invalid_edit_transactional',len(app.doc.gates)==before)
    app.doc.validate()
    ck('heartbeat',len(beats)>50 and max(np.diff(beats),default=0)<1)
    report={'checks':checks,'passed':sum(checks.values()),'heartbeat_max_gap_s':max(np.diff(beats),default=0),'heartbeats':len(beats)}
    (ROOT/'evidence/qk22/WORKFLOWS22.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
finally:app.close()
