"""Full Tk callback/worker workflows, in a withdrawn test-owned window."""
from pathlib import Path
import json,sys,tempfile,time,tkinter as tk
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lab.ui import LabApp
from lab.engine import example,Document,Gate

root=tk.Tk();root.withdraw();app=LabApp(root);root.withdraw();checks={};heartbeats=[]
def check(name,value):
    checks[name]=bool(value)
    if not value:raise AssertionError(name)
def pump(until=lambda:False,timeout=30):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        root.update();time.sleep(.005)
        if until():return
    raise TimeoutError('UI did not reach expected state: '+app.status.get())
def ready():pump(lambda:app.future is None and app.session is not None and not getattr(app,'pending_init',False))
def done():pump(lambda:not app.running and app.future is None and app.snapshot is not None and app.snapshot['index']==len(app.doc.gates))
def pulse():
    heartbeats.append(time.monotonic())
    if not app.closed:root.after(15,pulse)
root.after(15,pulse)
try:
    ready();check('initialization',app.snapshot['index']==0)
    app.buttons['Step'].invoke();pump(lambda:app.snapshot['index']==1 and app.future is None)
    check('step_exactly_one_gate',app.session.index==1)
    app.buttons['Run'].invoke();done();check('Bell_workflow',app.snapshot['fidelity']>1-1e-11)
    app.buttons['Reset'].invoke();ready();check('reset_initial_probabilities',abs(app.snapshot['logical'][0,0]-1)<1e-12)
    app.example_var.set('Grover 10');app.buttons['Load example'].invoke();ready();app.delay_ms=500
    app.buttons['Run'].invoke();pump(lambda:app.snapshot['index']>=1);app.buttons['Pause'].invoke()
    pump(lambda:app.future is None);index=app.session.index
    stop=time.monotonic()+.65
    while time.monotonic()<stop:root.update();time.sleep(.005)
    check('pause_does_not_advance',app.session.index==index and index<len(app.doc.gates))
    app.delay_ms=1;app.buttons['Run'].invoke();done();check('resume_and_Grover',app.snapshot['logical'][2,2].real>1-1e-11)
    app.buttons['New'].invoke();ready();check('new_empty',not app.doc.gates)
    app.editor_vars['kind'].set('H');app.editor_vars['q1'].set('0');app.buttons['Add'].invoke();ready()
    app.editor_vars['kind'].set('CX');app.editor_vars['q2'].set('1');app.buttons['Add'].invoke();ready()
    check('editor_build_Bell',[g.kind for g in app.doc.gates]==['H','CX'])
    app.circuit_tree.selection_set('1');app.buttons['↑'].invoke();ready();check('move_up',app.doc.gates[0].kind=='CX')
    app.circuit_tree.selection_set('0');app.buttons['↓'].invoke();ready();check('move_down',app.doc.gates[1].kind=='CX')
    app.circuit_tree.selection_set('1');app.editor_vars['kind'].set('CZ');app.buttons['Replace'].invoke();ready();check('replace',app.doc.gates[1].kind=='CZ')
    app.circuit_tree.selection_set('1');app.buttons['Remove'].invoke();ready();check('remove',len(app.doc.gates)==1)
    with tempfile.TemporaryDirectory() as tmp:
        file=Path(tmp)/'circuit.json';export=Path(tmp)/'result.json'
        app.save_to(file);saved=app.doc
        app.load_example();ready();app.load_from(file);ready();check('save_load',app.doc==saved)
        app.buttons['Run'].invoke();done();app.export_to(export)
        check('export_actual_results',json.loads(export.read_text())['snapshot']['index']==1)
    app.vars['backend'].set('Conventional');app.setting_changed('backend');ready()
    app.buttons['Run'].invoke();done();check('select_conventional',app.snapshot['sites']==[])
    app.vars['backend'].set('TriOctagon');app.setting_changed('backend');ready()
    app.example_var.set('Bell');app.load_example();ready()
    app.vars['noise'].set('Symmetric');app.vars['strength'].set('0.7');app.apply_settings();ready()
    app.buttons['Run'].invoke();done();check('noise_workflow',app.snapshot['fidelity']>1-1e-11)
    app.buttons['Compare'].invoke();pump(lambda:app.comparison is not None and app.future is None)
    check('comparison_complete',app.comparison['max_entry_error']<1e-11)
    check('comparison_table',len(app.compare_tree.get_children())==2)
    for view in ('Top','Bottom','3D'):
        app.view_var.set(view);app.layers_changed();root.update();check('view_'+view,app.geometry.view==view)
    for key in app.layer_vars:app.layer_vars[key].set(not app.layer_vars[key].get())
    app.layers_changed();check('toggle_layers',not app.geometry.layers['Edges'])
    app.inspect_site(0,4);check('site_inspection','vertex 4' in app.site_note.get())
    app.vars['strength'].set('nan');app.apply_settings();check('invalid_settings_reported','finite' in app.status.get())
    app.vars['strength'].set('.5');app.apply_settings();ready()
    # A reset during a compute must discard the old epoch, not resurrect old output.
    app.buttons['Run'].invoke();pump(lambda:app.future is not None)
    app.buttons['Reset'].invoke();ready();check('reset_discards_stale_result',app.snapshot['index']==0 and not app.running)
    app.example_var.set('GHZ');app.load_example();ready();app.buttons['Run'].invoke();done()
    check('three_shell_GHZ',abs(app.snapshot['logical'][0,7]-.5)<1e-11)
    app.vars['noise'].set('Symmetric');app.apply_settings()
    check('unsupported_three_shell_noise','Three-shell' in app.last_error)
    check('worker_heartbeat',len(heartbeats)>30)
    intervals=np.diff(heartbeats);maximum=float(intervals.max(initial=0))
    check('responsive_during_execution',maximum<1.)
    report={'passed':sum(checks.values()),'checks':checks,'maximum_heartbeat_gap_s':maximum,'heartbeats':len(heartbeats),'scope':'Tk callbacks and real background worker; separate observed Windows UI checks in UI_REVIEW.md'}
    (ROOT/'evidence/WORKFLOWS.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
finally:app.close()
