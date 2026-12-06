"""Real Tk callbacks + worker; no dialogs mocked in reported native smoke test."""
from pathlib import Path
import sys,time,json,copy,tempfile,tkinter as tk
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lab.ui_program import ProgramLab
from lab.program_examples import example
from lab.program import ProgramDocument
from lab.network import PURE,LOGICAL
root=tk.Tk();root.withdraw();app=ProgramLab(root);root.withdraw();checks={};beats=[]
def ck(name,result):
    checks[name]=bool(result)
    if not result:raise AssertionError(name)
def pump(condition,seconds=40):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        root.update();time.sleep(.003)
        if app.error:raise AssertionError(app.error)
        if condition():return
    raise TimeoutError(app.status.get())
def ready():pump(lambda:app.session is not None and app.future is None and not app.pending_init)
def done():pump(lambda:app.session and not app.future and not app.running and app.session.index==len(app.session.doc.gates))
def beat():
    beats.append(time.monotonic())
    if not app.closed:root.after(15,beat)
root.after(15,beat)
try:
    ready();app.delay_ms=1;ck('program_document',isinstance(app.doc,ProgramDocument));ck('pure_default',app.backend.get()==PURE)
    app.run();done();ck('first_call',len(app.session.invocations)==1 and app.session.index==10)
    app.input_vars['signal'].set('.3');app.repeat.set('2');app.continue_program();done();ck('persistent_three_calls',len(app.session.invocations)==3 and app.session.index==30)
    ck('input_history_result',abs(app.live_outputs['outputs']['response']-np.sin(.7*np.pi/2)**2)<1e-12)
    state=app.session.psi.copy();app.transform_vars['z'].set('2');app.apply_transform();ck('spatial_edit_preserves_state',np.array_equal(state,app.session.psi))
    app.mode.set('Fresh');app.repeat.set('1');app.continue_program();done();ck('fresh_resets',len(app.session.invocations)==1 and abs(app.live_outputs['outputs']['response']-np.sin(.3*np.pi/2)**2)<1e-12)
    app.reset();ready();app.step();pump(lambda:app.session.index==1 and app.future is None);app.pause();ck('single_step',app.session.index==1)
    app.stop_program();pump(lambda:app.session.stopped and app.future is None);ck('stop_retains_pending_plan',len(app.session.doc.gates)==10 and len(app.records)==2)
    app.reset();ready();ck('explicit_reset_after_stop',app.session.index==0 and not app.session.stopped)
    app.apply_document(example('Trainable rotation'));ready();app.input_vars['signal'].set('.2');app.parameter_vars['rotation'].set('.37');app.mode.set('Fresh');app.continue_program();done();ck('parameter_output',abs(app.live_outputs['outputs']['z']-np.cos(.57*np.pi))<1e-12)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'architecture.json';app.save_to(p);app.load_from(p);ready();ck('architecture_load_bindings','rotation' in app.parameter_vars)
        app.run();done();paths=app.export_to(Path(tmp)/'record.json');record=json.loads(paths[0].read_text());ck('full_program_export',record['schema']=='trioctagon-program-experiment' and len(record['invocations'])==1)
        app.run_export_to(Path(tmp)/'run.json');done();pump(lambda:app.run_export_path is None);ck('run_export',(Path(tmp)/'run.json').exists())
    app.apply_document(example('Reusable Bell pairs'));ready();app.run();done();ck('components_in_ui',set(app.doc.instances)=={'left','right'})
    app.component_choice.set('left');app.mode.set('Persistent');app.repeat.set('1');app.continue_program();done();ck('instance_repeat',app.session.invocations[-1]['component']=='left' and app.session.index==6)
    app.apply_document(example('Larger GHZ'));ready();app.run();done();ck('larger_selected',len(app.records[-1]['modules'])==3 and app.records[-1]['logical'] is None)
    app.tabs.select(app.pages['Timeline']);app.draw_timeline();app.pair_a.set('0');app.pair_b.set('11');app.draw_pair();ck('selected_pair_view',len(app.pair_table.get_children())==9)
    app.seek(3);ck('history_selection',app.cursor==3);app.seek(len(app.records)-1)
    app.apply_document(example('Repeated measurement feedback'));ready();app.run();done();app.repeat.set('2');app.component_choice.set('Whole program');app.continue_program();done();ck('feedback_scopes',len(app.session.classical.events)==3 and len(set(x['key'] for x in app.session.classical.events))==3)
    app.apply_document(example('Trainable rotation'));ready();app.backend.set(LOGICAL);app.apply_settings();ready();app.run();done();ck('density_backend_retained',app.session.rho is not None)
    app.circuit_tree.selection_set('1');app.select_gate();ident=app.doc.gates[1].operation_id;app.gate_vars['duration'].set('2');app.replace_gate();ready();ck('replace_preserves_binding_identity',app.doc.gates[1].operation_id==ident and 'rotation' in app.doc.parameters_bindings)
    app.circuit_tree.selection_set('1');app.remove_gate();ready();ck('remove_prunes_bound_parameter','rotation' not in app.doc.parameters_bindings)
    app.undo();ready();ck('undo_restores_binding','rotation' in app.doc.parameters_bindings)
    app.clear_gates();ready();ck('clear_prunes_bindings',not app.doc.gates and not app.doc.inputs and not app.doc.parameters_bindings)
    ck('worker_responsive',len(beats)>20);result=dict(passed=True,checks=checks,heartbeat_count=len(beats),max_heartbeat_gap_seconds=max(np.diff(beats)),native_dialog='Separate Windows smoke test; these callbacks do not exercise file-dialog entry.')
    (ROOT/'evidence/qk25/WORKFLOWS_PROGRAM.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
finally:app.close()
