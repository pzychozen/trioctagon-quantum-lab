"""Windows Tk workflow tests. File selection is mocked; manual UI is separate."""
from pathlib import Path
import sys,time,json,copy,tkinter as tk,tempfile
from unittest.mock import patch
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
from lab.ui_recovery import QuantumLab,GROUPS
from lab.circuit_library import example
from lab.network import GEOMETRIC,PURE
from lab.replay import verify_record
from lab import recovery
import numpy as np
root=tk.Tk();root.withdraw();app=QuantumLab(root);app.delay_ms=1;checks=[];beats=[]
def beat():
    beats.append(time.monotonic())
    if not app.closed:root.after(5,beat)
root.after(5,beat)
def pump(condition,seconds=30):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        root.update();time.sleep(.003)
        if app.error:raise AssertionError(app.error)
        if condition():return
    raise TimeoutError(app.status.get()+' / '+app.recovery_status.get())
def ready():pump(lambda:app.session is not None and not app.future and not app.pending_init)
def done():pump(lambda:not app.future and not app.running and app.session.index==len(app.session.doc.gates))
def check(name,value):
    assert value,name
    checks.append(name)
try:
    ready();check('quantum_first_Bell',app.doc.name=='Bell')
    for group,names in GROUPS.items():
        app.navigate(group);root.update()
        check('navigation_'+group,all(app.tabs.tab(app.pages[n],'state')=='normal' for n in names))
        check('hidden_other_panels_'+group,all(app.tabs.tab(p,'state')=='hidden' for n,p in app.pages.items() if n not in names))
    # Existing callers selecting hidden pages still reach their intended panel.
    app.tabs.select(app.pages['Connections']);root.update();check('legacy_navigation_reveals_group',app.workspace.get()=='Build & run')
    for name in ('Bell','GHZ','Grover','Teleportation'):
        app.apply_document(example(name));ready();app.run();done();check('circuit_'+name,abs(app.session.history[-1]['norm']-1)<1e-11)
    d=example('Bell');app.backend.set(GEOMETRIC);app.apply_document(d);ready();app.step();pump(lambda:not app.future and app.session.index==1);app.pause();idx=app.session.index
    root.update();check('step_pause',app.session.index==idx);app.run();done();check('geometric_Bell',app.session.history[-1]['modules'][0]['purity']<.50000001)
    state=app.session.history[-1]['logical'].copy();doc=copy.deepcopy(app.doc)
    app.navigate('Recovery');app.run_recovery();pump(lambda:app.recovery_future is None)
    check('worker_comparison',app.recovery_record is not None and len(app.recovery_table.get_children())==4)
    check('circuit_preserved_during_recovery',app.doc==doc and np.array_equal(app.session.history[-1]['logical'],state))
    app.recovery_table.selection_set('Wrong Y measurement');app.show_recovery_detail();app.recovery_branch.set('0');app.show_recovery_detail(False)
    check('conditional_branch_is_labelled','Conditional outcome 0' in app.recovery_detail.get('1.0','end'))
    app.recovery_branch.set('E');app.show_recovery_detail(False);check('zero_outcome_not_normalized','no numerically supported' in app.recovery_detail.get('1.0','end'))
    app.recovery_reference.set(True);app.run_recovery();pump(lambda:app.recovery_future is None)
    check('Bell_reference_recovered',abs(app.recovery_record['cases']['Correct record']['geometric']['final']['input_overlap']-1)<1e-12)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'settings.json';out=Path(tmp)/'record.json'
        with patch('lab.ui_recovery.filedialog.asksaveasfilename',return_value=str(p)):app.save_recovery()
        app.recovery_vars['theta_pi'].set('.1')
        with patch('lab.ui_recovery.filedialog.askopenfilename',return_value=str(p)):app.load_recovery()
        check('settings_callbacks_roundtrip',app.recovery_settings().reference and app.recovery_settings().theta_pi==.25)
        with patch('lab.ui_recovery.filedialog.asksaveasfilename',return_value=str(out)):app.export_recovery()
        check('export_callbacks_complete',out.is_file() and out.with_suffix('.csv').is_file())
        with patch('lab.ui_recovery.filedialog.askopenfilename',return_value=str(out)):app.replay_recovery()
        pump(lambda:app.recovery_future is None);check('replay_callback','Replay passed' in app.recovery_status.get())
        network=Path(tmp)/'network.json';app.save_to(network);app.load_from(network);ready();app.run();done()
        paths=app.export_to(Path(tmp)/'network-record.json');check('inherited_save_load_replay',verify_record(paths[0])['passed'])
    app.reset_recovery();check('reset_defaults',app.recovery_record is None and app.recovery_settings()==recovery.Settings())
    app.recovery_vars['theta_pi'].set('nan');app.run_recovery();check('invalid_parameters_rejected',app.recovery_future is None and 'finite' in app.recovery_status.get())
    check('event_loop_responsive',len(beats)>20)
finally:
    for callback in root.tk.call('after','info'):root.after_cancel(callback)
    app.close()
out=P/'results';out.mkdir(exist_ok=True);(out/'QK33_UI.json').write_text(json.dumps(dict(passed=True,count=len(checks),checks=checks,scope='Real Tk widgets and workers on Windows; file-dialog paths mocked. Separate manual sky interaction evidence covers visible navigation and native dialogs.'),indent=2)+'\n')
print('QK33 Tk workflows passed',len(checks))
