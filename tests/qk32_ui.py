"""Real Windows Tk callbacks, worker execution, files and captured application windows."""
from pathlib import Path
import sys,time,json,copy,tempfile,tkinter as tk,ast,ctypes
from ctypes import wintypes
from PIL import Image
import numpy as np
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
from lab.ui_computing import ComputingLab
from lab.circuit_library import example
from lab.program import ProgramDocument
OUT=P/'docs'/'qk32'/'images';OUT.mkdir(parents=True,exist_ok=True)
# Reuse the accepted PrintWindow capture function without running its separate UI campaign.
source=ast.parse((P/'tests/beta_dashboard_workflows.py').read_text(encoding='utf-8'));fn=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='capture');exec(compile(ast.Module(body=[fn],type_ignores=[]),'accepted_capture','exec'))
root=tk.Tk();app=ComputingLab(root);root.geometry('1740x1060+10+10');app.delay_ms=1;checks=[]
def check(name,ok=True):assert ok,name;checks.append(name)
def pump(test=None,seconds=30):
 end=time.monotonic()+seconds
 while time.monotonic()<end:
  root.update();time.sleep(.005)
  if app.error:raise AssertionError(app.error)
  if test and test():return
 if test:raise TimeoutError(app.status.get())
def ready():pump(lambda:app.session is not None and app.future is None and not app.pending_init)
def done():pump(lambda:app.session and not app.future and not app.running and app.session.index==len(app.session.doc.gates))
try:
 ready();app.tabs.select(app.pages['Circuit']);app.library_choice.set('Phase estimation');app.library_targets.set('0,1,2');app.library_parameter.set('.25');app.load_library();ready();check('editable QPE example',app.doc.name=='Phase estimation')
 app.run();done();check('QPE result 01',abs(app.session.psi[3])**2>1-1e-12);app.circuit_tree.selection_set('2');app.select_gate();check('controlled gate category',app.gate_category.get()=='Controlled / exchange');capture(root,OUT/'circuit_phase_estimation.png')
 app.inspect_primitives();pump(seconds=.15)
 for win in root.winfo_children():
  if isinstance(win,tk.Toplevel):capture(win,OUT/'primitive_inspector.png');win.destroy()
 app.library_choice.set('QFT');app.library_targets.set('0,1,2');app.load_library();ready();original=copy.deepcopy(app.doc);count=len(app.doc.gates);app.circuit_tree.selection_set([str(i) for i in range(count)]);app.sequence_tool(False);ready();check('duplicate sequence',len(app.doc.gates)==2*count)
 app.circuit_tree.selection_set([str(i) for i in range(count,2*count)]);app.sequence_tool(True);ready();app.run();done();check('QFT inverse from editor',abs(app.session.psi[0])**2>1-1e-12)
 app.apply_document(example('Bell'));ready();app.library_choice.set('Inverse QFT');app.library_targets.set('0,1');app.insert_library();ready();check('insert preserves topology',len(app.doc.connections)==1)
 app.gate_vars['kind'].set('U');app.gate_vars['q'].set('1');app.u_phi.set('.23');app.u_lam.set('-.17');app.add_gate();ready();check('U parameter edit',app.doc.gates[-1].phi==.23)
 app.gate_vars['kind'].set('Reset');app.gate_vars['q'].set('0');app.gate_vars['key'].set('r');app.add_gate();ready();app.run();done();check('reset in editor',app.session.history[-1]['modules'][0]['p0']>1-1e-12)
 with tempfile.TemporaryDirectory() as tmp:
  p=Path(tmp)/'architecture.json';app.save_to(p);app.load_from(p);ready();check('v5 JSON load',app.doc.gates[-1].kind=='Reset');app.run();done();paths=app.export_to(Path(tmp)/'experiment.json');data=json.loads(paths[0].read_text());check('complete JSON and CSV',paths[1].exists() and 'invocations' in data);(P/'results/qk32-ui-export.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
 app.tabs.select(app.pages['Timeline']);pump(seconds=.2);capture(root,OUT/'reset_timeline.png')
 app.apply_document(example('QFT'));ready();app.step();pump(lambda:app.session.index==1 and app.future is None);app.pause();before=app.session.index;pump(seconds=.15);check('step pause',app.session.index==before);app.reset();ready();check('reset execution',app.session.index==0)
 app.tabs.select(app.pages['Circuit']);app.gate_vars['kind'].set('Custom');app.custom_targets.set('0');app.custom_value=[[[1,0],[0,0]],[[0,0],[0,1]]];app.add_gate();ready();check('custom numerical input',app.doc.gates[-1].kind=='Custom')
finally:
 for callback in root.tk.call('after','info'):root.after_cancel(callback)
 app.close()
from survey.dashboard import Inspector
from observatory.examples import hybrid_example,NAMES
root=tk.Tk();native=Inspector(root)
try:
 root.geometry('1740x1060+10+10');native.install(hybrid_example(NAMES[5]));native.run();end=time.monotonic()+30
 while time.monotonic()<end:
  root.update();time.sleep(.01)
  if native.hybrid.completed and native.future is None:break
 check('native component selection UI',native.hybrid.completed and native.hybrid.selected=='positive');native.tabs.select(native.pages['Hybrid']);native.frame_all();root.update();capture(root,OUT/'native_component_selection.png')
finally:
 for callback in root.tk.call('after','info'):root.after_cancel(callback)
 native.close()
(P/'results/QK32_UI.json').write_text(json.dumps(dict(passed=True,checks=checks,count=len(checks),scope='Actual Windows Tk widgets/callbacks and workers; real save/load/export files. File-dialog selection not manually tested; owner exploratory review remains separate.'),indent=2)+'\n');print('QK32 WINDOWS UI PASSED',len(checks))
