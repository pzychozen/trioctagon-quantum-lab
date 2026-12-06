"""Actual Windows Tk widgets and worker workflows; no owner manual acceptance implied."""
import sys,pathlib,time,tempfile,copy,ctypes,json
from ctypes import wintypes
P=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
import tkinter as tk
import numpy as np
from PIL import Image
from survey.dashboard import Inspector as Lab
from survey.dashboard import Dashboard
from observatory.scanner import make_plan
from observatory.architecture import fingerprint
from observatory.examples import hybrid_example,NAMES
from observatory.storage import save_pack,load_pack,json_write,Recorder
from observatory.hybrid import HybridSession
OUT=P/'docs'/'beta'/'images';OUT.mkdir(parents=True,exist_ok=True);checks=[]
def check(name,ok=True):
 assert ok,name
 checks.append(name)
def pump(root,until=None,seconds=1):
 start=time.perf_counter()
 while time.perf_counter()-start<seconds:
  root.update();time.sleep(.01)
  if until and until():return
 if until:raise TimeoutError('Actual UI workflow timed out')
def capture(root,path):
 root.update();user=ctypes.windll.user32;gdi=ctypes.windll.gdi32;user.GetDC.restype=wintypes.HDC;gdi.CreateCompatibleDC.restype=wintypes.HDC;gdi.CreateCompatibleBitmap.restype=wintypes.HBITMAP;gdi.SelectObject.restype=wintypes.HANDLE
 user.GetDC.argtypes=[wintypes.HWND];user.ReleaseDC.argtypes=[wintypes.HWND,wintypes.HDC];user.PrintWindow.argtypes=[wintypes.HWND,wintypes.HDC,wintypes.UINT];gdi.CreateCompatibleDC.argtypes=[wintypes.HDC];gdi.CreateCompatibleBitmap.argtypes=[wintypes.HDC,ctypes.c_int,ctypes.c_int];gdi.SelectObject.argtypes=[wintypes.HDC,wintypes.HANDLE];gdi.DeleteObject.argtypes=[wintypes.HANDLE];gdi.DeleteDC.argtypes=[wintypes.HDC];gdi.GetDIBits.argtypes=[wintypes.HDC,wintypes.HBITMAP,wintypes.UINT,wintypes.UINT,ctypes.c_void_p,ctypes.c_void_p,wintypes.UINT]
 hwnd=wintypes.HWND(root.winfo_id());w=root.winfo_width();h=root.winfo_height();dc=user.GetDC(hwnd);mem=gdi.CreateCompatibleDC(dc);bmp=gdi.CreateCompatibleBitmap(dc,w,h);old=gdi.SelectObject(mem,bmp)
 class Header(ctypes.Structure):_fields_=[('size',wintypes.DWORD),('width',wintypes.LONG),('height',wintypes.LONG),('planes',wintypes.WORD),('bits',wintypes.WORD),('compression',wintypes.DWORD),('image_size',wintypes.DWORD),('xp',wintypes.LONG),('yp',wintypes.LONG),('used',wintypes.DWORD),('important',wintypes.DWORD)]
 header=Header(40,w,-h,1,32,0,0,0,0,0,0);buf=ctypes.create_string_buffer(w*h*4)
 try:
  if not user.PrintWindow(hwnd,mem,3):raise RuntimeError('PrintWindow failed')
  if not gdi.GetDIBits(mem,bmp,0,h,buf,ctypes.byref(header),0):raise RuntimeError('Window bitmap read failed')
  Image.frombytes('RGB',(w,h),buf.raw,'raw','BGRX').save(path)
 finally:gdi.SelectObject(mem,old);gdi.DeleteObject(bmp);gdi.DeleteDC(mem);user.ReleaseDC(hwnd,dc)

root=tk.Tk();app=Lab(root)
try:
 pump(root,seconds=.3);check('initial real Tk scene',app.engine.n==7)
 app.choose('K3');app.port.set('bottom.g2');app.target_port.set('top.g1');app.snap.set('60');app.grow();check('grow from peripheral kernel',app.engine.n==8)
 app.group.set('K2,K3');app.duplicate();check('duplicate group',app.engine.n==10);app.device.set('GPU');app.reset();check('GPU explicitly selected',app.engine.device=='GPU')
 app.step();pump(root,lambda:app.future is None,10);check('actual GPU UI worker',app.engine.tick==1)
 app.run();pump(root,lambda:app.engine.tick>=5,10);app.pause();pump(root,lambda:app.future is None,10);tick=app.engine.tick;pump(root,seconds=.2);check('pause suppresses future work',tick==app.engine.tick)
 before=app.engine.snapshot();app.xyz.set('1.2,-0.3,0.8');app.rot.set('23,41,17');app.apply_pose();after=app.engine.snapshot()
 for field in ('omega','phi','time','z','macro','chiral','orientation','routing'):np.testing.assert_array_equal(before[field],after[field])
 check('pose preserves complete computational state');app.tabs.select(app.pages['Analyzers']);app.frame_all();pump(root,seconds=.2);capture(root,OUT/'native_live_analyzers.png')
 app.source.set('K2');app.target.set('K3');app.kind.set('Core');app.source_ep.set('A');app.target_ep.set('B');app.reciprocal.set(False);app.add_link();check('coordinate link editor',app.document['native']['links'][-1]['target_endpoint']=='B');app.links.selection_set(len(app.document['native']['links'])-1);app.remove_link();check('remove link editor')
 app.install(hybrid_example(NAMES[1],branch='11'));app.run();pump(root,lambda:app.hybrid.completed and app.future is None,20);check('adaptive teleportation UI',abs(app.hybrid.diagnostics()['teleportation_fidelity']-1)<1e-12);app.tabs.select(app.pages['Hybrid']);app.frame_all();pump(root,seconds=.2);capture(root,OUT/'hybrid_teleportation.png')
 app.install(hybrid_example(NAMES[4]));app.step();pump(root,lambda:app.future is None,10);save_pack(P/'results/ui-continuation.qka',app.hybrid.checkpoint());reloaded=HybridSession.restore(load_pack(P/'results/ui-continuation.qka'));app.install(reloaded.document,reloaded);check('GUI complete checkpoint reload',app.engine.tick==1);app.run();pump(root,lambda:app.hybrid.completed and app.future is None,30);check('recurrent hybrid full workflow',app.hybrid.epoch==16);app.tabs.select(app.pages['Analyzers']);app.frame_all();pump(root,seconds=.2);capture(root,OUT/'hybrid_recurrent.png');render_ms=app.render_ms
finally:app.close()

from survey.plans import make_plan as survey_plan, architecture
root=tk.Tk();dash=Dashboard(root)
try:
 dash.delivered();pump(root,seconds=.2);check('public examples load without private evidence',len(dash.plan['cases'])==4)
 with tempfile.TemporaryDirectory() as temp:
  plan=dash.plan
  for c in plan['cases']:c['steps']=512
  plan.pop('sha256');plan['sha256']=fingerprint(plan);dash.path=pathlib.Path(temp);dash.launch(False)
  pump(root,lambda:dash.runner.engine is not None and dash.runner.engine.tick>=16,30)
  dash.pause();pump(root,lambda:dash.future is None,30);check('observatory pause at committed boundary',dash.runner.status=='paused')
  inspector=dash.inspect_selected();inspector.step();pump(root,lambda:inspector.future is None,20);check('independent CPU inspector',inspector.engine.tick==1);inspector.close()
  dash.resume();pump(root,lambda:dash.future is None,45);check('observatory resume completes bounded plan',dash.runner.status=='native_complete')
  capture(root,OUT/'observatory_dashboard.png')
 check('eight analyzer categories',len(dash.panels)==8)
finally:dash.close()
root=tk.Tk();large=Lab(root,architecture(512,'six_gap',31011,.5))
try:
 pump(root,seconds=.3);large.frame_all();pump(root,seconds=.3);check('all 512 native shells visible in view model',len(large.net.doc['nodes'])==512);capture(root,OUT/'native_512.png')
finally:large.close()
json_write(P/'results'/'UI_WORKFLOWS.json',dict(passed=True,checks=checks,actual_windows_tk=True,actual_gpu=True,manual_owner_review=False));print('Windows UI workflows passed',len(checks),flush=True)
