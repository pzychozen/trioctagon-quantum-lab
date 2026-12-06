"""Isolated Tk construction workspace using the inherited shell renderer."""
import copy,json,time,threading,tkinter as tk
from tkinter import ttk,filedialog,messagebox,simpledialog
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from native_lab.ui import NativeLab,BG,PANEL,TEXT,MUTED,TEAL,ORANGE
from native_lab.examples import make_example,NAMES as OLD_NAMES
from native_lab.core import complex_pairs,observation_preparation
from .architecture import validate,wrap,grow,duplicate_group,overlap_warnings,PORT_NAMES,OUTPUTS,next_id,REFERENCE_SPACING
from .examples import NAMES,hybrid_example,network
from .engine import BatchEngine
from .hybrid import HybridSession
from .resources import Budget,telemetry
from .analysis import metrics
from .storage import json_write,save_pack,load_pack,Recorder,plain

class Lab:
 view=NativeLab.view;project=NativeLab.project;start_drag=NativeLab.start_drag;camera_drag=NativeLab.camera_drag;wheel=NativeLab.wheel;frame_all=NativeLab.frame_all
 def draw(self):
  NativeLab.draw(self)
  if not hasattr(self,'canvas') or not hasattr(self,'engine') or self.future is not None:return
  for item in self.canvas.find_all():
   if self.canvas.type(item)=='text' and self.canvas.itemcget(item,'text').startswith('Stored:'):
    self.canvas.itemconfigure(item,text=f'View cache: {self.net.record_bytes/1024:.1f} KiB | Wire: {self.net.wire_bits:,} bits | Compute total: {self.engine.execution_seconds:.3f}s | Observe total: {self.engine.observation_seconds:.3f}s')
 def __init__(self,root,document=None):
  self.root=root;root.title('TriOctagon Native Lab · v0.2-beta.1 · experimental');root.geometry('1530x960');root.minsize(1160,740);root.configure(bg=BG);self.future=None;self.running=False;self.closed=False;self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='qk30-session');self.hybrid=None;self.recorder=None;self.history=deque(maxlen=160);self.selected='K0';self.yaw=-28.;self.pitch=27.;self.zoom=65.;self.pan=np.zeros(2);self.drag=None;self.screen_nodes={};self.render_ms=0.;self.record_current=None;self.budget=Budget();self.started=time.perf_counter()
  style=ttk.Style(root);style.theme_use('clam');style.configure('.',background=PANEL,foreground=TEXT,font=('Segoe UI',10));style.configure('TButton',padding=(7,4));style.configure('TEntry',fieldbackground=BG,foreground=TEXT);style.configure('TCombobox',fieldbackground=BG,foreground=TEXT);style.map('TCombobox',fieldbackground=[('readonly',BG)],foreground=[('readonly',TEXT)]);style.configure('TNotebook.Tab',padding=(9,5))
  top=ttk.Frame(root,padding=12);top.pack(fill='x');ttk.Label(top,text='NATIVE LAB · EXPERIMENTAL',font=('Segoe UI',20,'bold'),foreground=TEAL).pack(side='left');ttk.Label(top,text='  Native recurrence + explicit classical bridges + joint quantum states',foreground=MUTED).pack(side='left')
  bar=ttk.Frame(root,padding=(12,0,12,6));bar.pack(fill='x');self.example=tk.StringVar(value='Six-gap simultaneous');ttk.Combobox(bar,textvariable=self.example,values=(*OLD_NAMES,*NAMES),width=28,state='readonly').pack(side='left');self.button(bar,'Open example',self.open_example);self.button(bar,'Load',self.load);self.button(bar,'Save network',self.save);self.button(bar,'Save checkpoint',self.save_checkpoint);self.button(bar,'Recording…',self.recording);self.button(bar,'Budget…',self.edit_budget)
  self.device=tk.StringVar(value='CPU');ttk.Combobox(bar,textvariable=self.device,values=('CPU','GPU'),width=5,state='readonly').pack(side='right');ttk.Label(bar,text='Native / quantum device (applied on Reset)').pack(side='right')
  body=ttk.Panedwindow(root,orient='horizontal');body.pack(fill='both',expand=True,padx=12);left=ttk.Frame(body);right=ttk.Frame(body,width=460);body.add(left,weight=3);body.add(right,weight=2)
  vb=ttk.Frame(left);vb.pack(fill='x');self.show_observers=tk.BooleanVar(value=False);self.show_ports=tk.BooleanVar(value=True);self.show_labels=tk.BooleanVar(value=False)
  for label,v in [('Gap anchors',self.show_ports),('Twelve observers',self.show_observers),('Vertex labels',self.show_labels)]:ttk.Checkbutton(vb,text=label,variable=v,command=self.draw).pack(side='left')
  self.button(vb,'Frame all',self.frame_all);self.canvas=tk.Canvas(left,bg=BG,highlightthickness=0);self.canvas.pack(fill='both',expand=True,pady=6);self.canvas.bind('<Configure>',lambda _:self.draw());self.canvas.bind('<Button-1>',self.select_canvas)
  for b in (2,3):self.canvas.bind(f'<Button-{b}>',lambda e,b=b:self.start_drag(e,b));self.canvas.bind(f'<B{b}-Motion>',self.camera_drag)
  self.canvas.bind('<MouseWheel>',self.wheel);ttk.Label(left,text='Right drag: orbit · Middle drag: pan · Wheel: zoom · Click: select\nShells stay fixed. A/B/C markers are numerical readouts, not simulated particles.',foreground=MUTED).pack(anchor='w')
  runbar=ttk.Frame(left,padding=(0,6));runbar.pack(fill='x')
  for label,fn in [('Run',self.run),('Pause',self.pause),('Step',self.step),('Reset',self.reset),('Run & Export',self.run_export)]:self.button(runbar,label,fn)
  self.interval=tk.StringVar(value='100');ttk.Entry(runbar,textvariable=self.interval,width=5).pack(side='right');ttk.Label(runbar,text='Display ms').pack(side='right');self.progress=tk.StringVar();ttk.Label(left,textvariable=self.progress,foreground=TEAL).pack(anchor='w',pady=5)
  self.graph=tk.Canvas(left,bg=BG,height=125,highlightthickness=0);self.graph.pack(fill='x');ttk.Label(left,text='Live: state disagreement (teal), |chirality| (amber). Independent display scales; raw values remain in records.',foreground=MUTED).pack(anchor='w')
  self.tabs=ttk.Notebook(right);self.tabs.pack(fill='both',expand=True);self.pages={}
  for name in ('Build','Connect','Inspect','Analyzers','Hybrid'):
   page=ttk.Frame(self.tabs,padding=10);self.tabs.add(page,text=name);self.pages[name]=page
  p=self.pages['Build'];self.node,self.node_box=self.field(p,'Selected kernel','K0',[]);self.node_box.bind('<<ComboboxSelected>>',lambda _:self.choose(self.node.get()));self.xyz,_=self.field(p,'Position x,y,z','0,0,0');self.rot,_=self.field(p,'Rotation degrees','0,0,0');self.button(p,'Apply pose, preserve live state',self.apply_pose,fill=True)
  self.port,_=self.field(p,'Grow from gap','top.g0',PORT_NAMES);self.target_port,_=self.field(p,'Matching gap','bottom.g0',PORT_NAMES);self.snap,_=self.field(p,'Spacing percent','100',('10','30','60','90','100','Custom'));self.custom,_=self.field(p,'Custom percent','100');self.align=tk.BooleanVar(value=True);self.exclusive=tk.BooleanVar(value=False);ttk.Checkbutton(p,text='Align matching gap normals',variable=self.align).pack(anchor='w');ttk.Checkbutton(p,text='Exclusive physical port occupancy',variable=self.exclusive,command=lambda:self.guard(self.apply_exclusive)).pack(anchor='w');self.button(p,'Grow from selected kernel + reset',self.grow,fill=True);self.group,_=self.field(p,'Group node IDs','K0');self.button(p,'Duplicate selected group + reset',self.duplicate,fill=True);self.button(p,'Delete selected kernel + reset',self.delete,fill=True);self.button(p,'Edit complete architecture JSON…',self.editor,fill=True);ttk.Label(p,text=f'100% = shell circumdiameter {REFERENCE_SPACING:.8g}.\nPlacement changes no state. Distance rules are separate.\nGroup duplication copies initial settings, not unknown quantum information.',foreground=MUTED,wraplength=425).pack(anchor='w',pady=10)
  p=self.pages['Connect'];self.source,_=self.field(p,'From','K0');self.target,_=self.field(p,'To','K1');self.source_ep,_=self.field(p,'Source output','Omega',OUTPUTS);self.target_ep,_=self.field(p,'Target coordinate','Omega',('Omega','A','B','C'));self.kind,_=self.field(p,'Attachment','Gap',('Basic','Core','Gap'));self.link_port,_=self.field(p,'Source gap','top.g0',PORT_NAMES);self.link_target_port,_=self.field(p,'Target gap','bottom.g0',PORT_NAMES);self.codec,_=self.field(p,'Codec','continuous',('continuous','phase12','relative12','ternary'));self.alpha,_=self.field(p,'Total coupling','0.15');self.weight,_=self.field(p,'Relative weight','1');self.distance_mode,_=self.field(p,'Attenuation','constant',('constant','distance'));self.distance_value,_=self.field(p,'Value / scale','1');self.distance_effect,_=self.field(p,'Attenuation acts on','weights',('weights','strength'));self.reciprocal=tk.BooleanVar(value=True);ttk.Checkbutton(p,text='Add reciprocal directed connection',variable=self.reciprocal).pack(anchor='w');self.button(p,'Add connection + reset',self.add_link,fill=True);self.links=tk.Listbox(p,bg=BG,fg=TEXT,height=4,selectbackground='#31596a');self.links.pack(fill='both',expand=True,pady=5);self.button(p,'Remove selected connection + reset',self.remove_link,fill=True)
  p=self.pages['Inspect'];self.state_text=self.text(p);self.input_ep,_=self.field(p,'Input coordinate','A',('A','B','C','Omega'));self.input_value,_=self.field(p,'Complex pairs','[[0.5,0.1]]');self.button(p,'Inject at next native update (40%)',self.inject,fill=True)
  p=self.pages['Analyzers'];self.analysis_labels={}
  for name in ('A · Synchronization','B · Chirality','C · Stability','D · Propagation','E · Memory','F · Information efficiency','G · Hybrid quantum','H · Computing resources'):
   f=ttk.LabelFrame(p,text=name,padding=5);f.pack(fill='x',pady=3);v=tk.StringVar(value='Initialization');ttk.Label(f,textvariable=v,wraplength=440,font=('Consolas',9)).pack(anchor='w');self.analysis_labels[name[0]]=v
  p=self.pages['Hybrid'];ttk.Label(p,text='Native values are classical controls. Quantum states remain in the accepted joint-state engine. Observable feedback is simulator-only. No physical direct controls or hardware advantage are asserted.',foreground=MUTED,wraplength=425).pack(anchor='w',pady=5);self.hybrid_text=self.text(p);self.button(p,'Edit typed bridges / schedules…',self.editor,fill=True)
  self.status=tk.StringVar(value='Ready');ttk.Label(root,textvariable=self.status,foreground=MUTED,padding=10,wraplength=1480).pack(fill='x');root.protocol('WM_DELETE_WINDOW',self.close)
  self.install(document or wrap(make_example()));root.after(100,self.frame_all)
 def button(self,parent,label,fn,fill=False):
  b=ttk.Button(parent,text=label,command=lambda:self.guard(fn));b.pack(fill='x',pady=3) if fill else b.pack(side='left',padx=3);return b
 def field(self,p,label,value,values=None):
  f=ttk.Frame(p);f.pack(fill='x',pady=3);ttk.Label(f,text=label,width=22).pack(side='left');v=tk.StringVar(value=value);w=ttk.Combobox(f,textvariable=v,values=values,state='readonly',width=22) if values is not None else ttk.Entry(f,textvariable=v,width=24);w.pack(side='left',fill='x',expand=True);return v,w
 def text(self,p):
  t=tk.Text(p,bg=BG,fg=TEXT,insertbackground=TEXT,font=('Consolas',10),wrap='word',width=46,height=12);t.pack(fill='both',expand=True,pady=6);return t
 def put(self,w,s):w.delete('1.0','end');w.insert('1.0',s)
 def guard(self,fn):
  try:return fn()
  except Exception as exc:self.status.set(str(exc));messagebox.showerror('QK30',str(exc),parent=self.root)
 def idle(self):
  if self.future is not None:raise ValueError('Pause and wait for the current completed operation before editing/exporting')
  self.running=False
 def install(self,d,restored=None):
  self.idle();self.document=validate(d)
  if self.recorder:self.recorder.flush();self.recorder=None
  if self.hybrid:self.hybrid.close()
  self.hybrid=None
  if restored is not None:
   if isinstance(restored,HybridSession):self.hybrid=restored;self.engine=restored.native
   else:self.engine=restored
   self.device.set(self.engine.device)
  elif d.get('hybrid'):self.hybrid=HybridSession(d,self.device.get(),self.device.get(),self.budget);self.engine=self.hybrid.native
  else:self.engine=BatchEngine([d],self.device.get(),self.budget)
  self.selected=self.selected if self.selected in self.engine.starts[0] else self.engine.ids[0][1];self.history.clear();self.refresh(full=True);self.status.set(f'{len(d["native"]["nodes"])} kernels · {len(d["native"]["links"])} directed links. Estimate: {self.engine.estimate["ram_bytes"]/1024**2:.1f} MiB RAM; quantum allocation is separate.');self.frame_all()
 def reset(self):self.install(self.document)
 def open_example(self):self.install(hybrid_example(self.example.get()) if self.example.get() in NAMES else wrap(make_example(self.example.get())))
 def choose(self,n):self.selected=n;self.node.set(n);self.source.set(n);self.refresh(full=True)
 def select_canvas(self,e):
  if self.screen_nodes:self.choose(min(self.screen_nodes,key=lambda k:np.linalg.norm(self.screen_nodes[k]-[e.x,e.y])))
 def grow(self):
  self.idle();d=copy.deepcopy(self.document);d['exclusive_ports']=self.exclusive.get();d,n=grow(d,self.selected,self.port.get(),float(self.custom.get() if self.snap.get()=='Custom' else self.snap.get()),self.target_port.get(),self.align.get());self.selected=n;self.install(d);self.status.set(f'Grown through inherited gap. Conservative overlap warnings: {len(overlap_warnings(d))}.')
 def duplicate(self):
  self.idle();selected=[x.strip() for x in self.group.get().split(',')];d,mapping=duplicate_group(self.document,selected);self.install(d)
 def delete(self):
  self.idle();d=copy.deepcopy(self.document);n=d['native'];n['nodes']=[x for x in n['nodes'] if x['id']!=self.selected];n['links']=[x for x in n['links'] if self.selected not in (x['source'],x['target'])];n['inputs']=[x for x in n.get('inputs',[]) if x['node']!=self.selected]
  for g in d['groups']:g['nodes']=[x for x in g['nodes'] if x!=self.selected]
  self.install(d)
 def apply_exclusive(self):
  self.idle();d=copy.deepcopy(self.document);d['exclusive_ports']=self.exclusive.get();self.document=validate(d);self.engine.docs[0]=copy.deepcopy(d)
 def apply_pose(self):
  self.idle();d=copy.deepcopy(self.document);n=next(n for n in d['native']['nodes'] if n['id']==self.selected);n['position']=[float(x) for x in self.xyz.get().split(',')];n['rotation']=[float(x) for x in self.rot.get().split(',')];d=validate(d)
  # Layout updates preserve all states. Explicit distance policies are recompiled
  # by restoring the same complete checkpoint with the revised architecture.
  from .architecture import fingerprint
  data=self.engine.checkpoint();data['documents']=[d];data['fingerprints']=[fingerprint(d)];engine=BatchEngine.restore(data,budget=self.budget);self.engine=engine;self.document=d
  if self.hybrid:self.hybrid.native=engine;self.hybrid.document=d
  self.refresh(full=True);self.status.set('Live native and quantum states preserved. Only explicitly configured distance policies can change subsequent communication.')
 def add_link(self):
  self.idle();d=copy.deepcopy(self.document);d['native']['settings']['coupling']=float(self.alpha.get());policy=dict(mode=self.distance_mode.get(),effect=self.distance_effect.get(),**({'value':float(self.distance_value.get())} if self.distance_mode.get()=='constant' else {'scale':float(self.distance_value.get()),'power':1.}))
  e=dict(source=self.source.get(),target=self.target.get(),kind=self.kind.get(),source_endpoint=self.source_ep.get(),target_endpoint=self.target_ep.get(),codec=self.codec.get(),weight=float(self.weight.get()),enabled=True,attenuation=policy)
  if e['kind']=='Gap':e.update(source_port=self.link_port.get(),target_port=self.link_target_port.get())
  edges=[e]
  if self.reciprocal.get():
   r=copy.deepcopy(e)
   for a,b in [('source','target'),('source_endpoint','target_endpoint')]+([('source_port','target_port')] if e['kind']=='Gap' else []):r[a],r[b]=r[b],r[a]
   edges.append(r)
  for e in edges:e['id']=next_id({x['id'] for x in d['native']['links']},'L');d['native']['links'].append(e)
  self.install(d)
 def remove_link(self):
  self.idle();ix=self.links.curselection()
  if not ix:raise ValueError('Select a link')
  d=copy.deepcopy(self.document);d['native']['links'].pop(ix[0]);self.install(d)
 def inject(self):
  self.idle();a=np.asarray(json.loads(self.input_value.get()),float);self.engine.inject(self.selected,a[:,0]+1j*a[:,1],endpoint=self.input_ep.get());self.status.set('Input scheduled for the next native update; checkpoint includes it.')
 def editor(self):
  self.idle();w=tk.Toplevel(self.root);w.title('QK30 versioned architecture · JSON');w.geometry('920x760');t=tk.Text(w,bg=BG,fg=TEXT,insertbackground=TEXT,font=('Consolas',10));t.pack(fill='both',expand=True);t.insert('1.0',json.dumps(self.document,indent=2));ttk.Button(w,text='Validate and apply + reset',command=lambda:self.guard(lambda:(self.install(json.loads(t.get('1.0','end'))),w.destroy()))).pack(pady=6)
 def save(self):
  self.idle();p=filedialog.asksaveasfilename(defaultextension='.json',initialfile='qk30-network.json',parent=self.root)
  if p:json_write(p,self.document);self.status.set('Saved versioned architecture and declared initial states.')
 def save_checkpoint(self):
  self.idle();p=filedialog.asksaveasfilename(defaultextension='.qka',initialfile='qk30-continuation.qka',parent=self.root)
  if p:
   if self.recorder:self.recorder.flush()
   save_pack(p,self.hybrid.checkpoint() if self.hybrid else self.engine.checkpoint());self.status.set('Saved complete native/quantum continuation, pending inputs, messages and random state.')
 def load(self):
  self.idle();p=filedialog.askopenfilename(filetypes=[('QK30 / QK29','*.json *.qka')],parent=self.root)
  if not p:return
  if p.endswith('.qka'):
   data=load_pack(p);restored=HybridSession.restore(data,self.budget) if data.get('schema')=='qk30-hybrid-checkpoint' else BatchEngine.restore(data,budget=self.budget);self.install(restored.document if isinstance(restored,HybridSession) else restored.docs[0],restored)
  else:
   d=json.loads(Path(p).read_text(encoding='utf-8'))
   if isinstance(d,dict) and d.get('schema') in ('trioctagon-native-experiment','trioctagon-native-checkpoint'):
    from .compatibility import legacy_continuation
    restored=legacy_continuation(d,self.device.get(),self.budget);self.install(restored.docs[0],restored);self.status.set('Restored exact QK29 computational continuation. The original chronological JSON remains unchanged on disk.');return
   if isinstance(d,list):
    i=simpledialog.askinteger('Configuration list',f'Select configuration 0–{len(d)-1}',parent=self.root,minvalue=0,maxvalue=len(d)-1)
    if i is None:return
    d=d[i]['document']
   self.install(validate(d))
 def edit_budget(self):
  self.idle();s=simpledialog.askstring('Execution budgets','RAM MB, VRAM MB, GPU reserve MB, disk MB, seconds',initialvalue=','.join(str(getattr(self.budget,k)) for k in ('ram_mb','vram_mb','gpu_reserve_mb','disk_mb','seconds')),parent=self.root)
  if s:
   a=s.split(',');self.budget=Budget(*[int(v) for v in a[:4]],float(a[4]),self.budget.authorize_large);self.engine.budget=self.budget;self.engine.budget.check(self.engine.estimate,self.engine.device)
 def recording(self):
  self.idle();mode=simpledialog.askstring('Recording mode','architecture / checkpoint / summary / selected / full',initialvalue='summary',parent=self.root)
  if not mode:return
  p=filedialog.askdirectory(title='Choose an empty recording directory',parent=self.root)
  if p:
   if self.recorder:self.recorder.flush()
   self.recorder=Recorder(p,mode,selected=[self.engine.starts[0][self.selected]],disk_mb=self.budget.disk_mb);json_write(Path(p)/'architecture.json',self.document);save_pack(Path(p)/'INITIAL_CHECKPOINT',self.hybrid.checkpoint() if self.hybrid else self.engine.checkpoint());self.status.set(f'{mode} recording enabled. Bounded chunks, no whole-history JSON in RAM.')
 def run_export(self):self.recording();self.run() if self.recorder else None
 def run(self):
  if self.hybrid and self.hybrid.completed:self.status.set('Hybrid schedule complete. Reset to replay, or edit the declared epoch count.');return
  self.running=True
  if self.future is None:self.submit()
 def pause(self):self.running=False;self.status.set('Pausing at the current completed operation; state retained.')
 def step(self):
  self.running=False
  if self.future is None:self.submit()
 def submit(self):
  if self.closed or self.future is not None:return
  def work():
   self.engine.budget.check(self.engine.estimate,self.engine.device,elapsed=time.perf_counter()-self.engine.started)
   result=self.hybrid.step() if self.hybrid else self.engine.step();self.engine.sync();m=metrics(self.engine);h=self.hybrid.diagnostics() if self.hybrid else None
   if self.recorder:
    if h is not None and self.recorder.mode=='full':
     h['joint_quantum_state']=self.hybrid.quantum.state.read(0,2**self.hybrid.quantum.doc.qubits);h['latest_events']=self.hybrid.quantum.deltas;h['rng']=copy.deepcopy(self.hybrid.quantum.rng.bit_generator.state);h['pending_messages']=copy.deepcopy(self.hybrid.quantum.pending)
    self.recorder.append(self.engine,m,h)
    if not self.running or (self.hybrid and self.hybrid.completed):self.recorder.flush();save_pack(self.recorder.path/'CHECKPOINT',self.hybrid.checkpoint() if self.hybrid else self.engine.checkpoint())
   return m,h
  self.future=self.pool.submit(work);self.root.after(20,self.poll)
 def poll(self):
  if self.closed:return
  if not self.future.done():self.root.after(20,self.poll);return
  try:m,h=self.future.result();self.last_metrics=m;self.last_hybrid=h
  except Exception as exc:self.running=False;self.status.set('Stopped: '+str(exc))
  self.future=None;self.refresh()
  if self.hybrid and self.hybrid.completed:self.running=False;self.status.set('Hybrid schedule completed; quantum state and measurement records remain available.')
  if self.running:
   try:delay=max(20,min(3000,int(self.interval.get())))
   except ValueError:delay=100;self.interval.set('100')
   self.root.after(delay,lambda:self.submit() if self.running else None)
 def record(self):return self.record_current
 def refresh(self,full=False):
  e=self.engine;s=e.snapshot();states={};diagnostics={}
  for i,(_,key) in enumerate(e.ids):
   states[key]=dict(Omega=complex_pairs(s['omega'][i]),phi_index=int(s['phi'][i]),cycle_stage=int(s['cycle'][i]),identity_state=int(s['identity'][i]),z=float(s['z'][i]),Z_macro=s['macro'][i].tolist(),Z_chiral=s['chiral'][i].tolist(),Z_vec=s['orientation'][i].tolist(),t=float(s['time'][i]),step=int(s['step_count'][i]));diagnostics[key]=dict(kappa=float(np.linalg.norm(s['omega'][i])),triad_coherence=float(abs(np.mean(np.exp(3j*np.angle(s['omega'][i]))))))
  active=e.host(e.active) if hasattr(e,'active') else np.zeros(e.e,bool);self.record_current=dict(states=states,diagnostics=diagnostics,messages=[{'link':row[1]['id']} for i,row in enumerate(e.edge_rows) if active[i]],execution_seconds=e.execution_seconds,observation_seconds=e.observation_seconds)
  # Rendering is an explicitly bounded view, never a truncation of computational state.
  viewdoc=copy.deepcopy(self.document['native']);visible={n['id'] for n in viewdoc['nodes'][:256]};visible.add(self.selected);viewdoc['nodes']=[n for n in viewdoc['nodes'] if n['id'] in visible];viewdoc['links']=[x for x in viewdoc['links'] if x['source'] in visible and x['target'] in visible]
  self.net=SimpleNamespace(doc=viewdoc,nodes={key:e.native[i] for i,(_,key) in enumerate(e.ids)},wire_bits=s['wire_bits'],record_bytes=sum(len(json.dumps(v)) for v in states.values()))
  if full:
   self.node_box['values']=list(states);self.node.set(self.selected);n=next(n for n in self.document['native']['nodes'] if n['id']==self.selected);self.xyz.set(','.join(map(str,n['position'])));self.rot.set(','.join(map(str,n.get('rotation',[0,0,0]))));self.alpha.set(str(self.document['native']['settings']['coupling']));self.exclusive.set(self.document.get('exclusive_ports',False));self.links.delete(0,'end')
   for x in self.document['native']['links']:self.links.insert('end',f'{x["id"]}: {x["source"]} → {x["target"]} {x["kind"]}')
  self.put(self.state_text,json.dumps(states[self.selected],indent=2));m=metrics(e);self.history.append(m);h=self.hybrid.diagnostics() if self.hybrid else None
  self.put(self.hybrid_text,json.dumps(plain(h),indent=2) if h else 'No quantum bridge in this architecture.\nNative complex cancellation remains classical.');self.progress.set(f'{e.device} float64 · native tick {e.tick} · {e.n} kernels · {e.e} links · quantum ops {self.hybrid.quantum.index if self.hybrid else 0}')
  v=self.analysis_labels;v['A'].set(f'RMS {m["state_rms"]:.5g} · phase alignment {m["phase_alignment"]:.4f}\nInternal harmonic-3 coherence {m["harmonic3_coherence"]:.4f}');v['B'].set(f'+ {m["chirality_positive"]:.1%} / − {m["chirality_negative"]:.1%} / near zero {m["chirality_zero"]:.1%}\nMean |Cz| {m["chirality_magnitude"]:.5g}');v['C'].set(f'Max norm {m["norm_max"]:.5g} · Δ1 {m["delta1"]:.4g} · Δ2 {m["delta2"]:.4g}\nOmega repetition alone is not a complete-state cycle.');v['D'].set(f'Active links {m["active_links"]:.0f} · clipped {m["clipped_links"]:.0f}\nArrival / attenuation require matched scanner controls.');v['E'].set(f'Distance from initial Ω {m["initial_distance"]:.4g}\nState separation ≠ retrieval. Scanner separates phase / amplitude.');v['F'].set(f'Wire payload + headers {m["wire_bits"]:,} bits\nDecoder error {m["decoder_error"]:.3g} · live arrays {m["state_bytes"]:,} B');v['G'].set(f'Norm {h["norm"]:.12f} · leakage {h["leakage"]:.3g}\nProgram {h["program"]} · epoch {h["epoch"]}' if h else 'Native-only · no quantum claim');v['H'].set(f'Compute {e.execution_seconds:.3f}s · observe {e.observation_seconds:.3f}s\nRender {self.render_ms:.1f}ms · VRAM peak {e.peak_vram/1024**2:.1f} MiB\nRAM budget {self.budget.ram_mb} MiB · display ≤256 shells')
  self.draw();self.graph.delete('all');w=max(self.graph.winfo_width(),200)
  for field,color in [('state_rms',TEAL),('chirality_magnitude',ORANGE)]:
   vals=[r[field] for r in self.history]
   if len(vals)>1:scale=max(max(vals),1e-12);points=np.array([(8+i*(w-16)/(len(vals)-1),112-v/scale*100) for i,v in enumerate(vals)]);self.graph.create_line(*points.ravel(),fill=color,width=2)
 def close(self):
  self.running=False;self.closed=True;self.pool.shutdown(wait=True,cancel_futures=True)
  if self.recorder:self.recorder.flush();save_pack(self.recorder.path/'CHECKPOINT',self.hybrid.checkpoint() if self.hybrid else self.engine.checkpoint())
  if self.hybrid:self.hybrid.close()
  self.root.destroy()

def main():
 root=tk.Tk();Lab(root);root.mainloop()
if __name__=='__main__':main()
