"""Optional foreground observatory session; no daemon or scheduled background job."""
import json,time,queue,tkinter as tk
from tkinter import ttk,filedialog,messagebox
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from .scanner import make_plan,validate_plan,Scanner
from .storage import json_write
from .resources import telemetry
from .ui import BG,PANEL,TEXT,MUTED,TEAL,ORANGE

class Dashboard:
 def __init__(self,root):
  self.root=root;root.title('QK30 · Progressive Research Observatory');root.geometry('1300x900');root.configure(bg=BG);self.pool=ThreadPoolExecutor(max_workers=1);self.future=None;self.scanner=None;self.messages=queue.Queue();self.plan=None;self.path=None;self.last_resource={};self.closed=False
  style=ttk.Style(root);style.theme_use('clam');style.configure('.',background=PANEL,foreground=TEXT,font=('Segoe UI',10));style.configure('TButton',padding=(8,5));style.configure('TEntry',fieldbackground=BG,foreground=TEXT);style.configure('TCombobox',fieldbackground=BG,foreground=TEXT)
  head=ttk.Frame(root,padding=16);head.pack(fill='x');ttk.Label(head,text='PROGRESSIVE RESEARCH OBSERVATORY',foreground=TEAL,font=('Segoe UI',21,'bold')).pack(anchor='w');ttk.Label(head,text='Frozen plans · original CPU reference · qualified float64 GPU candidate · all outcomes retained',foreground=MUTED).pack(anchor='w',pady=5)
  bar=ttk.Frame(root,padding=(16,0));bar.pack(fill='x');self.stage=tk.StringVar(value='calibration');ttk.Combobox(bar,textvariable=self.stage,values=('calibration','small','extended','large'),state='readonly',width=14).pack(side='left');self.device=tk.StringVar(value='GPU');ttk.Combobox(bar,textvariable=self.device,values=('CPU','GPU'),state='readonly',width=5).pack(side='left',padx=5)
  for name,fn in [('Freeze plan',self.freeze),('Load plan',self.load_plan),('Run',self.run),('Pause',self.pause),('Resume',self.resume),('Cancel',self.cancel),('Open experiment',self.open_experiment)]:ttk.Button(bar,text=name,command=lambda f=fn:self.guard(f)).pack(side='left',padx=3)
  self.title=tk.StringVar(value='Prepare calibration, then an initial bounded scan. Extended stages remain pending GPT review.');ttk.Label(root,textvariable=self.title,foreground=ORANGE,padding=16,wraplength=1250).pack(anchor='w');self.progress=ttk.Progressbar(root,maximum=100);self.progress.pack(fill='x',padx=16)
  grid=ttk.Frame(root,padding=16);grid.pack(fill='both',expand=True);self.panels={}
  for i,(key,title) in enumerate([('A','Synchronization'),('B','Chirality'),('C','Stability'),('D','Information propagation'),('E','Memory and observation'),('F','Information efficiency'),('G','Hybrid quantum'),('H','Computing resources')]):
   frame=ttk.LabelFrame(grid,text=f'{key} · {title}',padding=10);frame.grid(row=i//2,column=i%2,sticky='nsew',padx=5,pady=5);v=tk.StringVar(value='Waiting for recorded observations');ttk.Label(frame,textvariable=v,wraplength=560,justify='left',font=('Consolas',10)).pack(anchor='nw');self.panels[key]=v
  for i in range(4):grid.rowconfigure(i,weight=1)
  for i in range(2):grid.columnconfigure(i,weight=1)
  self.log=tk.Text(root,height=6,bg=BG,fg=TEXT,font=('Consolas',9),wrap='word');self.log.pack(fill='x',padx=16,pady=(0,12));root.protocol('WM_DELETE_WINDOW',self.close);root.after(100,self.poll)
 def guard(self,fn):
  try:return fn()
  except Exception as exc:messagebox.showerror('QK30 Observatory',str(exc),parent=self.root)
 def idle(self):
  if self.future is not None:raise ValueError('Pause or cancel, then wait for the completed checkpoint before changing a plan')
 def freeze(self):
  self.idle();p=filedialog.asksaveasfilename(parent=self.root,initialfile=self.stage.get()+'-PLAN.json',defaultextension='.json')
  if not p:return
  self.plan=make_plan(self.stage.get(),self.device.get());json_write(p,self.plan);self.title.set(f'Frozen {self.plan["stage"]}: {len(self.plan["runs"])} configurations × {self.plan["steps"]} updates · SHA {self.plan["sha256"][:16]}');self.log.insert('end',f'Plan: {p}\nBudgets: {self.plan["budget"]}\n')
 def load_plan(self):
  self.idle();p=filedialog.askopenfilename(parent=self.root,filetypes=[('Frozen scan plan','*.json')])
  if p:self.plan=validate_plan(json.loads(Path(p).read_text()));self.stage.set(self.plan['stage']);self.device.set(self.plan['device']);self.title.set('Loaded verified frozen plan '+self.plan['sha256'][:16])
 def run(self):
  self.idle()
  if self.plan is None:raise ValueError('Freeze or load a plan first')
  if self.plan['stage'] in ('extended','large'):raise ValueError('Prepared stage only. GPT review is required before expanding this campaign; use an explicitly approved headless plan later.')
  p=filedialog.askdirectory(parent=self.root,title='Choose an empty stage output folder')
  if p:self.path=Path(p);self.launch(False)
 def launch(self,resume):
  self.scanner=None
  def work():
   s=Scanner(self.plan,self.path,resume);self.scanner=s
   def update(scanner):
    # Only lightweight numbers cross into Tk; resource polling is at most 1 Hz.
    self.messages.put(dict(tick=scanner.engine.tick,status=scanner.status,rows=scanner.rows[-len(scanner.plan['runs']):],execution=scanner.engine.execution_seconds,observe=scanner.engine.observation_seconds,record=scanner.recording_seconds,wire=int(scanner.engine.host(scanner.engine.wire_bits)),vram=scanner.engine.peak_vram,failures=len(scanner.failures),elapsed=scanner.elapsed(),disk=sum(c['bytes'] for c in scanner.chunks),budget=scanner.plan['budget'],live=scanner.live.copy()))
   update(s);status=s.run(update);return status
  self.future=self.pool.submit(work);self.title.set('Explicit foreground scan session running; pause/cancel writes a completed checkpoint.')
 def pause(self):
  if self.scanner:self.scanner.pause.set();self.title.set('Pause requested. Finishing the current bounded chunk and checkpoint.')
 def cancel(self):
  if self.scanner:self.scanner.cancel.set();self.title.set('Cancellation requested. Existing outcomes and continuation will be preserved.')
 def resume(self):
  self.idle()
  if self.path is None:
   p=filedialog.askdirectory(parent=self.root,title='Select a stage with PLAN.json and CHECKPOINT')
   if not p:return
   self.path=Path(p);self.plan=validate_plan(json.loads((self.path/'PLAN.json').read_text()))
  self.launch(True)
 def open_experiment(self):
  from .ui import Lab
  from tkinter import simpledialog
  if not self.plan:raise ValueError('Load a plan first')
  i=simpledialog.askinteger('Open configuration',f'Configuration index 0–{len(self.plan["runs"])-1}',parent=self.root,minvalue=0,maxvalue=len(self.plan['runs'])-1)
  if i is not None:Lab(tk.Toplevel(self.root),self.plan['runs'][i]['document'])
 def poll(self):
  if self.closed:return
  latest=None
  while not self.messages.empty():latest=self.messages.get()
  if latest:
   r=latest;rows=r['rows'];self.progress['value']=r['tick']/self.plan['steps']*100;self.title.set(f'{self.plan["stage"]}: {r["tick"]}/{self.plan["steps"]} updates · {len(rows)} configurations · {r["status"]}');values=[x['state_rms'] for x in rows];self.panels['A'].set(f'Across-kernel RMS range {min(values):.5g} – {max(values):.5g}\nAll seeds and configurations retained.\nSingle-kernel RMS is identically zero.');self.panels['B'].set(f'Mean |Cz| range {min(x["chirality_magnitude"] for x in rows):.5g} – {max(x["chirality_magnitude"] for x in rows):.5g}\nRecorded sign flips: {sum(x["chirality_flips"] for x in rows)}');self.panels['C'].set(f'Max norm {max(x["norm_max"] for x in rows):.6g}\nFailed batches: {r["failures"]}\nReadout repetition ≠ complete-state recurrence.');self.panels['D'].set('Matched signal / disturbance histories are retained.\nNo spatial speed or physical attenuation law.\nStrong mixing is compared before nonlinear F.');self.panels['E'].set('Amplitude, common-phase and phase-aligned distances\nare exported separately. Passive observations and\nexplicit phase-sensitive queries are distinct.');self.panels['F'].set(f'Wire payload + headers {r["wire"]:,} bits\nCommitted compressed evidence {r["disk"]/1024**2:.2f} MiB\nFull numerical observations are chunked.');self.panels['G'].set('Native campaign is separate from hybrid protocols.\nH3/H5 functionality and measurement-feedback replay\nare verified in the application acceptance suite.');self.panels['H'].set(f'Compute {r["execution"]:.3f}s · observe {r["observe"]:.3f}s\nRecord {r["record"]:.3f}s · elapsed {r["elapsed"]:.1f}s\nPeak pool VRAM {r["vram"]/1024**2:.1f} MiB\nTime budget {r["budget"]["seconds"]}s; disk {r["budget"]["disk_mb"]} MiB')
  if self.future and self.future.done():
   try:status=self.future.result();self.log.insert('end',f'{status}: {self.path}\n');self.title.set(f'Session {status}. Evidence and resumable CHECKPOINT: {self.path}')
   except Exception as exc:self.log.insert('end','Stopped: '+str(exc)+'\n');self.title.set('Failed; inspect retained evidence and error.')
   self.future=None
  if latest:
   live=latest.get('live',{});resource=live.get('resources',{});self.panels['D'].set(f'Active deliveries {live.get("active_links",0)} · clipped {live.get("clipped_links",0)}\nDecoder error {live.get("decoder_error",0):.5g}\nMatched history controls distinguish signal from baseline.');hist=live.get('histories',{});self.panels['E'].set('\n'.join(f'{k}: full {v["full_distance"]:.4g}; passive C {v["passive_chirality_distance"]:.4g}' for k,v in hist.items()) or 'Calibration: no paired history claims.\nThe small stage adds phase, amplitude, query and disturbance controls.');h=live.get('hybrid_current');self.panels['G'].set(f'Completed hybrid demonstrations: {live.get("hybrid_completed",0)}\n'+(f'Current epoch {h["epoch"]}; norm {h["norm"]:.12f}\nQuantum operations {h["operation"]}; leakage {h["leakage"]:.3g}' if h else 'No quantum computation in the current native batch.'));old=self.panels['H'].get();self.panels['H'].set(old+f'\nRSS {resource.get("ram_rss_bytes",0)/1024**2:.1f} MiB · GPU utilization {resource.get("gpu_utilization_percent","n/a")}%')
  self.root.after(100,self.poll)
 def close(self):
  if self.scanner:self.scanner.cancel.set()
  self.closed=True;self.pool.shutdown(wait=True,cancel_futures=True);self.root.destroy()

def main():
 root=tk.Tk();Dashboard(root);root.mainloop()
if __name__=='__main__':main()
