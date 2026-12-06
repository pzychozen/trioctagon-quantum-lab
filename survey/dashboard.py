"""Foreground survey monitor with one-slot notifications and independent inspection."""
from . import bootstrap
from .runner import Runner,LatestMailbox
from .plans import validate_plan
from observatory.ui import Lab,BG,PANEL,TEXT,MUTED,TEAL,ORANGE
from observatory.resources import Budget
from pathlib import Path
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
import json,copy,time

class Inspector(Lab):
    def draw(self):
        # The accepted view caches 256 shells. QK31's explicit 512-shell
        # inspection envelope renders the complete document, without touching
        # its backend state or the original application's implementation.
        if hasattr(self,'net') and hasattr(self,'document'):self.net.doc=self.document['native']
        super().draw()
        if hasattr(self,'analysis_labels'):
            label=self.analysis_labels.get('H')
            if label:label.set(label.get().replace('display ≤256 shells','display ≤512 shells (QK31 view)'))
    def frame_all(self):
        # Extend only the inherited viewport's zoom range. Exact original mesh,
        # marker and pose functions remain the geometric authority.
        from native_lab import ui as inherited
        import numpy as np
        points=[];states=self.record()['states']
        for n in self.net.doc['nodes']:
            local=np.concatenate([inherited.VERTICES-inherited.CENTRE,inherited.face_markers(inherited.from_pairs(states[n['id']]['Omega']))-inherited.CENTRE])
            if self.show_observers.get() and n['id']==self.selected:local=np.concatenate([local,(inherited.observer_shells()-inherited.CENTRE).reshape(-1,3)])
            points.extend(local@inherited.pose(n.get('rotation',[0,0,0])).T+np.array(n['position']))
        view=np.array(points)@self.view().T;low=view.min(0);high=view.max(0);span=np.maximum(high-low,.5);self.zoom=max(.02,min((max(self.canvas.winfo_width(),300)-100)/span[0],(max(self.canvas.winfo_height(),300)-160)/span[2],400));center=(low+high)/2;self.pan=np.array([-center[0],center[2]])*self.zoom;self.draw()
    def wheel(self,e):
        self.zoom=max(.02,min(400,self.zoom*(1.12 if e.delta>0 else 1/1.12)));self.draw()
    def install(self,d,restored=None):
        if len(d['native']['nodes'])>512:raise ValueError('Inspection envelope ends at 512 native kernels')
        self.budget=Budget(ram_mb=4096,vram_mb=4096,disk_mb=1024,seconds=3600,authorize_large=True)
        super().install(d,restored)

class Dashboard:
    def __init__(self,root,path=None):
        self.root=root;root.title('TriOctagon Research Observatory · v0.2-beta.1');root.geometry('1420x960');root.minsize(1050,760);root.configure(bg=BG)
        self.path=None;self.plan=None;self.future=None;self.runner=None;self.closed=False;self.mailbox=LatestMailbox();self.pool=ThreadPoolExecutor(max_workers=1);self.inspectors=[];self.history=deque(maxlen=160);self.last_selected=None;self.last_live=None;self.last_read=0.;self.last_report=0.;self.report_cache={};self.render_seconds=0.;self.disk_current=0
        style=ttk.Style(root);style.theme_use('clam');style.configure('.',background=PANEL,foreground=TEXT,font=('Segoe UI',10));style.configure('TButton',padding=(9,5));style.configure('Treeview',background=BG,fieldbackground=BG,foreground=TEXT,rowheight=25);style.configure('TCombobox',fieldbackground=BG,foreground=TEXT)
        style.map('TCombobox',fieldbackground=[('readonly',BG)],foreground=[('readonly',TEXT)])
        head=ttk.Frame(root,padding=14);head.pack(fill='x');ttk.Label(head,text='RESEARCH OBSERVATORY · EXPERIMENTAL',foreground=TEAL,font=('Segoe UI',22,'bold')).pack(anchor='w');ttk.Label(head,text='QK31   /   Matched experiments · native CPU authority · float64 GPU · bounded evidence',foreground=MUTED).pack(anchor='w',pady=4)
        bar=ttk.Frame(root,padding=(14,0));bar.pack(fill='x');self.stage=tk.StringVar(value='A');ttk.Combobox(bar,textvariable=self.stage,values=('A','B','C'),state='readonly',width=4).pack(side='left')
        for label,fn in [('Load example plan',self.delivered),('Open stage folder',self.open_folder),('Run a fresh copy',self.new_run),('Pause',self.pause),('Resume',self.resume),('Stop',self.cancel),('Inspect selection',self.inspect_selected)]:ttk.Button(bar,text=label,command=lambda f=fn:self.guard(f)).pack(side='left',padx=3)
        self.status=tk.StringVar(value='Load a bounded example or open your own survey folder. Scanning requires a qualified NVIDIA GPU. Nothing runs automatically.');ttk.Label(root,textvariable=self.status,foreground=ORANGE,padding=14,wraplength=1340).pack(fill='x');self.progress=ttk.Progressbar(root,maximum=100);self.progress.pack(fill='x',padx=14)
        self.tabs=ttk.Notebook(root);self.tabs.pack(fill='both',expand=True,padx=14,pady=10);overview=ttk.Frame(self.tabs);self.tabs.add(overview,text='Eight analyzers');self.panels={}
        for i,title in enumerate(('Synchronization','Chirality','Stability','Propagation / routing','Memory / observation','Information efficiency','Hybrid quantum','Computing resources')):
            key=chr(65+i);frame=ttk.LabelFrame(overview,text=key+' · '+title,padding=9);frame.grid(row=i//2,column=i%2,sticky='nsew',padx=5,pady=5);v=tk.StringVar(value='Waiting for recorded evidence');ttk.Label(frame,textvariable=v,wraplength=620,font=('Consolas',10),justify='left').pack(anchor='nw');self.panels[key]=v
        for i in range(4):overview.rowconfigure(i,weight=1)
        for i in range(2):overview.columnconfigure(i,weight=1)
        inspect=ttk.Frame(self.tabs);self.tabs.add(inspect,text='Configurations & live trajectory');self.case=tk.StringVar();self.case_box=ttk.Combobox(inspect,textvariable=self.case,state='readonly',width=95);self.case_box.pack(fill='x',padx=8,pady=8);self.case_box.bind('<<ComboboxSelected>>',lambda _:self.select_case());self.graph=tk.Canvas(inspect,bg=BG,height=240,highlightthickness=0);self.graph.pack(fill='x',padx=8);self.graph.bind('<Configure>',lambda _:self.draw_graph());ttk.Label(inspect,text='Recorded across-kernel RMS for the selected configuration. No interpolated physical motion. Up to 160 recent samples.',foreground=MUTED).pack(anchor='w',padx=8)
        self.tree=ttk.Treeview(inspect,columns=('id','tick','rms','group','chiral','failure'),show='headings',height=10)
        for k,title,width in [('id','Configuration',530),('tick','Tick',60),('rms','RMS',110),('group','Largest component',140),('chiral','Mean |chirality|',130),('failure','Status',130)]:self.tree.heading(k,text=title);self.tree.column(k,width=width)
        self.tree.pack(fill='both',expand=True,padx=8,pady=8);self.tree.bind('<<TreeviewSelect>>',self.tree_select)
        plots=ttk.Frame(self.tabs);self.tabs.add(plots,text='Coupling curves & distributions');pb=ttk.Frame(plots);pb.pack(fill='x');self.plot=tk.StringVar(value='coupling_response');ttk.Combobox(pb,textvariable=self.plot,values=('coupling_response','regime_map','selected_trajectories','memory_retention'),state='readonly').pack(side='left',padx=8,pady=8);ttk.Button(pb,text='Display recorded plot',command=lambda:self.guard(self.show_plot)).pack(side='left');self.plot_label=ttk.Label(plots,text='Plots become available after stage export.');self.plot_label.pack(fill='both',expand=True)
        self.footer=tk.StringVar(value='Native kernels are not qubits. Inspection runs a separate initial-state copy; it does not alter the survey.');ttk.Label(root,textvariable=self.footer,foreground=MUTED,padding=10,wraplength=1360).pack(fill='x');root.protocol('WM_DELETE_WINDOW',self.close)
        if path:self.load_path(path)
        self.poll_id=root.after(100,self.poll)
    def guard(self,fn):
        try:return fn()
        except Exception as exc:self.status.set(str(exc));messagebox.showerror('QK31',str(exc),parent=self.root)
    def idle(self):
        if self.future:raise ValueError('Pause and wait for the committed checkpoint first')
    def load_path(self,path):
        self.idle();path=Path(path);plan=validate_plan(json.loads((path/'PLAN.json').read_text()));self.path=path;self.plan=plan;self.stage.set(plan['stage']);self.case_box['values']=[c['id'] for c in plan['cases']];self.case.set(plan['cases'][0]['id']);self.last_read=0.;self.last_report=0.;self.report_cache={};self.history.clear();self.status.set('Viewing '+str(path));self.refresh_files(True)
    def delivered(self):
        self.idle();self.path=None
        self.plan=validate_plan(json.loads((bootstrap.ROOT/'examples/observatory'/(self.stage.get()+'.json')).read_text()))
        self.case_box['values']=[c['id'] for c in self.plan['cases']];self.case.set(self.plan['cases'][0]['id'])
        self.report_cache={};self.history.clear();self.last_live=None
        updates=sum(c['kernels']*c['steps'] for c in self.plan['cases'])
        self.status.set(f"Example {self.stage.get()}: {len(self.plan['cases'])} configurations, {updates:,} updates; GPU; {self.plan['budget']['seconds']:g}s wall limit. Run a fresh copy to begin.")
    def open_folder(self):
        p=filedialog.askdirectory(parent=self.root,title='Stage folder containing PLAN.json')
        if p:self.load_path(p)
    def new_run(self):
        self.idle()
        if self.plan is None:self.delivered()
        p=filedialog.askdirectory(parent=self.root,title='Choose an empty output directory for a fresh native survey')
        if not p:return
        p=Path(p)
        if any(p.iterdir()):raise ValueError('Choose an empty directory; delivered evidence is preserved')
        self.path=p;self.launch(False)
    def launch(self,resume):
        self.idle();self.runner=Runner(self.plan,self.path,resume,self.mailbox);self.future=self.pool.submit(self.runner.run);self.status.set('Running native survey. Memory/hybrid campaigns and verification use the documented stage CLI.');self.last_read=0
    def pause(self):
        if self.runner and self.future:self.runner.pause.set();self.status.set('Pause requested; finishing the bounded chunk and committing a checkpoint.')
        else:self.status.set('Read-only monitor: this window does not control a separately launched CLI process.')
    def cancel(self):
        if self.runner and self.future:self.runner.cancel.set();self.status.set('Stop requested. Committed evidence will remain resumable.')
    def resume(self):
        self.idle()
        if not self.path or not (self.path/'CURRENT.json').exists():raise ValueError('Open a stage with a committed continuation')
        # Published results are read-only through this application.
        if self.path.resolve().is_relative_to((bootstrap.ROOT/'results').resolve()):raise ValueError('Copy a delivered stage to a working folder before resuming it')
        self.launch(True)
    def select_case(self):self.history.clear();self.last_selected=self.case.get();self.draw_graph()
    def tree_select(self,event=None):
        selected=self.tree.selection()
        if selected:self.case.set(self.tree.item(selected[0])['values'][0]);self.select_case()
    def inspect_selected(self):
        if not self.plan:raise ValueError('Open a stage first')
        case=next(c for c in self.plan['cases'] if c['id']==self.case.get());window=tk.Toplevel(self.root);app=Inspector(window,copy.deepcopy(case['document']));window.title('QK31 · Independent configuration inspection · '+case['id']);self.inspectors.append(app);self.footer.set('Opened a CPU inspection copy at its initial state. The survey continues independently.');return app
    def refresh_files(self,force=False):
        if not self.path:return
        now=time.perf_counter()
        if force or now-self.last_read>=1:
            p=self.path/'LIVE.json'
            if p.exists():self.render(json.loads(p.read_text()))
            self.last_read=now
        if force or now-self.last_report>=5:
            self.disk_current=sum(p.stat().st_size for p in self.path.rglob('*') if p.is_file())
            for key in ('MEMORY','HYBRID','OUTCOMES','DISTRIBUTIONS','INTERESTING','VERIFICATION'):
                p=self.path/(key+'.json')
                if p.exists():self.report_cache[key]=json.loads(p.read_text())
            self.last_report=now
            if self.last_live:self.render(self.last_live)
    def render(self,live):
        start=time.perf_counter();self.last_live=live;rows=live['metrics'] or self.report_cache.get('OUTCOMES',[]);status=live['status'];self.progress['value']=100*live['completed']/max(1,live['total']);self.status.set(f"Stage {live['stage']} · {status} · {live['completed']}/{live['total']} configurations · batch {live['batch']}/{live['batches']} · native tick {live['tick']}")
        if rows:
            self.panels['A'].set(f"RMS range {min(r['rms'] for r in rows):.5g} – {max(r['rms'] for r in rows):.5g}\nLargest adjacent component: {max(r['largest_subgroup_fraction'] for r in rows):.1%}\nProximity threshold 0.001; grouping is a diagnostic, not a computational claim.")
            self.panels['B'].set(f"Mean |Cz| range {min(r['chirality_magnitude'] for r in rows):.5g} – {max(r['chirality_magnitude'] for r in rows):.5g}\nRaw sampled sign flips: {sum(r['sampled_sign_flips'] for r in rows)} (includes near-zero residuals)\nRobust 1e-10-deadband changes are exported separately.")
            self.panels['C'].set(f"Maximum norm {max(r['norm_max'] for r in rows):.6g}\nFailures in shown outcomes: {sum(r['failure']!=0 for r in rows)}\nNo finite-horizon result establishes global stability or complete-state recurrence.")
            self.panels['D'].set(f"Delivered payload totals: {sum(r['wire_bits'] for r in rows):,} bits\nFixed, rotating, chiral and six-gap policies are recorded separately.\nPulse / cancel / reinforce comparisons are in MATCHED_CONTROLS.json.")
            self.tree.delete(*self.tree.get_children())
            for r in rows:self.tree.insert('', 'end',values=(r['id'],r['tick'],f"{r['rms']:.6g}",f"{r['largest_subgroup_fraction']:.1%}",f"{r['chirality_magnitude']:.5g}",'valid' if not r['failure'] else 'frozen failure'))
            selected=next((r for r in rows if r['id']==self.case.get()),None)
            if selected:
                point=(selected['tick'],selected['rms'])
                if not self.history or self.history[-1]!=point:self.history.append(point)
            self.draw_graph()
        mem=self.report_cache.get('MEMORY');hybrid=self.report_cache.get('HYBRID')
        self.panels['E'].set(('Held-out retrieval conditions: '+str(len(mem['conditions']))+'\nActive accuracy range '+f"{min(r['readouts']['active_compact']['accuracy'] for r in mem['conditions']):.1%} – {max(r['readouts']['active_compact']['accuracy'] for r in mem['conditions']):.1%}"+'\nOne-bit task-specific register: 100%. Full comparisons remain in MEMORY.json.') if mem else 'Retrieval campaign has not yet been exported.\nState separation alone is not successful retrieval.')
        self.panels['F'].set(f"Complete stage disk use {max(self.disk_current,live['disk_bytes'])/1024**2:.1f} / {live['disk_budget_bytes']/1024**2:.0f} MiB\nBuffered frames {live['buffered_frames']} · dashboard pending snapshots ≤ 1\nCompressed records do not imply a more efficient mathematical representation.")
        good=[r for r in hybrid['rows'] if r.get('teleportation_fidelity') is not None and r['corrected'] and not r['disconnected']] if hybrid else []
        self.panels['G'].set((f"Hybrid/control cases: {len(hybrid['rows'])}; quantum registers 0–4 qubits\nCorrected connected teleportation minimum fidelity: {min(r['teleportation_fidelity'] for r in good):.12f}\nUncorrected/disconnected controls and feedback events are retained.") if hybrid else 'Native scan contains no quantum computation.\nH1–H5 results appear after the separate hybrid campaign.\nNative network size does not increase quantum capacity.')
        r=live['resource'];self.panels['H'].set(f"GPU chunk time {live['gpu_seconds']:.2f}s · compute wall {live['compute_wall_seconds']:.2f}s\nObservation {live['observation_seconds']:.2f}s · elapsed {live['elapsed']:.1f}s\nLast native-run sample: RSS {r.get('ram_rss_bytes',0)/1024**2:.1f} MiB · pool {r.get('gpu_pool_reserved_bytes',0)/1024**2:.1f} MiB\nRecorded shared-device utilization {r.get('gpu_utilization_percent','unavailable')}%")
        self.render_seconds+=time.perf_counter()-start
    def draw_graph(self):
        self.graph.delete('all');w=max(300,self.graph.winfo_width());h=max(100,self.graph.winfo_height());self.graph.create_text(15,15,anchor='nw',fill=TEAL,text=self.case.get())
        points=list(self.history)
        if len(points)<2:
            values=self.report_cache.get('INTERESTING',{}).get('trajectories',{}).get(self.case.get(),[]);points=[(v[0],v[1]) for v in values][-160:]
        if not points:return
        lo=min(v for _,v in points);hi=max(v for _,v in points);start=points[0][0];end=max(start+1,points[-1][0]);xy=[]
        for t,v in points:xy.extend((55+(w-75)*(t-start)/(end-start),h-30-(h-70)*(v-lo)/max(hi-lo,1e-12)))
        if len(points)>1:self.graph.create_line(*xy,fill=TEAL,width=2)
        self.graph.create_text(10,45,anchor='nw',fill=MUTED,text=f'{hi:.4g}');self.graph.create_text(10,h-35,anchor='nw',fill=MUTED,text=f'{lo:.4g}');self.graph.create_text(w-15,h-15,anchor='se',fill=MUTED,text=f'tick {end}')
    def show_plot(self):
        if not self.path:raise ValueError('Open a stage first')
        from PIL import Image,ImageTk
        p=self.path/'plots'/(self.plot.get()+'.png')
        if not p.exists():raise ValueError('This recorded plot is not available yet')
        img=Image.open(p);img.thumbnail((1250,680));self.photo=ImageTk.PhotoImage(img);self.plot_label.configure(image=self.photo,text='')
    def poll(self):
        if self.closed:return
        try:
            live=self.mailbox.get()
            if live:self.render(live)
            self.refresh_files()
            if self.future and self.future.done():
                result=self.future.result();self.future=None;self.status.set('Native survey '+result+'; verification and supplementary campaigns remain explicit CLI steps.');self.refresh_files(True)
        except Exception as exc:self.status.set('Monitor error: '+str(exc))
        self.poll_id=self.root.after(150,self.poll)
    def close(self):
        self.root.after_cancel(self.poll_id)
        if self.runner and self.future:self.runner.pause.set()
        for app in self.inspectors:
            if not app.closed:app.close()
        self.closed=True;self.pool.shutdown(wait=True,cancel_futures=True);self.root.destroy()

def main():
    import sys
    path=Path(sys.argv[1]) if len(sys.argv)>1 else None
    root=tk.Tk();Dashboard(root,path);root.mainloop()
