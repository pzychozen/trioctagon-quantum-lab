"""QK22 history, storage and adaptive information-transfer workspace."""
import copy,json,math,time,tkinter as tk
from tkinter import ttk,filedialog
from pathlib import Path
import numpy as np
from .ui import LabApp,EXAMPLES
from .engine import (ROOT,Gate,Document,Session,example,compare_histories,storage_document,jsonable,EDITOR_KINDS,rt)
from .view import BG,TEXT,MUTED,TEAL,ORANGE

class InformationLab(LabApp):
    def __init__(self,root):
        self.records=[];self.history_runs={};self.cursor=0;self.reviewing=False;self.extra_job=None
        super().__init__(root)
        root.title('TriOctagon Quantum Lab — QK22 Information Lab')
        ttk.Style().map('TCheckbutton',background=[('active',BG)],foreground=[('active',TEXT)])
        self.history_pool=self.executor
        for name in ('History','Storage','Teleportation'):
            self.pages[name]=ttk.Frame(self.tabs,padding=10);self.tabs.add(self.pages[name],text=name)
        # Existing example and gate controls keep their location and functionality.
        def descendants(widget):
            for child in widget.winfo_children():yield child;yield from descendants(child)
        for w in descendants(root):
            if isinstance(w,ttk.Combobox):
                if str(w.cget('textvariable'))==str(self.example_var):w.configure(values=EXAMPLES+('Teleport corrected','Teleport uncorrected'))
                if str(w.cget('textvariable'))==str(self.editor_vars['kind']):w.configure(values=EDITOR_KINDS)
        self.build_history();self.build_storage();self.build_transfer()
        self.root.after(30,self.poll_extra)
        self.status.set('QK22 • Stable erasure probabilities • History • Storage • Ideal teleportation')

    def build_history(self):
        page=self.pages['History'];row=ttk.Frame(page);row.pack(fill='x')
        ttk.Button(row,text='◀ Earlier',command=lambda:self.seek(self.cursor-1)).pack(side='left')
        ttk.Button(row,text='Later ▶',command=lambda:self.seek(self.cursor+1)).pack(side='left',padx=5)
        ttk.Button(row,text='Live endpoint',command=lambda:self.seek(len(self.records)-1)).pack(side='left')
        ttk.Button(row,text='Compare 3 noise histories',command=self.compare_noise).pack(side='left',padx=10)
        ttk.Button(row,text='Export history…',command=self.export_history).pack(side='right')
        self.history_status=tk.StringVar(value='Run or Step to record states. Earlier/Later only changes the viewed snapshot.')
        ttk.Label(page,textvariable=self.history_status,foreground=MUTED).pack(anchor='w',pady=6)
        row=ttk.Frame(page);row.pack(fill='x')
        self.metric=tk.StringVar(value='Local erasure');self.shell=tk.StringVar(value='0');self.site=tk.StringVar(value='0');self.anchor=tk.StringVar(value='0');self.time_axis=tk.StringVar(value='Model time');self.record_mode=tk.StringVar(value='Current')
        for title,var,choices,width in [('Metric',self.metric,('Fidelity','Local erasure','Total leakage','Site probability','Coherence magnitude','Coherence phase','Noise norm','Field symmetry breaking','State mirror distance'),22),('Q',self.shell,('0','1','2'),3),('Site',self.site,tuple(map(str,range(18))),3),('Anchor',self.anchor,tuple(map(str,range(18))),3),('Axis',self.time_axis,('Model time','Gate index','Compute seconds'),15)]:
            ttk.Label(row,text=title,foreground=MUTED).pack(side='left',padx=(0,4));c=ttk.Combobox(row,textvariable=var,values=choices,width=width,state='readonly');c.pack(side='left',padx=(0,8));c.bind('<<ComboboxSelected>>',lambda e:self.draw_history())
        ttk.Label(row,text='Inspect',foreground=MUTED).pack(side='left',padx=(0,4))
        inspector=ttk.Combobox(row,textvariable=self.record_mode,values=('Current','Off','Symmetric','Broken symmetry'),state='readonly',width=16);inspector.pack(side='left');inspector.bind('<<ComboboxSelected>>',lambda e:self.choose_record())
        self.history_canvas=tk.Canvas(page,height=140,bg=BG,highlightthickness=0);self.history_canvas.pack(fill='both',expand=True);self.history_canvas.bind('<Configure>',lambda e:self.draw_history())
        self.history_detail=tk.StringVar();ttk.Label(page,textvariable=self.history_detail,foreground=MUTED,wraplength=1020,font=('Segoe UI',9)).pack(anchor='w')
        self.history_table=self.table(page,('Step','Model time','Compute ms','Fidelity','Leakage','Applied norm','Field breaking'),3)
        self.history_table.bind('<<TreeviewSelect>>',self.select_history)

    def build_storage(self):
        page=self.pages['Storage']
        ttk.Label(page,text='Observe storage without building a long circuit',font=('Segoe UI',16,'bold')).pack(anchor='w',pady=7)
        row=ttk.Frame(page);row.pack(fill='x',pady=8)
        self.intervals=tk.StringVar(value='24');self.interval_duration=tk.StringVar(value='0.5');self.schedule=tk.StringVar(value='Sustained')
        for label,var in [('Intervals (1–128)',self.intervals),('Interval duration',self.interval_duration)]:
            ttk.Label(row,text=label).pack(side='left',padx=(0,6));ttk.Entry(row,textvariable=var,width=7).pack(side='left',padx=(0,20))
        ttk.Combobox(row,textvariable=self.schedule,values=('Sustained','First gate only'),state='readonly',width=18).pack(side='left')
        row=ttk.Frame(page);row.pack(fill='x',pady=8)
        ttk.Button(row,text='Build storage experiment',command=self.build_storage_experiment).pack(side='left')
        ttk.Button(row,text='Compare Off / Symmetric / Broken',command=lambda:self.build_storage_experiment(True)).pack(side='left',padx=10)
        ttk.Button(page,text='Set reflection-symmetric input',command=self.symmetric_input).pack(anchor='w',pady=10)
        text=('Use the left panel for noise type, strength, seed and auxiliary state. Storage uses Wait intervals with zero control Hamiltonian.\n\n'
              'First gate only applies the field during one storage interval, then turns it off. Sustained holds it on. No damping, repair or synchronization is added.\n\n'
              'The three-history comparison uses identical initial states and seeds. Each nonzero applied local field is normalized to the same requested spectral norm. Raw and symmetry-averaged norms remain visible in History.\n\n'
              'Local erasure is a probability, not a signed position. Values below 1e−12 are displayed below numerical resolution; exports retain the stable projection norm and the old cancellation-prone trace diagnostic.\n\n'
              'Reflection-symmetric input uses logical + states with identical uniform auxiliary states. It is an explicit preparation preset, not an altered geometry.')
        ttk.Label(page,text=text,wraplength=960,foreground=MUTED).pack(anchor='w',pady=10)

    def build_transfer(self):
        page=self.pages['Teleportation'];row=ttk.Frame(page);row.pack(fill='x')
        self.theta=tk.StringVar(value='.37');self.phi=tk.StringVar(value='.23');self.branch_var=tk.StringVar(value='Sample')
        for title,var in [('Source θ / π',self.theta),('φ / π',self.phi)]:
            ttk.Label(row,text=title).pack(side='left',padx=(0,5));ttk.Entry(row,textvariable=var,width=6).pack(side='left',padx=(0,10))
        ttk.Label(row,text='Outcome mode').pack(side='left',padx=5)
        ttk.Combobox(row,textvariable=self.branch_var,values=('Sample','00','01','10','11'),state='readonly',width=9).pack(side='left')
        ttk.Button(row,text='Corrected example',command=lambda:self.load_teleport(True)).pack(side='left',padx=8)
        ttk.Button(row,text='No corrections',command=lambda:self.load_teleport(False)).pack(side='left')
        self.transfer_canvas=tk.Canvas(page,height=170,bg=BG,highlightthickness=0);self.transfer_canvas.pack(fill='both',expand=True);self.transfer_canvas.bind('<Configure>',lambda e:self.draw_transfer())
        self.transfer_note=tk.StringVar(value='Prepare an example, then Step. Sample uses Born probabilities; 00–11 inspect explicit branches and retain their weights.')
        ttk.Label(page,textvariable=self.transfer_note,wraplength=1040,foreground=TEAL).pack(anchor='w',pady=5)
        self.event_table=self.table(page,('Step','Measurement','Outcome','P(0), P(1), P(E)','Branch weight','Selection'),2)
        row=ttk.Frame(page);row.pack(fill='x',pady=5)
        self.measure_key=tk.StringVar(value='m');self.condition_key=tk.StringVar();self.condition_value=tk.StringVar(value='1')
        for title,var,width in [('New measurement name',self.measure_key,10),('Gate condition name (blank = always)',self.condition_key,10),('= bit',self.condition_value,3)]:
            ttk.Label(row,text=title,foreground=MUTED).pack(side='left',padx=(0,4));ttk.Entry(row,textvariable=var,width=width).pack(side='left',padx=(0,10))
        ttk.Label(page,text='These fields apply to circuit-editor Add/Replace (Circuit tab in Experiment Observer). Ideal simulated measurement includes erasure; classical messages take zero model time here. No physical instrument or communication latency is claimed.',wraplength=1040,foreground=MUTED,font=('Segoe UI',9)).pack(anchor='w')

    def update_circuit(self):
        super().update_circuit()
        for i,g in enumerate(self.doc.gates):
            vals=list(self.circuit_tree.item(str(i),'values'))
            vals[1]=g.kind+(f' → {g.key}' if g.kind=='Measure' else f' if {g.condition_key}={g.condition_value}' if g.condition_key else '')
            self.circuit_tree.item(str(i),values=vals)
    def edit_gate(self):
        g=super().edit_gate()
        if hasattr(self,'measure_key'):
            g.key=self.measure_key.get();g.condition_key=self.condition_key.get().strip();g.condition_value=int(self.condition_value.get())
        return g
    def select_gate(self,event=None):
        super().select_gate(event)
        if hasattr(self,'measure_key'):
            try:g=self.doc.gates[self.selected()]
            except (ValueError,IndexError):return
            self.measure_key.set(g.key);self.condition_key.set(g.condition_key);self.condition_value.set(str(g.condition_value))
    def changed_circuit(self,index=None):
        super().changed_circuit(index)
    def commit_edit(self,d,index=None):
        d.validate();self.apply_document(d)
        if index is not None and d.gates:self.circuit_tree.selection_set(str(index));self.circuit_tree.see(str(index))
    def add(self):
        try:
            d=copy.deepcopy(self.settings());d.gates.append(self.edit_gate());self.commit_edit(d,len(d.gates)-1)
        except (ValueError,TypeError) as exc:self.fail(exc)
    def replace(self):
        try:i=self.selected();d=copy.deepcopy(self.doc);d.gates[i]=self.edit_gate();self.commit_edit(d,i)
        except (ValueError,TypeError) as exc:self.fail(exc)
    def remove(self):
        try:
            i=self.selected();d=copy.deepcopy(self.doc);del d.gates[i];self.commit_edit(d,min(i,len(d.gates)-1) if d.gates else None)
        except (ValueError,TypeError) as exc:self.fail(exc)
    def move(self,delta):
        try:
            i=self.selected();j=i+delta
            if 0<=j<len(self.doc.gates):
                d=copy.deepcopy(self.doc);d.gates[i],d.gates[j]=d.gates[j],d.gates[i];self.commit_edit(d,j)
        except (ValueError,TypeError) as exc:self.fail(exc)
    def apply_document(self,d):
        super().apply_document(d)
        if hasattr(self,'theta'):
            self.theta.set(str(d.input_theta));self.phi.set(str(d.input_phi));self.branch_var.set(d.branch);self.schedule.set(d.noise_schedule)
        if d.initial=='teleport':self.selectors['initial'].configure(values=('teleport',))
    def invalidate(self):
        super().invalidate();self.records=[];self.history_runs={};self.cursor=0;self.reviewing=False
        if hasattr(self,'history_table'):
            self.history_table.delete(*self.history_table.get_children());self.draw_history()
    def render(self):
        if hasattr(self,'history_table'):
            if self.session is not None and (not self.reviewing or self.record_mode.get()=='Current'):
                self.records=list(self.session.history)
                if not self.reviewing:self.cursor=len(self.records)-1;self.record_mode.set('Current')
                elif self.records:self.cursor=min(self.cursor,len(self.records)-1);self.snapshot=self.records[self.cursor]
        super().render()
        if hasattr(self,'history_table'):
            self.refresh_history();self.draw_transfer()
    def choose_record(self):
        mode=self.record_mode.get()
        if mode in self.history_runs:self.records=self.history_runs[mode]
        elif mode=='Current' and self.session is not None:self.records=list(self.session.history)
        else:self.status.set('Run the three-history comparison before selecting this record.');return
        self.refresh_history();self.seek(min(self.cursor,len(self.records)-1))
    def refresh_history(self):
        self.history_table.delete(*self.history_table.get_children())
        for i,s in enumerate(self.records):
            self.history_table.insert('','end',iid=str(i),values=(s['index'],f"{s['model_time']:.3f}",f"{s['elapsed']*1000:.2f}",f"{s['fidelity']:.8f}",f"{s['leakage']:.2e}",f"{s['noise_strength']:.4g}",f"{s['symmetry_breaking']:.4g}"))
        self.draw_history()
    def seek(self,index):
        if not self.records:return
        self.pause();self.cursor=max(0,min(index,len(self.records)-1));self.reviewing=True
        self.snapshot=self.records[self.cursor];super().render();self.draw_transfer();self.draw_history()
        self.history_status.set(f'Viewing record {self.cursor} / {len(self.records)-1}. Run/Step continues the live circuit at gate {self.session.index if self.session else 0}; comparison histories are separate records.')
        self.status.set('History playback • no re-execution and no state rewind')
    def select_history(self,_=None):
        selected=self.history_table.selection()
        if selected:self.seek(int(selected[0]))
    def run(self):self.reviewing=False;super().run()
    def step(self):self.reviewing=False;super().step()

    def metric_value(self,s):
        q=int(self.shell.get());site=int(self.site.get());anchor=int(self.anchor.get());key=self.metric.get()
        if key=='Fidelity':return s['fidelity']
        if key=='Total leakage':return s['leakage']
        if key=='Noise norm':return s['noise_fields'][q]['active_norm'] if q<len(s['noise_fields']) else float('nan')
        if key=='Field symmetry breaking':return s['symmetry_breaking']
        if q>=len(s['sites']):return float('nan')
        if key=='Local erasure':return s['local_erasure'][q]
        if key=='State mirror distance':return s['state_mirror_distance'][q]
        m=s['sites'][q];z=m[site,anchor]
        if key=='Site probability':return m[site,site].real
        if key=='Coherence magnitude':return abs(z)
        return float(np.angle(z)) if abs(z)>1e-12 else float('nan')
    def draw_history(self):
        if not hasattr(self,'history_canvas'):return
        c=self.history_canvas;c.delete('all');w=max(c.winfo_width(),600);h=max(c.winfo_height(),110)
        runs=self.history_runs or {'Current':self.records};colors={'Current':TEAL,'Off':'#93b9d2','Symmetric':TEAL,'Broken symmetry':ORANGE}
        axis={'Model time':'model_time','Gate index':'index','Compute seconds':'elapsed'}[self.time_axis.get()]
        points={name:[(s[axis],self.metric_value(s)) for s in hist] for name,hist in runs.items()}
        finite=[v for p in points.values() for _,v in p if np.isfinite(v)]
        if not finite:c.create_text(12,25,text='Run a circuit, or compare storage histories.',anchor='w',fill=MUTED);return
        ymax=max(1e-12,max(finite));ymin=0.
        if self.metric.get() in ('Fidelity','Site probability','Coherence magnitude','Field symmetry breaking'):ymax=1.
        if self.metric.get()=='Coherence phase':ymin=-np.pi;ymax=np.pi
        xmax=max(1e-9,max((x for p in points.values() for x,_ in p),default=1))
        x0,y0=70,h-28;x1,y1=w-22,23
        c.create_line(x0,y1,x0,y0,x1,y0,fill=MUTED)
        for value,y in [(ymin,y0),(ymax,y1)]:c.create_text(x0-8,y,text=f'{value:.3g}',anchor='e',fill=MUTED)
        c.create_text(x1,y0+14,text=f'{xmax:.3g} {self.time_axis.get()}',anchor='e',fill=MUTED)
        for k,(name,p) in enumerate(points.items()):
            color=colors[name];c.create_text(85+k*215,10,text=name,anchor='w',fill=color)
            last=None
            for x,y in p:
                if not np.isfinite(y):last=None;continue
                now=(x0+x/xmax*(x1-x0),y0-(y-ymin)/(ymax-ymin)*(y0-y1))
                if last:c.create_line(*last,*now,fill=color,width=2)
                c.create_oval(now[0]-2,now[1]-2,now[0]+2,now[1]+2,fill=color,outline='');last=now
        current=self.records[self.cursor] if self.records else next(iter(runs.values()))[0]
        q=int(self.shell.get());details=[]
        for name,hist in runs.items():
            s=hist[min(self.cursor,len(hist)-1)]
            if q<len(s['noise_fields']):
                r=s['noise_fields'][q];details.append(f"{name}: raw {r['raw_norm']:.4g} → averaged {r['averaged_norm']:.4g}; local configured/active {r['applied_norm']:.4g}/{r['active_norm']:.4g}; total active {s['total_noise_norm']:.4g}")
        if q<len(current.get('local_erasure',[])):details.append(f"Q{q} stable erasure {current['local_erasure'][q]:.4e}; old trace {current['raw_local_erasure'][q]:+.4e}")
        self.history_detail.set('\n'.join(details))
        self.history_status.set(f"Step {current['index']} • model time {current['model_time']:.4g} • compute {current['elapsed']:.4g} s • {self.metric.get()}. Near-zero plots retain a 1e−12 display floor; raw values are exported.")

    def compare_noise(self):
        try:d=copy.deepcopy(self.sync());d.validate()
        except (ValueError,TypeError) as exc:self.fail(exc);return
        if d.qubits>2:self.fail(ValueError('Three-noise comparison is limited to two shells; teleportation is ideal-only.'));return
        if any(g.kind=='Measure' for g in d.gates):self.fail(ValueError('Use storage/unitary circuits for matched noise histories; measurement branches differ.'));return
        if self.future or self.extra_job:self.status.set('Wait for the current operation, then compare histories.');return
        self.pause();self.extra_job=(self.epoch,self.history_pool.submit(compare_histories,d));self.status.set('Computing matched noise histories in the worker…');self.tabs.select(self.pages['History'])
    def poll_extra(self):
        if self.closed:return
        if self.extra_job and self.extra_job[1].done():
            epoch,future=self.extra_job;self.extra_job=None
            try:
                runs=future.result()
                if epoch==self.epoch:
                    self.history_runs=runs;self.records=runs.get(self.doc.noise,runs['Off']);self.record_mode.set(self.doc.noise);self.cursor=len(self.records)-1
                    self.snapshot=self.records[self.cursor];self.reviewing=True;super().render();self.refresh_history();self.draw_transfer();self.status.set('Matched noise histories complete. Earlier/Later compares the same stored step.')
            except Exception as exc:
                if epoch==self.epoch:self.fail(exc)
        self.root.after(30,self.poll_extra)
    def build_storage_experiment(self,compare_now=False):
        try:
            n=int(self.vars['qubits'].get())
            if n>2:raise ValueError('Use one or two shells for storage comparisons.')
            d=storage_document(int(self.intervals.get()),float(self.interval_duration.get()),self.vars['noise'].get(),self.schedule.get()=='First gate only',n)
            d.initial=self.vars['initial'].get();d.seed=int(self.vars['seed'].get());d.strength=float(self.vars['strength'].get());d.auxiliary=self.vars['auxiliary'].get();d.validate();self.apply_document(d)
            if compare_now:self.root.after(50,lambda epoch=self.epoch:self.after_storage_compare(epoch))
        except (ValueError,TypeError) as exc:self.fail(exc)
    def after_storage_compare(self,epoch):
        if self.closed or epoch!=self.epoch:return
        if self.future or self.pending_init:self.root.after(50,lambda:self.after_storage_compare(epoch))
        else:self.compare_noise()
    def symmetric_input(self):
        try:d=copy.deepcopy(self.sync());d.initial='+'*d.qubits;d.auxiliary='Matched uniform';self.apply_document(d)
        except (ValueError,TypeError) as exc:self.fail(exc)
    def load_teleport(self,corrected):
        try:
            d=example('Teleport corrected' if corrected else 'Teleport uncorrected');d.input_theta=float(self.theta.get());d.input_phi=float(self.phi.get());d.branch=self.branch_var.get();d.validate();self.apply_document(d)
            self.tabs.select(self.pages['Teleportation'])
        except (ValueError,TypeError) as exc:self.fail(exc)
    def draw_transfer(self):
        if not hasattr(self,'transfer_canvas'):return
        c=self.transfer_canvas;c.delete('all');s=self.snapshot
        if s is None:return
        w=max(c.winfo_width(),600);h=max(c.winfo_height(),150);n=len(s['local_logical'])
        for q,rho_ref in enumerate(s['local_logical']):
            r=rho_ref.shape[0]//2;rho=rho_ref.reshape(2,r,2,r).trace(axis1=1,axis2=3)
            x=(q+.5)*w/n;role=('Source','Intermediary','Destination')[q] if n==3 else 'Data shell'
            bloch=[float(np.trace(rho@rt.PAULI[axis]).real) for axis in 'XYZ']
            c.create_rectangle(x-w/n*.44,30,x+w/n*.44,h-25,fill='#142d3d',outline='#31566b')
            c.create_text(x,48,text=f'Q{q} · {role}',fill=TEAL,font=('Segoe UI',13,'bold'))
            c.create_text(x,80,text=f'P(0) {rho[0,0].real:.5f}   P(1) {rho[1,1].real:.5f}',fill=TEXT)
            c.create_text(x,105,text='Bloch  '+', '.join(f'{v:+.3f}' for v in bloch),fill=MUTED)
            c.create_text(x,129,text=f'purity {np.trace(rho@rho).real:.5f} · code mass {np.trace(rho).real:.5f}',fill=MUTED)
        self.event_table.delete(*self.event_table.get_children())
        for e in s['measurements']:
            p=e['probabilities'];self.event_table.insert('','end',values=(e['step'],e['key'],e['outcome'],', '.join(f'{p.get(k,0):.5g}' for k in ('0','1','E')),f"{e['branch_probability']:.6f}",e['selection']))
        if n==3:
            for key,q,y in [('source',0,18),('relay',1,7)]:
                if key in s['classical']:
                    x=(q+.5)*w/n;dest=2.5*w/n;color=ORANGE
                    c.create_line(x,y,dest,y,fill=color,dash=(5,3),arrow='last')
                    c.create_text(x+14,y-6,text=f"{key} → Q2: {s['classical'][key]}",anchor='w',fill=color,font=('Segoe UI',9))
        target=s['source_reference'];ref=target.shape[0]//2;target=target.reshape(2,ref,2,ref).trace(axis1=1,axis2=3)
        original=f"Original source: P(0)={target[0,0].real:.5f}, P(1)={target[1,1].real:.5f}, ρ01={target[0,1]:+.4f}"
        last=s['last'];event='Initialize' if last is None else last.label()+(' · skipped by classical condition' if s['skipped'] else '')
        status='ERASURE RECORDED — no outcome discarded' if s['erasure_event'] else 'Classical record: '+str(s['classical'])
        self.transfer_note.set(f"{original}\n{event} • destination/reference fidelity {s['destination_fidelity']:.9f} • branch weight {s['branch_probability']:.6f}\n{status}. Source/destination fidelity is distinct from whole-circuit fidelity.")
    def export_history_to(self,path):
        data={'schema':'qk22-history-v1','document':self.doc.__dict__,'current':self.records,'comparison':self.history_runs,'numerical_display_floor':1e-12}
        Path(path).write_text(json.dumps(jsonable(data),indent=2)+'\n',encoding='utf-8')
    def export_history(self):
        p=filedialog.asksaveasfilename(parent=self.root,defaultextension='.json',filetypes=[('Recorded states','*.json')])
        if p:
            try:self.export_history_to(p);self.status.set('Exported actual recorded states: '+p)
            except (ValueError,OSError) as exc:self.fail(exc)

def main():
    root=tk.Tk();InformationLab(root);root.mainloop()
