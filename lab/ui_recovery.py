"""Guided quantum workspace, retaining every existing editor and observer."""
from pathlib import Path
import json
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from .ui_computing import ComputingLab
from .view import BG,TEXT,MUTED,TEAL,ORANGE
from . import recovery
from .engine import jsonable

GROUPS={
 'Build & run':('Network','Circuit','Connections','Groups','Program'),
 'Observe':('Timeline','Pair inspector','Messages'),
 'Recovery':('Recovery experiment',),
 'Research & resources':('Research','Computing'),
 'Guide':('Start here','Capabilities','Guide'),
}

class QuantumLab(ComputingLab):
    def __init__(self,root):
        super().__init__(root)
        root.title('TriOctagon Quantum Lab — v0.2-beta.3')
        self.recovery_future=None;self.recovery_record=None
        self.build_recovery();self.build_current_guide()
        row=ttk.Frame(self.tabs.master);row.pack(fill='x',before=self.tabs,pady=(0,8))
        self.workspace=tk.StringVar(value='Build & run');self.navigation_guard=False
        for group in GROUPS:
            ttk.Radiobutton(row,text=group,variable=self.workspace,value=group,command=self.show_workspace).pack(side='left',padx=(0,15))
        self.tabs.bind('<<NotebookTabChanged>>',self.sync_workspace,add='+')
        from .circuit_library import example
        self.apply_document(example('Bell'))
        self.show_workspace(self.pages['Network']);root.after(100,self.poll_recovery)
        self.status.set('Bell is ready. Run, then choose Observe; or open Recovery for the independent error-record experiment.')

    def show_workspace(self,select=None):
        if self.navigation_guard:return
        self.navigation_guard=True
        try:
            names=GROUPS[self.workspace.get()];current=self.tabs.select()
            for name,page in self.pages.items():
                if name in names:self.tabs.add(page)
                else:self.tabs.hide(page)
            desired=select or next((self.pages[n] for n in names if str(self.pages[n])==current),self.pages[names[0]])
            self.tabs.select(desired)
        finally:self.navigation_guard=False

    def sync_workspace(self,event=None):
        if self.navigation_guard:return
        selected=self.tabs.select()
        for group,names in GROUPS.items():
            if any(str(self.pages[n])==selected for n in names):
                if self.workspace.get()!=group:self.workspace.set(group);self.show_workspace(selected)
                return

    def navigate(self,group,page=None):
        self.workspace.set(group);self.show_workspace(self.pages[page] if page else None)

    def build_current_guide(self):
        for name in ('Start here','Capabilities'):
            page=ttk.Frame(self.tabs,padding=16);self.pages[name]=page;self.tabs.add(page,text=name)
        p=self.pages['Start here']
        ttk.Label(p,text='One circuit, several ways to look at it',font=('Segoe UI',19,'bold')).pack(anchor='w',pady=8)
        steps=(('1  Build & run','Load Bell or teleportation from Circuit → library. Choose Conventional for a fast logical simulation; TriOctagon for supported full geometric execution.','Build & run','Circuit'),
               ('2  Observe','The same recording drives the timeline, pair inspector and messages. Choose an earlier operation to examine correlations and branch weights.','Observe','Timeline'),
               ('3  Try recovery','A separate, bounded experiment: see why keeping the correct error record matters, and why actual leakage is different. Your circuit is preserved.','Recovery',None),
               ('4  Keep your evidence','Export Full Experiment saves the circuit recording. Recovery has its own Export JSON + CSV and Verify replay buttons. Save settings before exploring another configuration.','Recovery',None))
        for title,desc,group,page in steps:
            box=ttk.LabelFrame(p,text=title,padding=12);box.pack(fill='x',pady=7)
            ttk.Label(box,text=desc,wraplength=930,foreground=MUTED).pack(anchor='w')
            ttk.Button(box,text='Open',command=lambda g=group,p=page:self.navigate(g,p)).pack(anchor='e')
        ttk.Label(p,text='Research & resources contains advanced sequence, training and scalable execution tools. The preserved Observer remains available from the left sidebar.',wraplength=950,foreground=MUTED).pack(anchor='w',pady=12)
        text=tk.Text(self.pages['Capabilities'],bg=BG,fg=TEXT,wrap='word',font=('Segoe UI',11),relief='flat',padx=12,pady=12)
        scroll=ttk.Scrollbar(self.pages['Capabilities'],command=text.yview);scroll.pack(side='right',fill='y');text.configure(yscrollcommand=scroll.set);text.pack(fill='both',expand=True)
        from .engine import ROOT
        text.insert('1.0',(ROOT/'docs/CURRENT_CAPABILITIES.txt').read_text(encoding='utf-8'));text.configure(state='disabled')

    def build_recovery(self):
        page=ttk.Frame(self.tabs,padding=12);self.pages['Recovery experiment']=page;self.tabs.add(page,text='Recovery experiment')
        ttk.Label(page,text='Information and its error record',font=('Segoe UI',18,'bold')).pack(anchor='w')
        ttk.Label(page,text='Separate experiment · hypothetical auxiliary instruments · one encoded qubit, prepared flag |0> · conventional comparator included',foreground=ORANGE,wraplength=1020).pack(anchor='w',pady=5)
        self.recovery_vars={key:tk.StringVar(value=str(getattr(recovery.Settings(),key))) for key in ('theta_pi','leakage_pi','input_theta_pi','input_phi_pi','vertex')}
        self.recovery_reference=tk.BooleanVar(value=False)
        row=ttk.Frame(page);row.pack(fill='x',pady=7)
        for label,key in (('Error θ / π','theta_pi'),('Site phase / π','leakage_pi'),('Input θ / π','input_theta_pi'),('Input φ / π','input_phi_pi'),('Site 0–17','vertex')):
            ttk.Label(row,text=label).pack(side='left');ttk.Entry(row,textvariable=self.recovery_vars[key],width=6).pack(side='left',padx=(5,13))
        ttk.Checkbutton(page,text='Use a Bell reference to check preservation of shared quantum information (input angles are then unused)',variable=self.recovery_reference).pack(anchor='w')
        row=ttk.Frame(page);row.pack(fill='x',pady=9)
        for title,fn in (('Run comparison',self.run_recovery),('Reset defaults',self.reset_recovery),('Save settings…',self.save_recovery),('Load…',self.load_recovery),('Export JSON + CSV…',self.export_recovery),('Verify replay…',self.replay_recovery)):
            ttk.Button(row,text=title,command=fn).pack(side='left',padx=(0,6))
        self.recovery_status=tk.StringVar(value='Start with the defaults and click Run comparison. The circuit on the left is separate and remains unchanged.')
        ttk.Label(page,textvariable=self.recovery_status,foreground=TEAL,wraplength=1020).pack(anchor='w',pady=3)
        self.recovery_canvas=tk.Canvas(page,bg=BG,height=145,highlightthickness=0);self.recovery_canvas.pack(fill='x',pady=5);self.recovery_canvas.bind('<Configure>',lambda _:self.draw_recovery())
        self.recovery_table=self.table(page,('Case','Overlap with input','Code mass','Erasure','Conventional difference'),4)
        self.recovery_table.master.pack_configure(fill='x',expand=False)
        self.recovery_table.bind('<<TreeviewSelect>>',lambda _:self.show_recovery_detail())
        row=ttk.Frame(page);row.pack(fill='x',pady=7)
        ttk.Label(row,text='Inspect operation').pack(side='left');self.recovery_step=tk.StringVar()
        self.recovery_steps=ttk.Combobox(row,textvariable=self.recovery_step,state='readonly',width=30);self.recovery_steps.pack(side='left',padx=6);self.recovery_steps.bind('<<ComboboxSelected>>',lambda _:self.show_recovery_detail(False))
        ttk.Label(row,text='Outcome').pack(side='left');self.recovery_branch=tk.StringVar(value='Weighted ensemble')
        cb=ttk.Combobox(row,textvariable=self.recovery_branch,values=('Weighted ensemble','0','1','2','3','4','5','E'),state='readonly',width=20);cb.pack(side='left',padx=6);cb.bind('<<ComboboxSelected>>',lambda _:self.show_recovery_detail(False))
        self.recovery_detail=tk.Text(page,bg=BG,fg=TEXT,height=7,wrap='word',font=('Consolas',10),relief='flat',padx=8,pady=8)
        sc=ttk.Scrollbar(page,command=self.recovery_detail.yview);sc.pack(side='right',fill='y');self.recovery_detail.configure(yscrollcommand=sc.set);self.recovery_detail.pack(fill='both',expand=True)
        ttk.Label(page,text='At θ = 0.25π the wrong Y measurement extracts logical Z and destroys coherence. Leakage is a separate site-phase disturbance; unoccupied sites can have no effect. Tiny residuals near zero are numerical. All branches stay in the export.',foreground=MUTED,wraplength=1020).pack(anchor='w',pady=6)

    def recovery_settings(self):
        return recovery.Settings(**{k:int(v.get()) if k=='vertex' else float(v.get()) for k,v in self.recovery_vars.items()},reference=self.recovery_reference.get()).validate()

    def set_recovery_settings(self,s):
        for k,v in self.recovery_vars.items():v.set(str(getattr(s,k)))
        self.recovery_reference.set(s.reference)

    def reset_recovery(self):
        if self.recovery_future:self.recovery_status.set('Wait for the small recovery job to finish.');return
        self.set_recovery_settings(recovery.Settings());self.recovery_record=None;self.recovery_table.delete(*self.recovery_table.get_children());self.recovery_detail.delete('1.0','end');self.draw_recovery();self.recovery_status.set('Defaults restored. Run comparison to generate a fresh recording.')

    def run_recovery(self):
        try:
            if self.recovery_future or not self.research_idle():return
            s=self.recovery_settings();self.recovery_future=('run',self.executor.submit(recovery.run,s));self.recovery_status.set('Running full geometry and conventional comparator on the worker…')
        except Exception as exc:self.recovery_status.set(str(exc))

    def poll_recovery(self):
        if self.closed:return
        if self.recovery_future and self.recovery_future[1].done():
            kind,f=self.recovery_future;self.recovery_future=None
            try:
                result=f.result()
                if kind=='replay':self.recovery_status.set('Replay passed: source identities, weighted states, outcomes and settings agree. Timings are excluded.')
                else:
                    self.recovery_record=result;self.recovery_table.delete(*self.recovery_table.get_children())
                    for name,v in result['cases'].items():
                        f=v['geometric']['final'];m=f['modules'][0];self.recovery_table.insert('','end',iid=name,values=(name,f"{f['input_overlap']:.6f}",f"{m['code_mass']:.6f}",f"{m['p_erasure']:.6f}",f"{v['max_entry_difference']:.2e}"))
                    self.recovery_table.selection_set('Correct record');self.draw_recovery();self.show_recovery_detail()
                    compute=sum(v[b]['execution_seconds'] for v in result['cases'].values() for b in ('geometric','conventional'));observe=sum(v[b]['observation_seconds'] for v in result['cases'].values() for b in ('geometric','conventional'))
                    self.recovery_status.set(f'Complete · computation {compute*1000:.1f} ms · observation {observe*1000:.1f} ms · select a case and operation below. Export uses these executed settings, not later edits.')
            except Exception as exc:self.recovery_status.set('Recovery rejected: '+str(exc))
        self.root.after(100,self.poll_recovery)

    def draw_recovery(self):
        c=self.recovery_canvas;c.delete('all')
        if not self.recovery_record:
            c.create_text(20,30,anchor='nw',text='Write a record → ignore it, read it correctly, or measure it incorrectly.\nA second control shows what happens when information leaves the code.',fill=MUTED,font=('Segoe UI',13));return
        width=max(600,c.winfo_width());span=width-420
        for i,(name,v) in enumerate(self.recovery_record['cases'].items()):
            y=17+i*33;r=v['geometric']['final'];value=r['input_overlap'];leak=r['modules'][0]['p_erasure']
            c.create_text(8,y,anchor='w',text=name,fill=TEXT,font=('Segoe UI',11));c.create_rectangle(200,y-10,200+span,y+10,fill='#213344',outline='')
            c.create_rectangle(200,y-10,200+span*max(0,min(1,value)),y+10,fill=TEAL,outline='')
            c.create_text(215+span,y,anchor='w',text=f'overlap {value:.3f} · erasure {leak:.3f}',fill=TEXT)

    def show_recovery_detail(self,reset=True):
        chosen=self.recovery_table.selection()
        if not chosen or not self.recovery_record:return
        result=self.recovery_record['cases'][chosen[0]]['geometric'];snapshots=result['snapshots']
        labels=[str(s['index'])+' · '+s['operation']['name'] for s in snapshots];self.recovery_steps['values']=labels
        if reset or self.recovery_step.get() not in labels:self.recovery_step.set(labels[-1]);self.recovery_branch.set('Weighted ensemble')
        index=labels.index(self.recovery_step.get());s=snapshots[index];choice=self.recovery_branch.get();note='Complete probability-weighted ensemble (no outcome selected).'
        if choice!='Weighted ensemble':
            if index!=len(snapshots)-1 or not result['branches']:
                note='Outcome inspection applies to the final measurement/correction boundary; showing this operation’s ensemble.'
            else:
                branch=next(b for b in result['branches'] if b['outcome']==choice)
                if branch['probability']<1e-24:note=f"Outcome {choice}: weight {branch['probability']:.3e}; no numerically supported conditional display. Raw weighted block is exported."
                else:s=branch['conditional'];note=f"Conditional outcome {choice}: Born weight {branch['probability']:.9g}; correction {branch['correction']}. This is NOT the unconditional state."
        m=s['modules'][0]
        text=f"{note}\nP(0)={m['p0']:.9g}   P(1)={m['p1']:.9g}   P(E)={m['p_erasure']:.9g}   code mass={m['code_mass']:.9g}\nBloch: {m['bloch']}\nRaw purity={m['purity']:.9g}   overlap with original logical + reference={s['input_overlap']:.9g}\nLogical density (full precision):\n"+json.dumps(jsonable(s['logical_density']),indent=2)
        self.recovery_detail.delete('1.0','end');self.recovery_detail.insert('1.0',text)

    def save_recovery(self):
        try:
            s=self.recovery_settings();p=filedialog.asksaveasfilename(parent=self.root,defaultextension='.json',initialfile='recovery-settings.json')
            if p:recovery.save_settings(p,s);self.recovery_status.set('Saved recovery settings: '+p)
        except Exception as exc:self.recovery_status.set(str(exc))

    def load_recovery(self):
        if self.recovery_future:return
        p=filedialog.askopenfilename(parent=self.root,filetypes=[('Recovery settings','*.json')])
        if not p:return
        try:self.set_recovery_settings(recovery.load_settings(p));self.recovery_status.set('Settings loaded. Click Run comparison; the prior recording is still available for export.')
        except Exception as exc:self.recovery_status.set(str(exc))

    def export_recovery(self):
        if not self.recovery_record:self.recovery_status.set('Run a comparison first.');return
        p=filedialog.asksaveasfilename(parent=self.root,defaultextension='.json',initialfile='recovery-experiment.json')
        if not p:return
        csv=Path(p).with_suffix('.csv')
        if csv.exists() and not messagebox.askyesno('Replace CSV?',f'Replace the companion CSV at {csv}?',parent=self.root):return
        try:paths=recovery.export(p,self.recovery_record);self.recovery_status.set('Exported complete JSON + compact CSV: '+str(paths[0]))
        except Exception as exc:self.recovery_status.set(str(exc))

    def replay_recovery(self):
        if self.recovery_future or not self.research_idle():return
        p=filedialog.askopenfilename(parent=self.root,filetypes=[('Recovery experiment','*.json')])
        if p:self.recovery_future=('replay',self.executor.submit(recovery.verify_record,p));self.recovery_status.set('Replaying source-bound recording on the worker…')

def main():
    import argparse
    p=argparse.ArgumentParser(description='TriOctagon offline quantum laboratory');p.add_argument('--network',type=Path);a=p.parse_args()
    root=tk.Tk();app=QuantumLab(root)
    if a.network:app.load_from(a.network)
    root.mainloop()
