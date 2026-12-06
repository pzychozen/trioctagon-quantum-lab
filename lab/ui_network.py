"""Small offline network builder; one numerical worker, static data-driven views."""
import copy,json,math,subprocess,sys,time,tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import ttk,filedialog,messagebox
import numpy as np
from .network import (NetworkDocument,NetworkGate,NetworkSession,Link,layout,demonstration,
                      DEMO_NAMES,CONTROL_NAMES,NETWORK_BACKENDS,LOGICAL,GEOMETRIC)
from .engine import ROOT,KINDS
from .experiment import export_full
from .ui import LabApp
from .view import BG,TEXT,MUTED,TEAL,ORANGE

COLORS=('#4edcba','#c292fa','#f8b76b','#75baff','#f58ca8','#d7d975')

def demo_controls(name):
    if name in ('Teleportation','Entanglement swapping','Sequential teleportation'):return CONTROL_NAMES[:4]
    if name=='Localized phase disturbance':return (CONTROL_NAMES[0],CONTROL_NAMES[2],CONTROL_NAMES[4])
    return (CONTROL_NAMES[0],CONTROL_NAMES[2])


class NetworkLab:
    table=LabApp.table
    def __init__(self,root):
        self.root=root;self.closed=False;self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='network')
        self.future=None;self.epoch=0;self.session=None;self.snapshot=None;self.records=[];self.cursor=0
        self.running=False;self.reviewing=False;self.pending_init=False;self.pending_step=False;self.error=None;self.delay_ms=140
        self.doc=demonstration('Sequential teleportation');self.selected=0;self.link_start=None;self.dragging=None;self.drag_moved=False
        root.title('TriOctagon Quantum Lab — Network Laboratory');root.geometry('1480x950');root.minsize(1000,650)
        root.configure(bg=BG);root.protocol('WM_DELETE_WINDOW',self.close)
        style=ttk.Style();style.theme_use('clam')
        style.configure('.',background=BG,foreground=TEXT,font=('Segoe UI',10))
        style.configure('TFrame',background=BG);style.configure('TLabel',background=BG)
        style.configure('TButton',background='#203749',padding=(8,6),borderwidth=0);style.map('TButton',background=[('active','#31536b')])
        style.configure('Go.TButton',background=TEAL,foreground='#08251f')
        style.configure('TCombobox',fieldbackground='#213344',background='#213344',foreground=TEXT,arrowcolor=TEAL)
        style.map('TCombobox',fieldbackground=[('readonly','#213344')],foreground=[('readonly',TEXT)])
        style.configure('TEntry',fieldbackground='#213344',foreground=TEXT,insertcolor=TEXT)
        style.configure('Treeview',background='#112333',fieldbackground='#112333',foreground=TEXT,rowheight=25)
        style.configure('Treeview.Heading',background='#203749',foreground=TEXT,font=('Segoe UI',9,'bold'))
        style.map('Treeview',background=[('selected','#236e6a')]);style.configure('TNotebook',background=BG,borderwidth=0)
        style.configure('TNotebook.Tab',padding=(16,8),background='#152b3b');style.map('TNotebook.Tab',background=[('selected','#2a4a5b')])
        header=tk.Frame(root,bg='#132c3c');header.pack(fill='x')
        tk.Label(header,text='TRIOCTAGON  /  Network Laboratory',font=('Segoe UI',22,'bold'),bg='#132c3c',fg=TEXT).pack(side='left',padx=20,pady=17)
        tk.Label(header,text='OFFLINE · JOINT STATES · EXPLICIT LINKS',bg='#132c3c',fg=TEAL,font=('Segoe UI',10,'bold')).pack(side='right',padx=20)
        self.status=tk.StringVar(value='Ready');ttk.Label(root,textvariable=self.status,foreground=MUTED,padding=(18,8)).pack(side='bottom',fill='x')
        # Keep the established layout, with scrollbars on smaller displays.
        self.workspace_view=tk.Canvas(root,bg=BG,highlightthickness=0)
        xbar=ttk.Scrollbar(root,orient='horizontal',command=self.workspace_view.xview);xbar.pack(side='bottom',fill='x')
        ybar=ttk.Scrollbar(root,orient='vertical',command=self.workspace_view.yview);ybar.pack(side='right',fill='y')
        self.workspace_view.configure(xscrollcommand=xbar.set,yscrollcommand=ybar.set);self.workspace_view.pack(fill='both',expand=True)
        main=ttk.Frame(self.workspace_view,padding=16);self.workspace_frame=main
        slot=self.workspace_view.create_window(0,0,window=main,anchor='nw')
        def resize(event):
            width=max(event.width,1440);height=max(event.height,875)
            self.workspace_view.itemconfigure(slot,width=width,height=height);self.workspace_view.configure(scrollregion=(0,0,width,height))
        self.workspace_view.bind('<Configure>',resize)
        left=ttk.Frame(main,width=275);left.pack(side='left',fill='y',padx=(0,18));left.pack_propagate(False)
        right=ttk.Frame(main);right.pack(side='left',fill='both',expand=True)
        self.demo=tk.StringVar(value='Sequential teleportation');self.control=tk.StringVar(value=CONTROL_NAMES[0]);self.backend=tk.StringVar(value=LOGICAL)
        self.initial=tk.StringVar();self.seed=tk.StringVar();self.theta=tk.StringVar();self.phi=tk.StringVar();self.forced=tk.StringVar();self.aux=tk.StringVar()
        ttk.Label(left,text='LOAD AN EXAMPLE',foreground=TEAL,font=('Segoe UI',11,'bold')).pack(anchor='w',pady=(0,9))
        c=ttk.Combobox(left,textvariable=self.demo,values=DEMO_NAMES,state='readonly');c.pack(fill='x');c.bind('<<ComboboxSelected>>',self.demo_selected)
        self.control_box=ttk.Combobox(left,textvariable=self.control,values=demo_controls(self.demo.get()),state='readonly');self.control_box.pack(fill='x',pady=6)
        row=ttk.Frame(left);row.pack(fill='x');ttk.Button(row,text='Load demonstration',command=self.load_demo).pack(side='left',expand=True,fill='x');ttk.Button(row,text='New',command=self.new).pack(side='left',padx=5)
        for title,var,choices in [('Execution backend',self.backend,NETWORK_BACKENDS),('Geometric auxiliary',self.aux,('Basis 0','Matched uniform','Random pure'))]:
            ttk.Label(left,text=title,foreground=MUTED).pack(anchor='w',pady=(12,3));ttk.Combobox(left,textvariable=var,values=choices,state='readonly').pack(fill='x')
        self.scope=tk.StringVar();ttk.Label(left,textvariable=self.scope,foreground=ORANGE,wraplength=270).pack(anchor='w',pady=9)
        for title,var in [('Initial: source / bits / all +',self.initial),('Seed',self.seed)]:
            ttk.Label(left,text=title,foreground=MUTED).pack(anchor='w',pady=(5,2));ttk.Entry(left,textvariable=var).pack(fill='x')
        row=ttk.Frame(left);row.pack(fill='x',pady=6)
        for title,var in [('θ / π',self.theta),('φ / π',self.phi)]:
            ttk.Label(row,text=title).pack(side='left');ttk.Entry(row,textvariable=var,width=7).pack(side='left',padx=(5,10))
        ttk.Label(left,text='Forced outcomes (blank = Born sample)',foreground=MUTED).pack(anchor='w',pady=(5,2));ttk.Entry(left,textvariable=self.forced).pack(fill='x')
        ttk.Label(left,text='Example: az=1,ax=0,bz=1,bx=0',foreground=MUTED,font=('Segoe UI',9)).pack(anchor='w')
        ttk.Button(left,text='Apply settings / reset',command=self.apply_settings).pack(fill='x',pady=10)
        row=ttk.Frame(left);row.pack(fill='x',pady=6)
        self.run_button=ttk.Button(row,text='Run',command=self.run,style='Go.TButton');self.run_button.pack(side='left',expand=True,fill='x')
        ttk.Button(row,text='Pause',command=self.pause).pack(side='left',expand=True,fill='x',padx=4);ttk.Button(row,text='Step',command=self.step).pack(side='left',expand=True,fill='x')
        ttk.Button(left,text='Reset state & history',command=self.reset).pack(fill='x',pady=4)
        ttk.Button(left,text='Export Full Experiment…',command=self.export_dialog).pack(fill='x',pady=(12,5))
        row=ttk.Frame(left);row.pack(fill='x');ttk.Button(row,text='Save network…',command=self.save_dialog).pack(side='left',expand=True,fill='x');ttk.Button(row,text='Load…',command=self.load_dialog).pack(side='left',expand=True,fill='x',padx=4)
        ttk.Button(left,text='Open preserved Observer ↗',command=self.open_observer).pack(fill='x',pady=12)
        self.title=tk.StringVar();self.metrics=tk.StringVar()
        ttk.Label(right,text='ACTIVE EXPERIMENT',foreground=MUTED,font=('Segoe UI',9)).pack(anchor='w')
        ttk.Label(right,textvariable=self.title,font=('Segoe UI',17,'bold')).pack(anchor='w')
        ttk.Label(right,text='Computational edits / loading reset the live state and history. Export first. Moving, rotating and grouping preserve the state.',foreground=ORANGE,wraplength=1060).pack(anchor='w',pady=4)
        ttk.Label(right,textvariable=self.metrics,foreground=TEAL,wraplength=1060).pack(anchor='w',pady=(6,10))
        self.tabs=ttk.Notebook(right);self.tabs.pack(fill='both',expand=True);self.pages={}
        for name in ('Network','Timeline','Pair inspector','Messages','Circuit','Guide'):
            page=ttk.Frame(self.tabs,padding=10);self.pages[name]=page;self.tabs.add(page,text=name)
        self.build_network();self.build_timeline();self.build_pair();self.build_messages();self.build_circuit();self.build_guide()
        self.apply_document(self.doc);root.after(20,self.poll)

    def build_network(self):
        p=self.pages['Network'];row=ttk.Frame(p);row.pack(fill='x')
        self.arrangement=tk.StringVar(value='Linear');self.edit_mode=tk.StringVar(value='Select / move');self.delay=tk.StringVar(value='2')
        ttk.Button(row,text='+ Module',command=self.add_module).pack(side='left');ttk.Button(row,text='− Last',command=self.remove_module).pack(side='left',padx=4)
        ttk.Combobox(row,textvariable=self.arrangement,values=('Linear','Triangular','Ring'),state='readonly',width=11).pack(side='left',padx=5)
        ttk.Button(row,text='Arrange',command=self.arrange).pack(side='left');ttk.Button(row,text='Connect pattern',command=self.connect_pattern).pack(side='left',padx=5)
        ttk.Combobox(row,textvariable=self.edit_mode,values=('Select / move','Toggle quantum','Toggle classical'),state='readonly',width=17).pack(side='left',padx=5)
        ttk.Label(row,text='Link delay').pack(side='left');ttk.Entry(row,textvariable=self.delay,width=5).pack(side='left',padx=5)
        ttk.Label(p,text='Solid teal: quantum interaction · dashed orange arrows: directed classical links. Toggle links by clicking two modules; drag in Select / move. Editing resets the recording. These are network-layout symbols, not new physical geometry.',foreground=MUTED,wraplength=1080).pack(anchor='w',pady=7)
        self.canvas=tk.Canvas(p,bg=BG,highlightthickness=0,height=350);self.canvas.pack(fill='both',expand=True)
        self.canvas.bind('<Configure>',lambda e:self.draw_network());self.canvas.bind('<Button-1>',self.canvas_down);self.canvas.bind('<B1-Motion>',self.canvas_drag);self.canvas.bind('<ButtonRelease-1>',self.canvas_up)
        self.local_table=self.table(p,('Module','P(0)','P(1)','P(E)','X','Y','Z','Purity','Code mass'),6)
        for col in self.local_table['columns']:self.local_table.column(col,width=100,minwidth=45)
        self.local_table.bind('<<TreeviewSelect>>',self.select_local)

    def build_timeline(self):
        p=self.pages['Timeline'];row=ttk.Frame(p);row.pack(fill='x')
        ttk.Button(row,text='◀ Earlier',command=lambda:self.seek(self.cursor-1)).pack(side='left');ttk.Button(row,text='Later ▶',command=lambda:self.seek(self.cursor+1)).pack(side='left',padx=5)
        ttk.Button(row,text='Live endpoint',command=lambda:self.seek(len(self.records)-1)).pack(side='left')
        self.trace_metric=tk.StringVar(value='P(1)');self.trace_axis=tk.StringVar(value='Model time')
        c=ttk.Combobox(row,textvariable=self.trace_metric,values=('P(0)','P(1)','Purity','Erasure','Bloch X','Bloch Y','Bloch Z','Pair XX','Pair YY','Pair ZZ','Connected XX'),state='readonly',width=15);c.pack(side='left',padx=12);c.bind('<<ComboboxSelected>>',lambda e:self.draw_timeline())
        c=ttk.Combobox(row,textvariable=self.trace_axis,values=('Model time','Operation'),state='readonly',width=12);c.pack(side='left');c.bind('<<ComboboxSelected>>',lambda e:self.draw_timeline())
        self.plot=tk.Canvas(p,bg=BG,highlightthickness=0,height=220);self.plot.pack(fill='both',expand=True);self.plot.bind('<Configure>',lambda e:self.draw_timeline())
        self.timeline_note=tk.StringVar();ttk.Label(p,textvariable=self.timeline_note,foreground=MUTED,wraplength=1080).pack(anchor='w',pady=6)
        self.timeline_table=self.table(p,('Op','Name','Targets','Model time','Wait','Compute ms','Observe ms','Weight','Pending'),6)
        for col in self.timeline_table['columns']:self.timeline_table.column(col,width=100,minwidth=40)
        self.timeline_table.bind('<<TreeviewSelect>>',self.select_history)

    def build_pair(self):
        p=self.pages['Pair inspector'];row=ttk.Frame(p);row.pack(fill='x');self.pair_a=tk.StringVar(value='0');self.pair_b=tk.StringVar(value='1');self.pair_boxes=[]
        ttk.Label(row,text='Inspect any two modules',font=('Segoe UI',15,'bold')).pack(side='left',padx=(0,30))
        for var in (self.pair_a,self.pair_b):
            cb=ttk.Combobox(row,textvariable=var,values=tuple(map(str,range(6))),state='readonly',width=4);cb.pack(side='left',padx=5);cb.bind('<<ComboboxSelected>>',lambda e:(self.draw_pair(),self.draw_timeline()));self.pair_boxes.append(cb)
        self.pair_note=tk.StringVar();ttk.Label(p,textvariable=self.pair_note,foreground=TEAL,wraplength=1050).pack(anchor='w',pady=10)
        self.pair_table=self.table(p,('Pauli pair','Expectation','Connected correlation'),9)
        self.matrix_text=tk.StringVar();ttk.Label(p,textvariable=self.matrix_text,font=('Consolas',10),foreground=MUTED).pack(anchor='w',pady=8)
        ttk.Label(p,text='Readouts follow the selected timeline snapshot. Correlation does not create a communication link. Moments are not a general entanglement measure. Conditional trajectories retain their Born branch weights; no outcome or entanglement is dropped.',foreground=MUTED,wraplength=1050).pack(anchor='w')

    def build_messages(self):
        p=self.pages['Messages'];ttk.Label(p,text='Classical messages are scheduled records, not quantum waves. A conditional gate can use a bit only after that module receives it. Waiting advances modeled time without evolving an ideal state.',foreground=MUTED,wraplength=1050).pack(anchor='w',pady=7)
        self.message_table=self.table(p,('ID','Key','Source','Target','Value','Sent','Delay','Arrival','Status'),5)
        for col in self.message_table['columns']:self.message_table.column(col,width=100,minwidth=40)
        self.event_table=self.table(p,('Time','Op','Event','Key','From / module','To','Value / detail'),8)
        for col in self.event_table['columns']:self.event_table.column(col,width=120,minwidth=40)

    def build_circuit(self):
        p=self.pages['Circuit'];row=ttk.Frame(p);row.pack(fill='x')
        self.gate_vars={k:tk.StringVar(value=v) for k,v in [('kind','H'),('q','0'),('r','1'),('angle','.5'),('duration','1'),('key','m'),('condition',''),('bit','1')]}
        for title,key,values,width in [('Gate','kind',KINDS+('Measure','Send','Await','Disturb'),10),('Q','q',None,3),('Q₂','r',None,3),('Angle / π','angle',None,5),('Duration','duration',None,5)]:
            ttk.Label(row,text=title).pack(side='left',padx=(0,4));w=ttk.Combobox(row,textvariable=self.gate_vars[key],values=values,state='readonly',width=width) if values else ttk.Entry(row,textvariable=self.gate_vars[key],width=width);w.pack(side='left',padx=(0,9))
        row=ttk.Frame(p);row.pack(fill='x',pady=7)
        for title,key,width in [('Measurement/message key','key',9),('Condition key (blank=always)','condition',9),('= bit','bit',3)]:
            ttk.Label(row,text=title).pack(side='left',padx=(0,4));ttk.Entry(row,textvariable=self.gate_vars[key],width=width).pack(side='left',padx=(0,10))
        for text,fn in [('Add',self.add_gate),('Replace',self.replace_gate),('Remove',self.remove_gate),('↑',lambda:self.move_gate(-1)),('↓',lambda:self.move_gate(1)),('Clear',self.clear_gates)]:ttk.Button(row,text=text,command=fn).pack(side='left',padx=3)
        ttk.Label(p,text='Send: Q→Q₂ using a measured key and the link delay. Await: wait for a key at Q. Disturb: coherent logical Rz kick at Q. Wait: ideal idle duration. Only linked two-module gates execute. Changes reset execution.',foreground=MUTED,wraplength=1060).pack(anchor='w',pady=6)
        self.circuit_tree=self.table(p,('#','Operation','Modules','Angle / π','Duration','Key','Condition'),10);self.circuit_tree.bind('<<TreeviewSelect>>',self.select_gate)

    def build_guide(self):
        guide=tk.Text(self.pages['Guide'],bg=BG,fg=TEXT,wrap='word',font=('Segoe UI',11),relief='flat',padx=15,pady=15);guide.pack(fill='both',expand=True)
        guide.insert('1.0',GUIDE);guide.configure(state='disabled')

    def fail(self,exc):self.running=False;self.error=str(exc);self.status.set('Cannot execute: '+str(exc))
    def demo_selected(self,event=None):
        choices=demo_controls(self.demo.get());self.control_box.configure(values=choices)
        if self.control.get() not in choices:self.control.set(choices[0])
    def load_demo(self):
        try:self.apply_document(demonstration(self.demo.get(),self.control.get()))
        except Exception as exc:self.fail(exc)
    def new(self):self.apply_document(NetworkDocument())
    def apply_document(self,doc):
        doc.validate();self.doc=copy.deepcopy(doc);self.initial.set(doc.initial);self.seed.set(str(doc.seed));self.theta.set(str(doc.input_theta));self.phi.set(str(doc.input_phi));self.aux.set(doc.auxiliary)
        self.forced.set(','.join(f'{k}={v}' for k,v in doc.forced_outcomes.items()));self.arrangement.set(doc.arrangement);self.selected=min(self.selected,doc.qubits-1)
        self.link_start=None;self.update_editor();self.reset()
    def apply_settings(self):
        try:
            d=copy.deepcopy(self.doc);d.initial=self.initial.get().strip();d.seed=int(self.seed.get());d.input_theta=float(self.theta.get());d.input_phi=float(self.phi.get());d.auxiliary=self.aux.get()
            items=[x.strip().split('=') for x in self.forced.get().split(',') if x.strip()]
            if any(len(x)!=2 for x in items) or len({x[0] for x in items})!=len(items):raise ValueError('Use unique key=0 or key=1 entries separated by commas.')
            d.forced_outcomes={k.strip():v.strip() for k,v in items};self.apply_document(d)
        except (ValueError,TypeError) as exc:self.fail(exc)
    def reset(self):
        self.epoch+=1;self.running=False;self.pending_step=False;self.pending_init=True;self.session=None;self.snapshot=None;self.records=[];self.cursor=0;self.reviewing=False;self.error=None
        self.scope.set('Logical only · 1–6 modules\nNo geometric noise or leakage model.' if self.backend.get()==LOGICAL else 'Full geometry · 1–3 ideal shells\nHypothetical direct controls.')
        self.status.set('Resetting. Edits change the next experiment; accepted sources are preserved.');self.render()
    def submit(self,kind,fn):self.future=(self.epoch,kind,self.executor.submit(fn))
    def poll(self):
        if self.closed:return
        if self.future and self.future[2].done():
            epoch,kind,future=self.future;self.future=None
            try:
                value=future.result()
                if epoch==self.epoch:
                    if kind=='init':self.session=value
                    self.records=list(self.session.history)
                    if not self.reviewing:self.cursor=len(self.records)-1
                    self.snapshot=self.records[min(self.cursor,len(self.records)-1)];self.render()
                    if self.session.index==len(self.doc.gates):self.running=False;self.status.set('Circuit complete. Inspect Timeline, pairs and messages, or export the recording.')
            except Exception as exc:
                if epoch==self.epoch:self.pending_init=False;self.pending_step=False;self.fail(exc)
        if not self.future:
            if self.pending_init:
                self.pending_init=False;d=copy.deepcopy(self.doc);backend=self.backend.get();self.submit('init',lambda:NetworkSession(d,backend))
            elif self.pending_step or self.running:
                self.pending_step=False
                if self.session and self.session.index<len(self.doc.gates) and time.monotonic()>=getattr(self,'next_step',0):
                    self.submit('step',self.session.step);self.next_step=time.monotonic()+self.delay_ms/1000
        self.root.after(20,self.poll)
    def run(self):
        if self.error:self.status.set('Resolve the reported issue and reset before running.');return
        self.reviewing=False;self.running=True;self.status.set('Running sequential operations. Pause stops at the next operation boundary.')
    def pause(self):self.running=False;self.pending_step=False;self.status.set('Paused; any current operation finishes before export.')
    def step(self):
        if self.error:self.status.set('Resolve the reported issue and reset first.');return
        self.running=False;self.reviewing=False
        if not self.future:self.pending_step=True;self.next_step=0
    def seek(self,index):
        if not self.records:return
        self.pause();self.reviewing=True;self.cursor=max(0,min(index,len(self.records)-1));self.snapshot=self.records[self.cursor];self.render()
        self.status.set(f'Viewing operation {self.cursor}; Run/Step resumes the live endpoint. No state rewind.')
    def select_history(self,event=None):
        items=self.timeline_table.selection()
        if items:self.seek(int(items[0]))
    def select_local(self,event=None):
        items=self.local_table.selection()
        if items:self.selected=int(items[0]);self.draw_network()

    def add_module(self):
        try:
            d=copy.deepcopy(self.doc)
            if d.qubits>=6:raise ValueError('Six logical modules is the supported maximum.')
            d.qubits+=1;d.positions=layout(d.qubits,d.arrangement)
            if d.initial!='source':d.initial+='+' if set(d.initial)=={'+'} else '0'
            self.apply_document(d)
        except ValueError as exc:self.fail(exc)
    def remove_module(self):
        try:
            d=copy.deepcopy(self.doc);q=d.qubits-1
            if q<1:raise ValueError('Retain at least one module.')
            if any(q in g.targets for g in d.gates):raise ValueError('Remove operations on the last module before removing it.')
            d.qubits-=1;d.positions=d.positions[:-1];d.quantum_links=[x for x in d.quantum_links if q not in x];d.classical_links=[x for x in d.classical_links if q not in (x.source,x.target)]
            if d.initial!='source':d.initial=d.initial[:-1]
            self.apply_document(d)
        except ValueError as exc:self.fail(exc)
    def arrange(self):
        d=copy.deepcopy(self.doc);d.arrangement=self.arrangement.get();d.positions=layout(d.qubits,d.arrangement);self.apply_document(d)
    def connect_pattern(self):
        try:
            delay=float(self.delay.get());d=copy.deepcopy(self.doc);n=d.qubits;edges=[[q,q+1] for q in range(n-1)]
            if self.arrangement.get()!='Linear' and n>2:edges.append([n-1,0])
            d.quantum_links=edges;d.classical_links=[Link(a,b,delay) for x,y in edges for a,b in ((x,y),(y,x))];self.apply_document(d)
        except ValueError as exc:self.fail(exc)
    def toggle_link(self,a,b):
        if a==b:return
        try:
            d=copy.deepcopy(self.doc)
            if self.edit_mode.get()=='Toggle quantum':
                match=next((x for x in d.quantum_links if set(x)=={a,b}),None)
                if match is not None:d.quantum_links.remove(match)
                else:d.quantum_links.append([a,b])
            elif self.edit_mode.get()=='Toggle classical':
                match=next((x for x in d.classical_links if (x.source,x.target)==(a,b)),None)
                if match is not None:d.classical_links.remove(match)
                else:d.classical_links.append(Link(a,b,float(self.delay.get())))
            self.apply_document(d)
        except ValueError as exc:self.fail(exc)
    def hit(self,x,y):
        return next((q for q,(cx,cy) in enumerate(getattr(self,'node_pixels',[])) if (x-cx)**2+(y-cy)**2<40**2),None)
    def canvas_down(self,event):
        q=self.hit(event.x,event.y)
        if q is None:return
        self.selected=q
        if self.edit_mode.get()=='Select / move':self.dragging=q;self.drag_moved=False
        elif self.link_start is None:self.link_start=q;self.status.set(f'Q{q} selected. Click the other end of the link.')
        else:a=self.link_start;self.link_start=None;self.toggle_link(a,q)
        self.draw_network()
    def canvas_drag(self,event):
        if self.dragging is None:return
        w=max(self.canvas.winfo_width(),400);h=max(self.canvas.winfo_height(),240)
        self.doc.positions[self.dragging]=[float(np.clip(event.x/w,.07,.93)),float(np.clip(event.y/h,.15,.78))];self.drag_moved=True;self.draw_network()
    def canvas_up(self,event):
        if self.dragging is not None and self.drag_moved:self.apply_document(self.doc)
        self.dragging=None;self.drag_moved=False

    def update_editor(self):
        self.circuit_tree.delete(*self.circuit_tree.get_children())
        for i,g in enumerate(self.doc.gates):self.circuit_tree.insert('','end',iid=str(i),values=(i+1,g.kind,','.join('Q'+str(q) for q in g.targets),g.angle if g.kind.startswith('R') or g.kind in ('Phase','Disturb') else '',g.duration,g.key if g.kind in ('Measure','Send','Await') else '',f'{g.condition_key}={g.condition_value}' if g.condition_key else ''))
    def edit_gate(self):
        v={k:x.get().strip() for k,x in self.gate_vars.items()};kind=v['kind'];targets=() if kind=='Wait' else (int(v['q']),int(v['r'])) if kind in ('CX','CZ','Phase','Send') else (int(v['q']),)
        return NetworkGate(kind,targets,float(v['angle']),float(v['duration']),v['key'],v['condition'],int(v['bit']))
    def gate_index(self):
        rows=self.circuit_tree.selection()
        if not rows:raise ValueError('Select a circuit operation first.')
        return int(rows[0])
    def add_gate(self):
        try:d=copy.deepcopy(self.doc);d.gates.append(self.edit_gate());self.apply_document(d)
        except (ValueError,TypeError) as exc:self.fail(exc)
    def replace_gate(self):
        try:d=copy.deepcopy(self.doc);d.gates[self.gate_index()]=self.edit_gate();self.apply_document(d)
        except (ValueError,TypeError) as exc:self.fail(exc)
    def remove_gate(self):
        try:d=copy.deepcopy(self.doc);del d.gates[self.gate_index()];self.apply_document(d)
        except (ValueError,TypeError) as exc:self.fail(exc)
    def move_gate(self,delta):
        try:
            i=self.gate_index();j=i+delta;d=copy.deepcopy(self.doc)
            if 0<=j<len(d.gates):d.gates[i],d.gates[j]=d.gates[j],d.gates[i];self.apply_document(d);self.circuit_tree.selection_set(str(j))
        except (ValueError,TypeError) as exc:self.fail(exc)
    def clear_gates(self):
        d=copy.deepcopy(self.doc);d.gates=[];d.forced_outcomes={};self.apply_document(d)
    def select_gate(self,event=None):
        try:g=self.doc.gates[self.gate_index()]
        except (ValueError,IndexError):return
        values=dict(kind=g.kind,q=str(g.targets[0] if g.targets else 0),r=str(g.targets[1] if len(g.targets)>1 else 1),angle=str(g.angle),duration=str(g.duration),key=g.key,condition=g.condition_key,bit=str(g.condition_value))
        for k,v in values.items():self.gate_vars[k].set(v)

    def render(self):
        self.title.set(self.doc.name);s=self.snapshot
        self.metrics.set(f"{self.doc.qubits} modules • {self.backend.get()} • initializing" if s is None else f"Operation {s['index']}/{len(self.doc.gates)} · model time {s['model_time']:.3f} · branch {s['branch_probability']:.5f} · retained state {s['state_bytes']/1024:.1f} KiB\nExecution {s['elapsed']*1000:.2f} ms · observation {s['observation_elapsed']*1000:.2f} ms · leakage {s['leakage']:.2e} · {s['pending_messages']} pending messages")
        self.local_table.delete(*self.local_table.get_children());self.timeline_table.delete(*self.timeline_table.get_children())
        if s:
            for m in s['modules']:self.local_table.insert('','end',iid=str(m['module']),values=(f"Q{m['module']}",f"{m['p0']:.5f}",f"{m['p1']:.5f}",f"{m['p_erasure']:.2e}",*(f"{m['bloch'][a]:+.3f}" for a in 'XYZ'),f"{m['purity']:.5f}",f"{m['code_mass']:.5f}"))
        for i,x in enumerate(self.records):
            g=x['last'];self.timeline_table.insert('','end',iid=str(i),values=(i,g.kind if g else 'Initialize',','.join(map(str,g.targets)) if g else 'all',f"{x['model_time']:.3f}",f"{x['wait_duration']:.3f}",f"{x['elapsed']*1000:.2f}",f"{x['observation_elapsed']*1000:.2f}",f"{x['branch_probability']:.5f}",x['pending_messages']))
        for box in self.pair_boxes:box.configure(values=tuple(map(str,range(self.doc.qubits))))
        if int(self.pair_a.get())>=self.doc.qubits:self.pair_a.set('0')
        if int(self.pair_b.get())>=self.doc.qubits:self.pair_b.set(str(max(0,self.doc.qubits-1)))
        self.draw_network();self.draw_timeline();self.draw_pair();self.draw_messages()

    def draw_network(self):
        if not hasattr(self,'canvas'):return
        c=self.canvas;c.delete('all');w=max(c.winfo_width(),400);h=max(c.winfo_height(),240)
        self.node_pixels=[(p[0]*w,p[1]*h) for p in self.doc.positions]
        for a,b in self.doc.quantum_links:
            x,y=self.node_pixels[a];u,v=self.node_pixels[b];c.create_line(x,y,u,v,fill=TEAL,width=3)
        for link in self.doc.classical_links:
            x,y=self.node_pixels[link.source];u,v=self.node_pixels[link.target];dx=u-x;dy=v-y;length=max(math.hypot(dx,dy),1);nx=-dy/length;ny=dx/length
            start=(x+dx/length*38+nx*8,y+dy/length*38+ny*8);end=(u-dx/length*38+nx*8,v-dy/length*38+ny*8)
            mid=((x+u)/2+nx*26,(y+v)/2+ny*26);c.create_line(*start,*mid,*end,smooth=True,fill=ORANGE,dash=(5,4),arrow='last')
            c.create_text(mid[0]+nx*10,mid[1]+ny*10,text=f'{link.delay:g}',fill=ORANGE,font=('Segoe UI',9))
        for q,(x,y) in enumerate(self.node_pixels):
            m=self.snapshot['modules'][q] if self.snapshot else None;p=m['p1'] if m else 0
            c.create_oval(x-35,y-35,x+35,y+35,fill='#173448',outline=TEXT if q==self.selected else COLORS[q],width=3 if q==self.selected else 2)
            if m:c.create_arc(x-30,y-30,x+30,y+30,start=90,extent=-360*float(np.clip(p,0,1)),style='arc',outline=COLORS[q],width=4)
            c.create_text(x,y,text=f'Q{q}',fill=TEXT,font=('Segoe UI',14,'bold'))
            if m:
                c.create_text(x,y+48,text=f"P1 {m['p1']:.3f} · purity {m['purity']:.3f}",fill=COLORS[q],font=('Segoe UI',9))
                c.create_text(x,y+64,text=' '.join(f"{m['bloch'][a]:+.2f}" for a in 'XYZ'),fill=MUTED,font=('Segoe UI',9))
            if self.link_start==q:c.create_oval(x-42,y-42,x+42,y+42,outline=ORANGE,dash=(3,2))
        c.create_text(8,h-10,text='Static readouts · ring segment = P(1) · numbers below = Bloch X Y Z · no physical propagation animation',anchor='sw',fill=MUTED,font=('Segoe UI',9))

    def selected_pair(self,s):
        a,b=sorted((int(self.pair_a.get()),int(self.pair_b.get())))
        return next((p for p in s['pairs'] if p['modules']==[a,b]),None)
    def draw_pair(self):
        self.pair_table.delete(*self.pair_table.get_children());s=self.snapshot
        pair=self.selected_pair(s) if s else None
        if pair is None:self.pair_note.set('Select two distinct modules recorded by this observation profile.');self.matrix_text.set('');return
        self.pair_note.set(f"Q{pair['modules'][0]} / Q{pair['modules'][1]} · operation {s['index']} · pair code mass {pair['code_mass']:.8f} · branch weight {s['branch_probability']:.6f}")
        for k,v in pair['correlations'].items():self.pair_table.insert('','end',values=(k,f'{v:+.9f}',f"{pair['connected'][k]:+.9f}"))
        self.matrix_text.set('Reduced density matrix, order 00,01,10,11:\n'+'\n'.join('  '.join(f'{z.real:+.5f}{z.imag:+.5f}i' for z in row) for row in pair['logical_density']))
    def draw_messages(self):
        self.message_table.delete(*self.message_table.get_children());self.event_table.delete(*self.event_table.get_children())
        if not self.snapshot:return
        for m in self.snapshot['messages']:self.message_table.insert('','end',values=(m['id'],m['key'],m['source'],m['target'],m['value'],f"{m['sent_time']:.3f}",m['delay'],f"{m['arrival_time']:.3f}",'delivered' if m['delivered'] else 'pending'))
        for e in sorted(self.snapshot['network_events'],key=lambda x:x['model_time']):self.event_table.insert('','end',values=(f"{e['model_time']:.3f}",e['operation'],e['kind'],e.get('key',''),e.get('source',e.get('module','')),e.get('target',''),e.get('value',e.get('outcome',e.get('reason',e.get('until',''))))))
    def draw_timeline(self):
        if not hasattr(self,'plot'):return
        c=self.plot;c.delete('all');w=max(c.winfo_width(),500);h=max(c.winfo_height(),180);metric=self.trace_metric.get();axis='index' if self.trace_axis.get()=='Operation' else 'model_time'
        if not self.records:c.create_text(15,30,text='Run or Step to record the network.',anchor='w',fill=MUTED);return
        series={};pair_mode=metric.startswith('Pair') or metric.startswith('Connected')
        if pair_mode:
            key=metric[-2:];values=[]
            for s in self.records:
                pair=self.selected_pair(s)
                if pair:values.append((s[axis],pair['connected' if metric.startswith('Connected') else 'correlations'][key]))
            series[f'Q{self.pair_a.get()} / Q{self.pair_b.get()} {metric}']=values
        else:
            for q in [m['module'] for m in self.records[0]['modules']]:
                key={'P(0)':'p0','P(1)':'p1','Purity':'purity','Erasure':'p_erasure'}.get(metric)
                series[f'Q{q}']=[(s[axis],m[key] if key else m['bloch'][metric[-1]]) for s in self.records for m in s['modules'] if m['module']==q]
        low=-1 if pair_mode or metric.startswith('Bloch') else 0;high=1;end=max(1e-9,self.records[-1][axis]);x0,y0=52,h-32;x1,y1=w-20,32
        c.create_line(x0,y1,x0,y0,x1,y0,fill=MUTED)
        for value in (low,high):c.create_text(x0-10,y0-(value-low)/(high-low)*(y0-y1),text=str(value),anchor='e',fill=MUTED)
        for k,(name,values) in enumerate(series.items()):
            color=COLORS[k%6];c.create_text(65+k*145,12,text=name,anchor='w',fill=color)
            points=[(x0+x/end*(x1-x0),y0-(v-low)/(high-low)*(y0-y1)) for x,v in values]
            if len(points)>1:c.create_line(*[z for p in points for z in p],fill=color,width=2)
            for x,y in points:c.create_oval(x-2,y-2,x+2,y+2,fill=color,outline=color)
        current=self.records[self.cursor];x=x0+current[axis]/end*(x1-x0);c.create_line(x,y1,x,y0,fill=TEXT,dash=(3,4))
        c.create_text(x1,y0+18,text=f'{end:g} {self.trace_axis.get()}',anchor='e',fill=MUTED)
        self.timeline_note.set('Lines connect recorded boundaries for readability; they do not assert between-gate dynamics. Measurement/message times appear in Messages. Pair selection is shared with Pair inspector. All local and pair data are exported.')

    def save_to(self,path):self.doc.save(path)
    def load_from(self,path):self.apply_document(NetworkDocument.load(path))
    def save_dialog(self):
        p=filedialog.asksaveasfilename(parent=self.root,defaultextension='.json',filetypes=[('Network circuit','*.json')])
        if p:
            try:self.save_to(p);self.status.set('Saved network: '+p)
            except Exception as exc:self.fail(exc)
    def load_dialog(self):
        p=filedialog.askopenfilename(parent=self.root,filetypes=[('Network circuit','*.json')])
        if p:
            try:self.load_from(p)
            except Exception as exc:self.fail(exc)
    def export_to(self,path):
        if self.future or self.pending_init or self.running or self.session is None:raise ValueError('Pause and wait for the current operation before export.')
        return export_full(path,self.session.doc,self.session.history,selected=f'Network timeline operation {self.cursor}')
    def export_dialog(self):
        self.pause()
        if self.future or self.pending_init:self.status.set('Wait for the current operation, then export.');return
        p=filedialog.asksaveasfilename(parent=self.root,defaultextension='.json',filetypes=[('Full experiment + CSV','*.json')])
        if not p:return
        csv=Path(p).with_suffix('.csv')
        if csv.exists() and not messagebox.askyesno('Replace companion CSV?',f'Replace {csv.name}?',parent=self.root):return
        try:paths=self.export_to(p);self.status.set('Exported full experiment JSON and companion CSV: '+str(paths[0]))
        except Exception as exc:self.fail(exc)
    def open_observer(self):subprocess.Popen([sys.executable,'-I','-B',str(ROOT/'quantum_lab.py'),'--observer'],cwd=ROOT)
    def close(self):
        self.closed=True;self.running=False;self.epoch+=1;self.executor.shutdown(wait=False,cancel_futures=True);self.root.destroy()


GUIDE='''NETWORK LABORATORY

Load a demonstration, then Run or Step. The network retains a single joint quantum state: genuine entanglement is never replaced with independent local states. Logical networks support up to six modules; geometric execution uses the unchanged accepted full-coordinate runtime and supports up to three ideal shells. Choosing an unsupported backend produces an explicit error, not a silent fallback. Apply settings / reset after changing the backend or preparation.

BUILD
Add modules, choose Linear / Triangular / Ring and Arrange. Arrangement changes display positions only. Connect pattern explicitly replaces links with adjacent connections (and closes a cycle for triangular/ring patterns). Quantum links are undirected solid teal. Classical links are directed orange arrows with modeled delays. Toggle quantum/classical links by clicking their endpoints; classical order is source then destination. Drag a module in Select / move. Editing resets the recording.

EXECUTE
Existing H, X/Y/Z rotations, CX/CZ, Phase, measurements and conditional gates are reused. A missing link stops normal execution. Disconnected demonstration controls explicitly record skipped interactions or unavailable corrections; they never bypass missing links. Their failures are evidence, not repaired protocols.

Measurement bits are initially known only to the measured module. Send schedules a bit on one directed classical link. Forwarding or a conditional operation waits for its required receipt; Await makes that wait explicit. Link delays can overlap subsequent quantum operations. Model waiting changes neither the ideal state nor CPU sleep time. Pending deliveries are not automatically flushed after the last operation. Add Await or Wait to observe them. All messages and arrivals retain their timestamps.

DEMONSTRATIONS
Transfer: adjacent SWAP decompositions carry an arbitrary source through intermediate modules. Teleportation: the existing protocol with explicit classical routing. Swapping: two independent Bell pairs followed by the intermediate Bell measurement and remote correction. Sequential teleportation: two complete hops using five modules and fresh entangled pairs. Local disturbance: a labeled coherent logical Rz kick followed by SWAP interactions and an interference readout. This is not site noise, damping or erasure. Six-module GHZ preserves the full joint coherence.

OBSERVE
Timeline records every editor-operation boundary. H/CX/CZ contain accepted internal primitives; their interiors are not extra snapshots. Select any two distinct modules in Pair inspector, including unlinked or distant pairs. Local marginal purity can fall while joint-state purity remains one: correlations can carry information. Conditional trajectories use the recorded measurement branch and retain its Born probability; branch weight is not erasure. The original Observer remains available for all-four-branch ensemble comparisons and its established bounded noise experiments.

EXPORT
Export Full Experiment reuses the Observer JSON/CSV recorder, adding topology, message events, waits and separate observation timing. Export while viewing the past still saves the complete live history. Zero leakage in logical mode is a model restriction, not a protection result. Full geometric mode computes actual accepted projection diagnostics.

LIMITS
No physical architecture, wave propagation, synchronization, generalized noise protection, hardware superiority or new geometry is claimed. Direct geometric controls remain hypothetical. Gates execute sequentially; independent gates are not simulated as concurrent pulses. Display coordinates do not determine gate strengths or propagation delays. All actions stay in this isolated application; accepted repositories and kernels are unchanged.
'''

def main():
    root=tk.Tk();NetworkLab(root);root.mainloop()
