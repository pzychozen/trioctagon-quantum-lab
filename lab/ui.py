"""Offline circuit workspace. Workers own numerical states; Tk owns rendering."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
import copy,json,subprocess,sys,time
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
import numpy as np
from .engine import (ROOT,Gate,Document,Session,example,compare,jsonable,KINDS,BACKENDS,NOISES,AUXILIARIES)
from .view import GeometryView,BG,TEXT,MUTED,TEAL,ORANGE

EXAMPLES=('Bell','GHZ','Grover 00','Grover 01','Grover 10','Grover 11','Entanglement reversal')
HELP='''GET STARTED
Choose an example and press Run. Step executes one editor gate; H, CX and CZ expand into the accepted QK20 primitives. Pause takes effect at the end of the current gate. Reset restores the chosen input. Editing or changing settings resets execution.

BUILD A CIRCUIT
Use New for a blank circuit. Choose a gate and target qubit(s), then Add. Select a row to edit it with Replace, or move/remove it. Q0 is the leftmost bit. Rotation angles are multiples of pi. Phase is exp(-i θ Λ₀), not a standard controlled-phase angle. Duration is per compiled primitive, in model units.

TWO BACKENDS
Conventional evolves a 2^n logical density matrix. TriOctagon evolves the actual 18^n physical-coordinate state factor, including the six-dimensional auxiliary subsystem per shell. They use the same compiled circuit. Compare runs both from the same input; conventional is the ideal reference when physical noise is selected.

NOISE & AUXILIARY STATES
Off, static symmetric site-and-edge noise, and a deliberately broken-symmetry negative control are supported. Each shell's seeded Hermitian field has spectral norm equal to strength. Noise acts throughout every primitive, including waits. Symmetric fields are D3 averages; no active correction or projection occurs. Three shells are supported without noise; noisy execution is limited to two. Auxiliary presets include basis, random pure joint, and maximally mixed joint states. The Python Session API accepts an arbitrary auxiliary ket/density or correlated encoded State, including reference systems. No physical noise is applied in Conventional mode.

READ THE GEOMETRY
Coordinates and vertex labels are the original, unresized shell. Grey: original mesh edges. Teal dashes: original gap connectors. Section, rotation and reflection layers are separately selectable. Rotation/reflection lines show coordinate-permutation supports, including derived chords, not native hardware connections. Orange inter-module lines identify the last interaction's participating modules, not invented physical wires. Views are camera projections, never physical animation.

Site size shows marginal site probability. Color shows arg(ρ[j,anchor]); click a site to select the anchor. Grey means the coherence is too small to have a meaningful phase. Entangled or mixed shells do not have a single local wavefunction. The readout table labels coherence magnitude and phase, not fictitious amplitudes. Exact single-shell pure amplitudes appear only when available. Logical probabilities are unconditional: leaked mass is not normalized away.

RESOURCE MODEL
Fidelity is squared Uhlmann fidelity against the ideal logical state using the subnormalized code block; leakage lowers it. State memory is the actual retained state array, not peak process memory. The compare table also lists retained noise-matrix bytes. Compute times include backend bookkeeping and the ideal reference update, but exclude UI rendering, setup and final snapshots. They are local measurements, not hardware speed claims. Costs count accepted hypothetical primitives and integrated control action.

SCOPE
The direct group-algebra controls are hypothetical. This is offline simulation, with no quantum hardware connection. Generic physical noise protection, native compilation and hardware availability are not established. QK22 adds ideal logical measurement, erasure records and classical conditional gates; those instruments are not hardware implementations. More than three qubits and three-shell noise remain unsupported. The preserved Qutrit Lab remains a separate workspace with its existing circuit format and functionality.

QK22 HISTORY AND TRANSFER
History records each gate boundary, with separate model time, gate index and compute seconds. Earlier/Later displays saved snapshots without evolving or rewinding the live state. Three-noise comparison uses matched inputs and seeds; local field norms are matched after symmetry averaging, and raw/averaged/local/total applied norms are reported. Local erasure uses a squared projection norm; the old signed trace diagnostic remains in exports. The 1e-12 plotting floor prevents magnifying roundoff into apparent waves.

Storage builds Wait intervals. First gate only switches the field off after one interval, with no artificial damping or recovery. Teleportation prepares an arbitrary source qubit from theta and phi, records both logical measurements, and conditionally corrects the destination. Sample follows Born probabilities; explicit 00–11 choices inspect branches with their probabilities retained. Measurement and classical transfer are instantaneous in this ideal software model. Source/destination fidelity is distinct from whole-circuit fidelity. Adaptive circuits cannot be flattened into one unitary Circuit.
'''

class LabApp:
    def __init__(self,root):
        self.root=root;self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='quantum')
        self.future=None;self.epoch=0;self.running=False;self.session=None;self.snapshot=None;self.comparison=None;self.closed=False;self.delay_ms=220
        self.doc=example('Bell');self.buttons={};self.last_error=None
        root.title('TriOctagon Quantum Lab — Protected workspace');root.geometry('1440x930');root.minsize(1240,900)
        root.configure(bg=BG);root.protocol('WM_DELETE_WINDOW',self.close)
        style=ttk.Style();style.theme_use('clam')
        style.configure('.',background=BG,foreground=TEXT,font=('Segoe UI',10))
        style.configure('TFrame',background=BG);style.configure('TLabel',background=BG)
        style.configure('TButton',padding=(10,7),background='#203749',foreground=TEXT,borderwidth=0)
        style.map('TButton',background=[('active','#31536b')],foreground=[('disabled','#5d7385')])
        style.configure('Go.TButton',background=TEAL,foreground='#08251f',font=('Segoe UI',10,'bold'))
        style.map('Go.TButton',background=[('active','#83edd0')])
        style.configure('TCombobox',fieldbackground='#213344',background='#213344',foreground=TEXT,arrowcolor=TEAL)
        style.map('TCombobox',fieldbackground=[('readonly','#213344')],foreground=[('readonly',TEXT)])
        style.configure('TEntry',fieldbackground='#213344',foreground=TEXT,insertcolor=TEXT)
        style.configure('Treeview',background='#112333',fieldbackground='#112333',foreground=TEXT,rowheight=28,borderwidth=0)
        style.configure('Treeview.Heading',background='#203749',foreground=TEXT,font=('Segoe UI',9,'bold'))
        style.map('Treeview',background=[('selected','#236e6a')])
        style.configure('TNotebook',background=BG,borderwidth=0);style.configure('TNotebook.Tab',padding=(18,9),background='#152b3b')
        style.map('TNotebook.Tab',background=[('selected','#2a4a5b')])
        style.configure('TCheckbutton',background=BG,foreground=TEXT)
        header=tk.Frame(root,bg='#132c3c');header.pack(fill='x')
        tk.Label(header,text='TRIOCTAGON  /  Quantum Lab',font=('Segoe UI',22,'bold'),fg=TEXT,bg='#132c3c').pack(side='left',padx=22,pady=17)
        tk.Label(header,text='PROTECTED WORKSPACE  ·  OFFLINE',font=('Segoe UI',10,'bold'),fg=TEAL,bg='#132c3c').pack(side='right',padx=22)
        self.status=tk.StringVar(value='Ready • Hypothetical direct controls • No hardware connection')
        ttk.Label(root,textvariable=self.status,padding=(20,9),foreground=MUTED).pack(side='bottom',fill='x')
        main=ttk.Frame(root,padding=18);main.pack(fill='both',expand=True)
        left=ttk.Frame(main,width=270);left.pack(side='left',fill='y',padx=(0,20));left.pack_propagate(False)
        right=ttk.Frame(main);right.pack(side='left',fill='both',expand=True)
        self.vars={k:tk.StringVar() for k in ('backend','qubits','initial','auxiliary','seed','noise','strength')}
        self.vars['backend'].set('TriOctagon');self.example_var=tk.StringVar(value='Bell')
        ttk.Label(left,text='YOUR EXPERIMENT',font=('Segoe UI',10,'bold'),foreground=TEAL).pack(anchor='w',pady=(0,10))
        ttk.Combobox(left,textvariable=self.example_var,values=EXAMPLES,state='readonly').pack(fill='x')
        row=ttk.Frame(left);row.pack(fill='x',pady=7)
        self.button(row,'Load example',self.load_example).pack(side='left',expand=True,fill='x',padx=(0,5))
        self.button(row,'New',self.new).pack(side='left')
        self.selectors={}
        for title,key,values in [('Backend','backend',BACKENDS),('Qubits','qubits',('1','2','3')),('Initial logical state','initial',('00','01','10','11','++')),
                                 ('Auxiliary state','auxiliary',AUXILIARIES),('Noise model','noise',NOISES)]:
            ttk.Label(left,text=title,foreground=MUTED).pack(anchor='w',pady=(8,3))
            cb=ttk.Combobox(left,textvariable=self.vars[key],values=values,state='readonly');cb.pack(fill='x');self.selectors[key]=cb
            cb.bind('<<ComboboxSelected>>',lambda e,k=key:self.setting_changed(k))
        row=ttk.Frame(left);row.pack(fill='x',pady=(12,3))
        for title,key in [('Strength','strength'),('Seed','seed')]:
            frame=ttk.Frame(row);frame.pack(side='left',expand=True,fill='x',padx=(0,8));ttk.Label(frame,text=title,foreground=MUTED).pack(anchor='w')
            entry=ttk.Entry(frame,textvariable=self.vars[key],width=9);entry.pack(fill='x');entry.bind('<Return>',self.apply_settings)
        self.button(left,'Apply settings / reset',self.apply_settings).pack(fill='x',pady=7)
        self.noise_note=tk.StringVar();ttk.Label(left,textvariable=self.noise_note,wraplength=265,foreground=MUTED,font=('Segoe UI',9)).pack(fill='x',pady=4)
        row=ttk.Frame(left);row.pack(fill='x',pady=(16,6))
        for text,fn in [('Run',self.run),('Pause',self.pause),('Step',self.step)]:self.button(row,text,fn,'Go.TButton' if text=='Run' else 'TButton').pack(side='left',expand=True,fill='x',padx=(0,4))
        row=ttk.Frame(left);row.pack(fill='x',pady=4)
        self.button(row,'Reset',self.reset).pack(side='left',expand=True,fill='x',padx=(0,4))
        self.button(row,'Compare',self.compare).pack(side='left',expand=True,fill='x')
        row=ttk.Frame(left);row.pack(fill='x',pady=(16,5))
        self.button(row,'Save…',self.save).pack(side='left',expand=True,fill='x',padx=(0,4));self.button(row,'Load…',self.load).pack(side='left',expand=True,fill='x')
        self.button(left,'Export current results…',self.export).pack(fill='x',pady=4)
        self.button(left,'Open original Qutrit Lab ↗',self.legacy).pack(fill='x',pady=(16,3))
        ttk.Label(left,text='Hypothetical controls · preserved kernels',foreground=ORANGE,wraplength=265,font=('Segoe UI',9)).pack(fill='x',pady=(4,0))
        self.title=tk.StringVar();self.metrics=tk.StringVar();self.cost=tk.StringVar()
        ttk.Label(right,textvariable=self.title,font=('Segoe UI',18,'bold')).pack(anchor='w')
        ttk.Label(right,textvariable=self.metrics,foreground=TEAL,font=('Segoe UI',11)).pack(anchor='w',pady=(6,3))
        ttk.Label(right,textvariable=self.cost,foreground=MUTED,font=('Segoe UI',9)).pack(anchor='w',pady=(0,10))
        self.tabs=ttk.Notebook(right);self.tabs.pack(fill='both',expand=True)
        pages={}
        for name in ('Geometry','Readout','Comparison','Guide'):
            pages[name]=ttk.Frame(self.tabs,padding=10);self.tabs.add(pages[name],text=name)
        self.pages=pages
        toolbar=ttk.Frame(pages['Geometry']);toolbar.pack(fill='x')
        self.view_var=tk.StringVar(value='3D');cb=ttk.Combobox(toolbar,textvariable=self.view_var,values=('3D','Top','Bottom'),state='readonly',width=8);cb.pack(side='left',padx=(0,10));cb.bind('<<ComboboxSelected>>',self.layers_changed)
        self.layer_vars={}
        for i,key in enumerate(('Edges','Gaps','Sections','Logical','Sites','Rotation','Reflection','Interactions','Noise','Labels')):
            var=tk.BooleanVar(value=key in ('Edges','Gaps','Logical','Sites','Interactions','Noise','Labels'));self.layer_vars[key]=var
            ttk.Checkbutton(toolbar,text=key,variable=var,command=self.layers_changed).pack(side='left')
        self.geometry=GeometryView(pages['Geometry']);self.geometry.pack(fill='both',expand=True,pady=(8,0));self.geometry.inspection=self.inspect_site
        self.site_note=tk.StringVar(value='Click a vertex for its probability and phase anchor. Original QK19 labels: 0–17; top/bottom projections overlap front and rear sites.')
        ttk.Label(pages['Geometry'],textvariable=self.site_note,foreground=MUTED,font=('Segoe UI',9)).pack(anchor='w',pady=4)
        self.readout=self.table(pages['Readout'],('Basis','Probability','|coherence to 0|','Phase to 0 (rad)'),4)
        ttk.Label(pages['Readout'],text='Raw code probabilities; leakage is separate. Coherences come from the logical density matrix.',foreground=MUTED).pack(anchor='w',pady=7)
        self.site_table=self.table(pages['Readout'],('Shell / site','Probability','|ρ[j,anchor]|','arg ρ[j,anchor]','Amplitude (pure 1-shell only)'),3)
        self.compare_tree=self.table(pages['Comparison'],('Backend','Compute (ms)','State (KiB)','Noise (KiB)','Fidelity','Leakage'),4)
        self.compare_note=tk.StringVar(value='Compare executes both backends from the same logical input. Conventional is the ideal reference when physical noise is enabled.')
        ttk.Label(pages['Comparison'],textvariable=self.compare_note,wraplength=900,foreground=MUTED).pack(fill='x',pady=12)
        guide=tk.Text(pages['Guide'],bg=BG,fg=TEXT,wrap='word',height=10,font=('Segoe UI',11),relief='flat',padx=12,pady=12)
        guide.pack(fill='both',expand=True);guide.insert('1.0',HELP);guide.configure(state='disabled')
        editor=ttk.Frame(right);editor.pack(fill='x',pady=(12,0))
        ttk.Label(editor,text='CIRCUIT  ·  step and pause at gate boundaries',foreground=TEAL,font=('Segoe UI',10,'bold')).pack(anchor='w',pady=(0,7))
        self.editor_vars={k:tk.StringVar(value=v) for k,v in [('kind','H'),('q1','0'),('q2','1'),('angle','0.5'),('duration','1')]}
        controls=ttk.Frame(editor);controls.pack(fill='x',pady=(0,7))
        for title,key,values,width in [('Gate','kind',KINDS,7),('Q','q1',('0','1','2'),3),('Q₂','q2',('0','1','2'),3),('Angle / π','angle',None,6),('Duration','duration',None,5)]:
            ttk.Label(controls,text=title,foreground=MUTED).pack(side='left',padx=(0,4))
            widget=ttk.Combobox(controls,textvariable=self.editor_vars[key],values=values,state='readonly',width=width) if values else ttk.Entry(controls,textvariable=self.editor_vars[key],width=width)
            widget.pack(side='left',padx=(0,9))
        for title,fn in [('Add',self.add),('Replace',self.replace),('↑',lambda:self.move(-1)),('↓',lambda:self.move(1)),('Remove',self.remove)]:self.button(controls,title,fn).pack(side='left',padx=(0,4))
        self.circuit_tree=self.table(editor,('#','Gate','Targets','Angle / π','Primitives','Duration / primitive'),5)
        self.circuit_tree.bind('<<TreeviewSelect>>',self.select_gate)
        self.apply_document(self.doc);self.root.after(30,self.poll)

    def button(self,parent,text,fn,style='TButton'):
        b=ttk.Button(parent,text=text,command=fn,style=style);self.buttons[text]=b;return b
    def table(self,parent,columns,height):
        f=ttk.Frame(parent);f.pack(fill='both',expand=True)
        t=ttk.Treeview(f,columns=columns,show='headings',height=height,selectmode='browse');t.pack(side='left',fill='both',expand=True)
        scroll=ttk.Scrollbar(f,command=t.yview);scroll.pack(side='right',fill='y');t.configure(yscrollcommand=scroll.set)
        for c in columns:t.heading(c,text=c);t.column(c,width=125,minwidth=50,anchor='center')
        return t
    def fail(self,exc):
        self.last_error=str(exc);self.running=False;self.status.set('Cannot run: '+str(exc))
    def settings(self):
        d=copy.deepcopy(self.doc)
        for key in ('initial','auxiliary','noise'):setattr(d,key,self.vars[key].get())
        d.qubits=int(self.vars['qubits'].get());d.seed=int(self.vars['seed'].get());d.strength=float(self.vars['strength'].get())
        return d.validate()
    def sync(self):
        d=self.settings()
        if d!=self.doc:self.doc=d;self.reset()
        return d
    def setting_changed(self,key):
        if key=='qubits':
            n=int(self.vars['qubits'].get());self.vars['initial'].set('0'*n)
            self.selectors['initial'].configure(values=[format(i,f'0{n}b') for i in range(2**n)]+['+'*n])
        self.apply_settings()
    def apply_settings(self,_=None):
        try:self.doc=self.settings();self.reset();self.update_circuit()
        except (ValueError,TypeError) as exc:self.invalidate();self.fail(exc)
    def invalidate(self):
        self.epoch+=1;self.running=False;self.pending_step=False;self.pending_init=False;self.session=None;self.snapshot=None;self.comparison=None
        self.compare_tree.delete(*self.compare_tree.get_children());self.compare_note.set('Compare this circuit from its initial state.')
    def apply_document(self,d):
        self.doc=d.validate()
        for key in ('qubits','initial','auxiliary','seed','noise','strength'):self.vars[key].set(str(getattr(d,key)))
        self.selectors['initial'].configure(values=[format(i,f'0{d.qubits}b') for i in range(2**d.qubits)]+['+'*d.qubits])
        self.update_circuit();self.reset()
    def load_example(self):self.apply_document(example(self.example_var.get()))
    def new(self):
        n=int(self.vars['qubits'].get());self.apply_document(Document(n,[],initial='0'*n))
    def reset(self):
        self.invalidate();self.title.set(self.doc.name+'  ·  ready');self.metrics.set('Step 0 / '+str(len(self.doc.gates))+'   ·   initial state preparing…')
        self.geometry.update_data(None,self.doc.qubits);self.readout.delete(*self.readout.get_children());self.site_table.delete(*self.site_table.get_children())
        self.noise_note.set('Conventional is the ideal logical reference; physical noise and auxiliary settings apply to TriOctagon.' if self.vars['backend'].get()=='Conventional' else 'Static field during every primitive. No active correction. Pause finishes the current gate.')
        self.status.set('Reset to initial state. Hypothetical direct controls; model time is not physical time.')
        self.pending_init=True
    def update_circuit(self):
        self.circuit_tree.delete(*self.circuit_tree.get_children())
        for i,g in enumerate(self.doc.gates):self.circuit_tree.insert('','end',iid=str(i),values=(i+1,g.kind,','.join('Q'+str(q) for q in g.targets),f'{g.angle:g}' if g.kind.startswith('R') or g.kind=='Phase' else '—',len(g.compile(self.doc.qubits)),g.duration))
        c=self.doc.costs();self.cost.set(f"{len(self.doc.gates)} editor gates  •  ≤{c['primitive_operations']} direct primitives  •  action ≤{c['control_action']:.3f}  •  ≤{c['model_duration']:g} model-time units")
    def edit_gate(self):
        kind=self.editor_vars['kind'].get();count=0 if kind=='Wait' else 2 if kind in ('CX','CZ','Phase') else 1
        g=Gate(kind,tuple(int(self.editor_vars[k].get()) for k in ('q1','q2')[:count]),float(self.editor_vars['angle'].get()),float(self.editor_vars['duration'].get()))
        g.compile(self.doc.qubits);return g
    def selected(self):
        selected=self.circuit_tree.selection()
        if not selected:raise ValueError('Select a circuit row first.')
        return int(selected[0])
    def changed_circuit(self,index=None):
        self.doc.validate();self.update_circuit();self.reset()
        if index is not None and self.doc.gates:self.circuit_tree.selection_set(str(index));self.circuit_tree.see(str(index))
    def add(self):
        try:
            self.sync();g=self.edit_gate()
            if len(self.doc.gates)>=128:raise ValueError('At most 128 gates supported.')
            self.doc.gates.append(g);self.changed_circuit(len(self.doc.gates)-1)
        except (ValueError,TypeError) as exc:self.fail(exc)
    def replace(self):
        try:i=self.selected();g=self.edit_gate();self.doc.gates[i]=g;self.changed_circuit(i)
        except (ValueError,TypeError) as exc:self.fail(exc)
    def move(self,delta):
        try:
            i=self.selected();j=i+delta
            if 0<=j<len(self.doc.gates):self.doc.gates[i],self.doc.gates[j]=self.doc.gates[j],self.doc.gates[i];self.changed_circuit(j)
        except ValueError as exc:self.fail(exc)
    def remove(self):
        try:i=self.selected();del self.doc.gates[i];self.changed_circuit(min(i,len(self.doc.gates)-1) if self.doc.gates else None)
        except ValueError as exc:self.fail(exc)
    def select_gate(self,_=None):
        try:g=self.doc.gates[self.selected()]
        except (ValueError,IndexError):return
        for key,value in [('kind',g.kind),('angle',g.angle),('duration',g.duration)]:self.editor_vars[key].set(str(value))
        for key,q in zip(('q1','q2'),g.targets):self.editor_vars[key].set(str(q))
    def submit(self,kind,fn):
        if self.future:return False
        self.future=(self.epoch,kind,self.executor.submit(fn));return True
    def initialize(self):
        self.pending_init=False;doc=copy.deepcopy(self.doc);backend=self.vars['backend'].get()
        def work():
            s=Session(doc,backend);return s,s.snapshot()
        self.submit('init',work)
    def step(self):
        try:self.sync()
        except (ValueError,TypeError) as exc:self.fail(exc);return
        self.running=False
        if self.future:
            if self.future[1]=='init':self.pending_step=True
            return
        if self.session is None:self.pending_step=True;self.pending_init=True;return
        if self.session.index>=len(self.doc.gates):self.status.set('Circuit complete. Reset to replay.');return
        session=self.session;self.submit('step',session.step);self.status.set('Computing one gate… UI remains available.')
    def run(self):
        try:self.sync()
        except (ValueError,TypeError) as exc:self.fail(exc);return
        self.running=True;self.next_due=0
        if self.session is None:self.pending_init=True
        self.status.set('Running • Pause stops after the current gate.')
    def pause(self):self.running=False;self.status.set('Paused; any in-flight gate finishes before the pause boundary.')
    def compare(self):
        try:self.sync()
        except (ValueError,TypeError) as exc:self.fail(exc);return
        if self.future:self.status.set('Wait for the current gate, then Compare.');return
        self.running=False;d=copy.deepcopy(self.doc)
        self.submit('compare',lambda:compare(d));self.status.set('Comparing both backends from the same input…');self.tabs.select(self.pages['Comparison'])
    def poll(self):
        if self.closed:return
        if self.future and self.future[2].done():
            epoch,kind,future=self.future;self.future=None
            try:
                result=future.result()
                if epoch==self.epoch:
                    if kind=='init':self.session,self.snapshot=result;self.render()
                    elif kind=='step':self.snapshot=result;self.render();self.next_due=time.monotonic()+self.delay_ms/1000
                    elif kind=='compare':self.comparison=result;self.render_comparison()
            except Exception as exc:
                if epoch==self.epoch:self.pending_init=False;self.fail(exc)
        if not self.future:
            if getattr(self,'pending_init',False):self.initialize()
            elif getattr(self,'pending_step',False):self.pending_step=False;self.step()
            elif self.running and time.monotonic()>=getattr(self,'next_due',0):
                if self.session and self.session.index<len(self.doc.gates):session=self.session;self.submit('step',session.step)
                else:self.running=False;self.status.set('Circuit complete • Try Compare, another example, or edit the circuit.')
        self.root.after(25,self.poll)
    def render(self):
        s=self.snapshot;self.title.set(f"{self.doc.name}  ·  {s['backend']}")
        self.metrics.set(f"Gate {s['index']} / {len(self.doc.gates)}   •   Fidelity {s['fidelity']:.8f}   •   Leakage {s['leakage']:.2e}   •   {s['elapsed']*1000:.2f} ms   •   State {s['state_bytes']/1024:.1f} KiB")
        self.geometry.update_data(s,self.doc.qubits);self.layers_changed();self.readout.delete(*self.readout.get_children())
        rho=s['logical']
        for j,p in enumerate(rho.diagonal().real):
            z=rho[j,0];self.readout.insert('','end',values=(format(j,f'0{self.doc.qubits}b'),f'{p:.10f}',f'{abs(z):.8f}','—' if abs(z)<1e-12 else f'{np.angle(z):+.6f}'))
        self.render_sites()
        if s['index'] and str(s['index']-1) in self.circuit_tree.get_children():self.circuit_tree.selection_set(str(s['index']-1));self.circuit_tree.see(str(s['index']-1))
    def render_sites(self):
        self.site_table.delete(*self.site_table.get_children())
        if not self.snapshot:return
        a=self.geometry.anchor
        for q,rho in enumerate(self.snapshot['sites']):
            for j in range(18):
                z=rho[j,a];amp=self.snapshot['physical_amplitudes']
                self.site_table.insert('','end',values=(f'Q{q} / {j}',f'{rho[j,j].real:.9f}',f'{abs(z):.7f}','—' if abs(z)<1e-12 else f'{np.angle(z):+.6f}','—' if amp is None else f'{amp[j]:+.6f}'))
    def layers_changed(self,_=None):
        self.geometry.view=self.view_var.get();self.geometry.layers={k:v.get() for k,v in self.layer_vars.items()};self.geometry.draw()
    def inspect_site(self,q,i):
        if self.snapshot and self.snapshot['sites']:
            rho=self.snapshot['sites'][q];self.site_note.set(f'Q{q} / vertex {i} • probability {rho[i,i].real:.8f} • phase anchor now vertex {i} on each shell');self.render_sites()
    def render_comparison(self):
        c=self.comparison;self.compare_tree.delete(*self.compare_tree.get_children())
        for key in ('conventional','trioctagon'):
            s=c[key];self.compare_tree.insert('','end',values=(s['backend'],f"{s['elapsed']*1000:.3f}",f"{s['state_bytes']/1024:.2f}",f"{s['noise_bytes']/1024:.2f}",f"{s['fidelity']:.10f}",f"{s['leakage']:.3e}"))
        self.compare_note.set(f"Maximum logical density-entry difference: {c['max_entry_error']:.3e}. Unconditional agreement fidelity: {c['fidelity']:.10f}.\nConventional is the ideal reference. Times exclude rendering, setup and final snapshots; memory columns are retained arrays, not peak process memory. Noise: {self.doc.noise}, strength {self.doc.strength:g}.")
        self.status.set('Comparison complete. No hardware-efficiency claim.');self.tabs.select(self.pages['Comparison'])
    def save_to(self,path):self.sync().save(path);self.status.set('Circuit and settings saved: '+str(path))
    def load_from(self,path):self.apply_document(Document.load(path));self.status.set('Loaded: '+str(path))
    def save(self):
        p=filedialog.asksaveasfilename(parent=self.root,defaultextension='.json',filetypes=[('Quantum Lab circuit','*.json')])
        if p:
            try:self.save_to(p)
            except (ValueError,TypeError,OSError) as exc:self.fail(exc)
    def load(self):
        p=filedialog.askopenfilename(parent=self.root,filetypes=[('Quantum Lab circuit','*.json')])
        if p:
            try:self.load_from(p)
            except (ValueError,TypeError,KeyError,OSError) as exc:self.fail(exc)
    def export_to(self,path):
        if self.snapshot is None:raise ValueError('Wait for initialization or run a circuit first.')
        data=dict(schema='trioctagon-lab-result-v1',document=asdict(self.doc),snapshot=self.snapshot,comparison=self.comparison,hypothetical_direct_controls=True)
        Path(path).write_text(json.dumps(jsonable(data),indent=2)+'\n',encoding='utf-8')
    def export(self):
        p=filedialog.asksaveasfilename(parent=self.root,defaultextension='.json',filetypes=[('Result JSON','*.json')])
        if p:
            try:self.export_to(p);self.status.set('Exported: '+p)
            except (ValueError,OSError) as exc:self.fail(exc)
    def legacy(self):
        flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
        subprocess.Popen([sys.executable,'-I','-B',str(ROOT/'legacy/quantum_lab.py')],cwd=ROOT/'legacy',creationflags=flags)
        self.status.set('Opened the preserved Qutrit Lab in a separate window.')
    def close(self):
        self.closed=True;self.running=False;self.epoch+=1;self.executor.shutdown(wait=False,cancel_futures=True);self.root.destroy()

def main():
    root=tk.Tk();LabApp(root);root.mainloop()
