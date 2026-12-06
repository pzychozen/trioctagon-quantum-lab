"""Small gate-catalogue extension to the established circuit editor."""
import json,tkinter as tk
from tkinter import ttk,filedialog
from pathlib import Path
from .gate_catalog import CATEGORIES,arity,describe
from .network import NetworkGate
from .circuit_library import NAMES,insert,example,duplicate_or_reverse
from .view import BG,TEXT,MUTED,TEAL

class GateTools:
    def build_circuit(self):
        super().build_circuit()
        p=self.pages['Circuit'];before=self.circuit_tree.master
        self.circuit_tree.configure(selectmode='extended',height=7)
        for column,width in zip(self.circuit_tree['columns'],(40,120,130,90,80,90,125,160)):
            self.circuit_tree.heading(column,text=column);self.circuit_tree.column(column,width=width,minwidth=35)
        self.gate_category=tk.StringVar(value='Single qubit')
        row=ttk.Frame(p);row.pack(fill='x',before=p.winfo_children()[0],pady=4)
        ttk.Label(row,text='Gate category').pack(side='left')
        box=ttk.Combobox(row,textvariable=self.gate_category,values=tuple(CATEGORIES),state='readonly',width=19);box.pack(side='left',padx=8);box.bind('<<ComboboxSelected>>',self.gate_category_changed)
        def find(widget):
            for w in widget.winfo_children():
                if isinstance(w,ttk.Combobox) and str(w.cget('textvariable'))==str(self.gate_vars['kind']):self.kind_box=w
                find(w)
        find(p);self.kind_box.bind('<<ComboboxSelected>>',self.gate_help)
        self.gate_detail=tk.StringVar();ttk.Label(row,textvariable=self.gate_detail,foreground=TEAL,wraplength=700).pack(side='left')
        self.third=tk.StringVar(value='2');self.u_phi=tk.StringVar(value='0');self.u_lam=tk.StringVar(value='0');self.inverse=tk.BooleanVar();self.route_map=tk.StringVar(value='{}');self.custom_targets=tk.StringVar(value='0');self.custom_value=[]
        row=ttk.Frame(p);row.pack(fill='x',before=before,pady=4)
        for title,var,width in [('Q₃',self.third,3),('U φ/π',self.u_phi,6),('U λ/π',self.u_lam,6),('Pair routes JSON',self.route_map,24)]:
            ttk.Label(row,text=title).pack(side='left',padx=(0,4));ttk.Entry(row,textvariable=var,width=width).pack(side='left',padx=(0,8))
        ttk.Checkbutton(row,text='Adjoint †',variable=self.inverse).pack(side='left')
        ttk.Button(row,text='Custom matrix…',command=self.custom_dialog).pack(side='left',padx=6)
        row=ttk.Frame(p);row.pack(fill='x',before=before,pady=4)
        self.library_choice=tk.StringVar(value='QFT');self.library_targets=tk.StringVar(value='0,1,2');self.library_parameter=tk.StringVar(value='.25')
        ttk.Combobox(row,textvariable=self.library_choice,values=NAMES,state='readonly',width=25).pack(side='left')
        for title,var,width in [('Targets',self.library_targets,11),('QPE phase turns',self.library_parameter,6)]:
            ttk.Label(row,text=title).pack(side='left',padx=5);ttk.Entry(row,textvariable=var,width=width).pack(side='left')
        ttk.Button(row,text='Insert component',command=self.insert_library).pack(side='left',padx=5)
        ttk.Button(row,text='Load example',command=self.load_library).pack(side='left')
        row=ttk.Frame(p);row.pack(fill='x',before=before,pady=4)
        for title,fn in [('Duplicate selected',lambda:self.sequence_tool(False)),('Inverse selected sequence',lambda:self.sequence_tool(True)),('Inspect primitives',self.inspect_primitives),('Gate guide',lambda:self.show_document('docs/QK32_GATE_GUIDE.md'))]:ttk.Button(row,text=title,command=fn).pack(side='left',padx=4)
        ttk.Label(p,text='Angles are π multiples; duration is per primitive. Pair routes use target slots, e.g. {"0-2":"c1"}. Auto requires a unique route for every primitive. Custom: ideal CPU only. Geometric controls remain hypothetical.',foreground=MUTED,wraplength=1000).pack(fill='x',before=before,pady=4)
        self.gate_category_changed()

    def gate_category_changed(self,event=None):
        names=CATEGORIES[self.gate_category.get()];self.kind_box.configure(values=names)
        if self.gate_vars['kind'].get() not in names:self.gate_vars['kind'].set(names[0])
        self.gate_help()
    def gate_help(self,event=None):
        k=self.gate_vars['kind'].get();count=arity(k)
        extra={'H':'Hadamard creates/evolves interference.','X':'Bit flip.','Y':'Pauli Y rotation.','Z':'Sign flip of |1>.','S':'P(π/2): quarter-turn phase of |1>.','Sdg':'S† = P(-π/2).','T':'P(π/4): eighth-turn phase of |1>.','Tdg':'T† = P(-π/4).','P':'diag(1, exp(iθ)), up to a whole-state phase.','SWAP':'Exchange both qubit states; three routed CX operations.','CH':'Controlled H; control first.','CRx':'Controlled Rx(θ); control first.','CRy':'Controlled Ry(θ); control first.','CRz':'Controlled Rz(θ); control first.','CP':'controlled diag(1, exp(iθ)); distinct from CRz','Phase':'Native diag(1, exp(-iθ), exp(-iθ), 1).','CCZ':'Minus sign only on |111>.','U':'Rz(φ) Ry(θ) Rz(λ), up to one global phase','Reset':'Born measurement, then X for outcome 1; requires key','Custom':'1–2 targets; numerical unitary; CPU only','CCX':'two controls, then target','CSWAP':'control, then two exchange targets'}.get(k,'Angles in π units; ordered targets; controlled gates list control first.')
        self.gate_detail.set(f'{k}: {count} target(s). {extra}')
    def edit_gate(self):
        v={k:x.get().strip() for k,x in self.gate_vars.items()};kind=v['kind'];count=arity(kind)
        targets=tuple(int(x.strip()) for x in self.custom_targets.get().split(',')) if kind=='Custom' else tuple(map(int,(v['q'],v['r'],self.third.get())[:count]))
        return NetworkGate(kind,targets,float(v['angle']),float(v['duration']),v['key'],v['condition'],int(v['bit']),phi=float(self.u_phi.get()) if kind=='U' else 0.,lam=float(self.u_lam.get()) if kind=='U' else 0.,adjoint=self.inverse.get(),matrix=self.custom_value if kind=='Custom' else [],routes=json.loads(self.route_map.get()),route='' if self.gate_route.get()=='Auto' else self.gate_route.get())
    def select_gate(self,event=None):
        super().select_gate(event)
        if not hasattr(self,'third'):return
        try:g=self.doc.gates[self.gate_index()]
        except (ValueError,IndexError):return
        self.third.set(str(g.targets[2] if len(g.targets)>2 else 2));self.u_phi.set(str(g.phi));self.u_lam.set(str(g.lam));self.inverse.set(g.adjoint);self.route_map.set(json.dumps(g.routes));self.custom_value=g.matrix;self.custom_targets.set(','.join(map(str,g.targets)))
        for cat,names in CATEGORIES.items():
            if g.kind in names:self.gate_category.set(cat);break
        self.gate_category_changed()
    def update_editor(self):
        super().update_editor()
        for i,g in enumerate(self.doc.gates):
            values=list(self.circuit_tree.item(str(i),'values'));values[1]=g.kind+('†' if g.adjoint else '');values[3]=g.angle;values[5]=g.key if g.kind in ('Reset','Measure','Send','Await') else '';values[-1]=json.dumps(g.routes) if g.routes else g.route or 'Auto';self.circuit_tree.item(str(i),values=values)
    def sequence_tool(self,reverse):
        try:self.remember();self.apply_document(duplicate_or_reverse(self.doc,[int(i) for i in self.circuit_tree.selection()],reverse))
        except (ValueError,TypeError) as e:self.status.set(str(e))
    def insert_library(self):
        try:
            selected=self.circuit_tree.selection();at=max(map(int,selected))+1 if selected else len(self.doc.gates)
            d=insert(self.doc,self.library_choice.get(),[int(x) for x in self.library_targets.get().split(',')],at,float(self.library_parameter.get()));self.remember();self.apply_document(d);self.status.set('Editable component inserted. Existing links and initial states retained; execution checks all routes.')
        except (ValueError,TypeError) as e:self.status.set(str(e))
    def load_library(self):
        try:
            name=self.library_choice.get();n=len(self.library_targets.get().split(','));d=example(name,n,float(self.library_parameter.get()));self.remember();self.apply_document(d);self.status.set('Loaded complete example with declared connections. Initial state was reset.')
        except (ValueError,TypeError) as e:self.status.set(str(e))
    def inspect_primitives(self):
        try:
            g=self.doc.gates[self.gate_index()];details=describe(g,self.doc.qubits)
            self.text_window('Executed primitive decomposition',json.dumps(details,indent=2))
        except (ValueError,TypeError) as e:self.status.set(str(e))
    def text_window(self,title,content):
        win=tk.Toplevel(self.root);win.title(title);win.geometry('800x650');text=tk.Text(win,bg=BG,fg=TEXT,wrap='word');scroll=ttk.Scrollbar(win,command=text.yview);scroll.pack(side='right',fill='y');text.configure(yscrollcommand=scroll.set);text.pack(fill='both',expand=True);text.insert('1.0',content);text.configure(state='disabled');return win
    def custom_dialog(self):
        win=tk.Toplevel(self.root);win.title('Experimental numerical unitary · ideal CPU only');win.geometry('800x600')
        ttk.Label(win,text='Ordered targets (first is most significant matrix bit)').pack();ttk.Entry(win,textvariable=self.custom_targets).pack()
        ttk.Label(win,text='JSON matrix: each entry [real, imaginary]. One or two targets. No expressions. Fixed unitarity tolerance 1e-10.').pack(pady=8)
        text=tk.Text(win,bg=BG,fg=TEXT,insertbackground=TEXT);text.pack(fill='both',expand=True);text.insert('1.0',json.dumps(self.custom_value or [[[1,0],[0,0]],[[0,0],[1,0]]],indent=2));note=tk.StringVar();ttk.Label(win,textvariable=note).pack()
        def load():
            path=filedialog.askopenfilename(filetypes=[('Numerical JSON','*.json')])
            if path:
                if Path(path).stat().st_size>32768:note.set('Matrix JSON exceeds 32 KiB.');return
                text.delete('1.0','end');text.insert('1.0',Path(path).read_text(encoding='utf-8'))
        def apply():
            try:
                raw=text.get('1.0','end')
                if len(raw)>32768:raise ValueError('Matrix JSON exceeds 32 KiB.')
                value=json.loads(raw);g=NetworkGate('Custom',tuple(int(x) for x in self.custom_targets.get().split(',')),matrix=value);g.compile(self.doc.qubits);self.custom_value=value;self.gate_vars['kind'].set('Custom');self.gate_category.set('Experimental matrix');self.gate_category_changed();win.destroy()
            except (ValueError,TypeError) as e:note.set(str(e))
        ttk.Button(win,text='Import JSON',command=load).pack(side='left');ttk.Button(win,text='Validate and use',command=apply).pack(side='right')
