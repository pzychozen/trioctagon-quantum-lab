"""QK25 workspace: declarative programs over the accepted connection editor."""
import copy,json,time,tkinter as tk
from pathlib import Path
from tkinter import ttk,filedialog,simpledialog,messagebox
from .ui_connections import ConnectionLab
from .network import PURE,LOGICAL,DEMO_NAMES
from .program import ProgramDocument
from .program_examples import EXAMPLES,example,spec
from .components import capture,save_component,load_component,instantiate
from .view import BG,TEXT,MUTED,TEAL
from quantum_network import PersistentSession
from .ui_gates import GateTools

class ProgramLab(GateTools,ConnectionLab):
    def __init__(self,root):
        self.init_repeat=1;self.init_running=False;self.live_outputs={}
        super().__init__(root)
        root.title('TriOctagon Quantum Lab — v0.2-beta.2 review candidate')
        self.build_program();self.apply_document(example('Circular memory'))
        self.tabs.select(self.pages['Program'])
        self.status.set('First experiment: click Run. Then Continue with another signal, or Fresh to start again. Network and Connections let you build your own.')
    def build_program(self):
        outer=ttk.Frame(self.tabs);self.pages['Program']=outer;self.tabs.add(outer,text='Program')
        canvas=tk.Canvas(outer,bg=BG,highlightthickness=0);scroll=ttk.Scrollbar(outer,orient='vertical',command=canvas.yview);scroll.pack(side='right',fill='y');canvas.pack(fill='both',expand=True);canvas.configure(yscrollcommand=scroll.set)
        p=ttk.Frame(canvas,padding=12);slot=canvas.create_window(0,0,window=p,anchor='nw');p.bind('<Configure>',lambda e:canvas.configure(scrollregion=canvas.bbox('all')));canvas.bind('<Configure>',lambda e:canvas.itemconfigure(slot,width=e.width))
        self.program_scroll=canvas
        ttk.Label(p,text='A live architecture, one joint state',font=('Segoe UI',16,'bold')).pack(anchor='w')
        ttk.Label(p,text='Run/Step executes the queued sequence. Continue appends calls without resetting. Fresh explicitly initializes again. Editing architecture resets execution; moving modules only changes layout.',foreground=MUTED,wraplength=1020).pack(anchor='w',pady=6)
        row=ttk.Frame(p);row.pack(fill='x',pady=5)
        self.program_example=tk.StringVar(value=EXAMPLES[0]);ttk.Combobox(row,textvariable=self.program_example,values=EXAMPLES,state='readonly',width=31).pack(side='left')
        ttk.Button(row,text='Load program',command=self.load_program_example).pack(side='left',padx=5)
        self.mode=tk.StringVar(value='Persistent');ttk.Combobox(row,textvariable=self.mode,values=('Persistent','Fresh'),state='readonly',width=12).pack(side='left',padx=8)
        self.repeat=tk.StringVar(value='1');ttk.Label(row,text='Calls').pack(side='left');ttk.Entry(row,textvariable=self.repeat,width=4).pack(side='left',padx=5)
        ttk.Button(row,text='Repeat / Continue',command=self.continue_program,style='Go.TButton').pack(side='left',padx=4)
        ttk.Button(row,text='Stop',command=self.stop_program).pack(side='left')
        self.program_status=tk.StringVar();ttk.Label(p,textvariable=self.program_status,foreground=TEAL,wraplength=1040).pack(anchor='w',pady=5)
        self.bindings_frame=ttk.Frame(p);self.bindings_frame.pack(fill='x',pady=4)
        row=ttk.Frame(p);row.pack(fill='x',pady=4)
        self.binding_name=tk.StringVar(value='signal');self.binding_type=tk.StringVar(value='Input')
        ttk.Entry(row,textvariable=self.binding_name,width=17).pack(side='left');ttk.Combobox(row,textvariable=self.binding_type,values=('Input','Parameter'),state='readonly',width=10).pack(side='left',padx=5)
        ttk.Button(row,text='Bind selected Circuit angle',command=self.bind_selected_angle).pack(side='left',padx=5)
        ttk.Button(row,text='Configure bindings / outputs…',command=self.edit_bindings).pack(side='left',padx=5)
        ttk.Label(p,text='Values apply to Continue or Reset; Run executes already queued values. Units: multiples of π. Outputs are non-invasive; scheduled Measure changes the state. Preparation changes require initialization.',foreground=MUTED,wraplength=1040).pack(anchor='w',pady=4)
        self.outputs_text=tk.StringVar();ttk.Label(p,text='Named outputs · live endpoint · rounded display; exports retain full precision',foreground=TEAL).pack(anchor='w',pady=4)
        self.output_table=self.table(p,('Output','Value','Meaning'),3)
        row=ttk.Frame(p);row.pack(fill='x',pady=7)
        self.profile=tk.StringVar(value='Full');self.module_selection=tk.StringVar(value='0');self.pair_selection=tk.StringVar(value='');self.op_budget=tk.StringVar(value='160')
        for label,var,width in [('Record',self.profile,10),('Modules: 0,1',self.module_selection,12),('Pairs: 0-1,1-2',self.pair_selection,15),('Operation cap',self.op_budget,5)]:
            ttk.Label(row,text=label).pack(side='left',padx=(0,5))
            w=ttk.Combobox(row,textvariable=var,values=('Full','Selected'),state='readonly',width=width) if var is self.profile else ttk.Entry(row,textvariable=var,width=width)
            w.pack(side='left',padx=(0,9))
        ttk.Button(row,text='Apply / reset',command=self.apply_profile).pack(side='left')
        ttk.Label(p,text='Full: up to 6 logical modules. Selected: pure-state only, up to 20; at most 8 locals + 8 pairs. Histories are bounded (160 Full / 512 Selected operations). Layouts may be larger; no partial simulation.',foreground=MUTED,wraplength=1000).pack(anchor='w')
        row=ttk.Frame(p);row.pack(fill='x',pady=(14,5));self.component_name=tk.StringVar(value='unit');self.component_choice=tk.StringVar(value='Whole program')
        ttk.Label(row,text='Components').pack(side='left',padx=(0,8));ttk.Entry(row,textvariable=self.component_name,width=14).pack(side='left')
        ttk.Button(row,text='Save selection…',command=self.save_selection_component).pack(side='left',padx=5)
        ttk.Button(row,text='Import / duplicate…',command=self.import_component).pack(side='left',padx=5)
        self.instance_box=ttk.Combobox(row,textvariable=self.component_choice,values=('Whole program',),state='readonly',width=20);self.instance_box.pack(side='left',padx=5)
        ttk.Label(p,text='Ctrl-select modules in Network, then save a component. Import it again with a new instance name to duplicate its architecture. Choose an instance to invoke repeatedly on its existing modules. No live-state cloning.',foreground=MUTED,wraplength=1040).pack(anchor='w')
        ttk.Label(p,text='Save Network exports the version-4/5 architecture for the headless Python API. Export Full Experiment preserves the expanded calls, inputs, routing, measurements, RNG and recording scope.',foreground=MUTED,wraplength=1040).pack(anchor='w',pady=10)
        help_row=ttk.Frame(p);help_row.pack(fill='x')
        for title,name in [('Quick start / manual','USER_MANUAL.md'),('Python tutorial','PYTHON_TUTORIAL.md'),('Installation','INSTALL.md')]:ttk.Button(help_row,text=title,command=lambda n=name:self.show_document(n)).pack(side='left',padx=5)
    def apply_document(self,doc):
        d=ProgramDocument.from_network(doc)
        self.input_vars={k:tk.StringVar(value=str(v['default'])) for k,v in d.inputs.items()}
        self.parameter_vars={k:tk.StringVar(value=str(v['default'])) for k,v in d.parameters_bindings.items()}
        super().apply_document(d)
        self.demo.set('Choose an example…');self.control_box.configure(state='disabled')
        if hasattr(self,'profile'):
            self.profile.set(d.recording_profile);self.module_selection.set(','.join(map(str,d.selected_modules)));self.pair_selection.set(','.join(f'{a}-{b}' for a,b in d.selected_pairs));self.op_budget.set(str(d.max_operations))
            self.instance_box.configure(values=('Whole program',*d.instances));self.component_choice.set('Whole program');self.program_example.set(d.name if d.name in EXAMPLES else 'Choose a program…');self.refresh_bindings()
    def demo_selected(self,event=None):
        self.control_box.configure(state='readonly');super().demo_selected(event)
    def load_demo(self):
        if self.demo.get() not in DEMO_NAMES:self.status.set('Choose an example to load. The current experiment is named above the workspace.');return
        super().load_demo()
    def show_document(self,name):
        path=Path(__file__).resolve().parents[1]/name
        if not path.is_file():self.status.set('Documentation file missing: '+name);return
        win=tk.Toplevel(self.root);win.title(name);win.geometry('900x680')
        text=tk.Text(win,bg=BG,fg=TEXT,wrap='word',font=('Segoe UI',11),padx=16,pady=16);scroll=ttk.Scrollbar(win,command=text.yview);scroll.pack(side='right',fill='y');text.configure(yscrollcommand=scroll.set);text.pack(fill='both',expand=True);text.insert('1.0',path.read_text(encoding='utf-8'));text.configure(state='disabled')
    def refresh_bindings(self):
        for w in self.bindings_frame.winfo_children():w.destroy()
        # Compact grids with a bounded editor; the JSON editor covers larger definitions.
        for i,(kind,table) in enumerate((('Inputs',self.input_vars),('Parameters',self.parameter_vars))):
            row=ttk.Frame(self.bindings_frame);row.pack(fill='x');ttk.Label(row,text=kind,width=11).pack(side='left')
            for j,(name,var) in enumerate(table.items()):
                if j and j%6==0:row=ttk.Frame(self.bindings_frame);row.pack(fill='x');ttk.Label(row,text='',width=11).pack(side='left')
                ttk.Label(row,text=name).pack(side='left',padx=3);ttk.Entry(row,textvariable=var,width=8).pack(side='left',padx=(0,7))
    def current_values(self):return ({k:float(v.get()) for k,v in self.input_vars.items()},{k:float(v.get()) for k,v in self.parameter_vars.items()})
    def load_from(self,path):self.apply_document(ProgramDocument.load(path))
    def load_program_example(self):
        if self.program_example.get() not in EXAMPLES:self.status.set('Choose a program example to load.');return
        self.remember();self.apply_document(example(self.program_example.get()));self.frame_camera()
    def reset(self):
        self.init_repeat=1;self.init_running=False;self.live_outputs={};super().reset()
        if self.backend.get()==PURE:self.scope.set('Exact pure conditional state · up to 20\nFull ≤6; Selected for larger networks.\nLogical only; no erasure/noisy mixture model.')
    def initialize(self,d,backend,inputs,params,count,component):
        session=PersistentSession(d,inputs,params,backend)
        if d.gates:
            for _ in range(count):session.queue(inputs,params,component)
        return session
    def poll(self):
        if self.closed:return
        if self.future and self.future[2].done():
            epoch,kind,future=self.future;self.future=None
            try:
                result=future.result()
                if epoch==self.epoch:
                    if kind=='export':
                        self.status.set('Saved experiment JSON and CSV: '+str(result[0]));self.root.after(20,self.poll);return
                    if kind=='init':self.session=result;self.running=self.running or self.init_running
                    self.records=list(self.session.history)
                    if not self.reviewing:self.cursor=len(self.records)-1
                    self.snapshot=self.records[min(self.cursor,len(self.records)-1)]
                    self.live_outputs=result if kind=='read' else self.live_outputs
                    # Small named readouts also run on the worker, never in drawing callbacks.
                    if kind!='read':self.submit('read',self.session.read)
                    if self.session.stopped or self.session.index==len(self.session.doc.gates):
                        self.running=False;self.status.set('Stopped; Reset to resume.' if self.session.stopped else 'Sequence complete. Continue retains the live state; Fresh initializes again.')
                    self.render()
            except Exception as exc:
                if epoch==self.epoch:self.pending_init=False;self.pending_step=False;self.fail(exc)
        if not self.future:
            if self.pending_init:
                self.pending_init=False
                try:
                    d=copy.deepcopy(self.doc);inputs,params=self.current_values();backend=self.backend.get();count=self.init_repeat;component=getattr(self,'init_component',None);self.init_component=None
                    self.submit('init',lambda:self.initialize(d,backend,inputs,params,count,component))
                except Exception as exc:self.fail(exc)
            elif self.session and self.session._stop.is_set() and not self.session.stopped:self.submit('stop',self.session.apply_stop)
            elif self.pending_step or self.running:
                if self.session and not self.session.stopped and self.session.index<len(self.session.doc.gates) and time.monotonic()>=getattr(self,'next_step',0):
                    self.pending_step=False;self.submit('step',self.session.step);self.next_step=time.monotonic()+self.delay_ms/1000
            if self.run_export_path and self.error:self.run_export_path=None
            if self.run_export_path and not self.future and self.session and not self.pending_init and not self.running and self.session.index==len(self.session.doc.gates):
                path=self.run_export_path;self.run_export_path=None
                try:self.begin_export(path)
                except Exception as exc:self.fail(exc)
        self.root.after(20,self.poll)
    def continue_program(self):
        try:
            if self.future or self.pending_init or self.running:raise ValueError('Pause and wait for the current operation before appending calls.')
            count=int(self.repeat.get());inputs,params=self.current_values();component=self.component_choice.get();component=None if component=='Whole program' else component
            if not 1<=count<=self.doc.max_invocations:raise ValueError('Calls must remain within the invocation budget.')
            size=len(self.doc.instances[component]['operations']) if component else len(self.doc.gates)
            if count*size>self.doc.max_operations:raise ValueError('Repeated calls exceed the operation budget.')
            if self.mode.get()=='Fresh':
                self.reset();self.init_repeat=count;self.init_running=True;self.init_component=component
            else:
                if not self.session or self.error:raise ValueError('Reset a valid program before continuing.')
                if self.session.index!=len(self.session.doc.gates):raise ValueError('Run the queued sequence before appending new calls.')
                if len(self.session.invocations)+count>self.doc.max_invocations or len(self.session.doc.gates)+count*size>self.doc.max_operations:raise ValueError('Persistent history budget exceeded. Export and reset explicitly.')
                session=self.session
                def append():
                    for _ in range(count):session.queue(inputs,params,component)
                self.submit('append',append);self.running=True;self.reviewing=False
        except (ValueError,TypeError,KeyError) as exc:self.status.set(str(exc))
    def stop_program(self):
        self.pause()
        if self.session:self.session.stop();self.status.set('Stopping at the operation boundary; completed history and pending plan are retained.')
    def run(self):
        if self.future and self.future[1]=='export':self.status.set('Export is in progress; wait before running.');return
        if self.session and self.session.stopped:self.status.set('Session stopped. Reset state & history to start again.');return
        if self.session and not self.pending_init and self.session.index==len(self.session.doc.gates):
            self.running=False;self.status.set('Queue complete. Use Continue for another call, or Fresh to initialize again.');return
        super().run()
    def step(self):
        if self.session and (self.session.stopped or self.session.index==len(self.session.doc.gates)):
            self.pending_step=False;self.status.set('No runnable queued operation. Continue, or Reset if stopped.');return
        super().step()
    def export_to(self,path):
        if self.future or self.pending_init or self.running or self.session is None:raise ValueError('Pause and wait before export.')
        return self.session.export(path,self.doc)
    def begin_export(self,path):
        if self.future or self.pending_init or self.running or self.session is None:raise ValueError('Pause and wait before export.')
        session=self.session;workspace=copy.deepcopy(self.doc);self.submit('export',lambda:session.export(path,workspace));self.status.set('Exporting JSON/CSV on the worker. The window remains available; wait before starting more computation.')
    def export_dialog(self):
        self.pause()
        if self.future or self.pending_init:self.status.set('Wait for the current operation, then export.');return
        path=filedialog.asksaveasfilename(parent=self.root,defaultextension='.json',filetypes=[('Complete experiment + CSV','*.json')])
        if not path:return
        csv=Path(path).with_suffix('.csv')
        if csv.exists() and not messagebox.askyesno('Replace companion CSV?',f'Replace {csv.name}?',parent=self.root):return
        try:self.begin_export(path)
        except Exception as exc:self.fail(exc)
    def render(self):
        super().render()
        if self.snapshot and self.session:
            self.metrics.set(self.metrics.get().replace(f"/{len(self.doc.gates)} ·",f"/{len(self.session.doc.gates)} ·"))
        if hasattr(self,'program_status'):
            calls=len(self.session.invocations) if self.session else 0;reserved=len(self.session.doc.gates) if self.session else 0
            self.program_status.set(f'Live state retained · {calls}/{self.doc.max_invocations} calls · {self.session.index if self.session else 0} completed operations · remaining: {self.doc.max_invocations-calls} calls / {self.doc.max_operations-reserved} unqueued operations · {self.doc.recording_profile} recording')
            self.outputs_text.set('Named outputs (live endpoint): '+json.dumps(self.live_outputs.get('outputs',{}),ensure_ascii=False))
            self.output_table.delete(*self.output_table.get_children())
            for name,value in self.live_outputs.get('outputs',{}).items():
                shown='not available' if value is None else '≈0' if isinstance(value,(int,float)) and value!=0 and abs(value)<1e-12 else f'{value:.7g}' if isinstance(value,(int,float)) else str(value)
                kind=self.doc.outputs.get(name,{}).get('kind','');self.output_table.insert('','end',values=(name,shown,'Recorded measurement' if kind=='measurement' else 'Non-invasive simulator observation'))
    def apply_profile(self):
        try:
            d=copy.deepcopy(self.doc);d.recording_profile=self.profile.get();d.selected_modules=[int(x) for x in self.module_selection.get().split(',') if x.strip()];d.selected_pairs=[[int(x) for x in pair.split('-')] for pair in self.pair_selection.get().split(',') if pair.strip()];d.max_operations=int(self.op_budget.get());d.execution_backend=self.backend.get();self.apply_document(d)
        except (ValueError,TypeError) as exc:self.fail(exc)
    def bind_selected_angle(self):
        try:
            d=copy.deepcopy(self.doc);g=d.gates[self.gate_index()];name=self.binding_name.get();table=d.inputs if self.binding_type.get()=='Input' else d.parameters_bindings
            table[name]=spec(g.angle,-1,1,[dict(kind='angle',operation=g.operation_id)]);d.validate();self.remember();self.apply_document(d)
        except (ValueError,IndexError) as exc:self.status.set(str(exc))
    def replace_gate(self):
        try:
            d=copy.deepcopy(self.doc);i=self.gate_index();g=self.edit_gate();g.operation_id=d.gates[i].operation_id;d.gates[i]=g;d.validate();self.remember();self.apply_document(d)
        except (ValueError,TypeError) as exc:self.status.set(str(exc))
    def prune_deleted_operations(self,d):
        ids={g.operation_id for g in d.gates}
        for table in (d.inputs,d.parameters_bindings):
            for name in list(table):
                if any(t.get('operation') and t['operation'] not in ids for t in table[name]['targets']):del table[name]
        d.instances={k:v for k,v in d.instances.items() if set(v['operations'])<=ids}
        keys={g.key for g in d.gates if g.kind in ('Measure','Reset')};d.forced_outcomes={k:v for k,v in d.forced_outcomes.items() if k in keys}
        d.outputs={k:v for k,v in d.outputs.items() if v['kind']!='measurement' or v['key'] in keys}
    def remove_gate(self):
        try:
            d=copy.deepcopy(self.doc);del d.gates[self.gate_index()];self.prune_deleted_operations(d);d.validate();self.remember();self.apply_document(d);self.status.set('Operation removed with its bindings / instance reference. Undo restores the architecture.')
        except (ValueError,TypeError) as exc:self.status.set(str(exc))
    def clear_gates(self):
        d=copy.deepcopy(self.doc);d.gates=[];self.prune_deleted_operations(d);self.remember();self.apply_document(d)
    def edit_bindings(self):
        dialog=tk.Toplevel(self.root);dialog.title('Validated numerical bindings and named outputs');dialog.geometry('920x650')
        ttk.Label(dialog,text='Declarative JSON only. See PYTHON_TUTORIAL.md for preparation, angle and output schemas. Applying resets execution.').pack(padx=12,pady=8)
        text=tk.Text(dialog,bg=BG,fg=TEXT,insertbackground=TEXT,font=('Consolas',11));text.pack(fill='both',expand=True,padx=12)
        text.insert('1.0',json.dumps({k:getattr(self.doc,k) for k in ('inputs','parameters_bindings','outputs')},indent=2))
        error=tk.StringVar();ttk.Label(dialog,textvariable=error,wraplength=850).pack()
        def apply():
            try:
                data=json.loads(text.get('1.0','end'));d=copy.deepcopy(self.doc)
                if set(data)!={'inputs','parameters_bindings','outputs'}:raise ValueError('Expected inputs, parameters_bindings and outputs only.')
                for k,v in data.items():setattr(d,k,v)
                d.validate();self.remember();self.apply_document(d);dialog.destroy()
            except (ValueError,TypeError,KeyError) as exc:error.set(str(exc))
        ttk.Button(dialog,text='Validate and apply / reset',command=apply).pack(pady=9)
    def save_selection_component(self):
        try:
            data=capture(self.doc,self.component_name.get(),[self.doc.node_ids[q] for q in self.selection]);path=filedialog.asksaveasfilename(parent=self.root,defaultextension='.json',initialfile=self.component_name.get()+'.component.json')
            if path:save_component(path,data);self.status.set('Component architecture saved; live state was not copied.')
        except (ValueError,OSError,KeyError) as exc:self.status.set(str(exc))
    def import_component(self):
        path=filedialog.askopenfilename(parent=self.root,filetypes=[('Component JSON','*.json')])
        if not path:return
        try:
            name=simpledialog.askstring('Component instance','Unique instance name (identifier):',initialvalue=self.component_name.get(),parent=self.root)
            if name:d=instantiate(self.doc,load_component(path),name);self.remember();self.apply_document(d);self.frame_camera()
        except (ValueError,OSError,KeyError,TypeError) as exc:self.status.set(str(exc))

def main():
    import argparse
    parser=argparse.ArgumentParser(description='QK25 offline programmable workspace');parser.add_argument('--network',type=Path);args=parser.parse_args()
    root=tk.Tk();app=ProgramLab(root)
    if args.network:
        try:app.load_from(args.network)
        except (ValueError,KeyError,TypeError,OSError) as exc:app.fail(exc)
    root.mainloop()
