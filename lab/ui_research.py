"""Optional Research workspace over the existing Program/Timeline tools."""
import copy,json,queue,threading,time,tkinter as tk
from pathlib import Path
from tkinter import ttk,filedialog
from .ui_program import ProgramLab
from .view import BG,TEXT,MUTED,TEAL
from .research_examples import NAMES,TASKS,architecture,task_data
from .research_sequences import import_csv,run_sequences,export_result
from .research_learning import train_readout,save_readout,load_readout,evaluate_readout
from .research_comparison import candidate_grid,compare_architectures
from .research_branch import make_branch
from .research_trace import read_trace
from .replay import record_session,verify_record

class ResearchLab(ProgramLab):
    def __init__(self,root):
        self.research_future=None;self.trace_future=None;self.cancel_research=threading.Event();self.progress_queue=queue.Queue(maxsize=8);self.research_result=None;self.readout=None;self.trace_path=None;self.trace_count=0;self.plot_points=[];self.plot_key=''
        super().__init__(root);root.title('TriOctagon Quantum Lab — Experimental Research Lab')
        self.build_research();self.load_task();root.after(100,self.poll_research)
    def build_research(self):
        page=ttk.Frame(self.tabs);self.pages['Research']=page;self.tabs.add(page,text='Research')
        inner=ttk.Notebook(page);inner.pack(fill='both',expand=True);self.research_tabs=inner
        setup=ttk.Frame(inner,padding=12);result=ttk.Frame(inner,padding=12);branch=ttk.Frame(inner,padding=12)
        inner.add(setup,text='Run & train');inner.add(result,text='Results & live trace');inner.add(branch,text='Compare & branch')
        ttk.Label(setup,text='An optional laboratory for sequential experiments',font=('Segoe UI',15,'bold')).pack(anchor='w')
        ttk.Label(setup,text='Uses a frozen copy of the active Program architecture. Preparation and independent sequence boundaries reset explicitly; persistent inputs retain the joint state. Training adjusts an external ridge readout only.',wraplength=1010,foreground=MUTED).pack(anchor='w',pady=5)
        row=ttk.Frame(setup);row.pack(fill='x',pady=5);self.research_example=tk.StringVar(value=NAMES[0])
        ttk.Combobox(row,textvariable=self.research_example,values=NAMES,state='readonly',width=28).pack(side='left');ttk.Button(row,text='Load architecture into Program',command=self.load_research_architecture).pack(side='left',padx=5)
        ttk.Button(row,text='Research manual',command=lambda:self.show_document('RESEARCH_MANUAL.md')).pack(side='left',padx=5)
        row=ttk.Frame(setup);row.pack(fill='x',pady=5);self.task=tk.StringVar(value=TASKS[0])
        ttk.Combobox(row,textvariable=self.task,values=TASKS,state='readonly',width=21).pack(side='left');ttk.Button(row,text='Load example data',command=self.load_task).pack(side='left',padx=5)
        ttk.Button(row,text='Import training CSV…',command=lambda:self.import_data(False)).pack(side='left',padx=5);ttk.Button(row,text='Import held-out CSV…',command=lambda:self.import_data(True)).pack(side='left',padx=5)
        self.data_status=tk.StringVar();ttk.Label(setup,textvariable=self.data_status,foreground=TEAL,wraplength=1000).pack(anchor='w',pady=4)
        ttk.Label(setup,text='CSV mapping (input name → column; targets are never supplied to the executor)').pack(anchor='w')
        self.csv_map=tk.Text(setup,height=3,bg=BG,fg=TEXT,insertbackground=TEXT);self.csv_map.pack(fill='x');self.csv_map.insert('1.0',json.dumps(dict(input_columns={'signal':'signal'},target_columns={'target':'target'},sequence_column='sequence',score_column='score')))
        ttk.Label(setup,text='Execution settings · optional grids by inputs / parameters / angles / outputs / durations / delays / speeds').pack(anchor='w',pady=(8,2))
        self.research_config=tk.Text(setup,height=6,bg=BG,fg=TEXT,insertbackground=TEXT);self.research_config.pack(fill='x');self.research_config.insert('1.0',json.dumps(dict(mode='Persistent',repetitions=1,quantization={}),indent=2))
        row=ttk.Frame(setup);row.pack(fill='x',pady=8);self.ridge=tk.StringVar(value='.001')
        ttk.Label(row,text='Ridge λ').pack(side='left');ttk.Entry(row,textvariable=self.ridge,width=9).pack(side='left',padx=5)
        for text,command in [('Run sequence',self.run_sequence_ui),('Train + controls',self.train_ui),('Cancel',self.cancel_job),('Export result…',self.export_research_dialog)]:ttk.Button(row,text=text,command=command).pack(side='left',padx=4)
        row=ttk.Frame(setup);row.pack(fill='x',pady=4)
        for text,command in [('Save readout…',self.save_readout_dialog),('Load readout…',self.load_readout_dialog),('Evaluate loaded readout',self.evaluate_readout_ui)]:ttk.Button(row,text=text,command=command).pack(side='left',padx=5)
        ttk.Label(setup,text='Research cap: 6 logical modules / 2 geometric shells, 256 rows, 32 sequences, 4096 planned operations per collection. Original Program limits remain unchanged. No silent rollover. Classical and reset controls may outperform this readout.',foreground=MUTED,wraplength=1020).pack(anchor='w',pady=8)
        self.research_status=tk.StringVar(value='Ready. Load a research architecture or use the active Program.');ttk.Label(page,textvariable=self.research_status,foreground=TEAL,wraplength=1040).pack(side='bottom',fill='x',padx=12,pady=6)
        self.research_status.trace_add('write',lambda *_:self.status.set(self.research_status.get()))
        self.progress_bar=ttk.Progressbar(result,maximum=100);self.progress_bar.pack(fill='x')
        self.trace_label=tk.StringVar(value='Measured statistics and simulator observations');ttk.Label(result,textvariable=self.trace_label,foreground=TEAL).pack(anchor='w',pady=5)
        self.trace_canvas=tk.Canvas(result,height=150,bg=BG,highlightthickness=0);self.trace_canvas.pack(fill='x')
        self.result_table=self.table(result,('Kind / model','Training / requested','Held-out / observed','Detail'),7)
        self.trace_details=tk.StringVar();ttk.Label(result,textvariable=self.trace_details,wraplength=1010,foreground=MUTED).pack(anchor='w',pady=5)
        row=ttk.Frame(result);row.pack(fill='x',pady=5)
        ttk.Button(row,text='Inspect last sequence in Timeline',command=self.inspect_result).pack(side='left',padx=5)
        ttk.Button(row,text='Open / follow external trace…',command=self.open_trace).pack(side='left',padx=5)
        self.follow_trace=tk.BooleanVar(value=False);ttk.Checkbutton(row,text='Follow local JSONL (500 ms)',variable=self.follow_trace).pack(side='left')
        ttk.Button(row,text='Export result…',command=self.export_research_dialog).pack(side='left',padx=5)
        ttk.Label(branch,text='Bounded architecture alternatives',font=('Segoe UI',14,'bold')).pack(anchor='w')
        ttk.Label(branch,text='Axes contain explicit values for parameters, connections, operations, policies, repetitions, quantization, duration or classical_interval. Use the same dataset and declared target for every candidate.',wraplength=1000,foreground=MUTED).pack(anchor='w')
        self.axes=tk.Text(branch,height=5,bg=BG,fg=TEXT,insertbackground=TEXT);self.axes.pack(fill='x',pady=5);self.axes.insert('1.0',json.dumps({'parameters':[{'turn':.1},{'turn':.23},{'turn':.4}]},indent=2))
        row=ttk.Frame(branch);row.pack(fill='x');self.objective_output=tk.StringVar(value='q0_Z');self.objective_target=tk.StringVar(value='target');self.selection_mode=tk.StringVar(value='grid');self.selection_seed=tk.StringVar(value='42')
        for label,var in [('Output',self.objective_output),('Target',self.objective_target),('Seed',self.selection_seed)]:ttk.Label(row,text=label).pack(side='left');ttk.Entry(row,textvariable=var,width=10).pack(side='left',padx=4)
        ttk.Combobox(row,textvariable=self.selection_mode,values=('grid','random'),state='readonly',width=10).pack(side='left',padx=5);ttk.Button(row,text='Compare (≤8 sampled / ≤16 grid)',command=self.compare_ui).pack(side='left')
        ttk.Label(branch,text='An alternative future from the Program timeline',font=('Segoe UI',14,'bold')).pack(anchor='w',pady=(18,5))
        ttk.Label(branch,text='Pause Program, select a completed Timeline boundary, then edit only its future. The parent stays unchanged. Below: binding changes specify a call ID; operation changes use a 1-based index. No topology/preparation edits.',wraplength=1000,foreground=MUTED).pack(anchor='w')
        self.branch_changes=tk.Text(branch,height=5,bg=BG,fg=TEXT,insertbackground=TEXT);self.branch_changes.pack(fill='x',pady=5);self.branch_changes.insert('1.0',json.dumps([dict(kind='input',call='call-2',name='signal',value=-.3)],indent=2))
        row=ttk.Frame(branch);row.pack(fill='x');ttk.Button(row,text='Branch at Timeline cursor',command=self.branch_ui).pack(side='left',padx=4);ttk.Button(row,text='Run two-call branch demo',command=self.branch_demo).pack(side='left',padx=4)
        ttk.Button(row,text='Cancel',command=self.cancel_job).pack(side='left',padx=4)
    def settings(self):
        d=json.loads(self.research_config.get('1.0','end'));d.setdefault('backend',self.backend.get());return d
    def load_research_architecture(self):
        if not self.research_idle():return
        self.apply_document(architecture(self.research_example.get()));self.frame_camera();self.tabs.select(self.pages['Research'])
    def load_task(self):
        task=self.task.get();self.training_data=task_data(task,710,'train');self.evaluation_data=task_data(task,711,'held',3);self.refresh_data_status()
    def refresh_data_status(self):
        self.data_status.set(f"Training: {len(self.training_data['rows'])} rows · held-out: {len(self.evaluation_data['rows'])} rows · separate sequence IDs. First row of each built-in sequence is warm-up, not scored.")
    def import_data(self,evaluation=False):
        path=filedialog.askopenfilename(parent=self.root,filetypes=[('Numerical CSV','*.csv')])
        if not path:return
        try:
            d=import_csv(path,**json.loads(self.csv_map.get('1.0','end')))
            if evaluation:self.evaluation_data=d
            else:self.training_data=d
            self.refresh_data_status()
        except Exception as exc:self.research_status.set(str(exc))
    def research_idle(self):
        if self.research_future or self.trace_future or self.future or self.pending_init or self.running:
            self.research_status.set('Pause and wait for current Program/Research work before starting another job.');return False
        return True
    def emit_progress(self,event):
        try:self.progress_queue.put_nowait(event)
        except queue.Full:
            try:self.progress_queue.get_nowait()
            except queue.Empty:pass
            self.progress_queue.put_nowait(event)
    def start_research(self,kind,fn):
        if not self.research_idle():return False
        self.cancel_research.clear();self.plot_points=[];self.plot_key='';self.trace_canvas.delete('all');self.research_status.set(kind+' running on the worker…')
        self.status.set('Research '+kind+' running; the original Program state is separate.');self.research_future=(kind,self.executor.submit(fn));return True
    def cancel_job(self):self.cancel_research.set();self.research_status.set('Cancellation requested; completed history is retained at the next operation boundary.')
    def run_sequence_ui(self):
        try:
            d=copy.deepcopy(self.doc);data=copy.deepcopy(self.training_data);settings=self.settings();self.start_research('sequence',lambda:run_sequences(d,data,settings,self.cancel_research,self.emit_progress))
        except Exception as exc:self.research_status.set(str(exc))
    def train_ui(self):
        try:
            d=copy.deepcopy(self.doc);tr=copy.deepcopy(self.training_data);ev=copy.deepcopy(self.evaluation_data);config=dict(sequence=self.settings(),ridge=float(self.ridge.get()))
            self.start_research('training',lambda:train_readout(d,tr,ev,config,self.cancel_research,self.emit_progress))
        except Exception as exc:self.research_status.set(str(exc))
    def compare_ui(self):
        try:
            candidates=candidate_grid(self.doc,json.loads(self.axes.get('1.0','end')),self.selection_mode.get(),8,int(self.selection_seed.get()));data=copy.deepcopy(self.evaluation_data);objective=dict(output=self.objective_output.get(),target=self.objective_target.get());settings=self.settings()
            self.start_research('comparison',lambda:compare_architectures(candidates,data,objective,settings,self.cancel_research,self.emit_progress))
        except Exception as exc:self.research_status.set(str(exc))
    def branch_ui(self):
        try:
            if not self.research_idle() or not self.session:return
            session=self.session;boundary=self.cursor;changes=json.loads(self.branch_changes.get('1.0','end'))
            self.start_research('branch',lambda:make_branch(record_session(session),boundary,changes,cancel=self.cancel_research,progress=self.emit_progress))
        except Exception as exc:self.research_status.set(str(exc))
    def branch_demo(self):
        def work():
            from quantum_network import Architecture
            s=Architecture(architecture('Interacting reservoir')).session();s.invoke({'signal':.1});s.invoke({'signal':.3})
            return make_branch(record_session(s),5,[dict(kind='input',call='call-2',name='signal',value=-.3)],cancel=self.cancel_research,progress=self.emit_progress)
        self.start_research('branch',work)
    def save_readout_dialog(self):
        if not self.readout:self.research_status.set('Train or load a readout first.');return
        path=filedialog.asksaveasfilename(parent=self.root,defaultextension='.json',initialfile='readout.json')
        if path:
            try:save_readout(path,self.readout);self.research_status.set('Readout, architecture, parameters and encoding saved.')
            except Exception as exc:self.research_status.set(str(exc))
    def load_readout_dialog(self):
        path=filedialog.askopenfilename(parent=self.root,filetypes=[('Readout JSON','*.json')])
        if path:
            try:self.readout=load_readout(path);self.research_status.set('Readout loaded. Evaluate uses its frozen architecture and input configuration.')
            except Exception as exc:self.research_status.set(str(exc))
    def evaluate_readout_ui(self):
        if not self.readout:self.research_status.set('Train or load a readout first.');return
        artifact=copy.deepcopy(self.readout);data=copy.deepcopy(self.evaluation_data);self.start_research('evaluation',lambda:evaluate_readout(artifact,data,self.cancel_research,self.emit_progress))
    def export_research_dialog(self):
        if self.research_result is None:self.research_status.set('Run an experiment first.');return
        path=filedialog.asksaveasfilename(parent=self.root,defaultextension='.json',initialfile='research_experiment.json')
        if path:
            result=self.research_result;self.start_research('export',lambda:export_result(path,result))
    def last_record(self):
        r=self.research_result or {}
        if 'sessions' in r:return r['sessions'][-1]['record'] if r['sessions'] else None
        if 'run' in r:r=r['run']
        elif 'runs' in r:r=list(r['runs'].values())[-1] if isinstance(r['runs'],dict) else r['runs'][-1]
        return r['sessions'][-1]['record'] if r.get('sessions') else None
    def inspect_result(self):
        record=self.last_record()
        if record is None:self.research_status.set('No sequence record; branch comparisons appear in the result table.');return
        self.start_research('inspect',lambda:verify_record(record,return_session=True)[1])
    def open_trace(self):
        path=filedialog.askopenfilename(parent=self.root,filetypes=[('Training trace','*.jsonl')])
        if path:self.trace_path=path;self.trace_count=0;self.follow_trace.set(True);self.research_tabs.select(1)
    def observe_progress(self,event):
        completed=event.get('completed',0);total=event.get('total',1);self.progress_bar['value']=100*completed/max(total,1)
        phase=event.get('phase',event.get('kind','event'));outputs=event.get('outputs',{})
        self.trace_details.set('Adjustable kernel parameters: '+json.dumps(event.get('parameters',{}))+' · actual routes: '+', '.join(str(r.get('connection',{}).get('id')) for r in event.get('routes',[]) if r.get('connection')))
        if outputs:
            name=next(iter(outputs));key=phase+'/'+name;value=outputs[name]
            if isinstance(value,(int,float)):
                if key!=self.plot_key:self.plot_key=key;self.plot_points=[]
                self.plot_points=(self.plot_points+[float(value)])[-200:];self.draw_trace()
        self.trace_label.set(f'{phase} · {completed}/{total} · simulator outputs '+json.dumps(outputs))
        if event.get('kind')=='fit':
            m=event.get('metrics',{}).get('network_readout',{})
            self.progress_bar['value']=100
            self.trace_label.set(f"Readout fit complete · training MSE {m.get('training',{}).get('mse')} · held-out MSE {m.get('held_out',{}).get('mse')}")
        observations=event.get('observations')
        if observations:
            local='; '.join(f"Q{i}: P1={m['p1']:.4g}, purity={m['purity']:.4g}" for i,m in enumerate(observations['modules'][:3]))
            self.trace_details.set(self.trace_details.get()+' · '+local+f" · {len(observations['pairs'])} shared pair observations; inspect exact matrices in Timeline/Pair inspector.")
        if event.get('readout_weights'):self.trace_details.set(self.trace_details.get()+' · fitted readout weights: '+json.dumps(event['readout_weights'])[:500])
        if 'validation_mse' in event:
            key='held-out MSE'
            if self.plot_key!=key:self.plot_key=key;self.plot_points=[]
            self.plot_points=(self.plot_points+[float(event['validation_mse'])])[-200:];self.draw_trace()
            self.trace_label.set(f"External measured objective · train MSE {event.get('training_mse')} · held-out MSE {event['validation_mse']}")
    def draw_trace(self):
        c=self.trace_canvas;c.delete('all');points=self.plot_points
        if not points:return
        w=max(c.winfo_width(),500);lo=min(points);hi=max(points);span=max(hi-lo,1e-6)
        xy=[v for i,y in enumerate(points) for v in (30+i/max(len(points)-1,1)*(w-60),125-(y-lo)/span*95)]
        if len(points)>1:c.create_line(*xy,fill=TEAL,width=2)
        c.create_text(12,10,anchor='nw',text=f'{self.plot_key} · observed output vs input row · [{lo:.4g}, {hi:.4g}]',fill=TEXT)
    def show_research_result(self,result):
        self.research_result=result;self.result_table.delete(*self.result_table.get_children())
        if result.get('artifact'):self.readout=result['artifact']
        metrics=result.get('metrics',{})
        if metrics and all(isinstance(v,dict) and 'training' in v for v in metrics.values()):
            for name,m in metrics.items():self.result_table.insert('','end',values=(name,f"MSE {m['training']['mse']:.6g}",f"MSE {m['held_out']['mse']:.6g}",'Train / held-out; fixed kernel, learned external readout'))
        elif result.get('ranking') is not None:
            for i,row in enumerate(result['ranking']):self.result_table.insert('','end',values=(row['name'],i+1,f"MSE {row['mse']:.6g}",f"{row['operations']} operations"))
        elif result.get('comparison') is not None:
            for row in result['comparison']:
                a=row['parent_modules'][0]['p1'];b=row['branch_modules'][0]['p1'];self.result_table.insert('','end',values=(f"Operation {row['operation']}",f'{a:.7g}',f'{b:.7g}','same shared observations' if row['same_state_and_causal_observations'] else 'diverged'))
            self.trace_label.set(f"Parent vs branch Q0 P(1); full shared observations compared. Boundary {result['boundary']}; first divergence {result['first_divergence']}.")
        elif 'predictions' in result:
            for i,(p,t) in enumerate(zip(result['predictions'],[r['targets'] for r in self.evaluation_data['rows'] if r['score']])):self.result_table.insert('','end',values=(f'Row {i}',json.dumps(t),json.dumps(p),'Loaded readout prediction'))
        else:
            for r in result.get('responses',[])[:256]:self.result_table.insert('','end',values=(f"{r['sequence']} / {r['row']}",json.dumps(r['targets']),json.dumps({k:round(v,6) for k,v in r['outputs'].items()}),f"model time {r['model_time']:.4g}"))
        self.research_tabs.select(1);self.research_status.set('Research '+result.get('status','completed')+'. Full numerical results available through Export; original Program remains separate.');self.status.set(self.research_status.get())
    def poll_research(self):
        if self.closed:return
        latest=None
        while not self.progress_queue.empty():
            try:latest=self.progress_queue.get_nowait()
            except queue.Empty:break
        if latest:self.observe_progress(latest)
        if self.research_future and self.research_future[1].done():
            kind,future=self.research_future;self.research_future=None
            try:
                r=future.result()
                if kind=='export':self.research_status.set('Saved complete Research JSON and response CSV.');self.status.set(self.research_status.get())
                elif kind=='inspect':
                    self.apply_document(r.architecture);self.pending_init=False;self.session=r;self.records=list(r.history);self.cursor=len(self.records)-1;self.snapshot=self.records[-1];self.live_outputs=r.read();self.render();self.tabs.select(self.pages['Timeline']);self.status.set('Reconstructed research sequence loaded for existing Timeline/Pair/Message inspection.')
                else:self.show_research_result(r)
            except Exception as exc:self.research_status.set('Research rejected: '+str(exc));self.status.set(self.research_status.get())
        if self.trace_future and self.trace_future.done():
            try:
                rows=self.trace_future.result()
                if len(rows)<self.trace_count:self.trace_count=0
                if len(rows)>self.trace_count:self.observe_progress(rows[-1]['event']);self.trace_count=len(rows)
            except Exception as exc:self.research_status.set('Trace: '+str(exc));self.follow_trace.set(False)
            self.trace_future=None
        if self.follow_trace.get() and self.trace_path and not self.research_future and not self.trace_future and time.monotonic()>=getattr(self,'next_trace',0):
            self.next_trace=time.monotonic()+.5;self.trace_future=self.executor.submit(read_trace,self.trace_path)
        self.root.after(100,self.poll_research)
    def run(self):
        if self.research_future:self.status.set('Research worker is busy; cancel or wait.');return
        super().run()
    def step(self):
        if self.research_future:self.status.set('Research worker is busy; cancel or wait.');return
        super().step()
    def continue_program(self):
        if self.research_future:self.status.set('Research worker is busy; cancel or wait.');return
        super().continue_program()
    def close(self):self.cancel_research.set();super().close()

def main():
    import argparse
    p=argparse.ArgumentParser(description='Offline experimental research workspace');p.add_argument('--network',type=Path);args=p.parse_args();root=tk.Tk();app=ResearchLab(root)
    if args.network:app.load_from(args.network)
    root.mainloop()
