"""Optional computing workspace; inherited Program and Research remain intact."""
from pathlib import Path
from collections import deque
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
import copy,json,queue,threading,time
from .ui_research import ResearchLab
from .view import BG,TEXT,MUTED,TEAL
from .program import ProgramDocument
from .computing.runner import run_sequence,configuration,iter_history
from .computing.resources import Budget,estimate,memory,gpu_devices,AuthorizationRequired
from .computing.data import Source,inspect_sources
from .computing.training import train,export_deployment
from .computing.campaign import run_campaign
from .computing.storage import atomic_json,read_json

class ComputingLab(ResearchLab):
    def __init__(self,root):
        self.compute_future=None;self.compute_cancel=threading.Event();self.compute_queue=queue.Queue(maxsize=8);self.compute_last=None;self.compute_result=None
        self.compute_retry=None
        super().__init__(root);root.title('TriOctagon Quantum Lab — v0.2-beta.2 · GPT review candidate');self.build_computing();root.after(100,self.poll_computing)
    def build_computing(self):
        page=ttk.Frame(self.tabs,padding=12);self.pages['Computing']=page;self.tabs.add(page,text='Computing & Resources')
        ttk.Label(page,text='Larger experiments, explicit resources',font=('Segoe UI',15,'bold')).pack(anchor='w')
        ttk.Label(page,text='Streaming and Training keep a complete joint logical state. GPU is optional; Disk uses bounded file operations. Geometric execution and Full scientific recording remain in Program / Research. No physical controls or noisy-network capability are added.',wraplength=1030,foreground=MUTED).pack(anchor='w',pady=4)
        book=ttk.Notebook(page);book.pack(fill='both',expand=True);self.compute_tabs=book
        setup=ttk.Frame(book,padding=10);advanced=ttk.Frame(book,padding=10);results=ttk.Frame(book,padding=10)
        for frame,name in ((setup,'Run'),(advanced,'Advanced configuration'),(results,'Progress & records')):book.add(frame,text=name)
        self.compute_device=tk.StringVar(value='CPU');self.compute_profile=tk.StringVar(value='Training');self.compute_action=tk.StringVar(value='Sequence');self.compute_storage=tk.StringVar(value=str(Path.home()/'TriOctagon_Experiments'));self.compute_data_root=tk.StringVar(value=str(Path.cwd()));self.compute_sources_mode=tk.StringVar(value='Research data');self.compute_workers=tk.StringVar(value='1');self.compute_gpu=tk.StringVar(value='0');self.compute_checkpoint=tk.StringVar(value='128')
        row=ttk.Frame(setup);row.pack(fill='x',pady=6)
        for label,var,options,width in [('Device',self.compute_device,('CPU','GPU','Disk'),9),('Record',self.compute_profile,('Full','Streaming','Training'),11),('Action',self.compute_action,('Sequence','Train readout','Compare candidates'),20),('Inputs',self.compute_sources_mode,('Research data','CSV sources'),16)]:
            ttk.Label(row,text=label).pack(side='left');ttk.Combobox(row,textvariable=var,values=options,state='readonly',width=width).pack(side='left',padx=4)
        for label,var in [('Output folder',self.compute_storage),('CSV job root',self.compute_data_root)]:
            row=ttk.Frame(setup);row.pack(fill='x',pady=5);ttk.Label(row,text=label,width=15).pack(side='left');ttk.Entry(row,textvariable=var).pack(side='left',fill='x',expand=True);ttk.Button(row,text='Browse…',command=lambda v=var:self.pick_compute_folder(v)).pack(side='left',padx=5)
        row=ttk.Frame(setup);row.pack(fill='x',pady=5)
        for label,var in [('Workers (independent jobs)',self.compute_workers),('GPU IDs (comma separated)',self.compute_gpu),('Checkpoint every rows',self.compute_checkpoint)]:ttk.Label(row,text=label).pack(side='left');ttk.Entry(row,textvariable=var,width=7).pack(side='left',padx=5)
        ttk.Label(setup,text='Use Research to load an architecture, tasks, feature choices and comparison axes. CSV mode reads sources below incrementally. A continuous sequence preserves its state; only explicit boundaries reset it.',wraplength=1010,foreground=MUTED).pack(anchor='w',pady=6)
        self.compute_sources=tk.Text(setup,height=6,bg=BG,fg=TEXT,insertbackground=TEXT);self.compute_sources.pack(fill='both',expand=True)
        spec=lambda name:dict(kind='csv',path=name+'.csv',input_columns={'signal':'signal'},target_columns={'target':'target'},sequence_column='sequence',score_column='score')
        self.compute_sources.insert('1.0',json.dumps({n:spec(n) for n in ('training','validation','held_out')},indent=2))
        row=ttk.Frame(setup);row.pack(fill='x',pady=8)
        for text,fn in [('Detect devices',self.detect_compute),('Estimate',self.estimate_compute),('Run',self.run_compute),('Cancel safely',self.cancel_compute),('Resume…',self.resume_compute),('Save job…',self.save_compute_job)]:ttk.Button(row,text=text,command=fn).pack(side='left',padx=4)
        ttk.Label(advanced,text='Explicit budgets (bytes). Defaults: 16 GiB RAM / VRAM / disk; 16 GiB warning threshold.',font=('Segoe UI',11,'bold')).pack(anchor='w')
        ttk.Label(advanced,text='Raise supported budgets deliberately. A warning still needs authorization; allocation feasibility remains enforced. These are conservative planning estimates, not hard OS memory reservations. Multiple workers process independent complete states.',wraplength=1010,foreground=MUTED).pack(anchor='w',pady=5)
        self.compute_budget=tk.Text(advanced,height=13,bg=BG,fg=TEXT,insertbackground=TEXT);self.compute_budget.pack(fill='both',expand=True);self.compute_budget.insert('1.0',json.dumps(configuration({})['budget'],indent=2))
        self.compute_authorize=tk.BooleanVar(value=False);ttk.Checkbutton(advanced,text='Authorize estimates above warning thresholds, within explicit budgets',variable=self.compute_authorize).pack(anchor='w',pady=5)
        ttk.Button(advanced,text='Computing manual / GPU guide',command=lambda:self.show_document('COMPUTING_GUIDE.md')).pack(anchor='w')
        ttk.Button(advanced,text='Trainable kernels / external programming',command=lambda:self.show_document('TRAINING_TUTORIAL.md')).pack(anchor='w')
        ttk.Button(advanced,text='OpenQASM / optional MPS capabilities',command=lambda:self.show_document('INTEROPERABILITY.md')).pack(anchor='w')
        self.compute_progress=ttk.Progressbar(results,maximum=100);self.compute_progress.pack(fill='x');self.compute_detail=tk.StringVar(value='No scalable job started.');ttk.Label(results,textvariable=self.compute_detail,wraplength=1000,foreground=TEAL).pack(fill='x',pady=6)
        self.compute_text=tk.Text(results,height=16,bg=BG,fg=TEXT,insertbackground=TEXT,wrap='none');self.compute_text.pack(fill='both',expand=True)
        row=ttk.Frame(results);row.pack(fill='x',pady=6)
        for text,fn in [('Inspect retained events…',self.inspect_compute),('Export compact model…',self.export_compute_model),('Open output folder',self.open_compute_output)]:ttk.Button(row,text=text,command=fn).pack(side='left',padx=5)
        self.compute_status=tk.StringVar(value='Ready. Advanced computation uses a separate frozen architecture.');ttk.Label(page,textvariable=self.compute_status,wraplength=1050,foreground=MUTED).pack(side='bottom',fill='x',pady=5)
        self.compute_status.trace_add('write',lambda *_:self.status.set(self.compute_status.get()))
    def pick_compute_folder(self,var):
        path=filedialog.askdirectory(parent=self.root)
        if path:var.set(path)
    def compute_settings(self):
        old=self.settings();config={k:copy.deepcopy(v) for k,v in old.items() if k in ('parameters','quantization','features','mode','repetitions')};budget=json.loads(self.compute_budget.get('1.0','end'));budget.update(checkpoint_every=int(self.compute_checkpoint.get()),authorize=self.compute_authorize.get());ids=[int(x.strip()) for x in self.compute_gpu.get().split(',')]
        config.update(device=self.compute_device.get(),profile=self.compute_profile.get(),workers=int(self.compute_workers.get()),gpu_id=ids[0],gpu_ids=ids,budget=budget,storage=self.compute_storage.get());return configuration(config)
    def compute_data(self):
        if self.compute_sources_mode.get()=='CSV sources':return json.loads(self.compute_sources.get('1.0','end'))
        return dict(training=dict(kind='inline',rows=copy.deepcopy(self.training_data['rows'])),held_out=dict(kind='inline',rows=copy.deepcopy(self.evaluation_data['rows'])))
    def compute_available(self):
        if self.compute_future:self.compute_status.set('Wait or cancel the current computing job.');return False
        return super().research_idle()
    def research_idle(self):
        if self.compute_future:self.research_status.set('Computing worker is active; cancel or wait.');return False
        return super().research_idle()
    def start_compute(self,name,fn,authorize=None):
        if not self.compute_available():return False
        self.compute_retry=(name,fn,authorize)
        self.compute_cancel.clear();self.compute_status.set(name+' running on the worker…');self.compute_tabs.select(2);self.compute_future=(name,self.executor.submit(fn));return True
    def compute_emit(self,event):
        try:self.compute_queue.put_nowait(event)
        except queue.Full:
            try:self.compute_queue.get_nowait()
            except queue.Empty:pass
            self.compute_queue.put_nowait(event)
    def detect_compute(self):self.start_compute('Device detection',lambda:dict(memory=memory(),gpu=gpu_devices()))
    def estimate_compute(self):
        try:
            doc=copy.deepcopy(self.doc);c=self.compute_settings();sources=self.compute_data();root=self.compute_data_root.get();count=__import__('math').prod(len(v) for v in json.loads(self.axes.get('1.0','end')).values()) if self.compute_action.get()=='Compare candidates' else 1
            def work():
                info=inspect_sources({k:Source(s,root) for k,s in sources.items()},Budget.parse(c['budget']));return {k:estimate(doc,v['rows'],c,count) for k,v in info.items()}
            self.start_compute('Resource estimate',work,lambda:c['budget'].update(authorize=True))
        except Exception as exc:self.compute_status.set(str(exc))
    def run_compute(self):
        try:
            c=self.compute_settings()
            if c['profile']=='Full':
                if c['device']!='CPU':raise ValueError('Full recording uses the preserved CPU executor.')
                self.tabs.select(self.pages['Research']);self.compute_status.set('Full selected: use the preserved Research Run / Train / Compare buttons.');return
            doc=copy.deepcopy(self.doc);sources=self.compute_data();root=self.compute_data_root.get();action=self.compute_action.get();out=Path(self.compute_storage.get())/time.strftime('experiment-%Y%m%d-%H%M%S');axes=json.loads(self.axes.get('1.0','end'));objective=dict(output=self.objective_output.get(),target=self.objective_target.get());ridge=float(self.ridge.get())
            if out.exists():raise ValueError('Output name already exists; wait one second or choose another folder.')
            self.compute_last=out
            def work():
                if action=='Sequence':return run_sequence(doc,sources['training'],out,c,root,self.compute_cancel,self.compute_emit)
                if action=='Train readout':return train(doc,sources,out,c,root,ridge,self.compute_cancel,self.compute_emit)
                return run_campaign(doc,sources['held_out'],out,c,root,axes=axes,objective=objective,cancel=self.compute_cancel,progress=self.compute_emit)
            self.start_compute(action,work,lambda:c['budget'].update(authorize=True))
        except Exception as exc:self.compute_status.set(str(exc))
    def cancel_compute(self):self.compute_cancel.set();self.compute_status.set('Cancellation requested at an operation boundary. Committed records remain intact.')
    def resume_compute(self):
        try:
            path=filedialog.askdirectory(parent=self.root,title='Choose an incremental sequence attempt')
            if not path:return
            old=Path(path);job=read_json(old/'job.json');out=old.with_name(old.name+'-resume-'+time.strftime('%H%M%S'));doc=ProgramDocument.from_external(job['architecture']);root=self.compute_data_root.get();self.compute_last=out
            job['configuration']['budget']['authorize']=False
            self.start_compute('Resume sequence',lambda:run_sequence(doc,job['source']['spec'],out,job['configuration'],root,self.compute_cancel,self.compute_emit,old),lambda:job['configuration']['budget'].update(authorize=True))
        except Exception as exc:self.compute_status.set('Resume: '+str(exc)+' · Training/campaign resume uses the saved headless job.')
    def save_compute_job(self):
        try:
            sources=self.compute_data();c=self.compute_settings();c.pop('storage',None);action={'Sequence':'sequence','Train readout':'train','Compare candidates':'campaign'}[self.compute_action.get()];j=dict(schema='trioctagon-computing-job',version=1,action=action,architecture=self.doc.external(),configuration=c)
            if action=='train':j.update(sources=sources,ridge=float(self.ridge.get()))
            else:j['source']=sources['held_out' if action=='campaign' else 'training']
            if action=='campaign':j.update(axes=json.loads(self.axes.get('1.0','end')),objective=dict(output=self.objective_output.get(),target=self.objective_target.get()))
            path=filedialog.asksaveasfilename(parent=self.root,initialdir=self.compute_data_root.get(),initialfile='computing-job.json',defaultextension='.json')
            if path:
                j['configuration']['budget']['authorize']=False
                atomic_json(path,j);self.compute_status.set('Saved portable job. CSV paths resolve relative to this JSON file; authorization is requested locally.')
        except Exception as exc:self.compute_status.set(str(exc))
    def inspect_compute(self):
        path=filedialog.askdirectory(parent=self.root,initialdir=str(self.compute_last or Path.cwd()),title='Choose a run containing records/')
        if not path:return
        def work():
            rows=deque(maxlen=32)
            for e in iter_history(Path(path)/'records'):rows.append(e)
            return dict(scope='Last 32 retained events; complete chunk history remains on disk.',events=list(rows))
        self.start_compute('Record inspection',work)
    def export_compute_model(self):
        model=filedialog.askopenfilename(parent=self.root,initialdir=str(self.compute_last or Path.cwd()),filetypes=[('Compact model','*.json')])
        if not model:return
        dest=filedialog.asksaveasfilename(parent=self.root,defaultextension='.zip',initialfile='trained-deployment.zip')
        if dest:self.start_compute('Compact deployment',lambda:export_deployment(model,dest))
    def open_compute_output(self):
        import os,subprocess,sys
        path=self.compute_last or Path(self.compute_storage.get())
        if not path.is_dir():self.compute_status.set('No output directory yet.');return
        if os.name=='nt':os.startfile(path)
        else:subprocess.Popen(['open' if sys.platform=='darwin' else 'xdg-open',str(path)])
    def show_compute(self,value):
        self.compute_result=value;text=json.dumps(value,indent=2,ensure_ascii=False,default=str);self.compute_text.delete('1.0','end');self.compute_text.insert('1.0',text[:60000]+('\nDisplay capped at 60,000 characters; use disk records for full precision.' if len(text)>60000 else ''))
    def poll_computing(self):
        if self.closed:return
        latest=None
        while not self.compute_queue.empty():
            try:latest=self.compute_queue.get_nowait()
            except queue.Empty:break
        if latest:
            self.compute_progress['value']=100*latest.get('completed',0)/max(1,latest.get('total',1));r=latest.get('resources',{});free=latest.get('storage_free_bytes');self.compute_detail.set(f"{latest.get('phase',latest.get('kind','Progress'))}: {latest.get('completed',0)}/{latest.get('total',1)} · execution {r.get('execution_seconds',0):.3f}s · observation {r.get('diagnostic_observation_seconds',0):.3f}s · RAM {r.get('rss_bytes',0)/1024**2:.1f} MiB · GPU state {r.get('device_state_bytes',0)/1024**2:.1f} MiB"+(' · disk free %.1f GiB'%(free/1024**3) if free else ''));self.show_compute(latest)
        if self.compute_future and self.compute_future[1].done():
            name,f=self.compute_future;self.compute_future=None
            try:r=f.result();self.show_compute(r);self.compute_status.set(name+': '+r.get('status','completed')+' · '+str(self.compute_last or 'No experiment output'));self.compute_progress['value']=100 if r.get('status','completed')=='completed' else self.compute_progress['value']
            except AuthorizationRequired as exc:
                self.show_compute(exc.estimate)
                retry=self.compute_retry
                plan=exc.estimate
                lines=[f"{label}: {plan[key]/1024**3:.3g} GiB" for key,label in (('ram_bytes','RAM'),('vram_bytes','VRAM'),('temporary_disk_bytes','Temporary storage'),('permanent_disk_bytes','Retained storage'),('disk_bytes','Campaign storage'),('minimum_disk_bytes','Minimum metadata')) if key in plan]
                lines.extend(f"{label}: {plan[key]:,}" for key,label in (('rows','Input rows'),('operations','Operations'),('workers','Workers'),('candidates','Candidates')) if key in plan)
                lines.extend(str(w) for w in plan.get('warnings',[]))
                detail='\n'.join(lines)
                if retry and retry[2] and messagebox.askyesno('Authorize resource estimate?', 'This job exceeds your configured warning threshold.\n\n'+detail+'\n\nFull estimate is in Progress & records.\nAuthorize this workload within its explicit budgets?\nEstimates do not reserve resources.',parent=self.root):
                    retry[2]();self.start_compute(retry[0],retry[1],retry[2])
                else:self.compute_status.set('Resource warning declined. No larger workload authorized.')
            except Exception as exc:self.compute_status.set(name+' rejected: '+str(exc))
        self.root.after(100,self.poll_computing)
    def run(self):
        if self.compute_future:self.status.set('Computing worker is active; cancel or wait.');return
        super().run()
    def step(self):
        if self.compute_future:self.status.set('Computing worker is active; cancel or wait.');return
        super().step()
    def continue_program(self):
        if self.compute_future:self.status.set('Computing worker is active; cancel or wait.');return
        super().continue_program()
    def close(self):self.compute_cancel.set();super().close()

def main():
    import argparse
    p=argparse.ArgumentParser(description='TriOctagon offline scalable laboratory');p.add_argument('--network',type=Path);args=p.parse_args();root=tk.Tk();app=ComputingLab(root)
    if args.network:app.load_from(args.network)
    root.mainloop()
