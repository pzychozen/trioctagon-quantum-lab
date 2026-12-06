"""Small offline Tkinter interface; computation lives in lab_core.py."""
import argparse,json,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'integration'))
import authority
authority.configure()
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
import lab_core as lab

DEMO={'Nine-state search':'search','Entangled pair · Bell':'bell','Three registers · GHZ':'ghz','Imported circuit':'imported'}
BACKEND={'Logical qutrits':'logical','Encoded shells':'encoded'}
METHOD={'Native mixer':'native_mixer','Retained Fourier':'retained_fourier','Fourier · no global correction':'fourier_without_global_correction'}

class QuantumLab:
    def __init__(self,root,audit_log=None):
        self.root=root; self.audit_log=audit_log; self.document=None; self.result=None; self.loaded=None; self.step=0; self.comparison=[]
        root.title('TriOctagon Quantum Lab'); root.geometry('1280x860'); root.minsize(1080,740)
        style=ttk.Style(); style.theme_use('clam')
        style.configure('.',font=('Segoe UI',10),background='#f0f4f7',foreground='#182d3d')
        style.configure('TButton',padding=(9,6)); style.configure('Accent.TButton',background='#096b72',foreground='white')
        style.map('Accent.TButton',background=[('active','#0d8389')]); style.configure('Treeview',rowheight=25,fieldbackground='white',background='white')
        style.configure('Treeview.Heading',font=('Segoe UI',10,'bold')); style.configure('TNotebook.Tab',padding=(10,7))
        header=tk.Frame(root,bg='#142f42',height=82); header.pack(fill='x')
        tk.Label(header,text='TriOctagon Quantum Lab',font=('Segoe UI',23,'bold'),fg='white',bg='#142f42').pack(anchor='w',padx=22,pady=(12,0))
        tk.Label(header,text='OFFLINE APPLICATION PREVIEW  /  Amplitudes · interference · entanglement',font=('Segoe UI',10),fg='#a8d8dc',bg='#142f42').pack(anchor='w',padx=24,pady=(0,12))
        main=ttk.Frame(root,padding=14); main.pack(fill='both',expand=True)
        left=ttk.Frame(main,width=260); left.pack(side='left',fill='y',padx=(0,16)); left.pack_propagate(False)
        self.demo=tk.StringVar(value='Nine-state search'); self.backend=tk.StringVar(value='Logical qutrits')
        self.mark=tk.StringVar(value='12'); self.iterations=tk.StringVar(value='2'); self.method=tk.StringVar(value='Native mixer')
        self.registers=tk.StringVar(value='2'); self.shots=tk.StringVar(value='1000'); self.seed=tk.StringVar(value='42'); self.domain=tk.StringVar(value='logical')
        self.selectors={}
        for title,var,values in [('Experiment',self.demo,list(DEMO)),('Execution',self.backend,list(BACKEND)),
                                 ('Marked pair',self.mark,[str(a)+str(b) for a in range(3) for b in range(3)]),
                                 ('Search iterations',self.iterations,['0','1','2','3']),('Preparation',self.method,list(METHOD)),
                                 ('Registers for imported circuit',self.registers,['2','3'])]:
            ttk.Label(left,text=title).pack(anchor='w',pady=(8,3))
            combo=ttk.Combobox(left,textvariable=var,values=values,state='readonly'); combo.pack(fill='x')
            combo.bind('<<ComboboxSelected>>',self.changed); self.selectors[title]=combo
        row=ttk.Frame(left); row.pack(fill='x',pady=(18,4))
        ttk.Button(row,text='Run',style='Accent.TButton',command=lambda:self.action('run')).pack(side='left',expand=True,fill='x',padx=(0,4))
        ttk.Button(row,text='Step',command=lambda:self.action('step')).pack(side='left',expand=True,fill='x')
        row=ttk.Frame(left); row.pack(fill='x',pady=4)
        ttk.Button(row,text='Reset',command=lambda:self.action('reset')).pack(side='left',expand=True,fill='x',padx=(0,4))
        ttk.Button(row,text='Run + inverse',command=lambda:self.action('inverse')).pack(side='left',expand=True,fill='x')
        ttk.Button(left,text='Compare preparations & backends',command=self.compare).pack(fill='x',pady=(8,14))
        for title,command in [('Save circuit…',self.save_circuit),('Load circuit…',self.load_circuit),('Export result…',self.export)]:
            ttk.Button(left,text=title,command=command).pack(fill='x',pady=3)
        ttk.Label(left,text='Known-item phase oracle.\nRetained, unoptimized sequences.\nCosts describe simulated controls.\nTwo encoded shells supported.',wraplength=245,foreground='#586c7c',font=('Segoe UI',9)).pack(anchor='w',pady=(12,0))
        right=ttk.Frame(main); right.pack(side='left',fill='both',expand=True)
        self.headline=tk.StringVar(value='Ready'); self.metrics=tk.StringVar(); self.note=tk.StringVar()
        ttk.Label(right,textvariable=self.headline,font=('Segoe UI',16,'bold')).pack(anchor='w',pady=(0,4))
        ttk.Label(right,textvariable=self.metrics).pack(anchor='w',pady=(0,4))
        ttk.Label(right,textvariable=self.note,wraplength=900,foreground='#45616c').pack(anchor='w',pady=(0,10))
        self.tabs=ttk.Notebook(right); self.tabs.pack(fill='both',expand=True)
        pages={}
        for name in ['State & interference','Compare','Primitive circuit','Sites & reductions','Measurement']:
            pages[name]=ttk.Frame(self.tabs,padding=10); self.tabs.add(pages[name],text=name)
        self.pages=pages
        self.canvas=tk.Canvas(pages['State & interference'],height=215,bg='white',highlightthickness=0)
        self.canvas.pack(fill='x',pady=(0,10)); self.canvas.bind('<Configure>',lambda _:self.draw())
        self.state_table=self.table(pages['State & interference'],['Basis','Real','Imaginary','Magnitude','Phase (rad)','Probability'],[65,140,140,110,120,120])
        ttk.Label(pages['State & interference'],text='Raw complex values. Phase is shown as — below magnitude 1e−12; amplitudes are never zeroed.').pack(anchor='w',pady=(7,0))
        self.compare_table=self.table(pages['Compare'],['Preparation','Backend','Marked %','Pulses','Local','Cross','|local angles|','|cross angles|','Leakage'],[150,75,85,60,60,60,110,110,100])
        self.compare_note=tk.StringVar(value='Compare runs the same marked pair and iteration count in all six combinations.')
        ttk.Label(pages['Compare'],textvariable=self.compare_note,wraplength=850).pack(anchor='w',pady=12)
        self.pulse_table=self.table(pages['Primitive circuit'],['#','Operation','Registers','α','β','δ / θ'],[40,115,80,180,180,180])
        self.site_summary=tk.StringVar(value='Physical site probabilities appear in encoded mode.')
        ttk.Label(pages['Sites & reductions'],textvariable=self.site_summary,wraplength=880).pack(anchor='w',pady=(0,8))
        self.site_table=self.table(pages['Sites & reductions'],['Site pair A,B','Probability','Amplitude real','Amplitude imag','Phase (rad)'],[120,150,170,170,150],height=8)
        self.reductions=tk.Text(pages['Sites & reductions'],height=10,font=('Consolas',10),wrap='word',bg='white',relief='flat')
        self.reductions.pack(fill='both',expand=True,pady=(12,0))
        controls=ttk.Frame(pages['Measurement']); controls.pack(fill='x',pady=(2,10))
        for title,var in [('Shots (1–10000)',self.shots),('Seed',self.seed)]:
            ttk.Label(controls,text=title).pack(side='left',padx=(0,5)); ttk.Entry(controls,textvariable=var,width=12).pack(side='left',padx=(0,15))
        ttk.Combobox(controls,textvariable=self.domain,values=['logical','sites'],state='readonly',width=10).pack(side='left',padx=5)
        ttk.Button(controls,text='Sample',command=self.measure).pack(side='left',padx=8)
        self.measure_note=tk.StringVar(value='Explicit simulated measurement. Logical measurement in encoded mode includes a complement outcome.')
        ttk.Label(pages['Measurement'],textvariable=self.measure_note,wraplength=860).pack(anchor='w',pady=8)
        self.count_table=self.table(pages['Measurement'],['Outcome','Actual shots'],[250,250])
        self.status=tk.StringVar(value='Offline • no hardware connection • no account or server')
        ttk.Label(root,textvariable=self.status,anchor='w',padding=(18,8),background='#dce8ed').pack(fill='x')
        self.action('run')

    def table(self,parent,columns,widths,height=10):
        frame=ttk.Frame(parent); frame.pack(fill='both',expand=True)
        tree=ttk.Treeview(frame,columns=columns,show='headings',height=height)
        y=ttk.Scrollbar(frame,orient='vertical',command=tree.yview); x=ttk.Scrollbar(frame,orient='horizontal',command=tree.xview)
        tree.configure(yscrollcommand=y.set,xscrollcommand=x.set)
        tree.grid(row=0,column=0,sticky='nsew'); y.grid(row=0,column=1,sticky='ns'); x.grid(row=1,column=0,sticky='ew')
        frame.rowconfigure(0,weight=1); frame.columnconfigure(0,weight=1)
        for c,w in zip(columns,widths): tree.heading(c,text=c); tree.column(c,width=w,minwidth=45,stretch=True)
        return tree

    def log(self,action,**values):
        if self.audit_log:
            with Path(self.audit_log).open('a',encoding='utf-8') as stream:
                stream.write(json.dumps({'action':action,'demo':self.demo.get(),'backend':self.backend.get(),
                                         'mark':self.mark.get(),'iterations':self.iterations.get(),'method':self.method.get(),**values})+'\n')

    def error(self,exc):
        self.status.set(str(exc)); self.log('error',message=str(exc)); messagebox.showerror('Quantum Lab',str(exc),parent=self.root)

    def changed(self,_=None):
        self.document=None; self.result=None; self.step=0; self.comparison=[]
        self.headline.set('Selection changed · press Run'); self.metrics.set(''); self.note.set('')
        for tree in [self.state_table,self.pulse_table,self.site_table,self.compare_table,self.count_table]: tree.delete(*tree.get_children())
        self.canvas.delete('all'); self.measure_note.set('Run this selection before sampling.'); self.log('selection_changed')
        self.site_summary.set('Run this selection to inspect site probabilities and reductions.')
        self.compare_note.set('Compare runs this marked pair and iteration count in all six combinations.')
        self.reductions.configure(state='normal'); self.reductions.delete('1.0','end'); self.reductions.configure(state='disabled')

    def current(self):
        if self.demo.get()=='Imported circuit':
            if self.loaded is None: raise ValueError('Load a circuit first')
            return lab.validate_document(self.loaded,BACKEND[self.backend.get()],int(self.registers.get()))[0]
        return lab.build(DEMO[self.demo.get()],BACKEND[self.backend.get()],tuple(map(int,self.mark.get())),int(self.iterations.get()),METHOD[self.method.get()])

    def action(self,action):
        try:
            if self.document is None: self.document=self.current()
            circuit=self.document['circuit']['operations']; steps=self.document['description'].get('steps',[])
            if action=='reset': end=0; self.step=0
            elif action=='step':
                boundaries=[s['end'] for s in steps] if steps else list(range(1,len(circuit)+1))
                self.step=min(self.step+1,len(boundaries)); end=boundaries[self.step-1] if boundaries else 0
            else: end=len(circuit); self.step=len(steps) if steps else len(circuit)
            self.result=lab.run(self.document,end=end,inverse=action=='inverse')
            self.render()
            stage='Initial state' if not end else next((s['label'] for s in steps if s['end']==end),'Circuit complete')
            self.status.set(('Forward circuit + inverse' if action=='inverse' else stage)+' · actual chronological pulses executed')
            self.log(action,executed=end,norm=self.result['norm_squared'],complement=self.result['complementary_weight'],
                     logical_probabilities=self.result['logical_probabilities'])
        except (ValueError,TypeError,OSError,ArithmeticError) as exc: self.error(exc)

    def render(self):
        r=self.result; count=r['cost']; desc=self.document['description']
        self.headline.set(f"{self.demo.get()}  ·  {r['backend']}  ·  {r['registers']} registers")
        self.metrics.set(f"Norm² {r['norm_squared']:.12f}     Complement {r['complementary_weight']:.2e}     Pulses {count['primitive_pulses']}  ({count['cross_register_pulses']} cross-register)")
        if desc.get('demo')=='search':
            expected=lab.exact_iterations()[desc['iterations']]; mark=3*desc['marked'][0]+desc['marked'][1]
            self.note.set(f"Marked |{''.join(map(str,desc['marked']))}〉 now: {100*r['logical_probabilities'][mark]:.7f}%   •   Exact final prediction: {expected['marked_probability']} = {100*expected['probability']:.7f}%")
        else: self.note.set('Inspect amplitudes and reduced states; replay the inverse to return to the prepared input.')
        self.state_table.delete(*self.state_table.get_children())
        for j,label in enumerate(r['logical_labels']):
            re,im=r['logical_amplitudes_re_im'][j]; phase=r['logical_phases'][j]
            self.state_table.insert('', 'end',values=(f'|{label}〉',f'{re:+.9f}',f'{im:+.9f}',f"{r['logical_magnitudes'][j]:.9f}", '—' if phase is None else f'{phase:+.6f}',f"{100*r['logical_probabilities'][j]:.7f}%"))
        self.pulse_table.delete(*self.pulse_table.get_children())
        for i,op in enumerate(r['actual_circuit']['operations']):
            if op['kind']=='local':
                p=op['pulse']; row=(i+1,p['kind'],chr(65+op['register']),f"{p['alpha']:+.8f}",f"{p['beta']:+.8f}",f"{p['delta']:+.8f}")
            else: row=(i+1,'interaction',','.join(chr(65+j) for j in op['registers']),'','',f"{op['angle']:+.8f}")
            self.pulse_table.insert('','end',values=row)
        self.site_table.delete(*self.site_table.get_children())
        if r['backend']=='encoded':
            self.site_summary.set(f"Actual 18 × 18 site-pair probabilities. Raw decoded mass {r['raw_decoded_probability_mass']:.12f}; complement {r['complementary_weight']:.3e}. No postselection.")
            for j,p in enumerate(r['site_probabilities']):
                re,im=r['state_re_im'][j]; phase='—' if math.hypot(re,im)<=lab.PHASE_FLOOR else f'{math.atan2(im,re):+.6f}'
                self.site_table.insert('','end',values=(f'{j//18:02d}, {j%18:02d}',f'{p:.10f}',f'{re:+.8f}',f'{im:+.8f}',phase))
        else: self.site_summary.set('Logical mode. Physical site data are available when explicitly running two encoded shells.')
        text=[]
        for d in r['reduced_states']:
            text.append(f"Register {chr(65+d['register'])} · dimension {d['dimension']}\nPurity {d['purity']:.10f}   entropy {d['entropy_bits']:.10f} bits\nSpectrum: "+', '.join(f'{x:.7g}' for x in d['eigenvalues']))
        self.reductions.configure(state='normal'); self.reductions.delete('1.0','end'); self.reductions.insert('end','\n\n'.join(text)); self.reductions.configure(state='disabled')
        self.count_table.delete(*self.count_table.get_children()); self.measure_note.set('Simulated measurement only. Choose shots, seed and domain, then Sample.')
        self.draw()

    def draw(self):
        self.canvas.delete('all')
        if not self.result: return
        p=self.result['logical_probabilities']; phases=self.result['logical_phases']; width=max(self.canvas.winfo_width(),500)
        if len(p)==9:
            cellw=(width-24)/3; cellh=63
            for j,value in enumerate(p):
                x=12+(j%3)*cellw; y=10+(j//3)*cellh
                strength=min(1,math.sqrt(max(0,value))); shade=tuple(int(a+(b-a)*strength) for a,b in zip((232,243,246),(10,112,123)))
                fill='#%02x%02x%02x'%shade
                self.canvas.create_rectangle(x,y,x+cellw-7,y+cellh-6,fill=fill,outline='')
                fg='white' if strength>.55 else '#163647'
                self.canvas.create_text(x+12,y+16,text=f'|{j//3}{j%3}〉   {100*value:.4f}%',anchor='w',fill=fg,font=('Segoe UI',12,'bold'))
                self.canvas.create_text(x+12,y+39,text='phase —' if phases[j] is None else f'phase {phases[j]:+.4f} rad',anchor='w',fill=fg,font=('Segoe UI',9))
        else:
            w=(width-30)/27
            for j,value in enumerate(p):
                x=15+j*w; y=175-155*value/max(max(p),1e-15)
                self.canvas.create_rectangle(x,y,x+w-3,175,fill='#117e85',outline='')
                self.canvas.create_text(x+w/2,190,text=self.result['logical_labels'][j],angle=45,font=('Segoe UI',8))
            self.canvas.create_text(15,12,text='27 logical basis states · raw probability',anchor='w',fill='#163647',font=('Segoe UI',11,'bold'))

    def compare(self):
        try:
            if self.demo.get()!='Nine-state search': raise ValueError('Comparison is available for the nine-state search demonstration')
            self.comparison=lab.compare(tuple(map(int,self.mark.get())),int(self.iterations.get()))
            self.compare_table.delete(*self.compare_table.get_children())
            labels={v:k for k,v in METHOD.items()}
            for r in self.comparison:
                c=r['cost']; self.compare_table.insert('','end',values=(labels[r['method']],r['backend'],f"{100*r['marked_probability']:.7f}",c['primitive_pulses'],c['local_primitive_pulses'],c['cross_register_pulses'],f"{c['local_absolute_integrated_controls']:.5f}",f"{c['cross_absolute_integrated_angles']:.5f}",f"{r['complementary_weight']:.2e}"))
            self.compare_note.set(f"Same mark |{self.mark.get()}〉, {self.iterations.get()} iterations. Exact probability {self.comparison[0]['exact_probability']}. Costs count the retained sequences; no pulse merging, minimality or hardware-speed claim.")
            self.tabs.select(self.pages['Compare']); self.log('compare',rows=self.comparison)
        except (ValueError,TypeError,ArithmeticError) as exc: self.error(exc)

    def measure(self):
        try:
            if not self.result: raise ValueError('Run a circuit before sampling')
            measured=lab.sample(self.result,int(self.shots.get()),int(self.seed.get()),self.domain.get()); self.result['measurement']=measured
            self.count_table.delete(*self.count_table.get_children())
            for label,count in measured['counts'].items(): self.count_table.insert('','end',values=(label,count))
            self.measure_note.set(f"{measured['shots']} simulated shots · seed {measured['seed']} · raw mass {measured['raw_mass']:.15g}. Sampler divides by this mass only; displayed state unchanged. Encoded logical sampling includes complement.")
            self.log('sample',measurement=measured)
        except (ValueError,TypeError) as exc: self.error(exc)

    def save_circuit(self):
        try:
            document=self.document or self.current()
            path=filedialog.asksaveasfilename(parent=self.root,title='Save quantum circuit',defaultextension='.json',filetypes=[('Circuit JSON','*.json')],initialdir=str(Path.home()/'Documents'))
            if path: lab.write_json(path,document); self.status.set('Circuit saved: '+path); self.log('save_circuit',path=path)
        except (ValueError,OSError) as exc: self.error(exc)

    def load_circuit(self):
        try:
            path=filedialog.askopenfilename(parent=self.root,title='Load quantum circuit',filetypes=[('JSON','*.json')],initialdir=str(Path.home()/'Documents'))
            if path:
                document=lab.load(path,BACKEND[self.backend.get()],int(self.registers.get()))
                self.loaded=document; self.demo.set('Imported circuit'); self.changed(); self.document=document
                self.action('reset'); self.status.set('Loaded circuit. Press Run to execute.'); self.log('load_circuit',path=path)
        except (ValueError,OSError) as exc: self.error(exc)

    def export(self):
        try:
            if not self.result: raise ValueError('Run a circuit before exporting')
            path=filedialog.asksaveasfilename(parent=self.root,title='Export quantum result',defaultextension='.json',filetypes=[('Result JSON','*.json')],initialdir=str(Path.home()/'Documents'))
            if path:
                result=dict(self.result)
                if self.comparison: result['comparison']=self.comparison
                lab.write_json(path,result); self.status.set('Result exported: '+path); self.log('export',path=path)
        except (ValueError,OSError) as exc: self.error(exc)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--audit-log',type=Path); args=p.parse_args()
    root=tk.Tk(); QuantumLab(root,args.audit_log); root.mainloop()
if __name__=='__main__': main()
