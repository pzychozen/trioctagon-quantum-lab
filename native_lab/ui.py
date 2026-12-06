"""Separate Tk workspace for actual native state; no quantum state conversion."""
import copy,json,colorsys,time,tkinter as tk
from tkinter import ttk,filedialog,messagebox
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from .network import NativeNetwork,ENDPOINTS,TARGETS,MODES,validate
from .examples import make_example,NAMES
from .core import complex_pairs,from_pairs
from .geometry import VERTICES,CENTRE,EDGES,PORTS,PORT_GEOMETRY,pose,face_markers,FRAMES,observer_shells,observers
from .io import load,save_network,csv_export

BG='#101923';PANEL='#192735';TEXT='#e2edf5';MUTED='#9badbd';TEAL='#54dbb5';ORANGE='#ffbe72'
def phase_color(z):
    rgb=colorsys.hsv_to_rgb((np.angle(z)/(2*np.pi))%1,.62,.98)
    return '#'+''.join(f'{round(c*255):02x}' for c in rgb)

class NativeLab:
    def __init__(self,root):
        self.root=root;root.title('TriOctagon · Native Lab | QK29 experimental');root.geometry('1480x920');root.minsize(1100,720)
        root.configure(bg=BG);self.closed=False;self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='native-step');self.future=None;self.running=False
        self.net=NativeNetwork(make_example());self.selected='K0';self.history_index=-1;self.yaw=-28.;self.pitch=27.;self.zoom=65.;self.pan=np.zeros(2);self.drag=None;self.screen_nodes={};self.render_ms=0.
        style=ttk.Style(root);style.theme_use('clam');style.configure('.',background=PANEL,foreground=TEXT,font=('Segoe UI',10));style.configure('TButton',padding=(9,5));style.configure('TEntry',fieldbackground=BG,foreground=TEXT);style.configure('TCombobox',fieldbackground=BG,foreground=TEXT);style.map('TCombobox',fieldbackground=[('readonly',BG)],foreground=[('readonly',TEXT)]);style.configure('Treeview',background=BG,fieldbackground=BG,foreground=TEXT,rowheight=25);style.map('Treeview',background=[('selected','#31596a')]);style.configure('TNotebook.Tab',padding=(10,6))
        top=ttk.Frame(root,padding=(14,10));top.pack(fill='x');ttk.Label(top,text='NATIVE LAB',font=('Segoe UI',20,'bold'),foreground=TEAL).pack(side='left');ttk.Label(top,text='  Actual Nornweave recurrence · CPU · experimental software communication',foreground=MUTED).pack(side='left')
        toolbar=ttk.Frame(root,padding=(12,0,12,8));toolbar.pack(fill='x');self.example=tk.StringVar(value='Six-gap simultaneous');ttk.Combobox(toolbar,textvariable=self.example,values=NAMES,width=25,state='readonly').pack(side='left')
        for title,fn in [('Open example',self.open_example),('Load',self.load_dialog),('Save network',self.save_dialog),('Export JSON + CSV',self.export_dialog)]:ttk.Button(toolbar,text=title,command=lambda f=fn:self.guard(f)).pack(side='left',padx=3)
        self.body=ttk.Panedwindow(root,orient='horizontal');self.body.pack(fill='both',expand=True,padx=12)
        left=ttk.Frame(self.body);right=ttk.Frame(self.body,width=440);self.body.add(left,weight=3);self.body.add(right,weight=1)
        viewbar=ttk.Frame(left);viewbar.pack(fill='x');self.show_observers=tk.BooleanVar(value=False);self.show_ports=tk.BooleanVar(value=True);self.show_labels=tk.BooleanVar(value=False)
        for label,var in [('Six gap anchors',self.show_ports),('Twelve observers',self.show_observers),('Vertex labels',self.show_labels)]:ttk.Checkbutton(viewbar,text=label,variable=var,command=self.draw).pack(side='left',padx=3)
        ttk.Button(viewbar,text='Frame all',command=self.frame_all).pack(side='right')
        self.canvas=tk.Canvas(left,bg=BG,highlightthickness=0);self.canvas.pack(fill='both',expand=True,pady=6);self.canvas.bind('<Configure>',lambda e:self.draw())
        self.canvas.bind('<Button-1>',self.select_canvas)
        for b in (2,3):self.canvas.bind(f'<Button-{b}>',lambda e,b=b:self.start_drag(e,b));self.canvas.bind(f'<B{b}-Motion>',self.camera_drag)
        self.canvas.bind('<MouseWheel>',self.wheel)
        ttk.Label(left,text='Right-drag orbit · Middle-drag pan · Wheel zoom · Click a shell to inspect\nThree colored markers = decoded A / B / C face states. Their positions are readouts, not independent particles.',foreground=MUTED).pack(anchor='w')
        control=ttk.Frame(left,padding=(0,8));control.pack(fill='x');self.run_button=ttk.Button(control,text='Run / Continue',command=self.run);self.run_button.pack(side='left')
        for title,fn in [('Pause',self.pause),('Step',self.step),('Reset',lambda:self.guard(self.reset))]:ttk.Button(control,text=title,command=fn).pack(side='left',padx=4)
        self.speed=tk.StringVar(value='120');ttk.Label(control,text='Display interval ms').pack(side='left',padx=5);ttk.Entry(control,textvariable=self.speed,width=6).pack(side='left');self.tick_label=tk.StringVar();ttk.Label(control,textvariable=self.tick_label,foreground=TEAL).pack(side='right')
        self.timeline=ttk.Scale(left,from_=0,to=1,command=self.seek);self.timeline.pack(fill='x');ttk.Label(left,text='History scrubber (pause first). Export keeps raw numerical precision and wire bytes.',foreground=MUTED).pack(anchor='w',pady=(3,8))
        row=ttk.Frame(right);row.pack(fill='x',pady=(0,7));self.node=tk.StringVar(value='K0');self.node_box=ttk.Combobox(row,textvariable=self.node,state='readonly',width=10);self.node_box.pack(side='left');self.node_box.bind('<<ComboboxSelected>>',lambda e:self.choose(self.node.get()))
        for title,fn in [('+',self.add_node),('Duplicate',self.duplicate_node),('Delete',self.delete_node)]:ttk.Button(row,text=title,command=lambda f=fn:self.guard(f)).pack(side='left',padx=2)
        tabs=ttk.Notebook(right);tabs.pack(fill='both',expand=True);self.tabs=tabs;self.pages={}
        for name in ('State','Connect','Input','History'):
            p=ttk.Frame(tabs,padding=10);tabs.add(p,text=name);self.pages[name]=p
        self.build_state();self.build_connect();self.build_input();self.build_history()
        self.status=tk.StringVar(value='Ready. Separate native mode; original Quantum Lab v0.1 remains unchanged.');ttk.Label(root,textvariable=self.status,foreground=MUTED,padding=(12,8),wraplength=1400).pack(fill='x')
        self.root.protocol('WM_DELETE_WINDOW',self.close);self.root.after(100,self.frame_all);self.refresh()

    def label(self,parent,text):ttk.Label(parent,text=text,foreground=MUTED,wraplength=400).pack(anchor='w',pady=(7,3))
    def field(self,parent,title,default,values=None,width=29):
        row=ttk.Frame(parent);row.pack(fill='x',pady=3);ttk.Label(row,text=title,width=17).pack(side='left');v=tk.StringVar(value=default)
        widget=ttk.Combobox(row,textvariable=v,values=values,state='readonly',width=width) if values is not None else ttk.Entry(row,textvariable=v,width=width)
        widget.pack(side='left',fill='x',expand=True);return v,widget
    def build_state(self):
        p=self.pages['State'];self.label(p,'Layout only — positions and rotations do not change the native trajectory.')
        self.xyz,_=self.field(p,'Position x,y,z','0,0,0');self.rot,_=self.field(p,'Rotation degrees','0,0,0');ttk.Button(p,text='Apply pose (keep current state)',command=lambda:self.guard(self.apply_pose)).pack(fill='x',pady=5)
        self.label(p,'Sending cap policies; selection is advanced after dispatch. Chirality uses native component Cz, |Cz| ≤ 1e−12 holds.')
        self.top_mode,_=self.field(p,'Upper policy','all',MODES);self.top_port,_=self.field(p,'Upper start','top.g0',tuple(x for x in PORTS if x.startswith('top')))
        self.bottom_mode,_=self.field(p,'Lower policy','all',MODES);self.bottom_port,_=self.field(p,'Lower start','bottom.g0',tuple(x for x in PORTS if x.startswith('bottom')))
        self.alpha,_=self.field(p,'Host coupling α','0.15');ttk.Button(p,text='Apply policies / coupling + reset',command=lambda:self.guard(self.apply_policies)).pack(fill='x',pady=5)
        self.state_text=tk.Text(p,bg=BG,fg=TEXT,insertbackground=TEXT,relief='flat',font=('Consolas',10),width=44,height=15,wrap='none');self.state_text.pack(fill='both',expand=True,pady=8)
    def build_connect(self):
        p=self.pages['Connect'];self.label(p,'Directed external numerical messages. Core and Basic differ in attachment view only; Gap can apply a source-port policy. Reciprocal means two explicit directed links.')
        self.src,self.src_box=self.field(p,'From kernel','K0',[]);self.dst,self.dst_box=self.field(p,'To kernel','K1',[])
        self.src_ep,_=self.field(p,'From endpoint','Omega',ENDPOINTS);self.dst_ep,_=self.field(p,'To endpoint','Omega',TARGETS)
        self.kind,_=self.field(p,'Attachment','Gap',('Basic','Core','Gap'));self.src_port,_=self.field(p,'Sending gap','top.g0',tuple(PORTS));self.dst_port,_=self.field(p,'Receiving gap','bottom.g0',tuple(PORTS))
        self.codec,_=self.field(p,'Message codec','continuous',('continuous','phase12','relative12','ternary'));self.weight,_=self.field(p,'Relative weight','1')
        self.reciprocal=tk.BooleanVar(value=False);ttk.Checkbutton(p,text='Also add reverse link',variable=self.reciprocal).pack(anchor='w')
        ttk.Button(p,text='Add connection + reset',command=lambda:self.guard(self.add_link)).pack(fill='x',pady=5)
        self.link_list=tk.Listbox(p,bg=BG,fg=TEXT,selectbackground='#31596a',height=7,font=('Consolas',9));self.link_list.pack(fill='both',expand=True)
        ttk.Button(p,text='Remove selected connection + reset',command=lambda:self.guard(self.remove_link)).pack(fill='x',pady=5)
    def build_input(self):
        p=self.pages['Input'];self.label(p,'Inject at the next step into the selected kernel. Full Ω accepts three [real,imag] pairs; A/B/C accepts one pair. Observation preparation accepts a numerical vector and uses the original 60/40 blend.')
        self.input_ep,_=self.field(p,'Endpoint','Omega',TARGETS);self.input_mode,_=self.field(p,'Preparation','direct',('direct','observation60_40'));self.strength,_=self.field(p,'Direct strength','0.4')
        self.input_text=tk.Text(p,height=5,bg=BG,fg=TEXT,insertbackground=TEXT,font=('Consolas',11),wrap='word');self.input_text.pack(fill='x',pady=8);self.input_text.insert('1.0','[[0.7,0.1],[-0.2,0.5],[0.3,-0.4]]')
        ttk.Button(p,text='Schedule input at next step',command=lambda:self.guard(self.inject)).pack(fill='x')
        self.label(p,'Input and network messages are norm-bounded (default 2). All sends use the same old snapshot; scheduled input is applied before incoming-message mixing. No text, memory databases or character services are loaded.')
        self.label(p,'Native recurrence, phase synchronization, unequal constant-derived rates and geometric clock remain intact. There is no quantum-state normalization, quantum register, reciprocal-history extension or GPU execution in this mode.')
    def build_history(self):
        p=self.pages['History'];self.label(p,'Selected node: triad coherence (teal) and |chirality| (amber). Diagnostic curves have independent display scaling; raw values are in exports.')
        self.history_canvas=tk.Canvas(p,bg=BG,height=140,highlightthickness=0);self.history_canvas.pack(fill='x',pady=8)
        self.history_text=tk.Text(p,bg=BG,fg=TEXT,relief='flat',font=('Consolas',9),width=44,wrap='word');self.history_text.pack(fill='both',expand=True)
    def idle(self):
        if self.future is not None:raise ValueError('Pause and wait for the current step to finish before editing or exporting')
        self.running=False
    def guard(self,fn):
        try:return fn()
        except Exception as exc:self.status.set(str(exc));messagebox.showerror('Native Lab',str(exc),parent=self.root)
    def install(self,net):
        self.idle();self.net=net;self.selected=self.selected if self.selected in net.nodes else next(iter(net.nodes));self.history_index=-1;self.refresh();self.frame_all()
    def open_example(self):self.install(NativeNetwork(make_example(self.example.get())));self.status.set('Loaded example with independent persistent native states.')
    def reset(self):self.install(NativeNetwork(self.net.doc));self.status.set('Reset to declared initial conditions; saved files are unchanged.')
    def choose(self,node):self.selected=node;self.node.set(node);self.refresh()
    def add_node(self):
        self.idle();d=copy.deepcopy(self.net.doc);i=0
        while f'K{i}' in self.net.nodes:i+=1
        n=copy.deepcopy(d['nodes'][0]);n.update(id=f'K{i}',position=[float(i)*1.5,0.,0.],rotation=[0.,0.,0.],policies={});d['nodes'].append(n);self.selected=n['id'];self.install(NativeNetwork(d))
    def duplicate_node(self):
        self.idle();d=copy.deepcopy(self.net.doc);n=copy.deepcopy(next(n for n in d['nodes'] if n['id']==self.selected));i=0
        while f'K{i}' in self.net.nodes:i+=1
        n['id']=f'K{i}';n['position'][0]+=1.6;d['nodes'].append(n);self.selected=n['id'];self.install(NativeNetwork(d));self.status.set('Duplicated initial configuration, not evolving state; network reset explicitly.')
    def delete_node(self):
        self.idle();d=copy.deepcopy(self.net.doc);d['nodes']=[n for n in d['nodes'] if n['id']!=self.selected];d['links']=[e for e in d['links'] if self.selected not in (e['source'],e['target'])];d['inputs']=[e for e in d['inputs'] if e['node']!=self.selected];self.install(NativeNetwork(d))
    def apply_pose(self):
        self.idle();d=copy.deepcopy(self.net.doc);n=next(n for n in d['nodes'] if n['id']==self.selected);n['position']=[float(x) for x in self.xyz.get().split(',')];n['rotation']=[float(x) for x in self.rot.get().split(',')];self.net.doc=validate(d);self.draw();self.status.set('Pose updated. Complete computational state and clock preserved.')
    def apply_policies(self):
        self.idle();d=copy.deepcopy(self.net.doc);n=next(n for n in d['nodes'] if n['id']==self.selected)
        n['policies']={cap:dict(mode=mode.get(),initial=port.get(),component=2,zero_tolerance=1e-12) for cap,mode,port in [('top',self.top_mode,self.top_port),('bottom',self.bottom_mode,self.bottom_port)]};d['settings']['coupling']=float(self.alpha.get());self.install(NativeNetwork(d))
    def add_link(self):
        self.idle();d=copy.deepcopy(self.net.doc)
        e=dict(source=self.src.get(),target=self.dst.get(),kind=self.kind.get(),source_endpoint=self.src_ep.get(),target_endpoint=self.dst_ep.get(),source_port=self.src_port.get(),target_port=self.dst_port.get(),codec=self.codec.get(),weight=float(self.weight.get()),enabled=True)
        edges=[e]
        if self.reciprocal.get():
            reverse=copy.deepcopy(e)
            for a,b in [('source','target'),('source_endpoint','target_endpoint'),('source_port','target_port')]:reverse[a],reverse[b]=reverse[b],reverse[a]
            edges.append(reverse)
        for e in edges:
            i=0
            while f'L{i}' in {x['id'] for x in d['links']}:i+=1
            e['id']=f'L{i}';d['links'].append(e)
        self.install(NativeNetwork(d))
    def remove_link(self):
        self.idle();selection=self.link_list.curselection()
        if not selection:raise ValueError('Select a connection first')
        d=copy.deepcopy(self.net.doc);d['links'].pop(selection[0]);self.install(NativeNetwork(d))
    def inject(self):
        self.idle();d=copy.deepcopy(self.net.doc);event=dict(tick=self.net.tick,node=self.selected,endpoint=self.input_ep.get(),mode=self.input_mode.get(),strength=float(self.strength.get()),values=json.loads(self.input_text.get('1.0','end')));d['inputs'].append(event);self.net.doc=validate(d);self.status.set(f'Queued numerical input for {self.selected} at tick {self.net.tick}. Press Step or Run.')
    def save_dialog(self):
        self.idle();p=filedialog.asksaveasfilename(parent=self.root,defaultextension='.json',initialfile='native-network.json',filetypes=[('Native JSON','*.json')])
        if p:save_network(self.net,p);self.status.set('Saved architecture and initial preparation: '+p)
    def load_dialog(self):
        self.idle();p=filedialog.askopenfilename(parent=self.root,filetypes=[('Native JSON','*.json')])
        if p:self.install(load(p));self.status.set('Loaded. Experiments/checkpoints continue exact native state; network files start from initial preparation.')
    def export_dialog(self):
        self.idle();p=filedialog.asksaveasfilename(parent=self.root,defaultextension='.json',initialfile='native-experiment.json',filetypes=[('Native JSON','*.json')])
        if p:self.net.export(p);csv_export(self.net,str(Path(p).with_suffix('.csv')));self.status.set('Exported full chronological experiment, continuation checkpoint and compact CSV.')
    def run(self):
        self.running=True
        if self.future is None:self.submit()
    def pause(self):self.running=False;self.status.set('Paused after the in-flight native update, if any. Continue retains all native state.')
    def step(self):
        self.running=False
        if self.future is None:self.submit()
    def submit(self):
        if self.closed or self.future is not None:return
        self.future=self.pool.submit(self.net.step);self.root.after(10,self.poll)
    def poll(self):
        if self.closed:return
        if not self.future.done():self.root.after(10,self.poll);return
        try:self.future.result()
        except Exception as exc:self.running=False;self.status.set('Stopped without partial state commit: '+str(exc))
        finally:self.future=None
        self.history_index=-1;self.refresh(state_only=True)
        if self.running:
            try:delay=max(20,min(3000,int(self.speed.get())))
            except ValueError:delay=120
            self.root.after(delay,lambda:self.submit() if self.running else None)
    def seek(self,value):
        if self.running or self.future is not None:return
        self.history_index=min(len(self.net.records)-1,max(0,int(float(value))));self.refresh(state_only=True,update_slider=False)
    def record(self):return self.net.records[self.history_index]
    def refresh(self,state_only=False,update_slider=True):
        if not hasattr(self,'state_text'):return
        if not state_only:
            ids=list(self.net.nodes);self.node_box['values']=ids;self.node.set(self.selected)
            for box,var in [(self.src_box,self.src),(self.dst_box,self.dst)]:
                box['values']=ids
                if var.get() not in ids:var.set(ids[0])
            n=next(n for n in self.net.doc['nodes'] if n['id']==self.selected);self.xyz.set(','.join(f'{v:g}' for v in n.get('position',[0,0,0])));self.rot.set(','.join(f'{v:g}' for v in n.get('rotation',[0,0,0])));self.alpha.set(str(self.net.doc['settings'].get('coupling',.15)))
            for cap,mode,port in [('top',self.top_mode,self.top_port),('bottom',self.bottom_mode,self.bottom_port)]:p=n.get('policies',{}).get(cap,{});mode.set(p.get('mode','all'));port.set(p.get('initial',cap+'.g0'))
            self.link_list.delete(0,'end')
            for e in self.net.doc['links']:self.link_list.insert('end',f"{e['id']} {e['source']}→{e['target']} {e['kind']} {e.get('codec','continuous')}")
        r=self.record();s=r['states'][self.selected];d=r['diagnostics'][self.selected]
        lines=[f"{self.selected}  |  native update {s['step']}  time {s['t']:.6g}",f"clock {s['phi_index']}/12   cycle {s['cycle_stage']}   identity {s['identity_state']}",f"κ {d['kappa']:.7f}   coherence {d['triad_coherence']:.7f}",'']
        for label,v in zip('ABC',s['Omega']):lines.append(f'{label}  {v[0]:+.8f} {v[1]:+.8f}i')
        lines+=[f"z  {s['z']:+.8f}"]
        for key in ('Z_macro','Z_chiral','Z_vec'):lines.append(key+'\n  '+'  '.join(f'{v:+.6f}' for v in s[key]))
        self.put(self.state_text,'\n'.join(lines));self.tick_label.set(f"tick {r['tick']} / {self.net.tick}   ·   {len(self.net.nodes)} kernels")
        if update_slider:self.timeline.configure(to=max(1,len(self.net.records)-1));self.timeline.set(len(self.net.records)-1)
        self.draw_history();self.draw()
    def put(self,widget,text):widget.configure(state='normal');widget.delete('1.0','end');widget.insert('1.0',text);widget.configure(state='disabled')
    def frame_all(self):
        pts=[]
        for n in self.net.doc['nodes']:
            local=np.concatenate([VERTICES-CENTRE,face_markers(from_pairs(self.record()['states'][n['id']]['Omega']))-CENTRE])
            if self.show_observers.get() and n['id']==self.selected:local=np.concatenate([local,(observer_shells()-CENTRE).reshape(-1,3)])
            pts.extend(local@pose(n.get('rotation',[0,0,0])).T+np.array(n['position']))
        view=np.array(pts)@self.view().T;low=view.min(axis=0);high=view.max(axis=0);span=np.maximum(high-low,.5)
        self.zoom=max(5,min((max(self.canvas.winfo_width(),300)-100)/span[0],(max(self.canvas.winfo_height(),300)-160)/span[2]));center=(low+high)/2;self.pan=np.array([-center[0],center[2]])*self.zoom;self.draw()
    def view(self):return pose([self.pitch,0,self.yaw])
    def project(self,points):
        p=np.asarray(points)@self.view().T;return np.column_stack([self.canvas.winfo_width()/2+self.pan[0]+self.zoom*p[:,0],self.canvas.winfo_height()/2+self.pan[1]-self.zoom*p[:,2]])
    def start_drag(self,e,button):self.drag=(e.x,e.y,button)
    def camera_drag(self,e):
        if not self.drag:return
        x,y,b=self.drag;dx,dy=e.x-x,e.y-y
        if b==3:self.yaw+=dx*.5;self.pitch=np.clip(self.pitch+dy*.5,-85,85)
        else:self.pan+=np.array([dx,dy])
        self.drag=(e.x,e.y,b);self.draw()
    def wheel(self,e):self.zoom=np.clip(self.zoom*(1.12 if e.delta>0 else 1/1.12),5,400);self.draw()
    def select_canvas(self,e):
        if not self.screen_nodes:return
        key=min(self.screen_nodes,key=lambda k:np.linalg.norm(self.screen_nodes[k]-[e.x,e.y]));self.choose(key)
    def draw(self):
        if not hasattr(self,'canvas') or self.future is not None:return
        started=time.perf_counter();c=self.canvas;c.delete('all');r=self.record();nodes={n['id']:n for n in self.net.doc['nodes']};active={m['link'] for m in r['messages']};self.screen_nodes={}
        def transform(n,pts):return np.asarray(pts)@pose(n.get('rotation',[0,0,0])).T+np.array(n.get('position',[0,0,0]))
        def attachment(n,e,side):
            if e['kind']=='Gap':v=PORT_GEOMETRY['anchors'][e[side+'_port']]
            elif e['kind']=='Core' and e.get(side+'_endpoint') in ('A','B','C'):
                k=('A','B','C').index(e[side+'_endpoint']);v=face_markers(from_pairs(r['states'][n['id']]['Omega']))[k]-CENTRE
            else:v=np.zeros(3)
            return transform(n,[v])[0]
        for e in self.net.doc['links']:
            points=self.project([attachment(nodes[e['source']],e,'source'),attachment(nodes[e['target']],e,'target')]);c.create_line(*points.ravel(),fill=TEAL if e['id'] in active else '#425665',width=2 if e['id'] in active else 1,arrow='last',dash=(4,3) if e['kind']=='Basic' else ())
        order=sorted(nodes,key=lambda k:(np.array(nodes[k]['position'])@self.view().T)[1])
        for key in order:
            n=nodes[key];center=self.project([n['position']])[0];self.screen_nodes[key]=center;pts=self.project(transform(n,VERTICES-CENTRE));selected=key==self.selected
            for a,b in EDGES:c.create_line(*pts[a],*pts[b],fill='#91aabd' if selected else '#486176',width=1.6 if selected else 1)
            if self.show_labels.get():
                for i,p in enumerate(pts):c.create_text(*p,text=str(i),fill=MUTED,font=('Segoe UI',7))
            if self.show_ports.get():
                for name,anchor in PORT_GEOMETRY['anchors'].items():
                    p=self.project(transform(n,[anchor]))[0];color=ORANGE if name.startswith('top') else '#a596ed';c.create_oval(p[0]-2.6,p[1]-2.6,p[0]+2.6,p[1]+2.6,fill=color,outline='')
            omega=from_pairs(r['states'][key]['Omega']);markers=self.project(transform(n,face_markers(omega)-CENTRE));centres=self.project(transform(n,FRAMES.centres-CENTRE))
            for j,(a,b,z) in enumerate(zip(centres,markers,omega)):
                color=phase_color(z);c.create_line(*a,*b,fill=color,width=2);radius=4 if selected else 3;c.create_oval(b[0]-radius,b[1]-radius,b[0]+radius,b[1]+radius,fill=color,outline=TEXT if selected else color)
                if selected:c.create_text(b[0]+8,b[1]-9,text='ABC'[j],fill=color,font=('Segoe UI',9,'bold'))
            c.create_text(center[0],center[1]+self.zoom*.88,text=key+(' · selected' if selected else ''),fill=TEAL if selected else TEXT,font=('Segoe UI',10,'bold'))
            if self.show_observers.get() and selected:
                from .core import NativeKernel
                snap=NativeKernel(params=self.net.nodes[key].checkpoint()['parameters'],dt=self.net.nodes[key].dt,state=r['states'][key]);values=observers(snap)
                for j,shell in enumerate(observer_shells()):
                    v=self.project(transform(n,shell-CENTRE));color='#526c7e'
                    for a,b in EDGES:c.create_line(*v[a],*v[b],fill=color)
                    p=v.mean(axis=0);c.create_text(p[0],p[1],text=f"O{j}\n{values[j,9]:+.3f}",fill=ORANGE,font=('Segoe UI',8))
        c.create_text(16,16,anchor='nw',text='NORNWEAVE NATIVE MODE\nStatic inherited shells · derived face markers · explicit software messages',fill=MUTED,font=('Segoe UI',10))
        c.create_text(16,c.winfo_height()-18,anchor='sw',text=f"Stored: {self.net.record_bytes/1024:.1f} KiB   |   Wire: {self.net.wire_bits:,} bits   |   Last compute: {r['execution_seconds']*1000:.2f} ms   |   Record: {r['observation_seconds']*1000:.2f} ms",fill=TEXT,font=('Segoe UI',9))
        self.render_ms=(time.perf_counter()-started)*1000
    def draw_history(self):
        c=self.history_canvas;c.delete('all');w=max(c.winfo_width(),300);h=140;rows=self.net.records
        curves=[([x['diagnostics'][self.selected]['triad_coherence'] for x in rows],TEAL),([np.linalg.norm(x['states'][self.selected]['Z_chiral']) for x in rows],ORANGE)]
        for values,color in curves:
            if len(values)>1:
                scale=max(max(abs(x) for x in values),1e-12);points=[(8+(w-16)*i/max(1,len(values)-1),h-12-(h-25)*v/scale) for i,v in enumerate(values)];c.create_line(*np.array(points).ravel(),fill=color,width=2)
        r=self.record();lines=[f"Snapshot tick {r['tick']}",f"Execution total: {self.net.execution_seconds:.6f} s",f"Recording total: {self.net.observation_seconds:.6f} s",f"Previous redraw: {self.render_ms:.2f} ms",f"Payload + headers: {r['cumulative_wire_bits']:,} bits",'']
        for m in r['messages']:lines.append(f"{m['link']} {m['source']} → {m['target']}\n {m['source_endpoint']} → {m['target_endpoint']}\n {m['codec']} {m['total_wire_bits']} bits; error {m['reconstruction_error']:.4g}")
        for d in r['routing_decisions']:lines.append(f"{d['node']} {d['cap']}: {d['selected_port']}\n {d['mode']} Cz={d['scalar']:+.5g} sign={d['sign']}")
        self.put(self.history_text,'\n'.join(lines))
    def close(self):
        self.running=False;self.closed=True;self.pool.shutdown(wait=True,cancel_futures=True);self.root.destroy()

def main():
    root=tk.Tk();NativeLab(root);root.mainloop()
if __name__=='__main__':main()
