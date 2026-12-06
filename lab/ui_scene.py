"""3D construction workspace; scene transforms never operate on quantum states."""
import copy,json,math,tkinter as tk
from pathlib import Path
from tkinter import ttk,filedialog,messagebox
import numpy as np
from .ui_network import NetworkLab,COLORS
from .network import Link,NetworkDocument,LOGICAL,GEOMETRIC
from .scene import SceneDocument,spatial_layout,rotation_matrix
from .engine import ROOT,rt
from .view import BG,TEXT,MUTED,TEAL,ORANGE


class NetworkSceneLab(NetworkLab):
    def __init__(self,root):
        self.selection=[0];self.undo_stack=[];self.camera_drag=None;self.run_export_path=None;self.spatial_revision=0
        self.xyz=np.array(json.loads((ROOT/'lab/coordinates.json').read_text())['vertices']);self.xyz-=self.xyz.mean(axis=0)
        self.mesh=rt.geometry().data['edges'];self.gaps=[r['pair'] for r in json.loads((ROOT/'accepted_qk20/authority/CONNECTION_LEDGER.json').read_text())['rows'] if r['category']=='original_reference_gap_connector']
        super().__init__(root)
        root.title('TriOctagon Quantum Lab — 3D Network Workspace')
        root.minsize(1000,650)
        self.install_run_export()
        self.frame_job=self.root.after(150,self.frame_camera)

    def build_network(self):
        p=self.pages['Network'];row=ttk.Frame(p);row.pack(fill='x')
        for title,fn in [('+ Module',self.add_module),('Duplicate',self.duplicate_selected),('Delete',self.delete_selected),('Undo',self.undo),('Frame all',self.frame_camera)]:ttk.Button(row,text=title,command=fn).pack(side='left',padx=(0,4))
        self.arrangement=tk.StringVar(value='Linear');ttk.Combobox(row,textvariable=self.arrangement,values=('Linear','Triangular','Ring'),state='readonly',width=10).pack(side='left',padx=4)
        ttk.Button(row,text='Arrange',command=self.arrange).pack(side='left');ttk.Button(row,text='Connect pattern',command=self.connect_pattern).pack(side='left',padx=4)
        row=ttk.Frame(p);row.pack(fill='x',pady=5)
        self.edit_mode=tk.StringVar(value='Select / move');ttk.Combobox(row,textvariable=self.edit_mode,values=('Select / move','Rotate','Toggle quantum','Toggle classical'),state='readonly',width=17).pack(side='left')
        self.link_rule=tk.StringVar(value='fixed');self.delay=tk.StringVar(value='2');self.speed=tk.StringVar(value='1')
        ttk.Label(row,text='Classical rule').pack(side='left',padx=7);ttk.Combobox(row,textvariable=self.link_rule,values=('fixed','distance/speed'),state='readonly',width=16).pack(side='left')
        for title,var in [('Delay',self.delay),('Speed',self.speed)]:ttk.Label(row,text=title).pack(side='left',padx=5);ttk.Entry(row,textvariable=var,width=5).pack(side='left')
        ttk.Button(row,text='Set selected link',command=self.configure_selected_link).pack(side='left',padx=5)
        self.network_action_row=row
        ttk.Label(p,text='Left: select / move / rotate · Ctrl-click: multi-select · Right-drag: orbit · Middle-drag: pan · Wheel: zoom. Solid teal = quantum; dashed orange = directed classical. Spatial edits never change the recorded quantum state.',foreground=MUTED,wraplength=1080,font=('Segoe UI',9)).pack(anchor='w',pady=4)
        body=ttk.Frame(p);body.pack(fill='both',expand=True)
        inspector=ttk.Frame(body,width=235);inspector.pack(side='right',fill='y',padx=(12,0));inspector.pack_propagate(False)
        self.canvas=tk.Canvas(body,bg=BG,highlightthickness=0,height=390);self.canvas.pack(side='left',fill='both',expand=True)
        self.canvas.bind('<Configure>',lambda e:self.draw_network());self.canvas.bind('<Button-1>',self.canvas_down);self.canvas.bind('<B1-Motion>',self.canvas_drag);self.canvas.bind('<ButtonRelease-1>',self.canvas_up)
        for button in (2,3):
            self.canvas.bind(f'<Button-{button}>',lambda e,b=button:self.camera_start(e,b));self.canvas.bind(f'<B{button}-Motion>',self.camera_motion);self.canvas.bind(f'<ButtonRelease-{button}>',lambda e:setattr(self,'camera_drag',None))
        self.canvas.bind('<MouseWheel>',self.wheel)
        for key,dx,dy in [('Left',-5,0),('Right',5,0),('Up',0,-5),('Down',0,5)]:
            self.canvas.bind('<'+key+'>',lambda e,x=dx,y=dy:self.orbit_keys(x,y))
        self.node_title=tk.StringVar();ttk.Label(inspector,textvariable=self.node_title,foreground=TEAL,font=('Segoe UI',11,'bold'),wraplength=235).pack(anchor='w',pady=(4,7))
        self.transform_vars={k:tk.StringVar(value='0') for k in ('x','y','z','rx','ry','rz')}
        for label,keys in [('Position (layout units)',('x','y','z')),('Rotation (degrees)',('rx','ry','rz'))]:
            ttk.Label(inspector,text=label,foreground=MUTED).pack(anchor='w');row=ttk.Frame(inspector);row.pack(fill='x',pady=3)
            for key in keys:ttk.Label(row,text=key.upper().removeprefix('R')).pack(side='left');ttk.Entry(row,textvariable=self.transform_vars[key],width=6).pack(side='left',padx=(2,5))
        ttk.Button(inspector,text='Apply position / rotation',command=self.apply_transform).pack(fill='x',pady=4)
        self.node_theta=tk.StringVar(value='0');self.node_phi=tk.StringVar(value='0')
        ttk.Label(inspector,text='Initial pure state (next reset)',foreground=MUTED).pack(anchor='w',pady=(7,2));row=ttk.Frame(inspector);row.pack(fill='x')
        for label,var in [('θ/π',self.node_theta),('φ/π',self.node_phi)]:ttk.Label(row,text=label).pack(side='left');ttk.Entry(row,textvariable=var,width=7).pack(side='left',padx=5)
        ttk.Button(inspector,text='Set node preparation',command=self.set_node_state).pack(fill='x',pady=4)
        self.distance_target=tk.StringVar(value='1');self.distance_value=tk.StringVar(value='3')
        row=ttk.Frame(inspector);row.pack(fill='x',pady=(7,0));ttk.Label(row,text='Distance to Q').pack(side='left');ttk.Entry(row,textvariable=self.distance_target,width=3).pack(side='left',padx=4);ttk.Entry(row,textvariable=self.distance_value,width=7).pack(side='left')
        ttk.Button(inspector,text='Set distance (move selected)',command=self.set_distance).pack(fill='x',pady=4)
        self.distance_note=tk.StringVar();ttk.Label(inspector,textvariable=self.distance_note,foreground=MUTED,wraplength=230,font=('Segoe UI',9)).pack(anchor='w')
        self.group_name=tk.StringVar(value='Group 1');self.group_parent=tk.StringVar(value='')
        groups=ttk.Frame(self.tabs,padding=14);self.pages['Groups']=groups;self.tabs.add(groups,text='Groups')
        ttk.Label(groups,text='Organize the architecture',font=('Segoe UI',16,'bold')).pack(anchor='w',pady=8)
        ttk.Label(groups,text='Ctrl-click modules in the 3D view, then assign them here. Parent groups form a named hierarchy for future subnetworks; they do not factorize the quantum state or create separate execution domains.',foreground=MUTED,wraplength=1000).pack(anchor='w',pady=8)
        row=ttk.Frame(groups);row.pack(fill='x',pady=10)
        for label,var in [('Group name',self.group_name),('Parent name (optional)',self.group_parent)]:ttk.Label(row,text=label).pack(side='left',padx=6);ttk.Entry(row,textvariable=var,width=22).pack(side='left')
        ttk.Button(row,text='Assign selected modules',command=self.assign_group).pack(side='left',padx=10)
        self.group_table=self.table(groups,('Group','Stable ID','Parent ID','Members'),9)
        self.local_table=self.table(p,('Module','P(0)','P(1)','P(E)','X','Y','Z','Purity','Code mass'),3)
        for col in self.local_table['columns']:self.local_table.column(col,width=100,minwidth=40)
        self.local_table.bind('<<TreeviewSelect>>',self.select_local)

    def apply_document(self,doc):
        doc=SceneDocument.from_network(doc)
        if hasattr(self,'backend'):self.backend.set(doc.execution_backend)
        self.selection=[min(self.selected,doc.qubits-1)]
        super().apply_document(doc)
        self.refresh_inspector()
    def apply_settings(self):
        self.doc.execution_backend=self.backend.get();super().apply_settings()
    def reset(self):
        self.doc.execution_backend=self.backend.get();self.run_export_path=None
        super().reset()
        if self.doc.qubits>6:self.scope.set(f'{self.doc.qubits} modules in workspace\nEditable / saveable; too large to execute. No partial simulation.')
    def remember(self):
        self.undo_stack.append(copy.deepcopy(self.doc));self.undo_stack=self.undo_stack[-30:]
    def spatial_commit(self,doc,record_undo=True):
        doc.validate()
        if record_undo:self.remember()
        self.doc=doc;self.spatial_revision+=1;self.draw_network();self.refresh_inspector()
        self.status.set('Spatial/group edit only: quantum state and recording unchanged. Execution uses the layout frozen at reset; current layout is exported separately.')
    def undo(self):
        if not self.undo_stack:return
        previous=self.undo_stack.pop()
        current=copy.deepcopy(self.doc);previous_physics=copy.deepcopy(previous)
        for field in ('positions','rotations','camera','groups','arrangement'):
            setattr(current,field,copy.deepcopy(getattr(previous,field)))
        if current==previous:self.spatial_commit(previous,False)
        else:self.apply_document(previous)
    def add_module(self):
        try:
            d=copy.deepcopy(self.doc);self.remember();q=self.selected;d.duplicate_node(q);new=d.node_ids[-1];d.initial_states[new]=dict(theta_pi=0.,phi_pi=0.);d.rotations[-1]=[0.,0.,0.]
            self.selected=d.qubits-1;self.apply_document(d);self.frame_camera()
        except (ValueError,IndexError) as exc:self.fail(exc)
    def duplicate_selected(self):
        try:
            d=copy.deepcopy(self.doc);d.duplicate_node(self.selected);self.remember();self.selected=d.qubits-1;self.apply_document(d)
            self.status.set('Duplicated configuration and initial preparation only. No unknown joint quantum state was cloned; execution was reset.')
        except ValueError as exc:self.fail(exc)
    def delete_selected(self):
        try:
            d=copy.deepcopy(self.doc);before=len(d.gates);d.delete_nodes(self.selection);self.remember();self.selected=0;self.apply_document(d)
            self.status.set(f'Deleted selected modules and attached links; removed {before-len(d.gates)} dependent schedule operations. Undo is available. Execution reset.')
        except (ValueError,KeyError) as exc:self.fail(exc)
    def remove_module(self):self.delete_selected()
    def arrange(self):
        d=copy.deepcopy(self.doc);d.arrangement=self.arrangement.get();d.positions=spatial_layout(d.qubits,d.arrangement);self.spatial_commit(d);self.frame_camera()
    def connect_pattern(self):
        try:
            d=copy.deepcopy(self.doc);n=d.qubits;edges=[[q,q+1] for q in range(n-1)]
            if self.arrangement.get()!='Linear' and n>2:edges.append([n-1,0])
            d.quantum_links=edges;d.classical_links=[Link(a,b,float(self.delay.get()),self.link_rule.get(),float(self.speed.get())) for x,y in edges for a,b in ((x,y),(y,x))]
            from .network_interfaces import communication_delay
            for link in d.classical_links:communication_delay(link,d.positions)
            d.validate();self.remember();self.apply_document(d)
        except ValueError as exc:self.fail(exc)
    def configure_selected_link(self):
        try:
            if len(self.selection)!=2:raise ValueError('Ctrl-click two modules in source → target order first.')
            a,b=self.selection;d=copy.deepcopy(self.doc);match=next((x for x in d.classical_links if (x.source,x.target)==(a,b)),None)
            link=Link(a,b,float(self.delay.get()),self.link_rule.get(),float(self.speed.get()))
            from .network_interfaces import communication_delay
            communication_delay(link,d.positions)
            if match:d.classical_links.remove(match)
            d.classical_links.append(link);self.remember();self.apply_document(d)
        except ValueError as exc:self.fail(exc)
    def toggle_link(self,a,b):
        if a==b:return
        try:
            d=copy.deepcopy(self.doc)
            if self.edit_mode.get()=='Toggle quantum':
                match=next((x for x in d.quantum_links if set(x)=={a,b}),None)
                if match is None:d.quantum_links.append([a,b])
                else:d.quantum_links.remove(match)
            else:
                match=next((x for x in d.classical_links if (x.source,x.target)==(a,b)),None)
                if match:d.classical_links.remove(match)
                else:
                    link=Link(a,b,float(self.delay.get()),self.link_rule.get(),float(self.speed.get()))
                    from .network_interfaces import communication_delay
                    communication_delay(link,d.positions);d.classical_links.append(link)
            d.validate();self.remember();self.apply_document(d)
        except ValueError as exc:self.fail(exc)
    def apply_transform(self):
        try:
            d=copy.deepcopy(self.doc);d.positions[self.selected]=[float(self.transform_vars[k].get()) for k in ('x','y','z')];d.rotations[self.selected]=[float(self.transform_vars[k].get()) for k in ('rx','ry','rz')];self.spatial_commit(d)
        except ValueError as exc:self.status.set('Invalid spatial edit: '+str(exc))
    def set_distance(self):
        try:
            other=int(self.distance_target.get());distance=float(self.distance_value.get())
            if other==self.selected or not 0<=other<self.doc.qubits or not np.isfinite(distance) or distance<0:raise ValueError('Use another valid module and a nonnegative finite distance.')
            d=copy.deepcopy(self.doc);delta=np.array(d.positions[self.selected])-d.positions[other];length=np.linalg.norm(delta);direction=delta/length if length>1e-12 else np.array([1.,0,0])
            d.positions[self.selected]=(np.array(d.positions[other])+distance*direction).tolist();self.spatial_commit(d)
        except ValueError as exc:self.status.set('Invalid distance: '+str(exc))
    def set_node_state(self):
        try:
            d=copy.deepcopy(self.doc);d.initial_states[d.node_ids[self.selected]]=dict(theta_pi=float(self.node_theta.get()),phi_pi=float(self.node_phi.get()));d.validate();self.remember();self.apply_document(d)
        except ValueError as exc:self.fail(exc)
    def assign_group(self):
        try:
            name=self.group_name.get().strip();parent_name=self.group_parent.get().strip();d=copy.deepcopy(self.doc)
            parent=next((g['id'] for g in d.groups if g['name']==parent_name),None)
            if parent_name and parent is None:raise ValueError('Create the parent group first.')
            group=next((g for g in d.groups if g['name']==name),None)
            if group is None:
                group=dict(id=f'group-{len(d.groups)}',name=name,parent=parent,members=[]);d.groups.append(group)
            group['parent']=parent;group['members']=sorted(set(group['members'])|{d.node_ids[q] for q in self.selection});self.spatial_commit(d)
        except ValueError as exc:self.status.set('Invalid group: '+str(exc))
    def refresh_inspector(self):
        if not hasattr(self,'node_title') or not isinstance(self.doc,SceneDocument):return
        q=self.selected;node=self.doc.node_ids[q];groups=[g['name'] for g in self.doc.groups if node in g['members']]
        self.node_title.set(f'Q{q} · {node}\n{self.doc.node_types[q]}'+('\n'+', '.join(groups) if groups else ''))
        for key,value in zip(('x','y','z','rx','ry','rz'),self.doc.positions[q]+self.doc.rotations[q]):self.transform_vars[key].set(f'{value:.6g}')
        default=dict(theta_pi=self.doc.input_theta if self.doc.initial=='source' and q==0 else .5 if self.doc.initial.startswith('+') else float(self.doc.initial[q]) if self.doc.initial!='source' else 0.,phi_pi=self.doc.input_phi if self.doc.initial=='source' and q==0 else 0.)
        state=self.doc.initial_states.get(node,default);self.node_theta.set(str(state['theta_pi']));self.node_phi.set(str(state['phi_pi']))
        try:
            other=int(self.distance_target.get());distance=np.linalg.norm(np.array(self.doc.positions[q])-self.doc.positions[other]);self.distance_note.set(f'Current center distance to Q{other}: {distance:.6g}. No quantum distance rule.')
        except (ValueError,IndexError):self.distance_note.set('Choose a valid target index.')
        if hasattr(self,'group_table'):
            self.group_table.delete(*self.group_table.get_children())
            for g in self.doc.groups:self.group_table.insert('','end',values=(g['name'],g['id'],g.get('parent') or '—',', '.join(g['members'])))

    def camera_basis(self):
        camera=self.doc.camera
        return rotation_matrix([camera['pitch'],0,camera['yaw']])
    def project(self,xyz):
        camera=self.doc.camera;view=(np.asarray(xyz)-camera['target'])@self.camera_basis().T
        center=np.array([max(self.canvas.winfo_width(),400)/2,max(self.canvas.winfo_height(),300)/2])
        return view[:,:2]*np.array([camera['zoom'],-camera['zoom']])+center,view[:,2]
    def frame_camera(self):
        if not isinstance(self.doc,SceneDocument):return
        points=np.concatenate([self.xyz@rotation_matrix(self.doc.rotations[q]).T+p for q,p in enumerate(self.doc.positions)])
        self.doc.camera['target']=((points.min(axis=0)+points.max(axis=0))/2).tolist()
        view=points@self.camera_basis().T;span=np.maximum(np.ptp(view[:,:2],axis=0),2.)
        size=np.array([max(self.canvas.winfo_width(),600)-120,max(self.canvas.winfo_height(),350)-160])
        self.doc.camera['zoom']=float(np.clip(np.min(size/span),.01,10000))
        self.draw_network()
    def orbit_keys(self,dx,dy):
        self.doc.camera['yaw']+=dx;self.doc.camera['pitch']=float(np.clip(self.doc.camera['pitch']+dy,-85,85));self.draw_network()
    def camera_start(self,event,button):self.camera_drag=(event.x,event.y,button)
    def camera_motion(self,event):
        if self.camera_drag is None:return
        x,y,button=self.camera_drag;dx=event.x-x;dy=event.y-y;camera=self.doc.camera
        if button==3:camera['yaw']+=dx*.5;camera['pitch']=float(np.clip(camera['pitch']+dy*.5,-85,85))
        else:
            delta=np.array([-dx,dy,0.])/camera['zoom'];camera['target']=(np.array(camera['target'])+delta@self.camera_basis()).tolist()
        self.camera_drag=(event.x,event.y,button);self.draw_network()
    def wheel(self,event):
        self.doc.camera['zoom']=float(np.clip(self.doc.camera['zoom']*1.12**(event.delta/120),.01,10000));self.draw_network()
    def hit(self,x,y):
        pixels=getattr(self,'node_pixels',[])
        if not pixels:return None
        distance,q=min((math.hypot(x-cx,y-cy),q) for q,(cx,cy) in enumerate(pixels))
        return q if distance<max(24,min(65,self.doc.camera['zoom'])) else None
    def canvas_down(self,event):
        self.canvas.focus_set()
        q=self.hit(event.x,event.y)
        if q is None:return
        self.selected=q
        if event.state&4:
            if q in self.selection and len(self.selection)>1:self.selection.remove(q)
            elif q not in self.selection:self.selection.append(q)
        else:self.selection=[q]
        mode=self.edit_mode.get()
        if mode in ('Select / move','Rotate'):
            self.dragging=(q,event.x,event.y,copy.deepcopy(self.doc));self.drag_moved=False
        elif self.link_start is None:self.link_start=q;self.status.set('Click the other endpoint; classical direction follows click order.')
        else:a=self.link_start;self.link_start=None;self.toggle_link(a,q)
        self.draw_network();self.refresh_inspector()
    def canvas_drag(self,event):
        if self.dragging is None:return
        q,x,y,original=self.dragging;dx=event.x-x;dy=event.y-y
        if abs(dx)+abs(dy)<2:return
        self.drag_moved=True
        if self.edit_mode.get()=='Rotate':self.doc.rotations[q]=(np.array(original.rotations[q])+[dy*.5,0,dx*.5]).tolist()
        else:
            delta=np.array([dx,-dy,0.])/self.doc.camera['zoom'];self.doc.positions[q]=(np.array(original.positions[q])+delta@self.camera_basis()).tolist()
        self.draw_network();self.refresh_inspector()
    def canvas_up(self,event):
        if self.dragging is not None and self.drag_moved:
            self.undo_stack.append(self.dragging[3]);self.undo_stack=self.undo_stack[-30:];self.spatial_commit(self.doc,False)
        self.dragging=None;self.drag_moved=False
    def select_local(self,event=None):
        super().select_local(event);self.selection=[self.selected];self.refresh_inspector()

    def draw_network(self):
        if not hasattr(self,'canvas') or not isinstance(self.doc,SceneDocument):return
        c=self.canvas;c.delete('all');xy,depth=self.project(self.doc.positions);self.node_pixels=xy.tolist()
        for a,b in self.doc.quantum_links:c.create_line(*xy[a],*xy[b],fill=TEAL,width=2)
        for link in self.doc.classical_links:
            x,y=xy[link.source];u,v=xy[link.target];dx=u-x;dy=v-y;length=max(math.hypot(dx,dy),1);nx=-dy/length;ny=dx/length
            offset=15;mid=((x+u)/2+nx*offset,(y+v)/2+ny*offset)
            c.create_line(x+nx*5,y+ny*5,*mid,u+nx*5,v+ny*5,smooth=True,fill=ORANGE,dash=(5,4),arrow='last')
            if len(self.selection)==2 and {link.source,link.target}==set(self.selection):c.create_text(mid[0]+nx*9,mid[1]+ny*9,text=f'{link.delay:g}' if link.rule=='fixed' else 'd/v',fill=ORANGE,font=('Segoe UI',8))
        for q in np.argsort(depth):
            color=COLORS[q%6];world=self.xyz@rotation_matrix(self.doc.rotations[q]).T+self.doc.positions[q];points,_=self.project(world)
            for a,b in self.mesh:c.create_line(*points[a],*points[b],fill=color,width=1)
            for a,b in self.gaps:c.create_line(*points[a],*points[b],fill='#718399',dash=(2,2))
            for x,y in points:c.create_oval(x-1.8,y-1.8,x+1.8,y+1.8,fill=color,outline='')
            x,y=xy[q];radius=max(14,min(65,self.doc.camera['zoom']*.8))
            if q in self.selection:c.create_rectangle(x-radius,y-radius,x+radius,y+radius,outline=TEXT,dash=(3,3))
            c.create_text(x,y-radius-12,text=f'Q{q} · {self.doc.node_ids[q]}',fill=TEXT,font=('Segoe UI',10,'bold'))
            m=next((m for m in self.snapshot['modules'] if m['module']==q),None) if self.snapshot else None
            if m:c.create_text(x,y+radius+12,text=f"P1 {m['p1']:.3f} · purity {m['purity']:.3f}",fill=color,font=('Segoe UI',9))
            if self.link_start==q:c.create_oval(x-12,y-12,x+12,y+12,outline=ORANGE,width=3)
        c.create_text(8,max(c.winfo_height(),300)-8,text='Original 18-site mesh · orthographic 3D camera · transforms are layout only',anchor='sw',fill=MUTED,font=('Segoe UI',9))

    def save_to(self,path):self.doc.execution_backend=self.backend.get();self.doc.save(path)
    def load_from(self,path):self.apply_document(SceneDocument.load(path))
    def export_to(self,path):
        if self.future or self.pending_init or self.running or self.session is None:raise ValueError('Pause and wait for the current operation before export.')
        from .scene import export_network
        return export_network(path,self.session,self.doc,f'Network timeline operation {self.cursor}')
    def install_run_export(self):
        ttk.Button(self.network_action_row,text='Run & Export…',command=self.run_export_dialog).pack(side='right',padx=4)
    def run_export_to(self,path):
        self.apply_settings()
        if self.error:return
        self.run_export_path=Path(path);self.run()
    def run_export_dialog(self):
        p=filedialog.asksaveasfilename(parent=self.root,defaultextension='.json',filetypes=[('Complete network experiment + CSV','*.json')])
        if not p:return
        cp=Path(p).with_suffix('.csv')
        if cp.exists() and not messagebox.askyesno('Replace companion CSV?',f'Replace {cp.name}?',parent=self.root):return
        self.run_export_to(p)
    def poll(self):
        super().poll()
        if self.closed:return
        if self.run_export_path and self.error:self.run_export_path=None
        if self.run_export_path and not self.future and not self.pending_init and self.session and self.session.index==len(self.doc.gates):
            path=self.run_export_path;self.run_export_path=None;self.running=False
            try:self.export_to(path);self.status.set('Run complete; full network JSON and CSV exported: '+str(path))
            except Exception as exc:self.fail(exc)

    def build_guide(self):
        widget=tk.Text(self.pages['Guide'],bg=BG,fg=TEXT,wrap='word',font=('Segoe UI',11),relief='flat',padx=15,pady=15);widget.pack(fill='both',expand=True)
        widget.insert('1.0',SCENE_GUIDE);widget.configure(state='disabled')


SCENE_GUIDE='''3D NETWORK WORKSPACE

The workspace displays copies of the original 18-site TriOctagon. The center position and Euler rotation are spatial layout only. Orbit with right-drag, pan with middle-drag, zoom with the wheel, and use Frame all to recover the view. The camera is orthographic. Left-drag moves a module in the camera plane; Rotate mode changes its orientation. Numerical X/Y/Z and Euler angles provide exact placement. Set distance moves the selected center along its current line from the reference module (positive X when coincident). Layout units have no claimed physical calibration.

CONSTRUCT
Add, Duplicate or Delete individual modules. Ctrl-click selects multiple modules. Duplication copies a known initial configuration, never an unknown shared quantum state. Deletion removes attached links and dependent operations, explicitly reports that count, and can be undone. Arrange changes layout only. Connect pattern explicitly changes topology. Topology/preparation/schedule changes reset execution; moving, rotating, camera changes and grouping preserve the live quantum state.

Use Toggle quantum or Toggle classical, then click endpoints to create/remove links. Quantum links are solid teal and undirected. Classical links are dashed orange and directed in click order. Ctrl-select two nodes, then Set selected link to configure the classical rule. Fixed delays ignore distance. Distance/speed is an explicitly selected classical timing rule only; it is not quantum coupling or physical propagation. Execution uses the positions frozen at Reset. Later layout edits are separately retained in the full export.

Initial node states are specified by theta/pi and phi/pi, with |psi> = cos(theta/2)|0> + exp(i phi) sin(theta/2)|1>. Preparation overrides reset execution. Named groups retain stable node IDs and optional parent groups; they are organizational hierarchy, not separately simulated subnetworks. Type and rule registries reserve explicit extension points. Unknown future types can be stored but cannot execute without an implemented adapter. No neural-network training or external application connection is installed.

EXECUTE
The workspace supports up to 64 modules. Joint logical execution supports at most six; full geometric execution supports at most three ideal shells. An oversized architecture is editable/saveable but is not partially simulated. Genuine entanglement is retained in the full joint logical density matrix; no independent-node approximation is used. Geometric direct controls remain hypothetical. General noisy-network execution is unsupported. Localized disturbance means an explicit coherent Rz phase kick, not noise, erasure or repair.

Run, Step, Pause and Reset use the accepted gate/instrument semantics. A measurement result is initially known only at its module. Send schedules it on a directed link. Forwarding and conditional operations wait for delivery; Await makes that wait explicit. Model waiting does not evolve an ideal state or sleep the CPU. Simultaneous quantum gates are not implemented. Missing links stop normal execution; disconnected demonstration controls record explicit skipped interactions/corrections instead.

EXPERIMENTS
The demonstrations include intermediate SWAP transfer, teleportation, entanglement swapping from two independent pairs, two-hop sequential teleportation, local phase disturbance followed by interactions, and six-module GHZ. Choose uncorrected/disconnected/no-disturbance controls where applicable. The complete chronology includes initialization, editor gates, measurements, messages and conditions. Composite-gate primitive interiors are not additional snapshots. Arrival events during a gate retain their scheduled timestamps; state readouts remain at operation boundaries.

OBSERVE / EXPORT
Timeline shows all module marginals and selected-pair traces. Pair inspector supports any two modules, connected or not. Pair correlation is not a general entanglement measure. Marginal mixedness can coexist with a pure joint state. Conditional records retain Born weights; branch weight is not erasure. Zero logical-mode leakage means no erasure sector is modeled. Geometric mode reports actual accepted projection diagnostics. The preserved Observer remains available for its all-four-branch ensembles and established small-system noise experiments.

Save Network / Load Network use a versioned JSON format with stable IDs, topology, 3D poses, groups, camera, initial conditions and operations. Run & Export resets with the current settings, executes, and saves a complete experiment JSON plus graphing CSV. Export Full Experiment saves the entire live recording even while viewing an earlier step. Export contains both the execution scene frozen at Reset and the current workspace scene. Execution and observation overhead are timed separately; rendering, idle time and file writing are not included in either total. No original application, accepted kernel or repository is changed.
'''


def main():
    import argparse
    parser=argparse.ArgumentParser(description='TriOctagon 3D network workspace')
    parser.add_argument('--network',type=Path,help='Open a saved architecture at startup')
    args=parser.parse_args()
    root=tk.Tk();app=NetworkSceneLab(root)
    if args.network:
        root.after_cancel(app.frame_job)
        try:app.load_from(args.network)
        except (ValueError,KeyError,TypeError,OSError) as exc:app.fail(exc)
    root.mainloop()
