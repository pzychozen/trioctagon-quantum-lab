"""QK24 connection inspector integrated into the existing 3D workspace."""
import copy,json,math,tkinter as tk
from pathlib import Path
from tkinter import ttk
import numpy as np
from .ui_scene import NetworkSceneLab
from .scene import rotation_matrix
from .connections import ConnectionDocument,GapPolicy,RoutingState,PORTS,CAPS,TYPES,port_geometry
from .network import Link
from .engine import ROOT
from .view import BG,TEXT,MUTED,TEAL,ORANGE

ROUTE_COLORS={'Basic':TEAL,'Core':'#b793ff','Gap':'#79bfff'}

class ConnectionLab(NetworkSceneLab):
    def __init__(self,root):
        self.connection_selected=None
        super().__init__(root)
        root.title('TriOctagon Quantum Lab — QK24 Connections')

    def build_network(self):
        super().build_network()
        self.show_ports=tk.BooleanVar(value=False);self.show_labels=tk.BooleanVar(value=False)
        ttk.Checkbutton(self.network_action_row,text='Ports / core',variable=self.show_ports,command=self.draw_network).pack(side='left',padx=6)
        ttk.Checkbutton(self.network_action_row,text='Labels',variable=self.show_labels,command=self.draw_network).pack(side='left')
        self.route_note=tk.StringVar(value='No route used yet.')
        ttk.Label(self.pages['Network'],textvariable=self.route_note,foreground=TEAL,wraplength=1080).pack(anchor='w',pady=4)
        self.build_connections()

    def build_connections(self):
        p=ttk.Frame(self.tabs,padding=14);self.pages['Connections']=p;self.tabs.add(p,text='Connections')
        ttk.Label(p,text='Basic · Core · Gap',font=('Segoe UI',17,'bold')).pack(anchor='w')
        ttk.Label(p,text='Independent routes; the same accepted gate executes once. Ports and core anchors add no quantum sites. Selecting a route does not rotate a module.',foreground=MUTED,wraplength=1050).pack(anchor='w',pady=5)
        self.connection_vars={k:tk.StringVar(value=v) for k,v in [('kind','Basic'),('source','0'),('target','1'),('source_port','top.g0'),('target_port','top.g0')]}
        row=ttk.Frame(p);row.pack(fill='x',pady=7)
        for title,key,values,width in [('Type','kind',TYPES,8),('From Q','source',None,3),('To Q','target',None,3),('From port','source_port',tuple(PORTS),12),('To port','target_port',tuple(PORTS),12)]:
            ttk.Label(row,text=title).pack(side='left',padx=(0,4))
            widget=ttk.Combobox(row,textvariable=self.connection_vars[key],values=values,state='readonly',width=width) if values else ttk.Entry(row,textvariable=self.connection_vars[key],width=width)
            widget.pack(side='left',padx=(0,8))
        self.connection_enabled=tk.BooleanVar(value=True)
        ttk.Checkbutton(row,text='Enabled',variable=self.connection_enabled).pack(side='left')
        row=ttk.Frame(p);row.pack(fill='x',pady=5)
        for title,fn in [('Add',self.add_connection),('Update selected',self.update_connection),('Enable / disable',self.toggle_connection),('Delete selected',self.delete_connection),('Connect matching gaps',self.matching_gaps),('Use selected modules',self.use_selected_modules),('Undo',self.undo)]:ttk.Button(row,text=title,command=fn).pack(side='left',padx=(0,5))
        ttk.Label(p,text='Rule: declared-gates · no additional parameters. All gaps may be reused; no occupancy restriction. Connection IDs survive edits and saving.',foreground=MUTED).pack(anchor='w',pady=5)
        self.connection_table=self.table(p,('ID','Type','From','Port','To','Port to','Enabled','Eligibility'),5)
        for col in self.connection_table['columns']:self.connection_table.column(col,width=110,minwidth=45)
        self.connection_table.column('Eligibility',width=255)
        self.connection_table.bind('<<TreeviewSelect>>',self.select_connection)
        policy=ttk.Frame(p);policy.pack(fill='x',pady=(12,4))
        ttk.Label(policy,text='Optional gap selector',font=('Segoe UI',12,'bold')).pack(side='left',padx=(0,15))
        self.policy_vars={k:tk.StringVar(value=v) for k,v in [('node','0'),('cap','top'),('mode','Off'),('port','top.g0'),('direction','G')]}
        for label,key,values,width in [('Q','node',None,3),('Cap','cap',CAPS,7),('Mode','mode',('Off','Manual','Cyclic'),8),('Initial port','port',tuple(PORTS),12),('Direction','direction',('G','Gdag'),7)]:
            ttk.Label(policy,text=label).pack(side='left',padx=(0,4))
            widget=ttk.Combobox(policy,textvariable=self.policy_vars[key],values=values,state='readonly',width=width) if values else ttk.Entry(policy,textvariable=self.policy_vars[key],width=width)
            widget.pack(side='left',padx=(0,8))
        ttk.Button(policy,text='Apply / reset',command=self.apply_policy).pack(side='left')
        row=ttk.Frame(p);row.pack(fill='x');ttk.Button(row,text='Read configured selector',command=self.read_policy).pack(side='left')
        self.policy_note=tk.StringVar();ttk.Label(row,textvariable=self.policy_note,foreground=TEAL,wraplength=850).pack(side='left',padx=12)
        ttk.Label(p,text='Off leaves every enabled port eligible. Manual chooses one port on this cap, without chirality. Cyclic advances only this participating endpoint/cap after a successful Gap interaction. The other cap has its own selector. Basic/Core are unaffected.',foreground=MUTED,wraplength=1050).pack(anchor='w',pady=7)
        from .connection_examples import EXAMPLES
        row=ttk.Frame(p);row.pack(fill='x',pady=6);self.connection_example=tk.StringVar(value=EXAMPLES[0])
        ttk.Combobox(row,textvariable=self.connection_example,values=EXAMPLES,state='readonly',width=40).pack(side='left');ttk.Button(row,text='Load connection example',command=self.load_connection_example).pack(side='left',padx=8)
        self.route_table=self.table(p,('Operation','Request','Resolved ID','Type','Status','Policy after'),4)
        for col in self.route_table['columns']:self.route_table.column(col,width=120,minwidth=45)
        self.route_table.column('Policy after',width=380)

    def apply_document(self,doc):
        super().apply_document(ConnectionDocument.from_network(doc))
        if hasattr(self,'policy_vars'):
            try:valid=0<=int(self.policy_vars['node'].get())<self.doc.qubits
            except ValueError:valid=False
            if not valid:self.policy_vars['node'].set('0')
            self.read_policy()
        self.refresh_connections()
    def load_from(self,path):self.apply_document(ConnectionDocument.load(path))
    def commit_connections(self,doc):
        doc.validate();self.remember();self.apply_document(doc)
        self.status.set('Connection / policy configuration saved in workspace. Execution reset; Undo available.')
    def connection_form(self):
        v={k:x.get() for k,x in self.connection_vars.items()};a=int(v['source']);b=int(v['target'])
        if not 0<=a<self.doc.qubits or not 0<=b<self.doc.qubits:raise ValueError('Choose valid module indices.')
        return dict(kind=v['kind'],source=self.doc.node_ids[a],target=self.doc.node_ids[b],source_port=v['source_port'] if v['kind']=='Gap' else None,target_port=v['target_port'] if v['kind']=='Gap' else None,enabled=self.connection_enabled.get())
    def add_connection(self):
        try:
            d=copy.deepcopy(self.doc);c=d.add_connection(**self.connection_form());d.validate();self.connection_selected=c.id;self.commit_connections(d)
        except (ValueError,TypeError) as exc:self.fail(exc)
    def selected_connection(self,doc=None):
        c=next((c for c in (doc or self.doc).connections if c.id==self.connection_selected),None)
        if c is None:raise ValueError('Select a connection row first.')
        return c
    def update_connection(self):
        try:
            d=copy.deepcopy(self.doc);c=self.selected_connection(d)
            for k,v in self.connection_form().items():setattr(c,k,v)
            self.commit_connections(d)
        except (ValueError,TypeError) as exc:self.fail(exc)
    def toggle_connection(self):
        try:
            d=copy.deepcopy(self.doc);c=self.selected_connection(d);c.enabled=not c.enabled;self.commit_connections(d)
        except ValueError as exc:self.fail(exc)
    def delete_connection(self):
        try:
            d=copy.deepcopy(self.doc);d.connections.remove(self.selected_connection(d));self.commit_connections(d)
            self.status.set('Connection deleted; explicit schedule references are retained and will report missing route. Undo available.')
        except ValueError as exc:self.fail(exc)
    def matching_gaps(self):
        try:
            d=copy.deepcopy(self.doc);v=self.connection_form();count=0
            for port in PORTS:
                from .connections import Connection
                c=Connection('', 'Gap',v['source'],v['target'],port,port)
                if c.signature() not in {x.signature() for x in d.connections}:
                    d.add_connection('Gap',v['source'],v['target'],port,port);count+=1
            if count:self.commit_connections(d)
            self.status.set(f'Added {count} missing matching gap routes. Existing routes kept; select one explicitly or restrict eligibility.')
        except ValueError as exc:self.fail(exc)
    def use_selected_modules(self):
        if len(self.selection)!=2:self.status.set('Ctrl-click two modules in the 3D view first.');return
        self.connection_vars['source'].set(str(self.selection[0]));self.connection_vars['target'].set(str(self.selection[1]))
    def select_connection(self,event=None):
        rows=self.connection_table.selection()
        if not rows:return
        self.connection_selected=rows[0];c=self.selected_connection();index={n:i for i,n in enumerate(self.doc.node_ids)}
        values=dict(kind=c.kind,source=str(index[c.source]),target=str(index[c.target]),source_port=c.source_port or 'top.g0',target_port=c.target_port or 'top.g0')
        for k,v in values.items():self.connection_vars[k].set(v)
        self.connection_enabled.set(c.enabled);self.draw_network()
    def apply_policy(self):
        try:
            v={k:x.get() for k,x in self.policy_vars.items()};q=int(v['node'])
            if not 0<=q<self.doc.qubits:raise ValueError('Choose an existing module.')
            d=copy.deepcopy(self.doc);d.gap_policies.setdefault(d.node_ids[q],{})[v['cap']]=GapPolicy(v['mode'],v['port'],v['direction']);self.commit_connections(d)
        except (ValueError,TypeError) as exc:self.fail(exc)
    def read_policy(self):
        try:
            q=int(self.policy_vars['node'].get());cap=self.policy_vars['cap'].get()
            if not 0<=q<self.doc.qubits:raise ValueError('Choose an existing module.')
            p=self.doc.gap_policies.get(self.doc.node_ids[q],{}).get(cap,GapPolicy(initial_port=cap+'.g0'))
            for key,value in [('mode',p.mode),('port',p.initial_port),('direction',p.direction)]:self.policy_vars[key].set(value)
            self.refresh_connections()
        except ValueError as exc:self.fail(exc)
    def load_connection_example(self):
        from .connection_examples import example
        self.remember();self.apply_document(example(self.connection_example.get()));self.frame_camera()

    def toggle_link(self,a,b):
        if self.edit_mode.get()!='Toggle quantum':return super().toggle_link(a,b)
        if a==b:return
        try:
            d=copy.deepcopy(self.doc);nodes={d.node_ids[a],d.node_ids[b]};match=next((c for c in d.connections if c.kind=='Basic' and {c.source,c.target}==nodes),None)
            if match:d.connections.remove(match)
            else:d.add_connection('Basic',d.node_ids[a],d.node_ids[b])
            self.commit_connections(d)
        except ValueError as exc:self.fail(exc)
    def connect_pattern(self):
        try:
            d=copy.deepcopy(self.doc);edges=[[i,i+1] for i in range(d.qubits-1)]
            if self.arrangement.get()!='Linear' and d.qubits>2:edges.append([d.qubits-1,0])
            wanted={frozenset((d.node_ids[a],d.node_ids[b])) for a,b in edges}
            d.connections=[c for c in d.connections if c.kind!='Basic' or frozenset((c.source,c.target)) in wanted]
            for a,b in edges:
                if not any(c.kind=='Basic' and {c.source,c.target}=={d.node_ids[a],d.node_ids[b]} for c in d.connections):d.add_connection('Basic',d.node_ids[a],d.node_ids[b])
            d.classical_links=[Link(a,b,float(self.delay.get()),self.link_rule.get(),float(self.speed.get())) for x,y in edges for a,b in ((x,y),(y,x))]
            self.commit_connections(d)
        except ValueError as exc:self.fail(exc)

    def build_circuit(self):
        super().build_circuit()
        row=ttk.Frame(self.pages['Circuit']);row.pack(fill='x',before=self.circuit_tree.master,pady=5)
        ttk.Label(row,text='Route (two-module gates)').pack(side='left');self.gate_route=tk.StringVar(value='Auto')
        self.route_box=ttk.Combobox(row,textvariable=self.gate_route,state='readonly',width=30);self.route_box.pack(side='left',padx=8)
        ttk.Label(row,text='Auto requires exactly one eligible route at that step.',foreground=MUTED).pack(side='left')
        self.circuit_tree.configure(columns=(*self.circuit_tree['columns'],'Route'))
        self.circuit_tree.heading('Route',text='Route');self.circuit_tree.column('Route',width=140)
    def edit_gate(self):
        g=super().edit_gate();g.route='' if self.gate_route.get()=='Auto' else self.gate_route.get();return g
    def select_gate(self,event=None):
        super().select_gate(event)
        try:self.gate_route.set(self.doc.gates[self.gate_index()].route or 'Auto')
        except (ValueError,IndexError):pass
    def update_editor(self):
        super().update_editor()
        if not hasattr(self,'route_box'):return
        self.route_box.configure(values=('Auto',*[c.id for c in getattr(self.doc,'connections',[])]))
        for i,g in enumerate(self.doc.gates):
            self.circuit_tree.item(str(i),values=(*self.circuit_tree.item(str(i),'values')[:7],g.route or 'Auto'))
    def add_gate(self):self.remember();super().add_gate()
    def replace_gate(self):self.remember();super().replace_gate()
    def remove_gate(self):self.remember();super().remove_gate()
    def move_gate(self,delta):self.remember();super().move_gate(delta)
    def clear_gates(self):self.remember();super().clear_gates()

    def refresh_connections(self):
        if not hasattr(self,'connection_table') or not isinstance(self.doc,ConnectionDocument):return
        routing=RoutingState(self.doc)
        if self.snapshot:routing.active=copy.deepcopy(self.snapshot.get('gap_policy_state',routing.active))
        self.connection_table.delete(*self.connection_table.get_children());index={n:i for i,n in enumerate(self.doc.node_ids)}
        for c in self.doc.connections:
            self.connection_table.insert('','end',iid=c.id,values=(c.id,c.kind,f'Q{index[c.source]}',c.source_port or '—',f'Q{index[c.target]}',c.target_port or '—','yes' if c.enabled else 'no',routing.inactive_reason(c) or 'eligible'))
        if self.connection_selected in {c.id for c in self.doc.connections}:self.connection_table.selection_set(self.connection_selected)
        active=routing.snapshot()
        try:
            q=int(self.policy_vars['node'].get());cap=self.policy_vars['cap'].get();node=self.doc.node_ids[q]
            if q<0:raise IndexError
            policy=self.doc.gap_policies.get(node,{}).get(cap,GapPolicy(initial_port=cap+'.g0'));current=active.get(node,{}).get(cap)
            following=routing.traversal[policy.direction][current] if current and policy.mode=='Cyclic' else current
            self.policy_note.set(f'Q{q} {cap}: {policy.mode} · initial {policy.initial_port} · '+(f'{policy.direction} · active {current} · next {following}' if current else 'all enabled ports eligible'))
        except (ValueError,IndexError,KeyError):self.policy_note.set('Choose an existing module/cap and Read configured selector.')
        self.route_table.delete(*self.route_table.get_children())
        for s in self.records:
            r=s.get('route_decision')
            if not r:continue
            c=r.get('connection') or {};self.route_table.insert('','end',values=(s['index'],r.get('requested','Auto'),c.get('id','—'),c.get('kind','—'),r['status'],json.dumps(r.get('policy_after',{}))))
        if self.session and self.session.routing and self.session.routing.last and self.session.routing.last['status']=='rejected':
            r=self.session.routing.last;self.route_table.insert('','end',values=(r['operation'],r['requested'],'—','—','rejected',r['reason']))
        r=self.snapshot.get('route_decision') if self.snapshot else None;c=(r or {}).get('connection') or {}
        self.route_note.set(f"Route: {c.get('id','—')} · {c.get('kind','—')} · {(r or {}).get('status','no interaction at this snapshot')}"+(f" · {c['source_port']} ↔ {c['target_port']}" if c.get('source_port') else ''))
    def render(self):super().render();self.refresh_connections()
    def fail(self,exc):super().fail(exc);self.refresh_connections()

    def draw_network(self):
        if not isinstance(getattr(self,'doc',None),ConnectionDocument):return super().draw_network()
        # Render legacy meshes/classical links without the compatibility quantum lines.
        links=self.doc.quantum_links;self.doc.quantum_links=[]
        try:super().draw_network()
        finally:self.doc.quantum_links=links
        if not hasattr(self,'canvas'):return
        canvas=self.canvas;geom=port_geometry();index={n:i for i,n in enumerate(self.doc.node_ids)}
        def world(q,local):return np.asarray(local)@rotation_matrix(self.doc.rotations[q]).T+self.doc.positions[q]
        def point(q,port):return self.project(np.array([world(q,geom['anchors'][port] if port else geom['core'])]))[0][0]
        routing=RoutingState(self.doc)
        if self.snapshot:routing.active=self.snapshot.get('gap_policy_state',routing.active)
        r=(self.snapshot or {}).get('route_decision') or {};used=(r.get('connection') or {}).get('id')
        pairs={}
        for c in self.doc.connections:pairs.setdefault(tuple(sorted((c.source,c.target))),[]).append(c)
        for members in pairs.values():
            for j,c in enumerate(members):
                a=index[c.source];b=index[c.target];start=point(a,c.source_port);end=point(b,c.target_port)
                delta=end-start;length=max(np.linalg.norm(delta),1);normal=np.array([-delta[1],delta[0]])/length
                mid=(start+end)/2+normal*((j-(len(members)-1)/2)*18)
                color='#ffe18b' if c.id==used and r.get('status')=='executed' else ROUTE_COLORS[c.kind] if not routing.inactive_reason(c) else '#526373'
                line=canvas.create_line(*start,*mid,*end,smooth=True,fill=color,width=4 if c.id==used else 2,dash=() if c.enabled else (2,5),tags='connection')
                canvas.tag_bind(line,'<Button-1>',lambda e,ident=c.id:self.pick_connection(ident))
                if self.show_labels.get():canvas.create_text(*mid,text=c.id,fill=color,font=('Segoe UI',8))
        canvas.tag_lower('connection')
        if self.show_ports.get():
            for q in range(self.doc.qubits):
                x,y=point(q,None);canvas.create_oval(x-5,y-5,x+5,y+5,outline=ROUTE_COLORS['Core'],width=2,tags='core_anchor')
                axis=self.project(np.array([world(q,[0,0,-.65]),world(q,[0,0,.65])]))[0]
                canvas.create_line(*axis[0],*axis[1],fill=ROUTE_COLORS['Core'],dash=(3,3))
                for port in PORTS:
                    x,y=point(q,port);cap=port.split('.')[0];selected=routing.active.get(self.doc.node_ids[q],{}).get(cap)==port
                    canvas.create_oval(x-4,y-4,x+4,y+4,fill='#ffe18b' if selected else ROUTE_COLORS['Gap'],outline=BG,tags=('gap_port',f'gap_{q}_{port}'))
                    if self.show_labels.get():canvas.create_text(x+6,y-5,text=port,anchor='sw',fill=TEXT,font=('Segoe UI',8))
    def pick_connection(self,ident):
        self.connection_selected=ident;self.connection_table.selection_set(ident);self.tabs.select(self.pages['Connections']);self.select_connection()
    def build_guide(self):
        super().build_guide()
        text=next(w for w in self.pages['Guide'].winfo_children() if isinstance(w,tk.Text));text.configure(state='normal')
        text.insert('1.0',GUIDE+'\n\n');text.configure(state='disabled')

GUIDE='''QK24 CONNECTIONS
Connections tab: Basic retains the original module link. Core uses the original centroid axis anchor; Gap uses one of six chord midpoints. All use the same accepted operation adapter, exactly once. They are computational route choices, not different physical Hamiltonians or extra state sites. Multiple types and gaps may coexist. Use the circuit Route selector when more than one route is eligible. Toggle quantum in the 3D view toggles Basic only; Connect pattern updates Basic/classical links and preserves Core/Gap routes.

Each module/cap selector is Off by default. Manual restricts that cap to one gap without chirality. Cyclic uses the actual native G/Gdag permutation of the three gaps and advances once only after a successful routed interaction on that endpoint/cap. Both participating endpoint selectors may advance; the other caps and Basic/Core routes are unaffected. G is +120 degrees around the original +z axis, and Gdag is its inverse; these names do not mean screen clockwise/counterclockwise. No physical rotation is applied. The six ports can be inspected by optional Ports/core and Labels overlays, or chosen directly in the connection inspector.

Topology and policy edits reset execution. Moving, rotating and camera controls remain layout only. Connections are undirected (CX target order is set by the gate), with separately named ports at both ends; reversed exact duplicates are rejected. The former fixed/distance-speed classical rules remain separate. Missing/disabled/incompatible/ambiguous routes report errors. Deliberate disconnected controls may skip only absent Auto links; they never bypass ambiguity or disabled-route errors. Save writes version 3, and Load migrates supported old files to Basic. Full export includes route choices, active ports, transitions and rejection attempts, alongside the existing full state recorder. Port policy timing is classical CPU bookkeeping included in execution time and separately reported.
'''

def main():
    import argparse
    parser=argparse.ArgumentParser(description='QK24 3D connection workspace');parser.add_argument('--network',type=Path)
    args=parser.parse_args();root=tk.Tk();app=ConnectionLab(root)
    if args.network:
        root.after_cancel(app.frame_job)
        try:app.load_from(args.network)
        except (ValueError,KeyError,TypeError,OSError) as exc:app.fail(exc)
    root.mainloop()
