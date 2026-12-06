"""Stationary projections of accepted coordinates, colored from reduced states."""
import colorsys,json,math
import tkinter as tk
import numpy as np
from .engine import ROOT,rt

BG='#0b1723';TEXT='#d9e8ef';MUTED='#8ca5b8';TEAL='#41dfba';PURPLE='#c499ff';ORANGE='#ffb872'

class GeometryView(tk.Canvas):
    def __init__(self,parent):
        super().__init__(parent,bg=BG,highlightthickness=0,height=280)
        data=json.loads((ROOT/'lab/coordinates.json').read_text())
        self.xyz=np.array(data['vertices']);self.xyz-=self.xyz.mean(axis=0)
        self.ledger=json.loads((ROOT/'accepted_qk20/authority/CONNECTION_LEDGER.json').read_text())
        self.data=rt.geometry().data;self.snapshot=None;self.qubits=2;self.view='3D';self.anchor=0
        self.layers={k:True for k in ('Edges','Gaps','Logical','Sites','Noise','Labels')}
        self.hit=[];self.inspection=None
        self.bind('<Configure>',lambda e:self.draw());self.bind('<Button-1>',self.pick)
    def pick(self,event):
        if not self.hit:return
        d,q,i=min(((math.hypot(event.x-x,event.y-y),q,i) for x,y,q,i in reversed(self.hit)),key=lambda t:t[0])
        if d<22:
            self.anchor=i
            if self.inspection:self.inspection(q,i)
            self.draw()
    def update_data(self,snapshot,n):self.snapshot=snapshot;self.qubits=n;self.draw()
    def project(self):
        if self.view=='Top':return self.xyz[:,[0,1]]*np.array([1,-1])
        if self.view=='Bottom':return self.xyz[:,[0,1]]*np.array([-1,-1])
        a=.55;b=.42
        rz=np.array([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1]])
        rx=np.array([[1,0,0],[0,math.cos(b),-math.sin(b)],[0,math.sin(b),math.cos(b)]])
        return (self.xyz@rz.T@rx.T)[:,[0,2]]*np.array([1,-1])
    def draw(self):
        self.delete('all');self.hit=[]
        w=max(self.winfo_width(),420);h=max(self.winfo_height(),250);n=self.qubits
        p=self.project();scale=min((w/n-55)/max(np.ptp(p[:,0]),1), (h-125)/max(np.ptp(p[:,1]),1))*.85
        snap=self.snapshot;sites=[] if snap is None else snap['sites']
        title='Original, unresized 18-site shell'
        if snap and not sites:title+='  ·  conventional backend has no site state'
        self.create_text(18,22,text=title,anchor='w',fill=TEXT,font=('Segoe UI',12,'bold'))
        self.create_text(18,44,text='Static view • size = site probability • color = coherence phase to selected site',anchor='w',fill=MUTED,font=('Segoe UI',9))
        centers=[]
        for q in range(n):
            center=np.array([(q+.5)*w/n,(h+20)/2]);centers.append(center);xy=p*scale+center
            def edge(a,b,color,width=1,dash=None):
                self.create_line(*xy[a],*xy[b],fill=color,width=width,dash=dash)
            if self.layers.get('Edges'):
                for a,b in self.data['edges']:edge(a,b,'#658096',2)
            for row in self.ledger['rows']:
                if self.layers.get('Gaps') and row['category']=='original_reference_gap_connector':edge(*row['pair'],'#40b8a5',2,(5,4))
                if self.layers.get('Sections') and row['category']=='original_principal_section_segment_also_face_chord':edge(*row['pair'],'#818ccc',1,(3,4))
            if self.layers.get('Rotation'):
                for a,b in enumerate(self.data['rotation_image']):edge(a,b,PURPLE,2,(3,3))
            if self.layers.get('Reflection'):
                for a,b in enumerate(self.data['reflection_image']):
                    if a<b:edge(a,b,ORANGE,2,(6,3))
            rho=sites[q] if sites else None
            probs=None if rho is None else np.maximum(0,rho.diagonal().real)
            order=np.argsort(self.xyz[:,2]*(1 if self.view!='Bottom' else -1)) if self.view in ('Top','Bottom') else range(18)
            for i in order:
                x,y=xy[i]
                r=4.;color='#9db2c3'
                if rho is not None and self.layers.get('Sites'):
                    r=4+20*math.sqrt(probs[i]);coh=rho[i,self.anchor]
                    if abs(coh)>1e-12:
                        hue=(np.angle(coh)/(2*np.pi))%1;rgb=colorsys.hsv_to_rgb(hue,.58,.96);color='#%02x%02x%02x'%tuple(int(c*255) for c in rgb)
                    else:color='#70818c'
                self.create_oval(x-r,y-r,x+r,y+r,fill=color,outline=TEXT if i==self.anchor else BG,width=2)
                if self.layers.get('Labels'):
                    rear=self.view in ('Top','Bottom') and self.xyz[i,2]*(1 if self.view=='Top' else -1)<0
                    self.create_text(x+9,y+(12 if rear else -11),text=str(i),fill=MUTED if rear else TEXT,font=('Segoe UI',9))
                self.hit.append((x,y,q,i))
            self.create_text(center[0],h-48,text=f'Q{q}  /  18 sites',fill=TEAL,font=('Segoe UI',12,'bold'))
            if rho is not None and self.layers.get('Noise'):
                leak=snap.get('local_erasure',[float(np.trace(rt.geometry().P0@m).real) for m in sites])[q]
                shown=f'{leak:.2e}' if leak>=1e-12 else '<1e-12'
                self.create_text(center[0],h-26,text=f"{snap['noise_kind']} · local erasure {shown}",fill=ORANGE if leak>1e-8 else MUTED,font=('Segoe UI',9))
        if snap and snap['last'] and self.layers.get('Interactions'):
            gate=snap['last']
            if gate.kind in ('CX','CZ','Phase'):
                a,b=gate.targets;x1=centers[a][0];x2=centers[b][0]
                self.create_line(x1,75,x2,75,fill=ORANGE,width=3,dash=(7,4))
                self.create_text((x1+x2)/2,62,text='Λ₀ interaction support · hypothetical direct control',fill=ORANGE,font=('Segoe UI',9))
        if snap and self.layers.get('Logical'):
            probs=snap['logical'].diagonal().real;labels=[format(j,f'0{n}b') for j in range(2**n)]
            text='   '.join(f'{a}: {100*b:.1f}%' for a,b in zip(labels,probs) if b>1e-5)
            self.create_text(w-16,22,text=text,anchor='e',fill=TEAL,font=('Segoe UI',10))

