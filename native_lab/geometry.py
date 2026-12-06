"""Inherited shell, ports, face decoder and passive twelve-frame dictionary."""
import sys,math
import numpy as np
from .authority import ROOT,face_state
# Stable Quantum Lab is installed at the shared distribution root.
from lab.connections import PORTS,port_geometry
from lab.engine import rt
import json
VERTICES=np.array(json.loads((ROOT/'lab/coordinates.json').read_text())['vertices'])
CENTRE=np.array([0.,np.sqrt(3)/6,0.])
from kernel_physics import geometry as native_geometry
MESH=native_geometry.folded_module()
EDGES=tuple(MESH.edges)
if not np.allclose(VERTICES,np.array(MESH.vertices,dtype=float),atol=1e-14,rtol=0):raise RuntimeError('Native/quantum shell coordinates differ')
PORT_GEOMETRY=port_geometry()
FRAMES=face_state.face_frames()
def pose(rotation):
    a,b,c=np.radians(rotation);x=np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])
    y=np.array([[np.cos(b),0,np.sin(b)],[0,1,0],[-np.sin(b),0,np.cos(b)]]);z=np.array([[np.cos(c),-np.sin(c),0],[np.sin(c),np.cos(c),0],[0,0,1]])
    return z@y@x
def face_markers(omega):return FRAMES.centres+face_state.decode_to_faces(omega)
def observer_frames():
    a=np.arange(12)*np.pi/6
    return np.stack([np.stack([[np.cos(v),np.sin(v),0],[0,0,1],[np.sin(v),-np.cos(v),0]],axis=1) for v in a])
OBSERVER_FRAMES=observer_frames()
K=np.sqrt(3)/12+np.sqrt(6)/4
REGISTRATION_SCALE=K/(1+np.sqrt(3)/2)
angle=np.pi/2-.244
REGISTRATION=REGISTRATION_SCALE*np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]])
def observers(kernel):
    s=kernel.state;p=kernel.params
    # Known clock/configuration: expand (z,Cx,Cy,Cz), never 120 independent states.
    theta=2*np.pi*s.phi_index/12
    macro=s.z*np.array([np.cos(theta),np.sin(theta),1.])
    vectors=np.stack([macro,s.Z_chiral,p.z_alpha*macro+p.z_beta*s.Z_chiral])
    projected=np.einsum('kji,vj->kvi',OBSERVER_FRAMES,vectors@REGISTRATION.T)
    return np.concatenate([np.full((12,1),s.z),projected.reshape(12,9)],axis=1)
def observer_shells():
    a=np.arange(12)*np.pi/6;centres=CENTRE+3*np.stack([np.cos(a),np.sin(a),np.zeros(12)],axis=1)
    return np.stack([c+.25*(VERTICES-CENTRE)@b.T for c,b in zip(centres,OBSERVER_FRAMES)])
