"""Exact complex128 CPU/CuPy/file adapters for the accepted compiled primitives.

Q0 is the most significant bit. File execution uses explicit bounded reads and
writes, not an mmap plus full-vector temporaries. GPU states stay on device.
"""
from pathlib import Path
from itertools import product
import math,time,hashlib,os
import numpy as np
from ..engine import rt
from ..instruments import choose
from ..program import initial_angles
from .resources import ResourceError

GPU_CODE=r'''
#include <cupy/complex.cuh>
extern "C" __global__ void one(complex<double>* a,const complex<double>* u,
 unsigned long long size,unsigned long long stride) {
 unsigned long long j=(unsigned long long)blockDim.x*blockIdx.x+threadIdx.x;
 if(j>=size/2)return;
 unsigned long long i=(j/stride)*(2*stride)+j%stride;
 complex<double> x=a[i],y=a[i+stride];
 a[i]=u[0]*x+u[1]*y; a[i+stride]=u[2]*x+u[3]*y;
}
extern "C" __global__ void phase(complex<double>* a,unsigned long long size,
 unsigned long long b0,unsigned long long b1,double real,double imag) {
 unsigned long long i=(unsigned long long)blockDim.x*blockIdx.x+threadIdx.x;
 if(i<size && ((bool)(i&b0)!=(bool)(i&b1)))a[i]*=complex<double>(real,imag);
}
extern "C" __global__ void collapse(complex<double>* a,unsigned long long size,
 unsigned long long bit,int outcome,double inverse) {
 unsigned long long i=(unsigned long long)blockDim.x*blockIdx.x+threadIdx.x;
 if(i<size)a[i]=((int)((bool)(i&bit))==outcome)?a[i]*inverse:complex<double>(0,0);
}
'''

class StateVector:
    def __init__(self,n,device='CPU',gpu_id=0,chunk_bytes=1024**2,path=None):
        if type(n)is not int or not 1<=n<=62:raise ResourceError('Unsupported integer state dimension.')
        self.n=n;self.size=1<<n;self.nbytes=self.size*16;self.device=device;self.gpu_id=gpu_id
        self.chunk=1<<max(1,int(math.log2(max(2,chunk_bytes//16))))
        self.io_read=0;self.io_write=0;self.host_transfer_bytes=0;self.gate_seconds=0.;self.observation_seconds=0.;self.file=None;self.a=None
        if device=='GPU':
            try:
                import cupy as cp
                self.cp=cp;self.context=cp.cuda.Device(gpu_id);self.context.use()
                self.a=cp.zeros(self.size,dtype=cp.complex128)
                self.kernels={name:cp.RawKernel(GPU_CODE,name) for name in ('one','phase','collapse')}
            except Exception as exc:raise ResourceError('GPU allocation/initialization failed; no CPU fallback: '+str(exc)) from exc
        elif device=='CPU':self.a=np.zeros(self.size,dtype=np.complex128)
        elif device=='Disk':
            if path is None:raise ResourceError('Disk execution needs an explicit new working file.')
            self.path=Path(path);self.file=self.path.open('x+b',buffering=0);self.file.truncate(self.nbytes)
        else:raise ResourceError('Unknown state device.')
    def sync(self):
        if self.device=='GPU':self.cp.cuda.get_current_stream().synchronize()
    def read(self,start,count):
        if self.file:
            self.file.seek(start*16);data=self.file.read(count*16);self.io_read+=len(data)
            if len(data)!=count*16:raise IOError('Truncated live state file.')
            return np.frombuffer(data,dtype='<c16').copy()
        if self.device=='GPU':
            result=self.cp.asnumpy(self.a[start:start+count]);self.host_transfer_bytes+=result.nbytes;return result
        return self.a[start:start+count].copy()
    def write(self,start,data):
        data=np.asarray(data,dtype='<c16')
        if self.file:self.file.seek(start*16);raw=data.tobytes();self.file.write(raw);self.io_write+=len(raw)
        elif self.device=='GPU':self.a[start:start+len(data)]=self.cp.asarray(data);self.host_transfer_bytes+=data.nbytes
        else:self.a[start:start+len(data)]=data
    def initialize(self,doc):
        kets=[]
        for node in doc.node_ids:
            angles=initial_angles(doc,node);t=np.pi*angles['theta_pi']/2;p=np.pi*angles['phi_pi'];kets.append(np.array([np.cos(t),np.exp(1j*p)*np.sin(t)]))
        for start in range(0,self.size,self.chunk):
            count=min(self.chunk,self.size-start);indices=np.arange(start,start+count,dtype=np.uint64);a=np.ones(count,complex)
            for q,ket in enumerate(kets):a*=ket[((indices>>(self.n-1-q))&1).astype(np.intp)]
            self.write(start,a)
        self.sync()
    def one(self,q,u):
        stride=1<<(self.n-1-q)
        if self.device=='GPU':
            self.kernels['one'](((self.size//2+255)//256,),(256,),(self.a,self.cp.asarray(u,dtype=self.cp.complex128),np.uint64(self.size),np.uint64(stride)));return
        if 2*stride<=self.chunk:
            for start in range(0,self.size,self.chunk):
                a=self.read(start,min(self.chunk,self.size-start));z=a.reshape(-1,2,stride);x=z[:,0,:].copy();y=z[:,1,:].copy();z[:,0,:]=u[0,0]*x+u[0,1]*y;z[:,1,:]=u[1,0]*x+u[1,1]*y;self.write(start,a)
        else:
            for block in range(0,self.size,2*stride):
                for offset in range(0,stride,self.chunk):
                    count=min(self.chunk,stride-offset);i=block+offset;x=self.read(i,count);y=self.read(i+stride,count)
                    self.write(i,u[0,0]*x+u[0,1]*y);self.write(i+stride,u[1,0]*x+u[1,1]*y)
    def primitive(self,o):
        begin=time.perf_counter()
        if self.device=='CPU':self.a=rt.ideal_step(self.a,o,self.n,logical=True)
        elif o.kind=='entangle':
            b0,b1=(1<<(self.n-1-q) for q in o.targets);phase=np.exp(-1j*o.angle)
            if self.device=='GPU':self.kernels['phase'](((self.size+255)//256,),(256,),(self.a,np.uint64(self.size),np.uint64(b0),np.uint64(b1),float(phase.real),float(phase.imag)))
            else:
                for start in range(0,self.size,self.chunk):
                    count=min(self.chunk,self.size-start);indices=np.arange(start,start+count,dtype=np.uint64);a=self.read(start,count);mask=((indices&b0)!=0)^((indices&b1)!=0);a[mask]*=phase;self.write(start,a)
        elif o.kind!='dwell':
            u=np.cos(o.angle/2)*np.eye(2)-1j*np.sin(o.angle/2)*rt.PAULI[o.kind];self.one(o.targets[0],u)
        self.sync();self.gate_seconds+=time.perf_counter()-begin
    def expectation(self,targets,axes):
        flip=0
        for q,axis in zip(targets,axes):
            if axis in 'XY':flip|=1<<(self.n-1-q)
        total=0j
        for start in range(0,self.size,self.chunk):
            count=min(self.chunk,self.size-start);a=self.read(start,count);partner=start^(flip&~(self.chunk-1));b=self.read(partner,count)
            local=np.arange(count,dtype=np.uint64);indices=local+start;b=b[(local^(flip&(self.chunk-1))).astype(np.intp)];phase=np.ones(count,complex)
            for q,axis in zip(targets,axes):
                sign=1-2*((indices>>(self.n-1-q))&1).astype(np.int8)
                if axis=='Y':phase*=1j*sign
                elif axis=='Z':phase*=sign
            total+=np.vdot(b,phase*a)
        return float(total.real)
    def reduced(self,targets):
        targets=tuple(targets)
        if len(targets) not in (1,2) or len(set(targets))!=len(targets) or any(not 0<=q<self.n for q in targets):raise ValueError('Selected reductions need one or two distinct valid modules.')
        begin=time.perf_counter()
        if self.device=='GPU':
            cp=self.cp;z=self.a.reshape((2,)*self.n).transpose(targets+tuple(q for q in range(self.n) if q not in targets)).reshape(2**len(targets),-1)
            result=cp.asnumpy(z@z.conj().T);self.host_transfer_bytes+=result.nbytes
        elif self.device=='CPU':
            from ..scalable import reduced
            result=reduced(self.a,self.n,targets)
        else:
            # Pauli reconstruction permits bounded contiguous file reads even
            # when target bits are far apart. It is exactly the partial trace.
            pauli={'I':np.eye(2),**rt.PAULI};result=np.zeros((2**len(targets),)*2,complex)
            for axes in product('IXYZ',repeat=len(targets)):
                op=pauli[axes[0]]
                for axis in axes[1:]:op=np.kron(op,pauli[axis])
                result+=self.expectation(targets,axes)*op/2**len(targets)
        self.observation_seconds+=time.perf_counter()-begin;return result
    def norm(self):
        if self.device=='GPU':return float(self.cp.vdot(self.a,self.a).real.get())
        return sum(float(np.vdot(a,a).real) for a in (self.read(start,min(self.chunk,self.size-start)) for start in range(0,self.size,self.chunk)))
    def measure(self,q,rng,forced=None):
        rho=self.reduced((q,));weights={'0':float(rho[0,0].real),'1':float(rho[1,1].real),'E':0.};outcome=choose(weights,rng,forced);inv=1/np.sqrt(weights[outcome]);bit=1<<(self.n-1-q)
        if self.device=='GPU':self.kernels['collapse'](((self.size+255)//256,),(256,),(self.a,np.uint64(self.size),np.uint64(bit),np.int32(outcome),float(inv)))
        else:
            for start in range(0,self.size,self.chunk):
                count=min(self.chunk,self.size-start);idx=np.arange(start,start+count,dtype=np.uint64);a=self.read(start,count);a[((idx&bit)!=0)!=(outcome=='1')]=0;a*=inv;self.write(start,a)
        self.sync();return outcome,weights
    def export(self,path):
        h=hashlib.sha256();path=Path(path)
        with path.open('xb') as f:
            for start in range(0,self.size,self.chunk):
                raw=self.read(start,min(self.chunk,self.size-start)).astype('<c16',copy=False).tobytes();h.update(raw);f.write(raw)
            f.flush();os.fsync(f.fileno())
        return dict(file=path.name,bytes=self.nbytes,sha256=h.hexdigest(),dtype='complex128-le',qubits=self.n)
    def restore(self,path):
        path=Path(path)
        if path.stat().st_size!=self.nbytes:raise ValueError('Checkpoint vector length mismatch.')
        with path.open('rb') as f:
            for start in range(0,self.size,self.chunk):self.write(start,np.frombuffer(f.read(min(self.chunk,self.size-start)*16),dtype='<c16'))
        self.sync()
    def metrics(self):
        d=dict(device=self.device,state_bytes=self.nbytes,explicit_host_buffer_bound_bytes=self.chunk*16*8,host_state_and_tensor_working_bound_bytes=4*self.nbytes if self.device=='CPU' else 0,device_state_bytes=self.nbytes if self.device=='GPU' else 0,bytes_read=self.io_read,bytes_written=self.io_write,host_device_transfer_bytes=self.host_transfer_bytes,gate_seconds=self.gate_seconds,observation_seconds=self.observation_seconds)
        if self.device=='GPU':d.update(gpu_id=self.gpu_id,gpu_pool_used_bytes=self.cp.get_default_memory_pool().used_bytes(),gpu_pool_reserved_bytes=self.cp.get_default_memory_pool().total_bytes())
        return d
    def close(self):
        if self.file:self.file.close();self.file=None
        self.a=None
