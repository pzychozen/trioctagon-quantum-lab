"""Chunked device-resident orchestration of unchanged QK30 native formulas.

Only scheduling, safety aggregation and independent-case isolation change here.
The inherited _communications and _gpu_native remain the arithmetic authority
for the GPU candidate; the original NativeKernel remains the CPU authority.
"""
from . import bootstrap
from observatory.engine import BatchEngine,STATE_FIELDS
from observatory.architecture import fingerprint
from observatory.resources import Budget
import numpy as np
import time,copy

class SurveyEngine(BatchEngine):
    def __init__(self,documents,budget=None):
        super().__init__(documents,'GPU',budget or Budget(ram_mb=4096,vram_mb=4096,gpu_reserve_mb=4096,disk_mb=2048,seconds=3600,authorize_large=True),strict_decisions=True)
        x=self.xp;self.case_count=len(documents);self.member=x.asarray(self.members,dtype=x.int32)
        self.failed=x.zeros(self.case_count,dtype=x.int32);self.failure_tick=x.full(self.case_count,-1,dtype=x.int64);self.case_wire=x.zeros(self.case_count,dtype=x.int64)
        self.original_enabled=self.enabled.copy() if self.e else x.zeros(0,bool)
        self.has_quantizers=any(e.get('codec') in ('phase12','relative12') for _,e,_,_ in self.edge_rows)
        self.has_chiral_routes=any(p.get('mode')=='chirality' for n in self.nodes for p in n.get('policies',{}).values())
        self.gpu_seconds=0.;self.launch_wall_seconds=0.;self.gpu_communication_seconds=0.;self.gpu_native_and_safety_seconds=0.;self.profile_timing=False
    def _per_case(self,flags):
        return self.xp.bincount(self.member,weights=flags.astype(self.xp.int32),minlength=self.case_count)>0
    def _step_device(self):
        x=self.xp;old={k:getattr(self,k) for k in STATE_FIELDS};previous=self.previous_omega;older=self.older_omega
        # QK30 increments counters in place: copy that small integer array.
        old['step_count']=self.step_count.copy()
        if self.e:self.enabled=self.original_enabled & (self.failed[self.edge_members]==0)
        route_boundary=x.zeros(self.n,bool)
        if self.has_chiral_routes:
            values=x.take_along_axis(self.chiral,self.component,axis=1)
            route_boundary=x.any((self.mode==4)&(self.tolerance>0)&(x.abs(x.abs(values)-self.tolerance)<2e-14)&(values!=0),axis=1)
        prepared,routes=self._communications()
        quant_case=x.zeros(self.case_count,bool)
        if self.e and self.has_quantizers:
            a=x.angle(self.raw);amp=x.abs(self.raw);phase=(a%(2*np.pi))*12/(2*np.pi);rel=((a-a[:,0,None])%(2*np.pi))*12/(2*np.pi)
            h=x.abs(phase-(x.floor(phase)+.5));rh=x.abs(rel-(x.floor(rel)+.5));m=(self.codec==1)[:,None]&self.payload_mask;rm=(self.codec==2)[:,None]&self.payload_mask;rm[:,0]=False
            bad=x.any(((m&(h<2e-13))|(rm&(rh<2e-13)))&(amp>0)&self.active[:,None],axis=1)
            quant_case=x.bincount(self.edge_members,weights=bad.astype(x.int32),minlength=self.case_count)>0
        self._gpu_native(prepared);self.routing=routes
        finite=x.all(x.isfinite(self.omega),axis=1)&x.isfinite(self.z)&x.all(x.isfinite(self.macro),axis=1)&x.all(x.isfinite(self.chiral),axis=1)&x.all(x.isfinite(self.orientation),axis=1)
        norm=x.linalg.norm(self.omega,axis=1);threshold=x.any((x.abs(norm[:,None]-self.thresholds)<2e-13)&((norm[:,None]!=0)|(self.thresholds!=0)),axis=1)
        theta=2*np.pi*self.phi/12;identity=(x.abs(x.cos(3*(theta-self.theta_lock)))<2e-14)&(self.z!=0)
        nonfinite=self._per_case(~finite);boundary=self._per_case(route_boundary|threshold|identity)|quant_case
        new=(self.failed==0)&(nonfinite|boundary);self.failure_tick=x.where(new,self.tick+1,self.failure_tick);self.failed=x.where(new,x.where(nonfinite,1,2),self.failed)
        freeze=self.failed[self.member]!=0
        for key in STATE_FIELDS:
            new_value=getattr(self,key);mask=freeze.reshape((self.n,)+(1,)*(new_value.ndim-1));setattr(self,key,x.where(mask,old[key],new_value))
        self.older_omega=x.where(freeze[:,None],older,previous);self.previous_omega=x.where(freeze[:,None],previous,old['omega'])
        if self.e:
            accepted=self.active & (self.failed[self.edge_members]==0);bits=x.bincount(self.edge_members,weights=(self.packet_bits*accepted).astype(x.float64),minlength=self.case_count).astype(x.int64);self.case_wire+=bits
        self.tick+=1
    def advance_chunk(self,steps):
        if type(steps)is not int or not 0<=steps<=128:raise ValueError('Device chunk must contain 0–128 updates')
        self.budget.check({**self.estimate,'steps':self.tick+steps},'GPU',elapsed=time.perf_counter()-self.started)
        x=self.xp;start=x.cuda.Event();end=x.cuda.Event();self.sync();wall=time.perf_counter();start.record()
        for _ in range(steps):self._step_device()
        end.record();end.synchronize();gpu=x.cuda.get_elapsed_time(start,end)/1000;self.gpu_seconds+=gpu;self.execution_seconds+=time.perf_counter()-wall;self.launch_wall_seconds+=time.perf_counter()-wall;self.wire_bits=x.sum(self.case_wire);self.peak_vram=max(self.peak_vram,x.get_default_memory_pool().total_bytes());self.budget.check(self.estimate,'GPU')
        return self.host(self.failed)
    def snapshot(self):
        d=super().snapshot();d.update(failed=self.host(self.failed),failure_tick=self.host(self.failure_tick),case_wire=self.host(self.case_wire));return d
    def checkpoint(self):
        d=super().checkpoint();d.update(schema='qk31-device-checkpoint',failed=self.host(self.failed),failure_tick=self.host(self.failure_tick),case_wire=self.host(self.case_wire),gpu_seconds=self.gpu_seconds,launch_wall_seconds=self.launch_wall_seconds);return d
    @classmethod
    def restore(cls,data,budget=None):
        if data.get('schema')!='qk31-device-checkpoint':raise ValueError('Unsupported QK31 device checkpoint')
        if [fingerprint(d) for d in data['documents']]!=data['fingerprints']:raise ValueError('Checkpoint architectures changed')
        obj=cls(data['documents'],budget);obj.tick=int(data['tick']);obj.wire_bits=int(data['wire_bits'])
        for k in STATE_FIELDS+('initial_omega','previous_omega','older_omega','failed','failure_tick','case_wire'):
            a=np.asarray(data[k]);expected=getattr(obj,k)
            if a.shape!=expected.shape or not np.all(np.isfinite(a)):raise ValueError('Invalid state array '+k)
            setattr(obj,k,obj.arr(a,expected.dtype))
        obj.input_cpu={int(t):[np.asarray(v['a']).copy(),np.asarray(v['b']).copy()] for t,v in data['inputs'].items()};obj.inputs={t:(obj.arr(a),obj.arr(b)) for t,(a,b) in obj.input_cpu.items()}
        for k,v in data.get('last_diagnostics',{}).items():setattr(obj,k,obj.arr(v))
        for k,v in data['timings'].items():setattr(obj,k+'_seconds',float(v))
        obj.peak_vram=int(data.get('peak_vram',0));obj.gpu_seconds=float(data.get('gpu_seconds',0));obj.launch_wall_seconds=float(data.get('launch_wall_seconds',0));return obj
    def case_checkpoint(self,i):
        d=self.checkpoint();a,b=self.offsets[i:i+2];out={k:d[k][a:b].copy() for k in STATE_FIELDS+('initial_omega','previous_omega','older_omega')}
        out.update(schema='qk30-native-checkpoint',version=1,device='CPU',tick=int(out['step_count'][0]),wire_bits=int(d['case_wire'][i]),documents=[copy.deepcopy(self.docs[i])],fingerprints=[fingerprint(self.docs[i])],strict_decisions=True,timings=d['timings'],inputs={t:{'a':v['a'][a:b].copy(),'b':v['b'][a:b].copy()} for t,v in d['inputs'].items()},last_diagnostics={},peak_vram=0)
        return out
