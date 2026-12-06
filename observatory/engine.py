"""Original CPU native step and explicitly qualified device-resident float64 candidate.

Communication is indexed and synchronous. Every experiment is an independent
block; no quantum amplitudes or observer feedback enter implicitly.
"""
import copy,time,json
import numpy as np
from native_lab.core import NativeKernel,from_pairs,complex_pairs,observation_preparation,pack_state
from native_lab.geometry import OBSERVER_FRAMES,REGISTRATION
from .architecture import validate,attenuation,PORT_NAMES,fingerprint
from .resources import Budget,estimate,BudgetError

MODES={'all':0,'manual':1,'positive':2,'negative':3,'chirality':4}
CODECS={'continuous':0,'phase12':1,'relative12':2,'ternary':3}
STATE_FIELDS=('omega','phi','time','step_count','z','macro','chiral','orientation','cycle','identity','routing')

class DecisionBoundaryError(RuntimeError):pass

class BatchEngine:
    def __init__(self,documents,device='CPU',budget=None,steps_estimate=0,strict_decisions=True):
        self.docs=[validate(d) for d in documents];self.device=device;self.budget=budget if isinstance(budget,Budget) else Budget(**(budget or {}));self.strict_decisions=strict_decisions
        if device not in ('CPU','GPU'):raise ValueError('Select original CPU or qualified float64 GPU explicitly')
        if device=='GPU':
            try:
                import cupy as cp
                cp.cuda.Device(0).use();self.xp=cp
            except Exception as exc:raise RuntimeError('Native GPU unavailable; no implicit CPU fallback: '+str(exc)) from exc
        else:self.xp=np
        self.offsets=[0];self.ids=[];self.nodes=[];self.native=[];self.edge_rows=[];self.members=[];self.starts=[];self.inputs={};self.tick=0;self.wire_bits=0;self.execution_seconds=0.;self.communication_seconds=0.;self.native_seconds=0.;self.observation_seconds=0.;self.peak_vram=0;self.last_metrics={}
        for b,d in enumerate(self.docs):
            local=sorted(d['native']['nodes'],key=lambda n:n['id']);index={n['id']:self.offsets[-1]+i for i,n in enumerate(local)}
            for n in local:
                self.ids.append((b,n['id']));self.nodes.append(n);self.native.append(NativeKernel(from_pairs(n['omega']),n.get('parameters'),n.get('dt')));self.members.append(b)
            for e in sorted(d['native']['links'],key=lambda e:e['id']):self.edge_rows.append((b,e,index[e['source']],index[e['target']]))
            self.starts.append(index);self.offsets.append(self.offsets[-1]+len(local))
        self.n=len(self.nodes);self.e=len(self.edge_rows);indegree=np.zeros((self.n,3),int)
        for _,e,src,dst in self.edge_rows:
            target=e.get('target_endpoint','Omega')
            if target=='Omega':indegree[dst]+=1
            else:indegree[dst,'ABC'.index(target)]+=1
        self.degree=int(indegree.max(initial=0));self.estimate=estimate(self.n,self.e,self.degree,steps_estimate);self.budget.check(self.estimate,device)
        self._compile();self._load_native_states();self.started=time.perf_counter()
        self.initial_omega=self.omega.copy();self.previous_omega=self.omega.copy();self.older_omega=self.omega.copy();self.decision_ambiguous=self.arr(False);self.encoding_seconds=0.;self.profile_timing=False
    def arr(self,value,dtype=None):return self.xp.asarray(value,dtype=dtype)
    def host(self,value):return self.xp.asnumpy(value) if self.device=='GPU' else np.asarray(value).copy()
    def sync(self):
        if self.device=='GPU':self.xp.cuda.get_current_stream().synchronize()
    def _compile(self):
        x=self.xp;n=self.n;params=[k.params for k in self.native]
        for name in ('eps','g','lambda_phase','lambda_vp','gamma','theta_lock','z_alpha','z_beta','phi_step_per_iter'):
            setattr(self,name,self.arr([getattr(p,name) for p in params]))
        self.k=self.arr([p.k_vals for p in params]);self.thresholds=self.arr([p.kappa_thresholds for p in params]);self.dt=self.arr([k.dt for k in self.native]);self.alpha=self.arr([self.docs[b]['native']['settings'].get('coupling',.15) for b in self.members])
        mode=np.zeros((n,2),int);route=np.zeros((n,2),int);component=np.full((n,2),2);tol=np.zeros((n,2))
        for i,node in enumerate(self.nodes):
            for c,cap in enumerate(('top','bottom')):
                p=node.get('policies',{}).get(cap,{});mode[i,c]=MODES[p.get('mode','all')];route[i,c]=int(p.get('initial',cap+'.g0')[-1]);component[i,c]=p.get('component',2);tol[i,c]=p.get('zero_tolerance',0.)
        self.mode=self.arr(mode);self.routing=self.arr(route);self.component=self.arr(component);self.tolerance=self.arr(tol)
        edge=[];gather=[[] for _ in range(n*3)];special_ticks=[]
        # Output columns: Omega 0..2, z 3, C 4..6, macro 7..9, total 10..12,
        # coherence 13, clock 14, cycle 15, identity 16, observers 17..136.
        for j,(b,e,src,dst) in enumerate(self.edge_rows):
            ep=e.get('source_endpoint','Omega');size=3 if ep=='Omega' else 1
            if ep=='Omega':cols=[0,1,2]
            elif ep in ('A','B','C'):cols=['ABC'.index(ep),0,0]
            elif ep=='z':cols=[3,0,0]
            elif ep.startswith('chirality.'):cols=[4+'xyz'.index(ep[-1]),0,0]
            elif ep.startswith('macro.'):cols=[7+'xyz'.index(ep[-1]),0,0]
            elif ep.startswith('orientation.'):cols=[10+'xyz'.index(ep[-1]),0,0]
            elif ep.startswith('observer.'):
                _,a,c=ep.split('.');cols=[17+10*int(a)+int(c),0,0]
            else:cols=[{'coherence':13,'clock':14,'cycle':15,'identity':16}[ep],0,0]
            nodes={v['id']:v for v in self.docs[b]['native']['nodes']};a,effect,distance=attenuation(e,nodes);w=e.get('weight',1.);p=PORT_NAMES.index(e['source_port']) if e['kind']=='Gap' else -1;codec=CODECS[e.get('codec','continuous')];schedule=e.get('schedule',{})
            body=16*size if codec==0 else 8*size+(size+1)//2 if codec==1 else 8*size+8+size//2 if codec==2 else 1
            edge.append((src,dst,*cols,size,codec,w*a,w if effect=='strength' else w*a,p,e.get('enabled',True),schedule.get('start',0),schedule.get('stop',2**31-1),schedule.get('period',1),schedule.get('on',schedule.get('period',1)),self.docs[b]['native']['settings'].get('message_norm_limit',2.),8*(14+body),b))
            target=e.get('target_endpoint','Omega');targets=range(3) if target=='Omega' else ['ABC'.index(target)]
            for i,c in enumerate(targets):gather[dst*3+c].append((j,i))
            if 'active_ticks' in e:special_ticks.append((j,e['active_ticks']))
        self.needs_observers=any(e.get('source_endpoint','').startswith('observer.') for _,e,_,_ in self.edge_rows)
        if self.e:
            a=np.array(edge);self.src=self.arr(a[:,0].astype(int));self.dst=self.arr(a[:,1].astype(int));self.cols=self.arr(a[:,2:5].astype(int));self.size=self.arr(a[:,5].astype(int));self.codec=self.arr(a[:,6].astype(int));self.w=self.arr(a[:,7]);self.base_w=self.arr(a[:,8]);self.port=self.arr(a[:,9].astype(int));self.enabled=self.arr(a[:,10].astype(bool));self.start=self.arr(a[:,11]);self.stop=self.arr(a[:,12]);self.period=self.arr(a[:,13]);self.on=self.arr(a[:,14]);self.limit=self.arr(a[:,15]);self.packet_bits=self.arr(a[:,16].astype(np.int64));self.edge_members=self.arr(a[:,17].astype(int))
        self.scheduled_only=self.arr([j in {t[0] for t in special_ticks} for j in range(self.e)])
        self.scheduled_ticks={t:self.arr([t in ticks if j in dict(special_ticks) else False for j,ticks in [(i,dict(special_ticks).get(i,[])) for i in range(self.e)]]) for t in sorted({t for _,ticks in special_ticks for t in ticks})}
        ge=np.full((n*3,max(1,self.degree)),self.e,int);gc=np.zeros_like(ge)
        for i,row in enumerate(gather):
            for j,(e,c) in enumerate(row):ge[i,j]=e;gc[i,j]=c
        self.ge=self.arr(ge);self.gc=self.arr(gc);self.payload_mask=self.arr(np.arange(3))[None,:]<(self.size[:,None] if self.e else 0)
        self.observer_matrix=self.arr(np.einsum('kji,jl->kil',OBSERVER_FRAMES,REGISTRATION))
        self.input_cpu={}
        for b,doc in enumerate(self.docs):
            limit=doc['native']['settings'].get('message_norm_limit',2.)
            for event in doc['native'].get('inputs',[]):
                tick=event['tick'];self.input_cpu.setdefault(tick,[np.ones((n,3)),np.zeros((n,3),complex)])
                if event.get('mode')=='observation60_40':value=observation_preparation(event['values']);beta=.4
                else:a=np.asarray(event['values']);value=a[:,0]+1j*a[:,1];beta=event.get('strength',.4)
                norm=np.linalg.norm(value)
                if norm>limit:value=value*limit/norm
                idx=self.starts[b][event['node']];target=range(3) if event.get('endpoint','Omega')=='Omega' else ['ABC'.index(event['endpoint'])]
                for j,v in zip(target,value):self.input_cpu[tick][0][idx,j]*=1-beta;self.input_cpu[tick][1][idx,j]=(1-beta)*self.input_cpu[tick][1][idx,j]+beta*v
        self.inputs={t:(self.arr(a),self.arr(b)) for t,(a,b) in self.input_cpu.items()}
    def _load_native_states(self):
        states=[k.state for k in self.native]
        for name,field in [('omega','Omega'),('phi','phi_index'),('time','t'),('step_count','step'),('z','z'),('macro','Z_macro'),('chiral','Z_chiral'),('orientation','Z_vec'),('cycle','cycle_stage'),('identity','identity_state')]:setattr(self,name,self.arr([getattr(s,field) for s in states]))
    def _observer_values(self):
        x=self.xp;vectors=x.stack([self.macro,self.chiral,self.orientation],axis=1);p=x.einsum('kij,nvj->nkvi',self.observer_matrix,vectors)
        return x.concatenate([x.broadcast_to(self.z[:,None,None],(self.n,12,1)),p.reshape(self.n,12,9)],axis=2).reshape(self.n,120)
    def outputs(self):
        x=self.xp;coherence=x.abs(x.mean(x.exp(3j*x.angle(self.omega)),axis=1));basic=x.concatenate([self.omega,self.z[:,None],self.chiral,self.macro,self.orientation,coherence[:,None],self.phi[:,None],self.cycle[:,None],self.identity[:,None]],axis=1)
        return x.concatenate([basic,self._observer_values()],axis=1) if self.needs_observers else basic
    def _communications(self):
        x=self.xp;prepared=self.omega.copy();self.active=x.zeros(self.e,bool);self.errors=x.zeros(self.e);self.clipped=x.zeros(self.e,bool);self.last_bits=0
        values=x.take_along_axis(self.chiral,self.component,axis=1);sign=x.where(x.abs(values)<=self.tolerance,0,x.where(values>0,1,-1));self.route_sign=sign
        if self.strict_decisions and self.device=='GPU':
            # Decision discontinuities have no all-input floating equivalence theorem.
            boundary=(self.mode==4)&(self.tolerance>0)&(x.abs(x.abs(values)-self.tolerance)<2e-14)&(values!=0)
            self.decision_ambiguous=x.any(boundary)
        else:self.decision_ambiguous=x.asarray(False)
        direction=x.where(self.mode==2,1,x.where(self.mode==3,-1,x.where(self.mode==4,sign,0)));next_routes=(self.routing+direction)%3
        if self.tick in self.inputs:a,b=self.inputs[self.tick];prepared=a*prepared+b
        if self.e:
            if self.profile_timing:self.sync()
            encode_start=time.perf_counter()
            table=self.outputs();raw=table[self.src[:,None],self.cols]*self.payload_mask;angle=x.angle(raw);amp=x.abs(raw);phase_index=(angle%(2*np.pi))*12/(2*np.pi);relative=((angle-angle[:,0,None])%(2*np.pi))*12/(2*np.pi)
            decoded=raw.copy();absolute=amp*x.exp(1j*((x.floor(phase_index+.5)%12)*2*np.pi/12));rel=amp*x.exp(1j*(angle[:,0,None]+(x.floor(relative+.5)%12)*2*np.pi/12));rel[:,0]=amp[:,0]*x.exp(1j*angle[:,0])
            decoded=x.where((self.codec==1)[:,None],absolute,decoded);decoded=x.where((self.codec==2)[:,None],rel,decoded);decoded=x.where((self.codec==3)[:,None],x.sign(raw.real),decoded)*self.payload_mask
            if self.profile_timing:self.sync()
            self.encoding_seconds+=time.perf_counter()-encode_start
            self.active=self.enabled&(self.tick>=self.start)&(self.tick<self.stop)&(((self.tick-self.start)%self.period)<self.on)
            self.active&=~self.scheduled_only|self.scheduled_ticks.get(self.tick,x.zeros(self.e,bool))
            cap=x.maximum(self.port,0)//3;selected=self.routing[self.src,cap];self.active&=(self.port<0)|(self.mode[self.src,cap]==0)|(selected==self.port%3)
            if self.strict_decisions and self.device=='GPU':
                half=x.abs(phase_index-(x.floor(phase_index)+.5));rh=x.abs(relative-(x.floor(relative)+.5));mask=(self.codec==1)[:,None]*self.payload_mask;rmask=(self.codec==2)[:,None]*self.payload_mask;rmask[:,0]=False
                self.decision_ambiguous|=x.any(((mask&(half<2e-13))|(rmask&(rh<2e-13)))&self.active[:,None]&(amp>0))
            norm=x.linalg.norm(decoded,axis=1);self.clipped=(norm>self.limit)&self.active;delivered=decoded*x.minimum(1,self.limit/x.maximum(norm,1e-300))[:,None]
            self.errors=x.linalg.norm(decoded-raw,axis=1)*self.active;self.raw=raw;self.decoded=decoded;self.delivered=delivered
            effective=x.concatenate([self.w*self.active,x.zeros(1)]);base=x.concatenate([self.base_w*self.active,x.zeros(1)]);values=x.concatenate([delivered,x.zeros((1,3),complex)],axis=0)
            denominator=x.sum(effective[self.ge],axis=1);base_den=x.sum(base[self.ge],axis=1);total=x.sum(values[self.ge,self.gc]*effective[self.ge],axis=1)
            strength=x.repeat(self.alpha,3)*denominator/x.maximum(base_den,1e-300);mean=total/x.maximum(denominator,1e-300);prepared=((1-strength)*prepared.reshape(-1)+strength*mean).reshape(self.n,3);self.effective_strength=strength.reshape(self.n,3)
            self.last_bits=x.sum(self.packet_bits*self.active)
        else:self.effective_strength=x.zeros((self.n,3));self.raw=self.decoded=self.delivered=x.zeros((0,3),complex)
        return prepared,next_routes
    def _gpu_native(self,prepared):
        x=self.xp
        # Mirrors the pinned scientific F3, including Arg0, simultaneous phases,
        # bypass at lambda=0, and all original wrapper readouts and counters.
        coupling=prepared@x.asarray([[-2.,1.,1.],[1.,-2.,1.],[1.,1.,-2.]])
        pre=prepared+self.eps[:,None]*prepared*(self.k-x.abs(prepared)**2)+self.g[:,None]*coupling
        phases=x.where(pre==0,0.,x.angle(pre));inc=self.lambda_phase[:,None]*(x.sin(3*(x.roll(phases,1,axis=1)-phases))+x.sin(3*(x.roll(phases,-1,axis=1)-phases)))
        result=x.abs(pre)*x.exp(1j*(phases+inc));result=x.where(pre==0,0j,result);self.omega=x.where((self.lambda_phase==0)[:,None],pre,result)
        self.phi=(self.phi+self.phi_step_per_iter)%12;self.time=self.time+self.dt;self.step_count+=1
        kappa=x.linalg.norm(self.omega,axis=1);rho=kappa/(1+kappa);theta=2*np.pi*self.phi/12
        self.z=self.lambda_vp*rho*x.cos(3*(theta-self.theta_lock))*x.exp(-self.gamma*self.time)
        self.macro=x.stack([self.z*x.cos(theta),self.z*x.sin(theta),self.z],axis=1)
        self.chiral=x.imag(x.conj(self.omega[:,[1,2,0]])*self.omega[:,[2,0,1]]);self.orientation=self.z_alpha[:,None]*self.macro+self.z_beta[:,None]*self.chiral
        self.cycle=x.sum(kappa[:,None]>self.thresholds,axis=1);self.identity=(self.cycle*3+x.where(self.z>0,1,x.where(self.z<0,2,0)))%9
        if self.strict_decisions:
            self.decision_ambiguous|=x.any((x.abs(kappa[:,None]-self.thresholds)<2e-13)&((kappa[:,None]!=0)|(self.thresholds!=0)))
            self.decision_ambiguous|=x.any((x.abs(x.cos(3*(theta-self.theta_lock)))<2e-14)&(self.z!=0))
    def _step(self,check=True,timing=False):
        self.profile_timing=timing
        if timing:self.sync()
        start=time.perf_counter();prepared,routes=self._communications()
        if timing:self.sync()
        middle=time.perf_counter()
        self.older_omega=self.previous_omega;self.previous_omega=self.omega.copy()
        if self.device=='CPU':
            trials=[NativeKernel.restore(k.checkpoint()) for k in self.native]
            for k,v in zip(trials,prepared):k.step(v)
            self.native=trials;self._load_native_states()
        else:self._gpu_native(prepared)
        self.routing=routes;self.tick+=1;self.wire_bits=self.wire_bits+self.last_bits
        if timing:self.sync()
        end=time.perf_counter();self.communication_seconds+=middle-start;self.native_seconds+=end-middle;self.execution_seconds+=end-start
        if check:self.check_numeric()
    def step(self,check=True,timing=True):
        backup={k:getattr(self,k).copy() for k in STATE_FIELDS+('previous_omega','older_omega')}
        old=(self.native,self.tick,self.wire_bits,self.execution_seconds,self.communication_seconds,self.native_seconds)
        try:self._step(check,timing)
        except Exception:
            for k,v in backup.items():setattr(self,k,v)
            self.native,self.tick,self.wire_bits,self.execution_seconds,self.communication_seconds,self.native_seconds=old
            raise
    def check_numeric(self):
        x=self.xp
        if any(not bool(x.all(x.isfinite(getattr(self,k)))) for k in ('omega','z','macro','chiral','orientation')):raise FloatingPointError('Nonfinite native trajectory; outcome is failed, not silently stabilized')
        if bool(self.decision_ambiguous):raise DecisionBoundaryError('GPU decision lies in a declared rounding boundary guard; select original CPU explicitly')
        if self.device=='GPU':self.peak_vram=max(self.peak_vram,x.get_default_memory_pool().total_bytes())
    def advance(self,steps,cancel=None,callback=None,stride=8):
        if type(steps)is not int or steps<0:raise ValueError('Invalid update count')
        self.budget.check({**self.estimate,'steps':self.tick+steps},self.device,elapsed=time.perf_counter()-self.started)
        for i in range(steps):
            if cancel and cancel.is_set():return 'cancelled'
            self.step(check=True,timing=True)
            if (i+1)%stride==0 or i==steps-1:
                self.check_numeric();self.budget.check(self.estimate,self.device,elapsed=time.perf_counter()-self.started)
                if callback:callback(self)
        self.sync();return 'complete'
    def snapshot(self):
        start=time.perf_counter();self.sync();out={k:self.host(getattr(self,k)) for k in STATE_FIELDS};out.update(tick=self.tick,wire_bits=int(self.host(self.wire_bits)),device=self.device);self.observation_seconds+=time.perf_counter()-start;return out
    def checkpoint(self):
        data=self.snapshot();data.update(documents=copy.deepcopy(self.docs),fingerprints=[fingerprint(d) for d in self.docs],schema='qk30-native-checkpoint',version=1,strict_decisions=self.strict_decisions,timings=dict(execution=self.execution_seconds,communication=self.communication_seconds,native=self.native_seconds,observation=self.observation_seconds,encoding=self.encoding_seconds),initial_omega=self.host(self.initial_omega),previous_omega=self.host(self.previous_omega),older_omega=self.host(self.older_omega),inputs={str(t):{'a':a,'b':b} for t,(a,b) in self.input_cpu.items()},last_diagnostics={k:self.host(getattr(self,k)) for k in ('active','errors','clipped','raw','decoded','delivered','effective_strength','route_sign') if hasattr(self,k)},peak_vram=self.peak_vram);return data
    @classmethod
    def restore(cls,data,device=None,budget=None):
        if data.get('schema')!='qk30-native-checkpoint' or data.get('version')!=1:raise ValueError('Unknown native continuation format')
        if [fingerprint(d) for d in data['documents']]!=data['fingerprints']:raise ValueError('Continuation architecture identity mismatch')
        obj=cls(data['documents'],device or data['device'],budget,strict_decisions=data['strict_decisions']);obj.tick=int(data['tick']);obj.wire_bits=int(data['wire_bits'])
        for k in STATE_FIELDS+('initial_omega','previous_omega','older_omega'):
            a=np.asarray(data[k]);expected=getattr(obj,k)
            if a.shape!=expected.shape or not np.all(np.isfinite(a)):raise ValueError('Invalid continuation array '+k)
            setattr(obj,k,obj.arr(a,expected.dtype))
        if np.any(obj.host(obj.step_count)!=obj.tick):raise ValueError('Continuation update counters differ')
        if obj.device=='CPU':
            for i,k in enumerate(obj.native):
                state=dict(Omega=complex_pairs(obj.omega[i]),phi_index=int(obj.phi[i]),cycle_stage=int(obj.cycle[i]),identity_state=int(obj.identity[i]),z=float(obj.z[i]),Z_macro=obj.macro[i].tolist(),Z_chiral=obj.chiral[i].tolist(),Z_vec=obj.orientation[i].tolist(),t=float(obj.time[i]),step=int(obj.step_count[i]));k.state=__import__('native_lab.core',fromlist=['unpack_state']).unpack_state(state)
        for key,value in data['timings'].items():setattr(obj,key+'_seconds',float(value))
        obj.input_cpu={int(t):[np.asarray(v['a']).copy(),np.asarray(v['b']).copy()] for t,v in data['inputs'].items()}
        for a,b in obj.input_cpu.values():
            if a.shape!=(obj.n,3) or b.shape!=(obj.n,3) or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):raise ValueError('Invalid pending input')
        obj.inputs={t:(obj.arr(a),obj.arr(b)) for t,(a,b) in obj.input_cpu.items()}
        for k,v in data.get('last_diagnostics',{}).items():
            if k not in ('active','errors','clipped','raw','decoded','delivered','effective_strength','route_sign'):raise ValueError('Unknown diagnostic field')
            setattr(obj,k,obj.arr(v))
        obj.peak_vram=int(data.get('peak_vram',0))
        return obj
    def inject(self,node,value,strength=.4,experiment=0,endpoint='Omega',delay=1):
        if not 0<=strength<=1 or type(delay)is not int or delay<1:raise ValueError('Feedback requires a positive explicit native delay')
        i=self.starts[experiment][node];target=range(3) if endpoint=='Omega' else ['ABC'.index(endpoint)];values=np.asarray(value,complex).reshape(-1)
        if len(values)!=len(target) or not np.all(np.isfinite(values)):raise ValueError('Invalid numerical feedback')
        limit=self.docs[experiment]['native']['settings'].get('message_norm_limit',2.);norm=np.linalg.norm(values)
        if norm>limit:values*=limit/norm
        tick=self.tick+delay-1;a,b=self.input_cpu.get(tick,[np.ones((self.n,3)),np.zeros((self.n,3),complex)])
        for j,v in zip(target,values):a[i,j]*=1-strength;b[i,j]=(1-strength)*b[i,j]+strength*v
        self.input_cpu[tick]=[a,b];self.inputs[tick]=(self.arr(a),self.arr(b))
