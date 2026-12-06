import sys,pathlib,time,tempfile,copy,json
P=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
from survey import bootstrap
import numpy as np
from observatory.examples import network
from observatory.engine import BatchEngine,STATE_FIELDS
from observatory.resources import Budget
from observatory.storage import json_write,digest
from survey.device import SurveyEngine
from survey.store import Store,DiskBudgetError
from survey.numerics import compare

checks=[];receipt={'comparisons':0,'maximum_absolute_error':0.};budget=Budget(ram_mb=4096,vram_mb=4096,seconds=600,authorize_large=True)
def check(name,v=True):
    assert v,name
    checks.append(name)
for n in (1,7,32,128,256,512):
    d=network(n,seed=31001);cpu=BatchEngine([d],budget=budget);gpu=SurveyEngine([d],budget)
    for _ in range(2):
        cpu.advance(16);gpu.advance_chunk(16)
        a,b=cpu.snapshot(),gpu.snapshot()
        for k in STATE_FIELDS:compare(a[k],b[k],path=k,receipt=receipt)
    check('native trajectory '+str(n));print(n,'native correspondence passed',flush=True)
# One invalid case must not stop or contaminate its independent peer.
good=network(7);bad=copy.deepcopy(good);bad['native']['nodes'][0]['parameters']['eps']=1e308
mixed=SurveyEngine([bad,good],budget);reference=BatchEngine([good],budget=budget);mixed.advance_chunk(8);reference.advance(8);assert mixed.host(mixed.failed).tolist()==[1,0];compare(mixed.host(mixed.omega)[7:],reference.omega,receipt=receipt);check('numerical failure isolation and frozen last valid state')
restored=SurveyEngine.restore(mixed.checkpoint(),budget);mixed.advance_chunk(4);restored.advance_chunk(4);compare(mixed.snapshot(),restored.snapshot(),receipt=receipt);check('heterogeneous failure continuation')
for fault_stage in ('before_write','after_fsync','after_replace','before_current'):
    with tempfile.TemporaryDirectory() as temp:
        s=Store(temp,limit_mb=16,reserve_mb=2,checkpoint_limit_mb=1,free_reserve_mb=0,create=True);s.chunk([{'tick':0,'a':np.arange(8)}]);s.checkpoint({'tick':0})
        def fail(stage):
            if stage==fault_stage:raise OSError('injected interrupted write')
        s.fault=fail
        try:s.checkpoint({'tick':1})
        except OSError:pass
        else:raise AssertionError('Failure hook not reached')
        s.fault=None;s.close();r=Store(temp,limit_mb=16,reserve_mb=2,checkpoint_limit_mb=1,free_reserve_mb=0);assert r.restore()=={'tick':0};check('recover interrupted checkpoint '+fault_stage);r.close()
with tempfile.TemporaryDirectory() as temp:
    s=Store(temp,limit_mb=16,reserve_mb=2,checkpoint_limit_mb=1,free_reserve_mb=0,create=True);s.chunk([{'tick':0}]);s.checkpoint({'tick':0});s.chunk([{'tick':1}]);oldtip=s.tip;s.close()
    r=Store(temp,limit_mb=16,reserve_mb=2,checkpoint_limit_mb=1,free_reserve_mb=0);r.restore();r.chunk([{'tick':2}]);r.checkpoint({'tick':2});assert [x['tick'] for x in r.frames()]==[0,2];assert r.db.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]==3;check('canonical journal branch excludes but preserves orphan evidence')
    r.limit=r.usage()+65536
    try:r.chunk([{'tick':3,'a':np.random.default_rng(1).normal(size=100000)}])
    except DiskBudgetError as exc:r.emergency(exc,3)
    else:raise AssertionError('Disk budget not enforced')
    r.close();r=Store(temp,limit_mb=16,reserve_mb=2,checkpoint_limit_mb=1,free_reserve_mb=0);assert r.restore()=={'tick':2};check('disk exhaustion retains a recoverable complete checkpoint');r.close()
compare({'value':1.+4.44e-16,'count':3},{'value':1.,'count':3},metric=True);check('cross-platform floating metrics use declared tolerance')
try:compare({'count':4},{'count':3},metric=True)
except AssertionError:check('discrete metrics remain exact')
else:raise AssertionError('Discrete count changed undetected')
json_write(P/'results'/'INFRASTRUCTURE.json',dict(passed=True,checks=checks,numerics=receipt,scope='GPU mathematical correspondence through 512 connected kernels; explicit fault injection, not a physical disk-fill attack'))
print('Infrastructure passed',len(checks),receipt,flush=True)
