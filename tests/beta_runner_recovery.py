import sys,pathlib,tempfile,copy,json
P=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
from survey.plans import make_plan
from survey.runner import Runner,LatestMailbox
from survey.store import Store
from survey.numerics import compare
from observatory.architecture import fingerprint
from observatory.storage import json_write
plan=make_plan('A');plan['cases']=plan['cases'][:4]
for c in plan['cases']:c['steps']=64
plan['frequencies'].update(observation=16,checkpoint=32,chunk_frames=3);plan.pop('sha256');plan['sha256']=fingerprint(plan);checks=[]
with tempfile.TemporaryDirectory() as temp:
 r=Runner(plan,pathlib.Path(temp)/'paused')
 def stop(s):
  if s.engine.tick>=32:s.pause.set()
 assert r.run(stop)=='paused';checks.append('pause at completed chunk with pending buffer flushed')
 resumed=Runner(plan,r.path,True);assert resumed.run()=='native_complete';direct=Runner(plan,pathlib.Path(temp)/'direct');assert direct.run()=='native_complete';compare(resumed.outcomes,direct.outcomes,metric=True);checks.append('pause/resume matches uninterrupted complete metrics')
 r=Runner(plan,pathlib.Path(temp)/'interrupted');fired=[False]
 def interrupted(s):
  if s.engine.tick>=16 and not fired[0]:
   fired[0]=True
   def fail(stage):
    if stage=='before_current':raise OSError('injected interrupted CURRENT update')
   s.store.fault=fail
 assert r.run(interrupted)=='disk_or_io_boundary';resumed=Runner(plan,r.path,True);assert resumed.run()=='native_complete';compare(resumed.outcomes,direct.outcomes,metric=True);checks.append('interrupted commit recovers canonical evidence and recomputes uncommitted tail')
 s=Store(resumed.path);state=s.restore();frames=list(s.frames());s.close();ticks=[f['tick'] for f in frames];assert ticks==[0,16,32,48,64],ticks;checks.append('no duplicate or missing canonical observations after recovery')
 mailbox=LatestMailbox()
 for i in range(10000):mailbox.put({'i':i})
 assert mailbox.get()=={'i':9999} and mailbox.get() is None;checks.append('dashboard mailbox stays at one pending snapshot')
 assert len(resumed.frames)==0 and len(resumed.last_rows)<=len(plan['cases']);checks.append('bounded metric and frame memory')
json_write(P/'results/RUNNER_RECOVERY.json',dict(passed=True,checks=checks));print('Runner recovery passed',len(checks),flush=True)
