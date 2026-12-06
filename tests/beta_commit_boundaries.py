import pathlib,sys,tempfile,json
P=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
from survey.store import Store
from observatory.storage import digest,json_write
checks=[]
opts=dict(limit_mb=16,reserve_mb=2,checkpoint_limit_mb=1,free_reserve_mb=0)
with tempfile.TemporaryDirectory(prefix='qk31-boundary-') as temp:
    s=Store(temp,create=True,**opts);s.chunk([{'tick':0}]);s.checkpoint({'tick':0})
    def fail(stage):
        if stage=='after_replace':raise OSError('Crash after chunk rename before journal insert')
    s.fault=fail
    try:s.chunk([{'tick':1,'evidence':'unindexed but preserved'}])
    except OSError:pass
    else:raise AssertionError('Fault did not fire')
    orphan=s.path/'chunks/00000002.qka';h=digest(orphan);s.close();s=Store(temp,**opts);assert s.restore()=={'tick':0};s.chunk([{'tick':2}]);s.checkpoint({'tick':2});assert digest(orphan)==h;assert [f['tick'] for f in s.frames()]==[0,2];checks.append('unindexed immutable chunk preserved after replay');s.close()
with tempfile.TemporaryDirectory(prefix='qk31-boundary-') as temp:
    s=Store(temp,create=True,**opts);s.chunk([{'tick':0}]);s.checkpoint({'tick':0});count=[0]
    def fail(stage):
        if stage=='after_replace':
            count[0]+=1
            if count[0]==2:raise OSError('Crash immediately after CURRENT rename')
    s.fault=fail
    try:s.checkpoint({'tick':1})
    except OSError:pass
    else:raise AssertionError('Commit fault did not fire')
    s.close();s=Store(temp,**opts);assert s.restore()=={'tick':1};checks.append('crash after CURRENT commit restores the new complete checkpoint');s.close()
json_write(P/'results'/'COMMIT_BOUNDARIES.json',dict(passed=True,checks=checks));print('Commit boundary tests passed',flush=True)
