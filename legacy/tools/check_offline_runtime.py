"""Run application CLI/core with network and optional math imports forbidden."""
import builtins,contextlib,io,json,socket,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'integration'))
import authority
authority.configure()
original_import=builtins.__import__; original_socket=socket.socket
def restricted_import(name,*args,**kwargs):
    if name.split('.')[0] in {'scipy','sympy','requests','httpx'}: raise ImportError('Not available in offline runtime check: '+name)
    return original_import(name,*args,**kwargs)
def no_network(*args,**kwargs): raise AssertionError('Offline runtime attempted network access')
def main():
    builtins.__import__=restricted_import; socket.socket=no_network
    try:
        import lab_core as lab
        from qk4_sources import verify_inputs,AUTHORITY,sha
        import numpy as np
        records=[]
        for demo,mode in [('search','logical'),('search','encoded'),('bell','encoded'),('ghz','logical')]:
            result=lab.run(lab.build(demo,mode),shots=100,seed=2026120408)
            records.append({'demo':demo,'mode':mode,'norm':result['norm_squared'],'counts_total':sum(result['measurement']['counts'].values())})
        import lab_cli
        old=sys.argv; sys.argv=['lab_cli.py','--demo','ghz']; stream=io.StringIO()
        try:
            with contextlib.redirect_stdout(stream): code=lab_cli.main()
        finally: sys.argv=old
        assert code==0
        import qk3,qk3_sources,qk2,qk2_sources
        imports=[{'module':m.__name__,'path':str(Path(m.__file__).resolve()),'sha256':sha(m.__file__)} for m in [qk3,qk3_sources,qk2,qk2_sources]]
        assert Path(qk3.__file__).resolve()==AUTHORITY/'qk3.py'
        assert not any(n.split('.')[0] in {'scipy','sympy'} for n in sys.modules)
        print(json.dumps({'status':'PASS','network_socket_creation_forbidden':True,'optional_imports_forbidden':True,
                          'cases':records,'CLI_GHZ':json.loads(stream.getvalue())['norm_squared'],
                          'actual_imports':imports,'frozen_inputs_unchanged':verify_inputs(),
                          'python':sys.version,'executable':sys.executable,'prefix':sys.prefix,'numpy':np.__version__},indent=2))
    finally: builtins.__import__=original_import; socket.socket=original_socket
if __name__=='__main__': main()
