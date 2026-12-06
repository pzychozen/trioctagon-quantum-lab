from pathlib import Path
import json,sys,time,unittest,socket,ssl
# Load SSL's socket subclass before denying socket construction. A clean venv
# otherwise exposes a lazy-import failure in unittest.mock/asyncio, not the app.
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
# Fail any attempted networking, while exercising the real runtime.
def denied(*a,**kw):raise RuntimeError('Network disabled for offline validation')
socket.socket=denied;socket.create_connection=denied
suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern='test_*.py')
start=time.perf_counter();result=unittest.TextTestRunner(verbosity=2).run(suite)
(ROOT/'evidence/ENGINE_TESTS.json').write_text(json.dumps({'tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'passed':result.wasSuccessful(),'seconds':time.perf_counter()-start,'network':'socket creation denied'},indent=2)+'\n')
raise SystemExit(not result.wasSuccessful())
