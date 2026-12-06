"""Actual session memory and separated execution/observation/export accounting."""
from pathlib import Path
import sys,json,time,tracemalloc,ctypes
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lab.program_examples import blank
from lab.network import NetworkGate as G
from quantum_network import Architecture
from lab.engine import jsonable

def main():
    out=ROOT/'evidence/qk25';rows=[]
    for n in (6,12,20):
        d=blank(n,f'{n}-module GHZ benchmark');d.recording_profile='Selected';d.max_operations=512;d.selected_modules=list(range(min(n,8)));d.selected_pairs=[[0,q] for q in range(1,min(n,9))]
        for q in range(n-1):d.add_connection('Core',d.node_ids[q],d.node_ids[q+1])
        d.gates=[G('H',(0,))]+[G('CX',(q,q+1)) for q in range(n-1)];a=Architecture(d)
        tracemalloc.start();start=time.perf_counter();s=a.session();s.invoke();wall=time.perf_counter()-start;current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
        overlap=(s.psi[0]+s.psi[-1])/np.sqrt(2);fidelity=float(abs(overlap)**2);assert abs(fidelity-1)<1e-11
        start=time.perf_counter();copied=list(s.history);history_ref_copy=time.perf_counter()-start
        start=time.perf_counter();text=json.dumps(jsonable(s.history),allow_nan=False);history_serialization=time.perf_counter()-start
        start=time.perf_counter();paths=s.export(out/f'benchmark_{n}.json');export=time.perf_counter()-start
        rows.append(dict(modules=n,editor_operations=s.index,state_bytes=s.psi.nbytes,initialization_seconds=s.initialization_seconds,execution_seconds=s.elapsed,observation_seconds=s.observation_elapsed,
            wall_with_python_allocation_tracing_seconds=wall,python_numpy_traced_current_bytes=current,python_numpy_traced_peak_bytes=peak,history_reference_copy_seconds=history_ref_copy,history_serialization_seconds=history_serialization,
            history_json_bytes=len(text.encode()),export_json_csv_seconds=export,json_bytes=paths[0].stat().st_size,csv_bytes=paths[1].stat().st_size,ghz_fidelity=fidelity,
            memory_caveat='tracemalloc observes Python/NumPy allocations, not total process working set; tracing perturbs time. Capacity gate timings are measured separately without tracing.'))
    (out/'SESSION_BENCHMARK.json').write_text(json.dumps(dict(passed=True,rows=rows),indent=2)+'\n');print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
