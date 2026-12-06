"""Bounded release workloads, exact 20-qubit GHZ and partial/rejected replay."""
from pathlib import Path
import argparse,json,sys,time,tracemalloc,copy
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lab.program_examples import example,blank
from lab.network import NetworkGate as G,Link
from quantum_network import Architecture
from tools.replay_experiment import replay

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);out=parser.parse_args().output;out.mkdir(parents=True,exist_ok=False);rows=[]
    for profile,budget,calls in [('Full',160,40),('Selected',512,64)]:
        d=example('Repeated measurement feedback');d.max_invocations=64;d.max_operations=budget;d.recording_profile=profile
        if profile=='Selected':d.selected_modules=[0,1];d.selected_pairs=[[0,1]];d.gates += [G('Wait',()),G('Ry',(0,),angle=.13),G('Rz',(1,),angle=.2),G('Wait',())]
        s=Architecture(d).session();tracemalloc.start();start=time.perf_counter()
        for _ in range(calls):s.invoke()
        wall=time.perf_counter()-start;current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
        assert s.index==budget and len(s.history)==budget+1 and len(s.invocations)==calls
        state=s.psi.copy();records=len(s.history)
        try:s.queue()
        except ValueError as exc:rejection=str(exc)
        else:raise AssertionError('Budget was not enforced')
        assert len(s.history)==records and np.array_equal(s.psi,state)
        start=time.perf_counter();paths=s.export(out/(profile+'.json'));export=time.perf_counter()-start
        check=replay(paths[0]);rows.append(dict(profile=profile,operations=s.index,calls=calls,snapshots=len(s.history),state_bytes=s.psi.nbytes,traced_peak_bytes=peak,traced_current_bytes=current,wall_with_tracing_seconds=wall,execution_seconds=s.elapsed,observation_seconds=s.observation_elapsed,export_seconds=export,json_bytes=paths[0].stat().st_size,csv_bytes=paths[1].stat().st_size,budget_rejection=rejection,replay=check))
    cases={}
    for kind in ('completed','partial','stopped','rejected'):
        d=example('Circular memory')
        if kind=='rejected':d.connections[0].enabled=False
        s=Architecture(d).session();s.queue()
        if kind=='rejected':
            try:s.run()
            except ValueError:pass
            else:raise AssertionError('Rejection required')
        else:s.run(max_steps=3 if kind in ('partial','stopped') else None)
        if kind=='stopped':s.stop();s.apply_stop()
        path=s.export(out/(kind+'.json'))[0];cases[kind]=replay(path)
    tampered=json.loads((out/'completed.json').read_text());tampered['rng_state']['state']['state']+=1
    bad=out/'tampered_rng.json';bad.write_text(json.dumps(tampered))
    try:replay(bad)
    except ValueError as exc:assert 'RNG state differs exactly' in str(exc)
    else:raise AssertionError('One-bit RNG alteration must fail replay')
    cases['rng_tamper_rejected']=True
    d=blank(20,'Release GHZ 20');d.recording_profile='Selected';d.max_operations=512;d.selected_modules=[0,9,19];d.selected_pairs=[[0,19]]
    for q in range(19):d.add_connection('Core',d.node_ids[q],d.node_ids[q+1])
    d.gates=[G('H',(0,))]+[G('CX',(q,q+1)) for q in range(19)];s=Architecture(d).session();s.invoke()
    expected=np.zeros(2**20,complex);expected[0]=expected[-1]=1/np.sqrt(2);overlap=np.vdot(expected,s.psi);error=float(np.max(abs(s.psi-expected*overlap/abs(overlap))));assert error<1e-11
    ghz=dict(qubits=20,state_bytes=s.psi.nbytes,fidelity=float(abs(overlap)**2),norm=float(np.vdot(s.psi,s.psi).real),maximum_phase_aligned_amplitude_error=error,execution_seconds=s.elapsed,observation_seconds=s.observation_elapsed)
    result=dict(passed=True,endurance=rows,replay_cases=cases,ghz20=ghz,memory_scope='tracemalloc Python/NumPy allocations, excluding full OS working set; tracing changes timing')
    (out/'SUMMARY.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
