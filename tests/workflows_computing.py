from pathlib import Path
import sys,time,json,tkinter as tk,argparse,threading
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lab.ui_computing import ComputingLab
from lab.research_examples import task_data
from lab.computing.storage import atomic_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    root=tk.Tk();root.withdraw();app=ComputingLab(root);checks={};beats=[]
    def beat():
        beats.append(time.monotonic())
        if not app.closed:root.after(10,beat)
    root.after(10,beat)
    def ready():
        end=time.monotonic()+120
        while time.monotonic()<end:
            root.update();time.sleep(.004)
            if not any((app.compute_future,app.research_future,app.future,app.pending_init,app.trace_future)):return
        raise TimeoutError(app.compute_status.get())
    def check(name,value):checks[name]=bool(value);assert value,name
    try:
        ready();check('Program stays the initial workspace',app.tabs.select()==str(app.pages['Program']));check('Computing tab discoverable','Computing' in app.pages)
        app.load_research_architecture();ready();app.compute_storage.set(str(a.output/'jobs'));app.compute_checkpoint.set('32')
        app.estimate_compute();ready();check('Memory and storage estimates visible','ram_bytes' in app.compute_text.get('1.0','end'))
        app.run_compute();ready();check('Streaming training profile runs from GUI',app.compute_result['status']=='completed');check('Precise result visible','completed_operations' in app.compute_text.get('1.0','end'))
        app.compute_profile.set('Streaming');app.compute_storage.set(str(a.output/'detailed'));app.run_compute();ready();check('Detailed streaming runs',app.compute_result['status']=='completed' and app.compute_result['profile']=='Streaming')
        app.compute_profile.set('Training');app.compute_action.set('Train readout');app.compute_storage.set(str(a.output/'trained'));app.run_compute();ready();check('Readout and controls run from GUI',app.compute_result['status']=='completed' and 'reset_held_out' in app.compute_result['metrics'])
        app.compute_action.set('Compare candidates');app.compute_workers.set('2');app.compute_storage.set(str(a.output/'compare'));app.run_compute();ready();check('Independent worker comparison from GUI',app.compute_result['completed']==3)
        app.compute_workers.set('1');app.compute_action.set('Sequence');app.training_data=task_data(length=240,sequences=1);app.compute_storage.set(str(a.output/'cancel'));app.run_compute();app.cancel_compute();ready();check('Safe GUI cancellation',app.compute_result['status']=='cancelled')
        app.compute_profile.set('Full');app.run_compute();check('Full opens existing Research workspace',app.tabs.select()==str(app.pages['Research']))
        app.load_task();app.run_sequence_ui();ready();check('Original Research still executes',app.research_result['status']=='completed')
        app.compute_profile.set('Training');app.compute_device.set('GPU');app.compute_gpu.set('999');app.estimate_compute();ready();check('Unavailable GPU visibly rejected','rejected' in app.compute_status.get())
        check('Tk remains responsive',len(beats)>20 and max(b-a for a,b in zip(beats,beats[1:]))<3)
        atomic_json(a.output/'SUMMARY.json',dict(passed=True,checks=checks,heartbeats=len(beats),maximum_heartbeat_gap_seconds=max(b-a for a,b in zip(beats,beats[1:])),scope='Real Tk callbacks/worker and state; native pointer/dialog checks are separate.'))
        print(json.dumps(checks))
    finally:app.close()
if __name__=='__main__':main()
