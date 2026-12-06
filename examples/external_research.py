"""External fixed-grid parameter experiment, readout training, trace and reload.
Parameter selection uses TRAINING MSE only. Validation statistics are recorded
for inspection, not used to choose weights or parameters. No autograd package.
"""
from pathlib import Path
import argparse,sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lab.research_examples import architecture,task_data
from lab.research_trace import TraceWriter
from quantum_research import train_readout,save_readout,load_readout,evaluate_readout
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    d=architecture('Interacting reservoir');tr=task_data('Delayed XOR',810,'train',4);ev=task_data('Delayed XOR',811,'held',2);trace=TraceWriter(out/'training.jsonl');runs=[];best=None
    for i,turn in enumerate((.1,.23,.4)):
        r=train_readout(d,tr,ev,dict(sequence=dict(parameters={'turn':turn}),controls=False),progress=trace);m=r['metrics']['network_readout'];trace(dict(kind='metric',completed=i+1,total=3,parameters={'turn':turn},training_mse=m['training']['mse'],validation_mse=m['held_out']['mse']))
        runs.append(dict(turn=turn,metrics=r['metrics']))
        if best is None or m['training']['mse']<best['metrics']['network_readout']['training']['mse']:best=r
    save_readout(out/'readout.json',best['artifact']);loaded=load_readout(out/'readout.json');again=evaluate_readout(loaded,ev)
    error=float(np.max(abs(np.asarray(again['predictions'])-best['held_out_predictions'])));assert error<1e-12
    result=dict(passed=True,selection='minimum training MSE only',trials=runs,chosen_parameters=best['artifact']['parameters'],maximum_reload_error=error)
    (out/'SUMMARY.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
