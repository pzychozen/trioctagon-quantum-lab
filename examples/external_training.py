"""External NumPy finite-difference optimization with known target and reload."""
from pathlib import Path
import argparse,json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from quantum_network import load_architecture

def train(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    path=Path(__file__).parent/'programs/trainable_rotation.json';a=load_architecture(path)
    signals=np.array([-.3,-.1,.1,.3]);target_parameter=.37;targets=np.cos(np.pi*(signals+target_parameter));trace=[]
    def loss(rotation):
        observed=np.array([r['outputs']['z'] for r in a.batch([{'signal':float(v)} for v in signals],{'rotation':float(rotation)})])
        return float(np.mean((observed-targets)**2))
    rotation=.05
    for step in range(45):
        cost=loss(rotation);trace.append(dict(step=step,rotation=rotation,loss=cost))
        h=1e-5;gradient=(loss(rotation+h)-loss(rotation-h))/(2*h)
        rotation=float(np.clip(rotation-.12*gradient,-.9,.9))
    a.save_parameters(output/'learned_parameters.json',{'rotation':rotation})
    fresh=load_architecture(path);loaded=fresh.load_parameters(output/'learned_parameters.json')
    replay=[fresh.evaluate({'signal':float(v)},loaded)['outputs']['z'] for v in signals]
    residual=float(np.max(np.abs(np.asarray(replay)-targets)));assert residual<1e-6,(rotation,residual)
    report=dict(passed=True,method='External central finite differences; no autodifferentiation, no learning advantage claim.',target_parameter=target_parameter,learned=loaded,signals=signals.tolist(),targets=targets.tolist(),reloaded_outputs=replay,max_error=residual,trace=trace)
    (output/'TRAINING.json').write_text(json.dumps(report,indent=2)+'\n');return report
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();print(json.dumps({k:v for k,v in train(args.output).items() if k!='trace'}))
