"""Run: python examples/external_program.py --output path/to/results.json"""
from pathlib import Path
import argparse,json,sys,math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from quantum_network import load_architecture

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    a=load_architecture(Path(__file__).parent/'programs/circular_memory.json');rows=[]
    for history in ([.1,.2,.3],[-.2,.1,.3]):
        s=a.session();observed=[];fresh=[]
        for signal in history:
            observed.append(s.invoke({'signal':signal})['outputs']['response'])
            fresh.append(a.evaluate({'signal':signal})['outputs']['response'])
        expected=[math.sin(math.pi*sum(history[:i+1])/2)**2 for i in range(len(history))]
        assert max(abs(x-y) for x,y in zip(observed,expected))<1e-12
        rows.append(dict(inputs=history,persistent=observed,independent_expected=expected,reset_between_inputs=fresh))
    assert abs(rows[0]['persistent'][-1]-rows[1]['persistent'][-1])>.1
    assert abs(rows[0]['reset_between_inputs'][-1]-rows[1]['reset_between_inputs'][-1])<1e-12
    args.output.write_text(json.dumps(dict(passed=True,temporal=rows,interpretation='Coherent angle accumulation with routed SWAPs, not intelligence or quantum advantage.'),indent=2)+'\n');print('Temporal comparison passed')
if __name__=='__main__':main()
