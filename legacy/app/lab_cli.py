"""Small offline CLI for search, entanglement and validated circuit replay."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'integration'))
import authority
authority.configure()
import lab_core as lab

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo',choices=['search','bell','ghz'],default='search')
    parser.add_argument('--backend',choices=['logical','encoded'],default='logical')
    parser.add_argument('--mark',default='12',help='Two digits 0–2')
    parser.add_argument('--iterations',type=int,default=2)
    parser.add_argument('--method',choices=lab.METHODS,default='native_mixer')
    parser.add_argument('--load',type=Path); parser.add_argument('--registers',type=int,default=2)
    parser.add_argument('--save-circuit',type=Path); parser.add_argument('--output',type=Path)
    parser.add_argument('--shots',type=int,default=0); parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--domain',choices=['logical','sites'],default='logical')
    parser.add_argument('--inverse',action='store_true'); parser.add_argument('--compare',action='store_true')
    args=parser.parse_args()
    try:
        if len(args.mark)!=2 or any(c not in '012' for c in args.mark): raise ValueError('Mark must be two digits 0–2')
        marked=tuple(map(int,args.mark))
        if args.shots<0: raise ValueError('Shots must be zero (disabled) or 1–10000')
        if args.compare:
            result={'comparison':lab.compare(marked,args.iterations)}
        else:
            doc=lab.load(args.load,args.backend,args.registers) if args.load else lab.build(args.demo,args.backend,marked,args.iterations,args.method)
            result=lab.run(doc,inverse=args.inverse,shots=args.shots,seed=args.seed,domain=args.domain)
            if args.save_circuit: lab.write_json(args.save_circuit,doc)
        if args.output: lab.write_json(args.output,result)
        print(json.dumps(result,indent=2,allow_nan=False)); return 0
    except (ValueError,OSError,TypeError) as exc:
        print('Quantum Lab: '+str(exc),file=sys.stderr); return 2
if __name__=='__main__': raise SystemExit(main())
