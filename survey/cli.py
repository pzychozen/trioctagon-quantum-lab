"""Explicit, bounded public examples. No automatic campaign advancement."""
import argparse,json
from pathlib import Path
from . import bootstrap
from .runner import Runner

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--example',choices=('A','B','C'),default='A')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    path=(args.output/'PLAN.json') if args.resume else bootstrap.ROOT/'examples/observatory'/(args.example+'.json')
    plan=json.loads(path.read_text())
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        parser.error('Fresh execution requires an empty output directory')
    print(f"{len(plan['cases'])} cases; qualified float64 NVIDIA GPU required; wall limit {plan['budget']['seconds']:g}s",flush=True)
    status=Runner(plan,args.output,args.resume).run()
    print(status,flush=True)
    if status!='native_complete':raise SystemExit(2)

if __name__=='__main__':main()
