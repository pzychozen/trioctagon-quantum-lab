"""Bounded headless program evaluation; no GUI, services, or JSON expressions."""
from pathlib import Path
import argparse,json
from quantum_network import load_architecture
from lab.network import LOGICAL,GEOMETRIC,PURE

def assignments(items):
    result={}
    for item in items:
        key,sep,value=item.partition('=')
        if not sep or key in result:raise ValueError('Use unique name=value assignments.')
        result[key]=float(value)
    return result

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('network',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--backend',choices=('logical','geometric','pure'));p.add_argument('--input',action='append',default=[]);p.add_argument('--parameter',action='append',default=[]);p.add_argument('--parameters-file',type=Path)
    p.add_argument('--repeat',type=int,default=1,help='Persistent invocations in one session (bounded by architecture)');p.add_argument('--compact',action='store_true');p.add_argument('--outputs',help='Comma-separated named output subset')
    p.add_argument('--batch',type=Path,help='JSON list of input dictionaries; each case starts fresh');p.add_argument('--sweep',help='Declared parameter=value,value,...; each case starts fresh')
    args=p.parse_args(argv)
    try:
        a=load_architecture(args.network);ins=assignments(args.input);params=a.load_parameters(args.parameters_file) if args.parameters_file else {};params.update(assignments(args.parameter));backend={'pure':PURE,'logical':LOGICAL,'geometric':GEOMETRIC}.get(args.backend)
        if args.batch and args.sweep or (args.batch or args.sweep) and args.repeat!=1:raise ValueError('Batch/sweep and persistent repeat are separate execution modes.')
        if args.batch:
            if args.batch.stat().st_size>100_000:raise ValueError('Batch file too large.')
            cases=json.loads(args.batch.read_text());result=a.batch(cases,params,backend)
        elif args.sweep:
            name,sep,grid=args.sweep.partition('=')
            if not sep:raise ValueError('Sweep syntax: parameter=value,value,...')
            result=a.sweep(name,[float(x) for x in grid.split(',')],ins,params,backend)
        else:
            if not 1<=args.repeat<=a.document.max_invocations or args.repeat*len(a.document.gates)>a.document.max_operations:raise ValueError('Requested repeat exceeds declared budget.')
            s=a.session(ins,params,backend)
            for _ in range(args.repeat):s.invoke(ins,params)
            if not args.compact and not args.outputs:
                paths=s.export(args.output);print(json.dumps(dict(json=str(paths[0]),csv=str(paths[1]),completed_operations=s.index)));return
            result=s.read(args.outputs.split(',') if args.outputs else None)
        args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8');print(json.dumps(dict(output=str(args.output),mode='compact',repeat=args.repeat)))
    except (ValueError,KeyError,TypeError,OSError) as exc:p.exit(2,str(exc)+'\n')
if __name__=='__main__':main()
