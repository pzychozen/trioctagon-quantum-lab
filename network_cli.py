"""Headless runner for version-3 networks, with version-1/2 migration."""
from pathlib import Path
import argparse,json,os,sys
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
sys.dont_write_bytecode=True;sys.path.insert(0,str(Path(__file__).resolve().parent))
from lab.scene import export_network
from lab.connections import ConnectionDocument as SceneDocument
from lab.network import NetworkSession,LOGICAL,GEOMETRIC

def main():
    # Version-4 programs use the programmable runner; old CLI semantics stay intact.
    if len(sys.argv)>1 and not sys.argv[1].startswith('-'):
        try:version=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8')).get('version')
        except (OSError,ValueError):version=None
        if version==4:
            from program_cli import main as program_main
            return program_main()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('network',type=Path);parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--backend',choices=('logical','geometric'))
    parser.add_argument('--export-on-error',action='store_true',help='Save the completed prefix and route rejection evidence; still exit with code 2')
    args=parser.parse_args()
    try:
        doc=SceneDocument.load(args.network)
        if args.backend:doc.execution_backend=LOGICAL if args.backend=='logical' else GEOMETRIC
        session=NetworkSession(doc,doc.execution_backend)
        try:
            while session.index<len(doc.gates):session.step()
        except ValueError:
            if args.export_on_error:export_network(args.output,session)
            raise
        paths=export_network(args.output,session)
        print(json.dumps(dict(json=str(paths[0]),csv=str(paths[1]),operations=session.index,backend=session.backend,model_time=session.model_time)))
    except (ValueError,KeyError,TypeError,OSError) as exc:parser.exit(2,str(exc)+'\n')
if __name__=='__main__':main()
