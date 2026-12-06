import argparse,json
from pathlib import Path
from .scanner import make_plan,Scanner
from .storage import json_write,load_pack,save_pack
from .examples import hybrid_example,NAMES
from .hybrid import HybridSession

def main():
 p=argparse.ArgumentParser(description='QK30 isolated laboratory and bounded observatory');sub=p.add_subparsers(dest='command',required=True)
 sub.add_parser('lab');sub.add_parser('observatory')
 f=sub.add_parser('plan');f.add_argument('stage',choices=('calibration','small','extended','large'));f.add_argument('output');f.add_argument('--device',choices=('CPU','GPU'),default='GPU')
 s=sub.add_parser('scan');s.add_argument('plan');s.add_argument('output');s.add_argument('--resume',action='store_true')
 h=sub.add_parser('hybrid');h.add_argument('example',choices=('H1','H2','H3','H5'));h.add_argument('output');h.add_argument('--device',choices=('CPU','GPU'),default='CPU')
 a=p.parse_args()
 if a.command=='lab':from .ui import main as run;run()
 elif a.command=='observatory':from .dashboard import main as run;run()
 elif a.command=='plan':json_write(a.output,make_plan(a.stage,a.device))
 elif a.command=='scan':
  runner=Scanner(json.loads(Path(a.plan).read_text()),a.output,a.resume)
  try:status=runner.run(lambda s:print(f'{s.engine.tick}/{s.plan["steps"]}: {s.status}',flush=True))
  except KeyboardInterrupt:runner.status='cancelled';runner.checkpoint();status='cancelled'
  print(status,flush=True)
  if status!='complete':raise SystemExit(2)
 else:
  h=HybridSession(hybrid_example(next(n for n in NAMES if n.startswith(a.example))),a.device,a.device);h.run();save_pack(a.output,h.checkpoint());print(json.dumps({'status':'complete','epochs':h.epoch,'operations':h.quantum.index}));h.close()
if __name__=='__main__':main()
