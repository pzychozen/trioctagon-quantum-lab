"""Verify a QK25/QK26 program recording, including successful routes."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lab.replay import verify_record as replay,compare
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('recording',type=Path);args=p.parse_args()
    try:print(json.dumps(replay(args.recording),indent=2))
    except (ValueError,KeyError,TypeError,OSError) as exc:p.exit(2,str(exc)+'\n')
