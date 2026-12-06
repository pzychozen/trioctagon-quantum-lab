"""TriOctagon Quantum Lab: GUI by default, or `cli` followed by CLI options."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / 'integration'))
import authority
authority.configure()

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'cli':
        del sys.argv[1]
        from lab_cli import main
    else:
        from lab_ui import main
    raise SystemExit(main())
