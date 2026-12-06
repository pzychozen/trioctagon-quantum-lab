"""Launch the isolated experimental workspace, or the preserved qutrit app."""
from pathlib import Path
import os,sys
# Bound BLAS worker counts before numerical imports; UI has one compute worker.
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
if __name__=='__main__':
    if '--legacy' in sys.argv:
        import runpy
        sys.argv=[str(ROOT/'legacy/quantum_lab.py')]
        runpy.run_path(str(ROOT/'legacy/quantum_lab.py'),run_name='__main__')
    elif '--observer' in sys.argv:
        from lab.ui_observe import main
        main()
    else:
        from lab.ui_computing import main
        main()
