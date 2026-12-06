"""Explicit opt-in experimental launcher; stable Quantum Lab is unchanged."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
if __name__=="__main__":
    from survey.dashboard import Inspector
    import tkinter as tk
    r=tk.Tk();Inspector(r);r.mainloop()
