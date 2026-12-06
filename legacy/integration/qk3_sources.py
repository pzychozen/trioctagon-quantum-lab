"""Repository path adapter for the unchanged accepted QK3 implementation."""
from authority import ROOT, PIN, sha, module, verify_inputs, record as import_record
QK2_ROOT = ROOT / 'runtime'

def load_qk2():
    return module('qk2', QK2_ROOT / 'qk2.py')
