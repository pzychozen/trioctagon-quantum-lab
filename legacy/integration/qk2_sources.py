"""Repository path adapter for the unchanged accepted QK2 implementation."""
from authority import ROOT, PIN, sha, module, record, checked, verify_inputs
QK1_ROOT = QK0_ROOT = ROOT / 'runtime'
NATIVE = ROOT / 'authorities/native'

def load_qk0():
    return module('qk0_accepted_api', QK0_ROOT / 'qk0.py')

def load_qk1():
    checked(QK1_ROOT / 'data/shell_graph.json')
    return module('qk1_accepted_api', QK1_ROOT / 'qk1.py')

def load_geometry():
    return module('qk2_pinned_native_geometry', NATIVE / 'kernel_physics/geometry.py')
