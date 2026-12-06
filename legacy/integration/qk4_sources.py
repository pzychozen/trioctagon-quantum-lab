"""Portable QK4 imports; original historical adapter is in research/QK4."""
from authority import ROOT, sha, module as load_module, verify_inputs
REPO_ROOT = ROOT
AUTHORITY = ROOT / 'runtime'
PACKET = ROOT / 'research/QK4/input/qk4_packet/QK4_APPLICATION_PROBE'

def load_qk3():
    verify_inputs()
    return load_module('qk3', AUTHORITY / 'qk3.py')
