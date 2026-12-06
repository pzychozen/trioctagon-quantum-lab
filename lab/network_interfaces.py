"""Explicit extension points. JSON selects registered names; it never loads code.

New units or rules must supply a reviewed adapter and tests. These registries do
not implement training, external execution, physical couplings or hidden forces.
"""
import numpy as np

NODE_TYPES={'trioctagon.qubit':dict(logical_dimension=2,geometric=True,
    description='Original 18-site shell representation with accepted logical qubit operations')}
QUANTUM_INTERACTIONS={'declared-gates':dict(description='Only scheduled accepted gates on declared links; spatial distance has no effect')}

def fixed_delay(link,positions):return float(link.delay)
def distance_delay(link,positions):
    if not np.isfinite(link.speed) or link.speed<=0:raise ValueError('Distance/speed communication requires positive finite speed.')
    return float(np.linalg.norm(np.asarray(positions[link.source])-positions[link.target])/link.speed)
CLASSICAL_RULES={'fixed':fixed_delay,'distance/speed':distance_delay}

def communication_delay(link,positions):
    if link.rule not in CLASSICAL_RULES:raise ValueError('Unsupported classical interaction rule: '+str(link.rule))
    result=CLASSICAL_RULES[link.rule](link,positions)
    if not np.isfinite(result) or not 0<=result<=1e6:raise ValueError('Communication delay must be finite and at most 1e6 model units.')
    return result

def validate_units(doc,backend):
    unsupported=[x for x in doc.node_types if x not in NODE_TYPES]
    if unsupported:raise ValueError('Architecture contains unregistered node types: '+', '.join(sorted(set(unsupported))))
    if doc.quantum_rule not in QUANTUM_INTERACTIONS:raise ValueError('Unsupported quantum interaction rule: '+doc.quantum_rule)
    for link in doc.classical_links:communication_delay(link,doc.positions)
