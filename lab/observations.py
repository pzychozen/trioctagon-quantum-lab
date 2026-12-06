"""Observation only: unconditional marginals and zero-on-erasure Pauli moments.

No channel, evolution equation or state normalization is changed here.
"""
from itertools import combinations
import numpy as np
from .engine import rt


def trace_reference(rho):
    r = rho.shape[0] // 2
    return rho.reshape(2, r, 2, r).trace(axis1=1, axis2=3)


def logical_subset(rho, n, targets):
    """Trace all unselected logical modules and any external reference."""
    ref = rho.shape[0] // 2**n
    z = rho.reshape((2,) * n + (ref,) + (2,) * n + (ref,))
    z = np.trace(z, axis1=n, axis2=2*n+1)
    count = n
    for q in sorted(set(range(n)) - set(targets), reverse=True):
        z = np.trace(z, axis1=q, axis2=count+q)
        count -= 1
    return z.reshape(2**len(targets), 2**len(targets))


def physical_pair(state, targets):
    """Keep a pair's code block; trace ALL other physical sites, including erasure.

The 3x3 sector table gives joint P(0/1/E,0/1/E). It is a probability
table, not a density matrix pretending that six erasure modes form a qubit.
"""
    n = state.qubits
    a = state.amplitudes
    for q in targets:
        a = rt.apply(a, rt.geometry().V.conj().T, (q,), n, 18)
    other = [q for q in range(n) if q not in targets]
    z = a.reshape((18,)*n + a.shape[1:])
    z = z.transpose(tuple(targets) + tuple(other) + (n, n+1))
    z = z.reshape(3, 6, 3, 6, -1)
    sectors = np.sum(abs(z)**2, axis=(1, 3, 4))
    code = z[:2, :, :2, :, :].transpose(0, 2, 1, 3, 4).reshape(4, -1)
    return code @ code.conj().T, sectors


def module_metrics(rho, erasure):
    mass = float(np.trace(rho).real)
    purity = float(np.trace(rho @ rho).real)
    return dict(p0=float(rho[0, 0].real), p1=float(rho[1, 1].real),
                p_erasure=float(erasure), code_mass=mass,
                bloch={axis: float(np.trace(rho @ rt.PAULI[axis]).real) for axis in 'XYZ'},
                purity=purity, purity_given_code=purity/mass**2 if mass > 1e-24 else None)


def pair_metrics(rho, modules):
    corr = {a+b: float(np.trace(rho @ np.kron(rt.PAULI[a], rt.PAULI[b])).real)
            for a in 'XYZ' for b in 'XYZ'}
    connected = {a+b: corr[a+b]-modules[0]['bloch'][a]*modules[1]['bloch'][b]
                 for a in 'XYZ' for b in 'XYZ'}
    return dict(code_mass=float(np.trace(rho).real), correlations=corr, connected=connected)


def observe(state, rho, n, local_logical, local_erasure):
    modules = []
    for q, with_ref in enumerate(local_logical):
        reduced = trace_reference(with_ref)
        modules.append(dict(module=q, logical_density=reduced,
                            **module_metrics(reduced, local_erasure[q] if state is not None else 0.)))
    pairs = []
    for i, j in combinations(range(n), 2):
        if state is not None:
            reduced, sectors = physical_pair(state, (i, j))
        else:
            reduced = logical_subset(rho, n, (i, j))
            sectors = np.zeros((3, 3)); sectors[:2, :2] = reduced.diagonal().real.reshape(2, 2)
        pairs.append(dict(modules=[i, j], logical_density=reduced, joint_outcome_probabilities=sectors,
                          **pair_metrics(reduced, [modules[i], modules[j]])))
    return modules, pairs
