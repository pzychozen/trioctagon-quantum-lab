"""QK0: a NumPy-only three-state simulator with two adopted real controls.

Basis order is (0, 1, 2), R(x0,x1,x2)=(x2,x0,x1). No native kernel
imports, clock, radial nonlinearity, phase synchronizer, or geometry are used.
"""
from numbers import Real

import numpy as np

TOL = 2e-12
R = np.eye(3, dtype=complex)[[2, 0, 1]]
L = R + R.conj().T - 2 * np.eye(3)
P = -L / 3
C = 1j * (R - R.conj().T) / np.sqrt(3)
PROJECTORS = (np.eye(3) - P, (P + C) / 2, (P - C) / 2)
for _matrix in (R, L, P, C, *PROJECTORS):
    _matrix.setflags(write=False)


def _real(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f'{name} must be a finite real scalar')
    try:
        value = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be a finite real scalar') from exc
    if not np.isfinite(value):
        raise ValueError(f'{name} must be a finite real scalar')
    return value


def initialize(amplitudes, *, normalize=False):
    """Copy a finite normalized vector, or explicitly normalize a nonzero one.

    Normalization is opt-in and occurs only here, never after gate application.
    It retains relative amplitudes and phases, including the common phase.
    """
    try:
        vector = np.array(amplitudes, dtype=np.complex128, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('state must contain three finite complex amplitudes') from exc
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError('state must contain three finite complex amplitudes')
    scale = max(np.max(np.abs(vector.real)), np.max(np.abs(vector.imag)))
    if scale == 0:
        raise ValueError('the zero vector is not a quantum state')
    if normalize:
        vector /= scale
        vector /= np.linalg.norm(vector)
    with np.errstate(over='ignore', invalid='ignore'):
        norm2 = np.vdot(vector, vector).real
    if not np.isfinite(norm2) or abs(norm2 - 1) > TOL:
        raise ValueError('state must have unit norm; use normalize=True explicitly')
    return vector


def gate(alpha, beta):
    """U=E0+exp(-i(alpha+beta))E+ +exp(-i(alpha-beta))E-.

    Angles are dimensionless software controls, not native physical rates.
    Separate phasors avoid overflow when summing two finite control values.
    """
    alpha, beta = _real(alpha, 'alpha'), _real(beta, 'beta')
    a, b = np.exp(-1j * alpha), np.exp(-1j * beta)
    e0, plus, minus = PROJECTORS
    return e0 + a * b * plus + a * b.conjugate() * minus


def apply(amplitudes, alpha, beta):
    """Return U times the validated state, without renormalizing the result."""
    result = gate(alpha, beta) @ initialize(amplitudes)
    norm2 = np.vdot(result, result).real
    if not np.isfinite(norm2) or abs(norm2 - 1) > TOL:
        raise ArithmeticError('unitary step failed norm check; result was not normalized')
    return result


def inverse(amplitudes, alpha, beta):
    """Apply U(alpha,beta) dagger to a normalized state."""
    return apply(amplitudes, -_real(alpha, 'alpha'), -_real(beta, 'beta'))


def channel_probabilities(amplitudes):
    return np.abs(initialize(amplitudes)) ** 2


def mode_probabilities(amplitudes):
    """Probabilities in balanced, C=+1, C=-1 order."""
    vector = initialize(amplitudes)
    return np.array([np.linalg.norm(e @ vector) ** 2 for e in PROJECTORS])


def chirality_expectation(amplitudes):
    """One scalar <C>, distinct from the three raw native pair readouts."""
    vector = initialize(amplitudes)
    return float(np.vdot(vector, C @ vector).real)


def dilation(g):
    """Six-dimensional [[M,-S],[S,M]], ancilla-major basis (0, then 1).

    M=I+gL and S=sqrt(1-(1-3g)^2)P; supported domain 0 <= g <= 2/3.
    This is a dilation of coupling only, not a full native quantum update.
    """
    g = _real(g, 'g')
    if not 0 <= g <= 2 / 3:
        raise ValueError('coupling dilation requires 0 <= g <= 2/3')
    m = PROJECTORS[0] + (1 - 3 * g) * P
    s = np.sqrt(3 * g * (2 - 3 * g)) * P
    return np.block([[m, -s], [s, m]])


def successful_branch(amplitudes, g):
    """Return unnormalized ancilla-0 branch and its probability, not a gate.

    The input is |0> tensor psi. Normalizing a nonzero output would be
    conditional postselection; it is deliberately not done here.
    """
    vector = initialize(amplitudes)
    joint = dilation(g) @ np.concatenate((vector, np.zeros(3, dtype=complex)))
    branch = joint[:3]
    return branch, float(np.vdot(branch, branch).real)


if __name__ == '__main__':
    import json
    psi = initialize([1 + 2j, -3 + 0.5j, 0.75 - 1j], normalize=True)
    moved = apply(psi, 0, 2 * np.pi / 3)
    branch, probability = successful_branch(psi, 1 / 60)
    print(json.dumps({
        'input_amplitudes_re_im': [[z.real, z.imag] for z in psi],
        'forward_transfer_re_im': [[z.real, z.imag] for z in moved],
        'transfer_max_abs_error': float(np.max(np.abs(moved - R @ psi))),
        'mixer_channel_probabilities': channel_probabilities(apply([1, 0, 0], 2 * np.pi / 3, 0)).tolist(),
        'mode_probabilities': mode_probabilities(psi).tolist(),
        'chirality_expectation': chirality_expectation(psi),
        'coupling_success_probability': probability,
        'coupling_unnormalized_branch_re_im': [[z.real, z.imag] for z in branch],
    }, indent=2))
