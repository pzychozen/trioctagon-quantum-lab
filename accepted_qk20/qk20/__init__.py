"""QK20: hypothetical direct group-algebra controls; not native hardware."""
from .runtime import Geometry, State, Operation, Circuit, NoiseInterval, initialize, encode, decode, execute, logical_execute
from .circuits import bell, reversal, grover, hadamard, cnot
