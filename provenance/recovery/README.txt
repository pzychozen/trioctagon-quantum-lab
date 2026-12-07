Bounded recovery authority

DERIVATION.txt is a byte-identical copy from the accepted
AUXILIARY_RECORD_EXPERIMENT_20261206_01 research checkpoint.
SHA-256: b438eb2983b44fbb12ccdbb65e9440e0a5b1ef9140d69b5e5ae10949d95eb3cc

The application implements only the prepared |0> flag interaction and fixed
record measurements/corrections. The derivation includes additional research
that is NOT being integrated (general spectral instruments, repeated protocols,
unknown auxiliary preparation and auxiliary scrambling studies).

Existing QK20 source identities are retained in provenance/PRESERVED_INPUTS.json.
The new recovery export also hashes every directly relevant application source
and geometry authority. Import path verification remains in lab/engine.py.

For leakage, the same flag preparation/writer is followed by the original
site-phase disturbance U_v = I + d |v><v|, d = exp(-i lambda)-1. The full
18-coordinate path is compared against the independently evaluated channel:
  w = E*|v>,   code = I + d w w*,
  loss reference amplitude = d sqrt(<v|P0|v>) w* (flag output).
The orthogonal erasure output is retained with its reference. No leakage is
postselected away. This is a declared equivalent channel; an ordinary two-qubit
Hilbert space on its own has no geometric erasure sector.

The user's Research Integration Assessment authorized I1–I4 as internal software
engineering. This candidate makes no publication or scientific novelty claim.
