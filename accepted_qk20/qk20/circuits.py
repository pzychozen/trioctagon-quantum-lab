"""Complete example circuits compiled to the declared hypothetical alphabet."""
import numpy as np
from .runtime import Operation as Op,Circuit
def hadamard(q):return [Op('Y',(q,),np.pi/2),Op('X',(q,),np.pi)] # -i H
def cz(a,b):return [Op('entangle',(a,b),np.pi/2),Op('Z',(a,),np.pi/2),Op('Z',(b,),np.pi/2)] # -i CZ
def cnot(a,b):return hadamard(b)+cz(a,b)+hadamard(b) # i CNOT
def bell():return Circuit(2,hadamard(0)+cnot(0,1),'bell')
def reversal():
    b=bell();return Circuit(2,b.operations+b.inverse().operations,'entanglement_reversal')
def grover(target=3):
    if target not in range(4):raise ValueError('target must be 0..3')
    flips=[Op('X',(q,),np.pi) for q in range(2) if not (target>>(1-q))&1]
    hs=hadamard(0)+hadamard(1);xs=[Op('X',(q,),np.pi) for q in range(2)]
    return Circuit(2,hs+flips+cz(0,1)+flips+hs+xs+cz(0,1)+xs+hs,f'grover_{target}')
