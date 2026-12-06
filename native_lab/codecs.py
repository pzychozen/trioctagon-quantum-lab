"""Explicit wire formats. Only messages are quantized, never live native state."""
import struct
import numpy as np
CODES={'continuous':0,'phase12':1,'relative12':2,'ternary':3}
HEADER=struct.Struct('<BBBBHHHI') # version, codec, count, reserved, source, target, channel, tick
def _pack4(values):
    v=list(values);return bytes(int(v[i])|((int(v[i+1]) if i+1<len(v) else 0)<<4) for i in range(0,len(v),2))
def _unpack4(b,n):
    out=np.array([(b[i//2]>>(4*(i%2)))&15 for i in range(n)])
    if np.any(out>=12):raise ValueError('Invalid twelve-sector symbol')
    return out
def encode(values,codec,source=0,target=0,tick=0,channel=0):
    v=np.asarray(values,dtype=complex).reshape(-1);n=len(v)
    if n not in (1,3) or not np.all(np.isfinite(v)) or codec not in CODES:raise ValueError('Unsupported finite payload')
    if codec=='continuous':body=np.stack([v.real,v.imag],-1).astype('<f8').tobytes();semantic_bits=128*n
    elif codec=='phase12':
        sectors=np.floor((np.angle(v)%(2*np.pi))*12/(2*np.pi)+.5).astype(int)%12
        body=abs(v).astype('<f8').tobytes()+_pack4(sectors);semantic_bits=64*n+4*n
    elif codec=='relative12':
        common=float(np.angle(v[0]));rel=np.floor(((np.angle(v[1:])-common)%(2*np.pi))*12/(2*np.pi)+.5).astype(int)%12
        body=abs(v).astype('<f8').tobytes()+struct.pack('<d',common)+_pack4(rel);semantic_bits=64*n+64+4*(n-1)
    else:
        if n!=1 or v[0].imag!=0:raise ValueError('Ternary encoder accepts one real diagnostic only')
        body=bytes([int(np.sign(v[0].real))+1]);semantic_bits=2
    wire=HEADER.pack(1,CODES[codec],n,0,source,target,channel,tick)+body
    decoded=decode(wire)
    return wire,decoded,dict(codec=codec,payload_semantic_bits=semantic_bits,payload_storage_bits=8*len(body),header_bits=HEADER.size*8,total_wire_bits=8*len(wire),reconstruction_error=float(np.linalg.norm(decoded-v)),common_phase='quantized absolute' if codec=='phase12' else 'retained binary64' if codec in ('continuous','relative12') else 'not retained; diagnostic only',amplitude='retained binary64' if codec!='ternary' else 'not retained; sign only')
def decode(wire):
    if len(wire)<HEADER.size:raise ValueError('Truncated packet')
    version,codec,n,reserved,src,dst,channel,tick=HEADER.unpack(wire[:HEADER.size]);b=wire[HEADER.size:]
    if version!=1 or reserved!=0 or codec not in CODES.values() or n not in (1,3):raise ValueError('Unsupported packet')
    lengths={0:16*n,1:8*n+(n+1)//2,2:8*n+8+n//2,3:1}
    if len(b)!=lengths[codec] or codec==3 and (n!=1 or b[0]>2):raise ValueError('Invalid packet length/symbol')
    if codec==0:
        a=np.frombuffer(b,dtype='<f8').reshape(n,2);out=a[:,0]+1j*a[:,1]
    elif codec in (1,2):
        amp=np.frombuffer(b[:8*n],dtype='<f8')
        if np.any(amp<0):raise ValueError('Negative amplitude')
        if codec==1:phase=_unpack4(b[8*n:],n)*2*np.pi/12
        else:phase=struct.unpack('<d',b[8*n:8*n+8])[0]+np.r_[0,_unpack4(b[8*n+8:],n-1)*2*np.pi/12]
        out=amp*np.exp(1j*phase)
    else:out=np.array([complex(b[0]-1)])
    if not np.all(np.isfinite(out)):raise ValueError('Nonfinite decoded message')
    return out
