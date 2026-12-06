"""Independent accepted-native API and exact-coordinate correspondence audit."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'legacy/integration'))
from lab.engine import rt,verify_sources
from lab.connections import PORTS,port_geometry
from authority import module
from qk2_sources import load_geometry

def audit():
    checked=verify_sources(True);geom=load_geometry();shell=geom.folded_module();vertices=shell.vertices
    native=module('qk24_accepted_control',ROOT/'legacy/runtime/qk2.py');api=native.ControlSimulator()
    images=[vertices.index(geom.rotate_c3(v)) for v in vertices];G=np.eye(18)[:,images]
    assert np.array_equal(api.G,G) and np.array_equal(rt.geometry().G,G)
    assert np.array_equal(G@G@G,np.eye(18)) and np.array_equal(G.conj().T,G@G)
    assert api.shell.source_commit=='83a7c0f5e21e1314a7fcf542dafebd2556433ff7'
    xyz=np.array(json.loads((ROOT/'lab/coordinates.json').read_text())['vertices'])
    assert np.max(abs(xyz-np.array(vertices,dtype=float)))<1e-14
    ports=port_geometry();rows=[]
    for port,(a,b) in PORTS.items():
        midpoint=tuple((vertices[a][k]+vertices[b][k])/2 for k in range(3))
        assert (midpoint[2]>0)==port.startswith('top.')
        assert np.max(abs(np.array(midpoint,dtype=float)-ports['core_original']-ports['anchors'][port]))<1e-14
        for direction,matrix in [('G',G),('Gdag',G.T)]:
            target=ports['traversal'][direction][port];ends=PORTS[target];image=np.argmax(matrix,axis=0)
            assert {int(image[a]),int(image[b])}==set(ends)
            f=geom.rotate_c3
            expected=f(midpoint) if direction=='G' else f(f(midpoint))
            actual=tuple((vertices[ends[0]][k]+vertices[ends[1]][k])/2 for k in range(3))
            assert expected==actual
        rows.append(dict(port=port,site_indices=[a,b],midpoint_exact=list(map(str,midpoint)),G=ports['traversal']['G'][port],Gdag=ports['traversal']['Gdag'][port]))
    # Core is the original rotation-axis reference, not a new mesh vertex.
    center=tuple(geom.CENTROID);assert geom.rotate_c3(center)==center and center not in vertices
    files=[Path(geom.__file__),Path(native.__file__),ROOT/'legacy/runtime/qk1.py',ROOT/'legacy/runtime/data/shell_graph.json',Path(rt.__file__),ROOT/'accepted_qk20/qk20/data/geometry.json',ROOT/'accepted_qk20/authority/CONNECTION_LEDGER.json',ROOT/'lab/coordinates.json']
    assert Path(geom.__file__).resolve()==ROOT/'legacy/authorities/native/kernel_physics/geometry.py'
    assert Path(native.__file__).resolve()==ROOT/'legacy/runtime/qk2.py'
    return dict(passed=True,accepted_source_files=checked,source_commit=api.shell.source_commit,core_axis=dict(x='0',y='sqrt(3)/6',direction=[0,0,1],anchor=list(map(str,center))),
        G_site_image=images,Gdag_site_image=np.argmax(G.T,axis=0).tolist(),ports=rows,
        source_identity=[dict(path=p.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files])

if __name__=='__main__':
    result=audit();(ROOT/'evidence/qk24/PORT_NATIVE_AUDIT.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
