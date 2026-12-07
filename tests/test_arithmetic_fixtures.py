"""Quarantined research regressions. They do NOT install a candidate engine."""
from pathlib import Path
import hashlib,importlib.util,json,sys,unittest
from fractions import Fraction
import numpy as np
P=Path(__file__).resolve().parents[1]
F=P/'tests/fixtures/native_arithmetic'

class NativeResearchFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # mpmath is a test-only dependency; no app dependency or runtime import.
        import mpmath
        spec=importlib.util.spec_from_file_location('qk33_frozen_foundation',F/'foundation.py')
        cls.f=importlib.util.module_from_spec(spec);spec.loader.exec_module(cls.f)
        cls.cases={v['id']:v for v in json.loads((F/'CASES.json').read_text())['cases']}
    def test_frozen_research_identity_and_actual_app_native_identity(self):
        manifest=json.loads((F/'PROVENANCE.json').read_text(encoding='utf-8-sig'))
        for row in manifest['files']:self.assertEqual(hashlib.sha256((F/row['path']).read_bytes()).hexdigest(),row['sha256'])
        self.assertEqual((P/'native_lab/vendor/kernel_physics/dynamics.py').read_bytes(),(F/'authority/accepted_precision/source/native_dynamics.py').read_bytes())
    def test_exact_product_collision_and_rotated_counterexamples(self):
        f=self.f
        a=.9900000000000001;b=.99;g=f.DEFAULT.g
        self.assertNotEqual(Fraction(a)*Fraction(g),Fraction(b)*Fraction(g))
        self.assertEqual(g*a,g*b)
        for i,phase in enumerate((1,1j,-1,-1j)):
            with self.subTest(rotation_index=i):
                z=phase*np.array([0j,a*1j,-b*1j]);ref=f.reference(z)
                candidate,meta=f.filtered(z)
                np.testing.assert_allclose(candidate,ref,atol=3e-14,rtol=3e-14)
                if i in (0,2):self.assertGreater(np.max(abs(f.evaluate('fsum',z,f.DEFAULT)[0]-ref)),.003)
        # Known fsum failure is expected, not a requirement on the preserved engine.
    def test_exact_zero_and_legacy_cancellation_limit(self):
        f=self.f;c=f.native.DynamicsConfig(1,0,1/300,(1,1,1));z=np.array([1+1j,1,-1])
        x,y=f.old.exact_pre_component(z,c,0);self.assertEqual((x,y),(0,0))
        out,meta=f.filtered(z,c);self.assertEqual(out[0],0j);self.assertIn(0,meta['exact_zero_confirmed'])
        self.assertTrue(np.all(f.native.arg0(np.array([0j,complex(-0.,-0.)]))==0))
        case=self.cases['cancellation_1'];z=np.array([complex(float.fromhex(x),float.fromhex(y)) for x,y in case['hex_components']]);c=f.native.DynamicsConfig(**case['config']);ref=f.reference(z,c)
        self.assertGreater(np.max(abs(f.evaluate('accepted',z,c)[0]-ref)),.003)
        np.testing.assert_allclose(f.filtered(z,c)[0],ref,atol=3e-13,rtol=3e-13)
    def test_canonical_payload_and_exact_signed_relationships(self):
        f=self.f;data=json.loads((F/'REGRESSIONS.json').read_text());payload=bytes.fromhex(data['decoding']['payload_hex'])
        decoded=f.decode(payload,'polar20_12',canonical=True)
        self.assertEqual(decoded[0],0j);self.assertEqual(decoded[2],-decoded[1])
        golden=json.loads((F/'CANONICAL_GOLDEN.json').read_text())
        self.assertEqual([[v.real.hex(),v.imag.hex()] for v in decoded],golden['decoded_hex'])
        # Exact integer grid identities, not proximity snapping near an axis.
        for code in (0,1,127,512,901,1023):
            v=f.symmetric_value(1.,code,12,True)
            self.assertEqual(f.symmetric_value(1.,code+2048,12,True),-v)
            self.assertEqual(f.symmetric_value(1.,code+1024,12,True),complex(-v.imag,v.real))
            self.assertEqual(f.symmetric_value(1.,-code,12,True),v.conjugate())
        with self.assertRaises(ValueError):f.decode(np.array([1],dtype='<u4').tobytes(),'polar20_12',True)

if __name__=='__main__':unittest.main()
