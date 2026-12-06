"""Relocation must retain authority and reject an unrelated imported kernel."""
import types
import unittest
from unittest.mock import patch
import authority
import qk2_sources

class IntegrationTests(unittest.TestCase):
    def test_frozen_bytes_and_real_imports(self):
        authority.verify_inputs()
        for loader, name in [(qk2_sources.load_qk0, 'qk0.py'), (qk2_sources.load_qk1, 'qk1.py')]:
            self.assertEqual(authority.checked(loader().__file__), authority.ROOT / 'runtime' / name)
        self.assertEqual(authority.checked(qk2_sources.load_geometry().__file__),
                         authority.ROOT / 'authorities/native/kernel_physics/geometry.py')

    def test_reject_source_tampering(self):
        with patch('authority.sha', return_value='0' * 64):
            with self.assertRaises(RuntimeError):
                qk2_sources.load_qk0()

    def test_reject_foreign_module(self):
        impostor = types.ModuleType('qk0_accepted_api')
        impostor.__file__ = str(authority.ROOT.parent / 'foreign_kernel.py')
        with patch.dict('sys.modules', {'qk0_accepted_api': impostor}):
            with self.assertRaises(RuntimeError):
                qk2_sources.load_qk0()

    def test_output_cannot_overwrite_repository(self):
        import lab_core
        with self.assertRaises(ValueError):
            lab_core.write_json(authority.ROOT / 'runtime/qk0.py', {})
