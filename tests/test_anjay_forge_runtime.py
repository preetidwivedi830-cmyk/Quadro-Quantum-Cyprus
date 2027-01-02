from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = PROJECT_ROOT / "quadro_quantum_cyprus" / "quadro_quantum_cyprus"
sys.path.insert(0, str(PACKAGE_ROOT))

import anjay_forge


class ForgeRuntimeTests(unittest.TestCase):
    def test_valid_module_passes_static_validation(self):
        source = (
            '"""Small test module."""\n'
            "from __future__ import annotations\n"
            "def run(context: dict) -> dict:\n"
            "    return {'status': 'ok'}\n"
        )
        self.assertEqual(anjay_forge._validate_generated_code(source, "part_001.py"), [])

    def test_unsafe_import_is_rejected(self):
        source = (
            '"""Unsafe import test."""\n'
            "import os\n"
            "def run(context: dict) -> dict:\n"
            "    return {'status': 'bad'}\n"
        )
        errors = anjay_forge._validate_generated_code(source, "part_001.py")
        self.assertTrue(any("import is not allowed" in error for error in errors))

    def test_runtime_executes_dependency_ladder_and_captures_output(self):
        tasks = [
            {"id": 1, "file": "part_001.py", "requires": [], "phase": "test", "role": "first"},
            {"id": 2, "file": "part_002.py", "requires": [1], "phase": "test", "role": "second"},
        ]
        code = {
            1: (
                '"""First test part."""\n'
                "def run(context: dict) -> dict:\n"
                "    print('first output captured')\n"
                "    return {'value': 42}\n"
            ),
            2: (
                '"""Second test part."""\n'
                "def run(context: dict) -> dict:\n"
                "    assert context['dependency_results']['part_001']['value'] == 42\n"
                "    print('dependency connected')\n"
                "    return {'status': 'integrated'}\n"
            ),
        }
        with tempfile.TemporaryDirectory() as temporary:
            report = anjay_forge._execute_generated_package(
                Path(temporary), tasks, code, "runtime test", {"files": []}
            )
        self.assertEqual(report["passed"], 2)
        self.assertEqual(report["failed"], 0)
        self.assertIn("dependency connected", report["rows"][1]["stdout"])

    def test_safe_placeholder_is_valid_and_explicitly_unimplemented(self):
        task = {"id": 9, "phase": "testing"}
        source = anjay_forge._safe_placeholder(task, "provider did not return code")
        self.assertEqual(anjay_forge._validate_generated_code(source, "part_009.py"), [])
        self.assertIn('"status": "not_implemented"', source)

    def test_runtime_exception_is_reported(self):
        tasks = [
            {"id": 1, "file": "part_001.py", "requires": [], "phase": "test", "role": "failure"},
        ]
        code = {
            1: (
                '"""Runtime failure test."""\n'
                "def run(context: dict) -> dict:\n"
                "    raise ValueError('intentional test failure')\n"
            )
        }
        with tempfile.TemporaryDirectory() as temporary:
            report = anjay_forge._execute_generated_package(
                Path(temporary), tasks, code, "runtime failure test", {"files": []}
            )
        self.assertEqual(report["failed"], 1)
        self.assertIn("ValueError", report["rows"][0]["error"])


if __name__ == "__main__":
    unittest.main()
