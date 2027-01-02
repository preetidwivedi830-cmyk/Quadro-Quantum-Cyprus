from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "quadro_quantum_cyprus" / "quadro_quantum_cyprus"))
import anjay_forge as forge


def task(number, requires=()):
    return {"id": number, "file": f"part_{number:03d}.py", "requires": list(requires),
            "phase": "test", "role": "contract"}


def source(value):
    return f'def run(context):\n    return {{"value": {value}}}\n'


class ForgeArchitectureTests(unittest.TestCase):
    def test_waves_order_dependencies_and_reject_invalid_graphs(self):
        waves = forge._dependency_waves([task(3, [2]), task(1), task(2, [1]), task(4)])
        self.assertEqual([[t["id"] for t in wave] for wave in waves], [[1, 4], [2], [3]])
        for tasks in ([task(1), task(1)], [task(1, [9])], [task(1, [2]), task(2, [1])]):
            with self.assertRaises(ValueError):
                forge._dependency_waves(tasks)

    def test_context_is_bounded_and_reports_missing_sources(self):
        rows = forge._dependency_context([task(4, [1, 2, 3])], {1: "abcdef", 3: "xyz"}, budget=3)
        self.assertEqual(rows[0]["source"], "abc")
        self.assertTrue(rows[0]["truncated"])
        self.assertEqual(rows[1]["status"], "unavailable")
        self.assertEqual(rows[2]["status"], "omitted_by_budget")

    def test_relevant_interfaces_are_selected_first(self):
        inventory = {"files": [
            {"path": "aaa.py", "module": "aaa", "public_functions": ["render"]},
            {"path": "memory.py", "module": "memory", "public_functions": ["retrieve_memory"]},
        ]}
        rows = forge._select_interfaces("retrieve memory", [task(1)], inventory)
        self.assertEqual(rows[0]["path"], "memory.py")

    def test_partial_provider_response_only_retries_missing_parts(self):
        providers = [{"name": "First"}, {"name": "Second"}]
        calls = []

        def respond(provider, prompt, max_tokens):
            calls.append((provider["name"], prompt))
            if provider["name"] == "First":
                return json.dumps({"files": [{"id": 1, "code": source(1)},
                                             {"id": 2, "code": "import os"}]})
            return json.dumps({"files": [{"id": 2, "code": source(2)}]})

        counts = {}
        with patch.object(forge, "_call_provider", side_effect=respond):
            code, owners, warnings = forge._generate_batch(
                0, [task(1), task(2, [9])], "test project", {"files": []},
                providers, counts, {9: source(9)}
            )
        self.assertEqual(set(code), {1, 2})
        self.assertEqual(owners, {1: "First", 2: "Second"})
        self.assertIn('"id": 9', calls[1][1])
        self.assertNotIn('"id": 1,', calls[1][1])
        self.assertTrue(warnings)
        self.assertEqual(counts, {"First": 1, "Second": 1})

    def test_runtime_blocks_dependents_of_placeholders(self):
        tasks = [task(2, [1]), task(1)]
        code = {1: forge._safe_placeholder(task(1), "test"), 2: source(2)}
        with tempfile.TemporaryDirectory() as temporary:
            report = forge._execute_generated_package(Path(temporary), tasks, code, "test", {"files": []})
        self.assertEqual(report["passed"], 0)
        self.assertEqual(report["not_implemented"], 1)
        self.assertEqual(report["blocked"], 1)
        self.assertEqual([r["status"] for r in report["rows"]], ["not_implemented", "blocked"])

    def test_provider_errors_redact_credentials(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "example-secret"}, clear=True):
            message = forge._provider_error({"name": "Gemini"}, RuntimeError("key example-secret"))
        self.assertNotIn("example-secret", message)

    def test_full_plan_uses_phase_contracts_and_is_acyclic(self):
        tasks = forge._make_tasks("Build a test service", forge.PHASE_FALLBACKS)
        self.assertEqual(len(tasks), 500)
        self.assertEqual(tasks[1]["requires"], [1])
        self.assertEqual(tasks[26]["requires"], [1, 2, 26])
        self.assertEqual(sum(map(len, forge._dependency_waves(tasks))), 500)

    def test_job_packages_dependency_ordered_results_with_mock_provider(self):
        seen = set()

        def generate(index, batch, request, inventory, providers, counts, context):
            for item in batch:
                self.assertTrue(set(item["requires"]).issubset(context))
            values = {item["id"]: source(item["id"]) for item in batch}
            seen.update(values)
            return values, {key: "Test" for key in values}, []

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            job = root / "job"
            job.mkdir()
            project = root / "project"
            project.mkdir()
            (project / "original.py").write_text("def original(): pass\n", encoding="utf-8")
            with patch.dict(forge.JOBS, {"test": {"job_dir": str(job)}}, clear=True), \
                 patch.object(forge, "configured_providers", return_value=[{"name": "Test", "kind": "test"}]), \
                 patch.object(forge, "_phase_plan", return_value=(forge.PHASE_FALLBACKS, "Test")), \
                 patch.object(forge, "_generate_batch", side_effect=generate):
                forge._run_job("test", "Build a test service", str(project))
                state = forge.JOBS["test"]
                self.assertEqual(state["status"], "completed", state.get("message"))
                self.assertEqual(state["runtime_summary"]["passed"], 500)
                self.assertTrue(state["source_files_unchanged"])
                with zipfile.ZipFile(job / "anjay_forge_500.zip") as archive:
                    self.assertIn("manifest.json", archive.namelist())
                    self.assertIn("parts/part_500.py", archive.namelist())
        self.assertEqual(len(seen), 500)


if __name__ == "__main__":
    unittest.main()
