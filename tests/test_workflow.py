import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "experiments" / "run.py"


class WorkflowTests(unittest.TestCase):
    def run_workflow(self, *args):
        return subprocess.run(
            [sys.executable, str(RUNNER), *args],
            check=True, capture_output=True, text=True, cwd=ROOT,
        ).stdout

    def test_figure2_plan_orders_each_server_before_its_clients(self):
        lines = self.run_workflow("figure2").splitlines()
        llama = lines.index("[serve] Start the patched vLLM server for llama31_8b")
        qwen = lines.index("[serve] Start the patched vLLM server for qwen3_14b")
        self.assertIn("[generate] llama31_8b:", lines[llama + 1])
        self.assertIn("[generate] llama31_8b:", lines[qwen - 1])
        self.assertIn("[generate] qwen3_14b:", lines[qwen + 1])

    def test_setup_preview_only_prints_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            runs = Path(directory) / "new"
            plan = self.run_workflow("toolsandbox", "--stage", "setup", "--dry-run",
                                     "--commands", "--runs", str(runs))
            self.assertIn("165848b9a78cead7ca7fe7c89c688b58e6501219", plan)
            self.assertFalse(runs.exists())

    def test_results_from_unified_entry_point(self):
        results = json.loads(self.run_workflow("results"))
        self.assertEqual(results["primary_retail"]["changed_other_order_after_rejection"], 122)
        self.assertEqual([row["counts"][2] for row in results["figure2"]["conditions"]], [128, 12, 25])


if __name__ == "__main__":
    unittest.main()
