import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from train import evaluate


class QualityGateTests(unittest.TestCase):
    def test_baseline_accepts_repeatably(self):
        report = evaluate("baseline", 0.80)
        self.assertTrue(report["accepted"])
        self.assertEqual(report, evaluate("baseline", 0.80))
        self.assertNotEqual(report["training_sha256"], report["evaluation_sha256"])

    def test_boundary_includes_equality(self):
        measured = evaluate("baseline", 0.80)["accuracy"]
        self.assertTrue(evaluate("baseline", measured)["accepted"])
        self.assertFalse(evaluate("baseline", measured + 0.0001)["accepted"])

    def test_regression_changes_only_evaluation_data(self):
        baseline = evaluate("baseline", 0.80)
        changed = evaluate("reversed-labels", 0.80)
        self.assertEqual(baseline["decision_boundary"], changed["decision_boundary"])
        self.assertEqual(baseline["training_sha256"], changed["training_sha256"])
        self.assertNotEqual(baseline["evaluation_sha256"], changed["evaluation_sha256"])
        self.assertFalse(changed["accepted"])

    def test_cli_writes_evidence_for_both_exit_codes(self):
        entrypoint = Path(__file__).resolve().parents[1] / "train.py"
        with tempfile.TemporaryDirectory() as work:
            for scenario, expected_code in (("baseline", 0), ("reversed-labels", 1)):
                with self.subTest(scenario=scenario):
                    report_path = Path(work) / scenario / "result.json"
                    result = subprocess.run(
                        [sys.executable, "-B", str(entrypoint), "--scenario", scenario,
                         "--report", str(report_path)],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(result.returncode, expected_code, msg=result.stderr)
                    report = json.loads(report_path.read_text(encoding="utf-8"))
                    self.assertEqual(report["accepted"], expected_code == 0)
                    self.assertEqual(report, json.loads(result.stdout))


if __name__ == "__main__":
    unittest.main()
