import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import analyze_benchmark_v4 as analyzer  # noqa: E402
import rescore  # noqa: E402


class SavedRunsTest(unittest.TestCase):

    def test_saved_runs_match_golden(self):
        golden = rescore.load_golden()
        scored = rescore.score_saved_runs(golden)

        for name in golden:
            self.assertEqual(golden[name].keys(), scored[name].keys())
            for request_id, expected in golden[name].items():
                with self.subTest(
                    file=name,
                    model=expected["model"],
                    question=expected["question_id"],
                ):
                    self.assertEqual(expected, scored[name][request_id])


if __name__ == "__main__":
    unittest.main()
