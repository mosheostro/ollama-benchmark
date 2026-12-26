import contextlib
import io
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import analyze_benchmark_v4 as analyzer  # noqa: E402
import rescore  # noqa: E402


CONFIG = analyzer.normalize_evaluation_config(
    analyzer.load_json(analyzer.CONFIG_PATH)
)


def judge(question_id, answer):
    rule = CONFIG["questions"][question_id]
    return analyzer.evaluate_response(answer, rule)["judgment"]


def make_record(answer, question_id="Q02", number=1, **fields):
    return {
        "request_id": f"r{number}",
        "question_id": question_id,
        "model": "m",
        "category": "c",
        "status": "success" if answer.strip() else "empty_response",
        "completion_status": "completed",
        "inference_phase": "warm_inference",
        "answer": answer,
        "thinking_length_chars": 0,
        "metrics": {},
        **fields,
    }


def evaluate_records(*records):
    return analyzer.evaluate_quality(
        {"results": list(records), "models": ["m"]},
        CONFIG,
    )


def printed(function, *args):
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        function(*args)
    return output.getvalue()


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



class UnansweredTest(unittest.TestCase):

    def assert_not_evaluated(self, record):
        evaluations, summary = evaluate_records(record)
        self.assertEqual("not_evaluated", evaluations[0]["evaluation_status"])
        self.assertIsNone(evaluations[0]["judgment"])
        self.assertFalse(evaluations[0]["manual_review_required"])
        self.assertTrue(evaluations[0]["reason"])
        self.assertTrue(evaluations[0]["evidence"])
        self.assertIsNone(summary["m"]["pass_rate_percent"])

    def test_empty_answer(self):
        self.assert_not_evaluated(make_record(""))

    def test_truncated_answer(self):
        self.assert_not_evaluated(
            make_record("Paris", completion_status="length_limit_reached")
        )

    def test_coverage_is_shown_next_to_pass_rate(self):
        _, summary = evaluate_records(
            *(make_record("Paris", number=n) for n in range(9)),
            make_record("", number=9),
        )
        table = printed(analyzer.print_judgment_table, summary, {}, {})

        self.assertEqual(100.0, summary["m"]["pass_rate_percent"])
        self.assertRegex(table, r"ANSWERED\s+PASS %")
        self.assertRegex(table, r"9/10\s+100\.0")


if __name__ == "__main__":
    unittest.main()
