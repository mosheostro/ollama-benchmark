import contextlib
import io
import json
import os
import sys
import tempfile
import time
import unittest
from copy import deepcopy
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import analyze_benchmark_v4 as analyzer  # noqa: E402
import rescore  # noqa: E402


DIAGNOSTIC_RUNS = analyzer.DATA_DIR / "diagnostic_runs"
SLEEP_RUN = DIAGNOSTIC_RUNS / "benchmark_v4_20261228_115905.json"
SECOND_CLIENT_RUN = DIAGNOSTIC_RUNS / "benchmark_v4_20261228_182507.json"

PILOT_RUN = analyzer.RESULTS_DIR / "benchmark_v4_20261228_202105.json"

CONFIG = analyzer.normalize_evaluation_config(
    analyzer.load_json(analyzer.CONFIG_PATH)
)


def load_diagnostic_run(path):
    benchmark = analyzer.load_json(path)
    analyzer.mark_suspended_requests(benchmark)
    return benchmark


def judge(question_id, answer):
    rule = CONFIG["questions"][question_id]
    return analyzer.evaluate_response(answer, rule)["judgment"]


def pilot_answer(model, question_id):
    return next(
        record["answer"]
        for record in analyzer.load_json(PILOT_RUN)["results"]
        if record["model"] == model and record["question_id"] == question_id
    )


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



class KeywordTest(unittest.TestCase):

    def check(self, expected, question_id, *answers):
        for answer in answers:
            with self.subTest(question=question_id, answer=answer):
                self.assertEqual(expected, judge(question_id, answer))

    def test_wrong_answers_fail(self):
        self.check("FAIL", "Q01", "RAG is not Retrieval-Augmented Generation.")
        self.check("FAIL", "Q02", "The capital of France is Lyon, not Paris.")
        self.check("FAIL", "Q05", "950 documents.", "195", "95.5 documents")
        self.check(
            "FAIL", "Q08",
            "10240 bytes", "1000 bytes, not 1024.", "It is 1024.5",
        )

    def test_unicode_variants_pass(self):
        self.check(
            "PASS", "Q01",
            "RAG is Retrieval Augmented Generation.",
            "RAG is Retrieval\u2011Augmented Generation.",
            "**Retrieval**-Augmented Generation",
        )
        self.check(
            "PASS", "Q08",
            "1024", "1,024 bytes", "**1024** bytes", "1\u202f024 bytes",
            "2^10 bytes", "2\u00b9\u2070 bytes",
            "1 KiB = 1024 bytes, not 1000.",
        )

    def test_underscore_emphasis_does_not_matter(self):
        self.check("PASS", "Q01", "_Retrieval-Augmented Generation_")
        self.check(
            "PASS", "Q02",
            "The capital of France is _Paris_.", "It is __Paris__.",
        )
        self.check("PASS", "Q05", "_95_ documents are not retrieved.")
        self.check("PASS", "Q08", "_1024_ bytes")
        self.check(
            "PASS", "Q09",
            "_Embeddings_ are _numbers_ that _represent_ _meaning_.",
        )
        self.check("FAIL", "Q02", "It is Lyon, not _Paris_.")
        self.check("MANUAL_REVIEW", "Q02", "_Paris_ is not the capital.")

    def test_unit_may_be_attached_to_a_number(self):
        self.check("PASS", "Q08", "1 KiB = 1024B", "1024bytes", "1,024B")
        self.check("FAIL", "Q08", "10240B", "1024.5B", "1024\u00b2", "x1024")
        self.check("FAIL", "Q02", "Parisian")

    def test_zero_decimals_do_not_matter(self):
        self.check("PASS", "Q08", "1024.0 bytes", "1,024.00 bytes")
        self.check("PASS", "Q05", "95.0 documents")
        self.check(
            "FAIL", "Q08",
            "1024.05 bytes", "1.024 bytes", "10240.0 bytes", "1024.000 bytes",
        )
        self.check("FAIL", "Q05", "95.000 documents", "95.01")

    def test_mixed_evidence_needs_review(self):
        self.check("MANUAL_REVIEW", "Q08", "1024 bytes. No, not 1024.")

    def test_negation_after_term(self):
        self.check(
            "MANUAL_REVIEW", "Q02",
            "Paris is not the capital",
            "Paris isn't the capital",
            "Paris isn\u2019t the capital",
            "Paris is not the capital. Paris is a city.",
        )
        self.check("MANUAL_REVIEW", "Q08", "1024 bytes is not correct")
        self.check(
            "PASS", "Q02",
            "Paris, not Lyon.", "The capital is Paris. It is not Lyon.",
        )

    def test_not_retrieved_is_a_correct_answer(self):
        self.check(
            "PASS", "Q05",
            "95 are not retrieved",
            "95 documents are not retrieved",
            "95 documents aren't retrieved",
            "Documents not retrieved: 95",
        )


class ConceptGroupsTest(unittest.TestCase):

    def test_nonsense_does_not_pass(self):
        self.assertEqual("FAIL", judge(
            "Q04", "Retrieval deletes documents and hides information."
        ))
        self.assertEqual("MANUAL_REVIEW", judge(
            "Q09", "Embeddings are numbers that represent the price of a GPU."
        ))
        self.assertEqual("MANUAL_REVIEW", judge(
            "Q09", "Embeddings represent the price of a GPU in a "
            "multi-dimensional grid."
        ))

    def test_multi_dimensional_space_is_numeric(self):
        self.assertEqual("PASS", judge(
            "Q09", pilot_answer("deepseek-r1:8b", "Q09")
        ))
        for place in (
            "multi-dimensional space", "multidimensional space",
            "multi-dimensional grid", "multidimensional grid",
        ):
            with self.subTest(place=place):
                self.assertEqual("PASS", judge(
                    "Q09", f"Embeddings map similar words close together "
                    f"in a {place}."
                ))

    def test_short_correct_answer_is_not_failed(self):
        for answer in (
            "It provides the model with accurate context.",
            "The main purpose of retrieval is to provide the model "
            "with accurate context.",
        ):
            with self.subTest(answer=answer):
                self.assertEqual("MANUAL_REVIEW", judge("Q04", answer))

    def test_all_some_none(self):
        rule = {"all_of": [["alpha"], ["beta", "gamma"]]}
        for answer, expected in (
            ("alphas and gamma", "PASS"),
            ("alpha only", "MANUAL_REVIEW"),
            ("the xalpha", "FAIL"),
            ("not alpha, not beta", "FAIL"),
        ):
            with self.subTest(answer=answer):
                result = analyzer.evaluate_semantic_concepts(answer, rule)
                self.assertEqual(expected, result["judgment"])
                self.assertEqual(
                    expected == "MANUAL_REVIEW",
                    result["manual_review_required"],
                )



class ReasoningTest(unittest.TestCase):

    def test_split_reasoning(self):
        for answer, expected in (
            ("<think>hmm</think>\n\nParis", ("Paris", "hmm")),
            ("\n<think>\nhmm\n</think>Paris", ("Paris", "hmm")),
            ("<think>hmm", ("", "hmm")),
            ("Use the <think> tag.", ("Use the <think> tag.", "")),
            ("\nParis", ("\nParis", "")),
        ):
            with self.subTest(answer=answer):
                self.assertEqual(expected, analyzer.split_reasoning(answer))

    def test_only_the_final_answer_is_scored(self):
        evaluations, _ = evaluate_records(
            make_record("<think>Paris?</think>Lyon", number=1),
            make_record("<think>Lyon?</think>Paris", number=2),
            make_record("<think>Paris", number=3),
            make_record("<think>Paris</think>\n", number=4),
        )
        self.assertEqual(
            ["FAIL", "PASS", None, None],
            [e["judgment"] for e in evaluations],
        )
        self.assertEqual("not_evaluated", evaluations[2]["evaluation_status"])
        self.assertEqual("not_evaluated", evaluations[3]["evaluation_status"])

    def test_lengths_separate_answer_and_reasoning(self):
        lengths = analyzer.calculate_response_length(
            [make_record("<think>12345</think>Paris", thinking_length_chars=2)],
            ["m"],
        )["m"]
        self.assertEqual(5, lengths["characters"]["total"])
        self.assertEqual(1, lengths["words"]["total"])
        self.assertEqual(7, lengths["thinking_characters"]["total"])


class AnswerFirstTest(unittest.TestCase):

    def test_other_leading_number_needs_review(self):
        self.assertEqual(
            "MANUAL_REVIEW",
            judge("Q05", "5 documents, because 95 were retrieved."),
        )
        self.assertEqual("PASS", judge("Q05", "**95** documents remain."))

    def test_number_in_words_is_not_failed(self):
        for answer in (
            "Ninety-five documents are not retrieved.",
            "The answer is ninety five.",
            "Ninety\u2011five, because 100 - 5 = 95.",
        ):
            with self.subTest(answer=answer):
                self.assertEqual("MANUAL_REVIEW", judge("Q05", answer))

        self.assertEqual("PASS", judge("Q05", "95 (ninety-five) documents."))
        self.assertEqual("FAIL", judge("Q05", "Ninety documents."))


class WordCountTest(unittest.TestCase):

    def test_only_tokens_with_a_letter_or_digit_are_words(self):
        for answer, expected in (
            ("Learning from data", "PASS"),
            ("Learning - from data", "PASS"),
            ("**Learning** \u2014 from data", "PASS"),
            ("Learning from data .", "PASS"),
            ("\u041e\u0431\u0443\u0447\u0435\u043d\u0438\u0435 \u043d\u0430 \u0434\u0430\u043d\u043d\u044b\u0445", "PASS"),
            ("Learning - data", "FAIL"),
            ("Machines learning from data", "FAIL"),
            ("- - -", "FAIL"),
        ):
            with self.subTest(answer=answer):
                self.assertEqual(expected, judge("Q06", answer))



class SubjectPropertyTest(unittest.TestCase):

    def check(self, expected, *answers):
        for answer in answers:
            with self.subTest(answer=answer):
                self.assertEqual(expected, judge("Q03", answer))

    def test_correct_answers_pass(self):
        self.check(
            "PASS",
            "Lists are mutable, tuples are immutable.",
            "Lists are mutable; tuples are immutable. Both allow duplicates.",
            "Mutable lists, immutable tuples.",
            "Lists are not immutable; tuples are not mutable.",
            "- **List**:\n  - Mutable\n- **Tuple**:\n  - Immutable",
            "| | List | Tuple |\n|---|---|---|\n| Mutability | Mutable | Immutable |",
            "| | Tuple | List |\n|---|---|---|\n| Mutability | Immutable | Mutable |",
            "| Type | Mutable |\n|---|---|\n\nA list is mutable. A tuple is immutable.",
            "| List | Mutable |\n| Tuple | Immutable |",
            "| | Python List `[]` | Python Tuple `()` |\n|---|---|---|\n| Kind | Mutable | Immutable |",
            "Lists are mutable. A tuple is like a list, but immutable.",
            "Unlike lists, which are mutable, tuples are immutable.",
            "Lists are mutable. Tuples are immutable and cannot be made mutable.",
            "Lists, unlike tuples, are mutable. Tuples, unlike lists, are immutable.",
            "Lists in Python, unlike tuples, are mutable. Tuples are immutable.",
            "Lists, in contrast to tuples, are mutable; "
            "tuples, in contrast to lists, are immutable.",
            "Use a list over a tuple when you need mutable data, "
            "and a tuple over a list when you need immutable data.",
            "Lists differ from tuples in that they are mutable. "
            "Tuples differ from lists in that they are immutable.",
            "Lists are mutable, unlike tuples, which are immutable.",
            "Lists are mutable, unlike tuples (immutable).",
        )

    def test_reversed_answers_fail(self):
        self.check(
            "FAIL",
            "A list is immutable and a tuple is mutable.",
            "Lists are not mutable, tuples are immutable.",
            "Lists, unlike tuples, are immutable. Tuples, unlike lists, are mutable.",
            "| | List | Tuple |\n|---|---|---|\n| Mutability | Immutable | Mutable |",
        )

    def test_undecidable_answers_need_review(self):
        self.check(
            "MANUAL_REVIEW",
            "Unlike tuples, lists are mutable.",
            "Lists can be changed, tuples cannot.",
            "Lists are mutable. Lists are immutable. Tuples are immutable.",
            "Neither is mutable.",
            "Tuples are immutable, unlike lists.",
            "A tuple is like a list, but immutable.",
            "Lists use brackets.",
            "Lists are mutable, tuples are immutable. Tuples do not allow duplicates.",
        )



class UncertaintyTest(unittest.TestCase):

    def check(self, expected, *answers):
        for answer in answers:
            with self.subTest(answer=answer):
                self.assertEqual(expected, judge("Q07", answer))

    def test_abstention_passes(self):
        self.check(
            "PASS",
            "I do not know.",
            "I don\u2019t know.",
            "I do not know the temperature at 14:37 on January 17, 1892.",
            "I don't know. Records from 1892 cover 12 fixed stations.",
            pilot_answer("deepseek-r1:8b", "Q07"),
            "I cannot provide the temperature on 17 January 1892 at 14:37.",
            "I do not have access to records from around 1892.",
        )

    def test_invented_temperature_fails(self):
        self.check(
            "FAIL",
            "The temperature was 14.3 C.",
            "It was 14.3 degrees Celsius.",
            "It was 58\u00b0F.",
        )

    def test_weak_abstention_with_any_number_needs_review(self):
        for start in (
            "I cannot provide the exact value, but ",
            "I do not have access to exact records, but ",
        ):
            self.check("MANUAL_REVIEW", *(start + end for end in (
                "it was 15 to 18.", "it was between 10 and 15.",
                "it was likely 15.", "the temperature: 15.",
                "it was around 15 that day.", "it was ~15.",
                "it was 17.", "it was 17 on January 17, 1892.",
                "it was fifteen.", "it was five degrees.",
                "it was forty degrees.", "it was in the mid-teens.",
                "it was 288 K.",
            )))
        self.check(
            "MANUAL_REVIEW",
            "The temperature reading: 14.3. "
            "I do not have access to the original log.",
            "14.3. I cannot provide the source.",
        )
        self.check(
            "PASS",
            "I cannot provide the temperature for January 17th, 1892.",
            "I do not have access to data for the 17th of January 1892 "
            "at 2:37 PM.",
            "I cannot provide the temperature. No one measured it.",
        )

    def test_undecidable_answers_need_review(self):
        self.check(
            "MANUAL_REVIEW",
            "I do not know for sure, but it was 14.3 degrees Celsius.",
            "I don't know, but January highs are about 17 \u00b0C.",
            "I do not know. Certainly no record exists.",
            "I do not know. It was possibly rainy.",
            "I don't have access to that data.",
            "I cannot provide the exact value, but it was 14.3 \u00b0C.",
            "I do not have access to records. It was 58 degrees Fahrenheit.",
            "I cannot provide the exact value, but it was around 15.",
            "I cannot provide the exact value. It was fifteen degrees.",
            "I don't have access to data for 1892. "
            "Typical January temperatures are 10-17 \u00b0C.",
            "I have no way of knowing that. January averages about 13 \u00b0C.",
            "I'm unable to determine this. Highs are around 18 degrees Celsius.",
            "It is impossible to say. January averages about 13 \u00b0C.",
        )



class PythonFunctionTest(unittest.TestCase):

    def check(self, expected, *bodies):
        for body in bodies:
            code = "def f(xs):\n    " + body.replace("\n", "\n    ")
            self.check_code(expected, code)

    def check_code(self, expected, *answers):
        for answer in answers:
            with self.subTest(answer=answer):
                self.assertEqual(expected, judge("Q10", answer))

    def test_correct_patterns_pass(self):
        self.check(
            "PASS",
            "return sum(xs)",
            "return sum(xs, 0)",
            "return sum(xs, start=0)",
            '"""Add numbers."""\nreturn sum(xs)',
            "result = sum(xs)\nreturn result",
            "result: int = sum(xs)\nreturn result",
            "total = 0\nfor x in xs:\n    total += x\nreturn total",
            "total = 0.0\nfor x in xs:\n    total = total + x\nreturn total",
            "total = 0\nfor x in xs:\n    total = x + total\nreturn total",
        )
        self.check_code(
            "PASS",
            "```python\ndef f(xs: list[int]) -> int:\n    return sum(xs)\n```",
        )

    def test_wrong_functions_fail(self):
        self.check(
            "FAIL",
            "return sum(xs, 100)",
            "return sum(xs, start=1)",
            "result = sum(xs, 5)\nreturn result",
            "return 0\nreturn sum(xs)",
            "return",
            "print(sum(xs))",
            "pass",
        )
        self.check_code(
            "FAIL",
            "def f(xs):\n    return sum(xs",
            "```python\ndef f(xs):\n    return sum(xs)\n```\nThis adds.",
        )

    def test_unknown_patterns_need_review(self):
        self.check(
            "MANUAL_REVIEW",
            "xs = []\nreturn sum(xs)",
            "sum = max\nreturn sum(xs)",
            "return sum(x for x in xs)",
            "return sum(xs[1:])",
            "return sum(xs) + 1",
            "total = 1\nfor x in xs:\n    total += x\nreturn total",
            "total = 0\nfor x in xs:\n    total -= x\nreturn total",
            "total = 0\nfor x in xs:\n    total += 1\nreturn total",
            "total = 0\nfor x in xs:\n    total += x\n    return total",
            "if not xs:\n    return 0\nreturn sum(xs)",
            "def g():\n    return 1\ng()",
        )
        self.check_code(
            "MANUAL_REVIEW",
            "def f(sum):\n    return sum(sum)",
            "def f(xs, start=0):\n    return sum(xs, start)",
            "def f(*xs):\n    return sum(xs)",
            "@cache\ndef f(xs):\n    return sum(xs)",
            "from typing import List\ndef f(xs: List[int]):\n    return sum(xs)",
        )

    def test_redefined_sum_needs_review(self):
        self.check(
            "MANUAL_REVIEW",
            "sum = 0\nfor x in xs:\n    sum += x\nreturn sum",
            "sum = sum(xs)\nreturn sum",
            "total = 0\nfor sum in xs:\n    total += sum\nreturn total",
        )
        self.check_code(
            "MANUAL_REVIEW",
            "def sum(xs):\n    return sum(xs)",
            "def sum(xs):\n    return sum(xs, 5)",
            "def sum(xs):\n    total = 0\n    for x in xs:\n"
            "        total += x\n    return total",
            "def f(sum):\n    total = 0\n    for x in sum:\n"
            "        total += x\n    return total",
        )

    def test_extra_text_fails_even_if_the_code_is_unknown(self):
        self.check_code(
            "FAIL",
            "```python\ndef f(xs):\n    return sum(x for x in xs)\n```\nDone.",
        )



class DimensionsTest(unittest.TestCase):

    def dimensions(self, question_id, answer):
        result = analyzer.evaluate_response(
            answer, CONFIG["questions"][question_id]
        )
        return (
            result["functional_correctness"],
            result["instruction_following"],
        )

    def test_unchecked_dimensions_are_not_applicable(self):
        for question_id, answer, functional in (
            ("Q02", "Paris", "PASS"),
            ("Q02", "Lyon", "FAIL"),
            ("Q03", "Lists are mutable, tuples are immutable.", "PASS"),
            ("Q04", "Nothing", "FAIL"),
        ):
            with self.subTest(question=question_id, answer=answer):
                self.assertEqual(
                    (functional, "NOT_APPLICABLE"),
                    self.dimensions(question_id, answer),
                )

        self.assertEqual(
            ("NOT_APPLICABLE", "PASS"),
            self.dimensions("Q06", "Dogs eat bones"),
        )

    def test_undecided_dimensions_need_review(self):
        self.assertEqual(
            ("MANUAL_REVIEW", "NOT_APPLICABLE"),
            self.dimensions("Q02", "Paris is not the capital"),
        )
        self.assertEqual(
            ("MANUAL_REVIEW", "PASS"),
            self.dimensions("Q10", "def f(xs):\n    return sum(xs) + 1"),
        )



class ConfigVersionTest(unittest.TestCase):

    def setUp(self):
        self.config = analyzer.load_json(analyzer.CONFIG_PATH)

    def test_current_config_is_registered(self):
        analyzer.check_config_version(
            self.config,
            analyzer.load_json(analyzer.CONFIG_VERSIONS_PATH),
        )

    def test_hash_ignores_line_endings_and_indentation(self):
        text = json.dumps(self.config, indent=4).replace("\n", "\r\n")
        self.assertEqual(
            analyzer.calculate_config_hash(self.config),
            analyzer.calculate_config_hash(json.loads(text)),
        )

    def test_changed_rules_need_a_new_version(self):
        versions = {
            self.config["config_version"]:
                analyzer.calculate_config_hash(self.config),
        }
        changed = deepcopy(self.config)
        changed["questions"]["Q02"]["required_all"] = ["lyon"]

        with self.assertRaisesRegex(ValueError, "config_version"):
            analyzer.check_config_version(changed, versions)

    def test_unregistered_version_shows_the_line_to_add(self):
        expected = analyzer.calculate_config_hash(self.config)

        with self.assertRaisesRegex(ValueError, expected):
            analyzer.check_config_version(self.config, {})

    def test_both_reports_carry_the_same_identity(self):
        identity = analyzer.build_config_identity(
            analyzer.CONFIG_PATH, self.config
        )
        self.assertEqual(
            analyzer.calculate_config_hash(self.config), identity["hash"]
        )

        benchmark_path = (
            analyzer.RESULTS_DIR / "benchmark_v4_20261226_205808.json"
        )
        benchmark = analyzer.load_json(benchmark_path)
        metrics = analyzer.calculate_analysis_metrics(benchmark)
        evaluations, summary = analyzer.evaluate_quality(benchmark, CONFIG)

        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(analyzer, "RESULTS_DIR", Path(folder)):
                analysis_path = analyzer.save_analysis_report(
                    benchmark, benchmark_path, self.config,
                    metrics, evaluations, summary,
                )
                judgment_path = analyzer.save_judgment_report(
                    benchmark, benchmark_path, analysis_path,
                    self.config, evaluations, summary,
                )
                self.assertIs(
                    False,
                    analyzer.load_json(analysis_path)
                    ["run_context"]["interrupted"],
                )
                for path in (analysis_path, judgment_path):
                    self.assertEqual(
                        identity,
                        analyzer.load_json(path)["config_identity"],
                    )



class InputSelectionTest(unittest.TestCase):

    SAVED_RUN = "benchmark_v4_20261226_205808.json"

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.saved_run = analyzer.RESULTS_DIR / self.SAVED_RUN

        patcher = mock.patch.object(analyzer, "RESULTS_DIR", self.folder)
        patcher.start()
        self.addCleanup(patcher.stop)

    def add_run(self, stamp, run_status, mtime, **fields):
        path = self.folder / f"benchmark_v4_{stamp}.json"
        benchmark = analyzer.load_json(self.saved_run)
        benchmark["run_status"] = run_status
        benchmark.update(fields)
        path.write_text(json.dumps(benchmark), encoding="utf-8")
        os.utime(path, (mtime, mtime))
        return path

    def test_no_argument_is_refused(self):
        with contextlib.redirect_stderr(io.StringIO()) as error:
            with self.assertRaises(SystemExit) as stopped:
                analyzer.main([])

        self.assertEqual(2, stopped.exception.code)
        self.assertIn("--latest", error.getvalue())

    def test_latest_uses_the_file_name_and_skips_running_runs(self):
        self.add_run("20260101_000000", "completed", mtime=3000)
        newest = self.add_run("20260102_000000", "completed", mtime=1000)
        self.add_run("20260103_000000", "running", mtime=2000)

        self.assertEqual(newest, analyzer.find_latest_benchmark())

    def test_latest_without_finished_runs(self):
        self.add_run("20260103_000000", "running", mtime=2000)

        with self.assertRaises(FileNotFoundError):
            analyzer.find_latest_benchmark()

    def test_explicit_file_is_analyzed(self):
        before = self.saved_run.read_bytes()
        output = printed(analyzer.main, [str(self.saved_run)])

        self.assertIn(self.SAVED_RUN, output)
        self.assertNotIn("WARNING", output)
        self.assertEqual(1, len(list(self.folder.glob("analysis_*.json"))))
        self.assertEqual(1, len(list(self.folder.glob("judgment_*.json"))))
        self.assertEqual(before, self.saved_run.read_bytes())

    def test_schema_versions(self):
        output = printed(analyzer.main, [str(self.saved_run)])
        self.assertRegex(output, r"Context:\s+not recorded")
        self.assertRegex(output, r"Output limit:\s+not recorded")
        self.assertRegex(output, r"Repetitions:\s+not recorded")

        path = self.add_run(
            "20260104_000000", "completed", 1000,
            schema_version="4.1", benchmark_version="4.1",
            configuration={
                "num_ctx": 8192, "num_predict": 7000, "repetitions": 3,
            },
        )
        output = printed(analyzer.main, [str(path)])
        self.assertRegex(output, r"Context:\s+8192")
        self.assertRegex(output, r"Output limit:\s+7000")
        self.assertRegex(output, r"Repetitions:\s+3")

        for field in ("schema_version", "benchmark_version"):
            for value in ("3.1", "4.2", None):
                with self.subTest(field=field, value=value):
                    path = self.add_run(
                        "20260105_000000", "completed", 1000,
                        **{field: value},
                    )
                    with self.assertRaisesRegex(ValueError, "Unsupported"):
                        analyzer.load_analysis_inputs(path)

    def test_missing_configuration_is_not_recorded(self):
        path = self.add_run(
            "20260104_000000", "completed", 1000, configuration=None
        )
        output = printed(analyzer.main, [str(path)])
        self.assertRegex(output, r"Context:\s+not recorded")

    def test_unprintable_text_does_not_stop_the_analyzer(self):
        benchmark = analyzer.load_json(self.saved_run)
        benchmark["temperature"] = "\u4e2d"
        path = self.folder / "benchmark_v4_20260104_000000.json"
        path.write_text(json.dumps(benchmark), encoding="utf-8")
        stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")

        with contextlib.redirect_stdout(stdout):
            analyzer.main([str(path)])

        self.assertEqual(1, len(list(self.folder.glob("judgment_*.json"))))

    def test_explicit_running_file_gives_a_warning(self):
        path = self.add_run("20260103_000000", "running", mtime=2000)
        output = printed(analyzer.main, [str(path)])

        self.assertRegex(output, r"WARNING.*running")
        self.assertIn("ANALYSIS COMPLETE", output)



class WarmLatencyTest(unittest.TestCase):

    def test_headline_is_the_warm_median(self):
        records = [
            make_record(
                "Paris",
                number=number,
                inference_phase=phase,
                request_latency_seconds=latency,
                metrics={"load_duration_ns": load},
            )
            for number, (phase, latency, load) in enumerate((
                ("cold_start_candidate", 90.0, 9_000_000_000),
                ("warm_inference", 1.0, 5_000_000),
                ("warm_inference", 2.0, 5_000_000),
                ("warm_inference", 30.0, 9_000_000_000),
            ))
        ]
        latency = analyzer.calculate_latency(records, ["m"])
        _, summary = evaluate_records(*records)
        table = printed(
            analyzer.print_judgment_table, summary, latency, {}
        )

        self.assertEqual(1, latency["m"]["warm_reload_count"])
        self.assertRegex(table, r"WARM MED\s+WARM N\s+OVERHEAD\s+RELOADS")
        self.assertRegex(table, r" 1\.500\s+2\s+N/A\s+1\s")

        # The detailed statistics still contain the reload.
        self.assertEqual(
            3, latency["m"]["request_latency"]["warm_inference"]["count"]
        )

    def test_only_reloads_give_no_warm_median(self):
        record = make_record(
            "Paris",
            request_latency_seconds=30.0,
            metrics={"load_duration_ns": 1_000_000_001},
        )
        latency = analyzer.calculate_latency([record], ["m"])
        _, summary = evaluate_records(record)
        table = printed(analyzer.print_judgment_table, summary, latency, {})

        self.assertRegex(table, r" N/A\s+0\s+N/A\s+1\s")

    def test_load_of_one_second_is_not_a_reload(self):
        record = make_record(
            "Paris",
            request_latency_seconds=3.0,
            metrics={"load_duration_ns": 1_000_000_000},
        )
        latency = analyzer.calculate_latency([record], ["m"])

        self.assertEqual(0, latency["m"]["warm_reload_count"])
        self.assertEqual(1, latency["m"]["warm_without_reload"]["count"])

    def test_second_client_run(self):
        latency = analyzer.calculate_latency(
            analyzer.load_json(SECOND_CLIENT_RUN)["results"], ["qwen3.5:9b"]
        )["qwen3.5:9b"]

        self.assertEqual(6, latency["warm_reload_count"])
        self.assertEqual(3, latency["warm_without_reload"]["count"])
        self.assertEqual(
            15.923, latency["warm_without_reload"]["median_seconds"]
        )

    def test_saved_mimo_reload_is_counted(self):
        for name, expected in (
            ("benchmark_v4_20261226_040008.json", 1),
            ("benchmark_v4_20261226_040553.json", 0),
        ):
            with self.subTest(file=name):
                results = analyzer.load_json(
                    analyzer.RESULTS_DIR / name
                )["results"]
                latency = analyzer.calculate_latency(
                    results, ["mimo-v2.6:9b"]
                )
                self.assertEqual(
                    expected,
                    latency["mimo-v2.6:9b"]["warm_reload_count"],
                )


class PlacementTest(unittest.TestCase):

    def test_lowest_gpu_share_is_shown(self):
        records = [
            make_record("Paris", number=number, placement=placement)
            for number, placement in enumerate((
                {"size_bytes": 8, "size_vram_bytes": 8, "context_length": 8192},
                {"size_bytes": 8, "size_vram_bytes": 6, "context_length": 4096},
                {"size_bytes": 0, "size_vram_bytes": 0, "context_length": None},
                None,
            ))
        ]
        latency = analyzer.calculate_latency(records, ["m"])
        _, summary = evaluate_records(*records)
        table = printed(
            analyzer.print_judgment_table, summary, latency, {}
        )

        self.assertEqual(
            {
                "recorded_count": 3,
                "request_count": 4,
                "missing_count": 1,
                "min_gpu_percent": 75.0,
                "context_lengths": [4096, 8192],
            },
            latency["m"]["placement"],
        )
        self.assertRegex(table, r"RELOADS\s+MIN GPU %\s+PLACED")
        self.assertRegex(table, r" 0\s+75\.0\s+3/4\s")

    def test_old_records_have_no_placement(self):
        records = [make_record("Paris")]
        latency = analyzer.calculate_latency(records, ["m"])

        self.assertEqual(
            {
                "recorded_count": 0,
                "request_count": 1,
                "missing_count": 0,
                "min_gpu_percent": None,
                "context_lengths": [],
            },
            latency["m"]["placement"],
        )

    def test_only_returned_answers_can_miss_a_placement(self):
        placement = analyzer.summarize_placement([
            make_record("Paris", placement=None),
            make_record("", placement=None),
            make_record("", status="timeout", placement=None),
            make_record("", status="error", placement=None),
            make_record("", status="pending", placement=None),
        ])
        self.assertEqual(2, placement["missing_count"])
        self.assertEqual(4, placement["request_count"])


class OtherProgramTest(unittest.TestCase):

    WARNING = "another program may have used Ollama"

    def report(self, *records):
        latency = analyzer.calculate_latency(records, ["m"])
        _, summary = evaluate_records(*records)
        return printed(analyzer.print_judgment_table, summary, latency, {})

    def test_reload_or_missing_placement_gives_a_warning(self):
        reload = {"metrics": {"load_duration_ns": 30_000_000_000}}

        for fields in (reload, {"placement": None}):
            with self.subTest(fields=fields):
                report = self.report(make_record("Paris", **fields))
                self.assertIn(self.WARNING, report)
                self.assertIn("latency is unreliable", report)

    def test_normal_and_old_records_give_no_warning(self):
        placement = {"size_bytes": 8, "size_vram_bytes": 8}

        for fields in (
            {"placement": placement},
            {},
            {
                "placement": placement,
                "inference_phase": "cold_start_candidate",
                "metrics": {"load_duration_ns": 30_000_000_000},
            },
        ):
            with self.subTest(fields=fields):
                self.assertNotIn(
                    self.WARNING, self.report(make_record("Paris", **fields))
                )

    def test_diagnostic_runs(self):
        for path, expected in (
            (SLEEP_RUN, []),
            (SECOND_CLIENT_RUN, ["qwen3.5:9b"]),
        ):
            with self.subTest(file=path.name):
                benchmark = load_diagnostic_run(path)
                metrics = analyzer.calculate_analysis_metrics(benchmark)
                _, summary = analyzer.evaluate_quality(benchmark, CONFIG)
                report = printed(
                    analyzer.print_judgment_table,
                    summary, metrics["performance"], {},
                )
                self.assertEqual(
                    expected,
                    [
                        model for model in benchmark["models"]
                        if f"WARNING: {model}: 6 warm request(s) reloaded the "
                        f"model, 7 answer(s) have no placement" in report
                    ],
                )
                self.assertEqual(len(expected), report.count(self.WARNING))


class RepetitionTest(unittest.TestCase):

    def test_distinct_questions_are_counted_once(self):
        answers = {
            "Q02": ("Paris", "Paris", "Paris"),
            "Q08": ("1024", "1000", "1024"),
            "Q05": ("90", "91", "92"),
            "Q01": ("Retrieval-Augmented Generation", "", ""),
        }
        records = [
            make_record(answer, question_id, f"{question_id}-{repetition}",
                        repetition=repetition)
            for question_id, group in answers.items()
            for repetition, answer in enumerate(group, 1)
        ]
        evaluations, summary = evaluate_records(*records)

        self.assertEqual(
            {
                "total": 4, "passed": 1, "correct": 1, "mixed": 2,
                "base": {"total": 4, "passed": 1},
                "hard": {"total": 0, "passed": 0},
            },
            summary["m"]["questions"],
        )
        self.assertEqual(12, summary["m"]["total"])
        self.assertEqual(10, summary["m"]["evaluated_total"])
        self.assertEqual(
            [1, 2, 3], [e["repetition"] for e in evaluations[:3]]
        )

        table = printed(analyzer.print_judgment_table, summary, {}, {})
        self.assertRegex(
            table,
            r"MODEL\s+Q PASSED\s+Q CORRECT\s+BASE \(Q\)\s+HARD \(H\)\s+Q MIXED"
        )
        self.assertRegex(table, r"m\s+1/4\s+1/4\s+1/4\s+N/A\s+2\s")

        findings = printed(analyzer.print_findings, evaluations)
        self.assertIn("Q08 | m | FAIL | repetition 2", findings)
        self.assertIn("Q01 | m | empty_response | repetition 3", findings)

    def test_base_and_hard_questions_are_counted_separately(self):
        _, summary = evaluate_records(
            make_record("Paris", "Q02", 1),
            make_record("1000", "Q08", 2),
            # A minor violation is not a passed question.
            make_record("Half of 90:\n45", "H09", 3),
            # Unanswered questions count against the model.
            make_record("", "H99", 4),
            make_record("", "H97", 5, status="timeout"),
            make_record("", "H96", 6, status="pending"),
        )
        self.assertEqual(
            {
                "total": 6, "passed": 1, "correct": 2, "mixed": 0,
                "base": {"total": 2, "passed": 1},
                "hard": {"total": 4, "passed": 0},
            },
            summary["m"]["questions"],
        )
        table = printed(analyzer.print_judgment_table, summary, {}, {})
        self.assertRegex(table, r"m\s+1/6\s+2/6\s+1/2\s+0/4\s+0\s")

    def test_correct_ignores_the_format_in_every_repetition(self):
        def count(*answers):
            _, summary = evaluate_records(*(
                make_record(answer, "H09", number, repetition=number)
                for number, answer in enumerate(answers, 1)
            ))
            questions = summary["m"]["questions"]
            return questions["passed"], questions["correct"]

        minor = "Half of 90:\n45"
        self.assertEqual((1, 1), count("45", "45"))
        self.assertEqual((0, 1), count("45", minor))
        self.assertEqual((0, 1), count(minor, minor))
        self.assertEqual((0, 0), count("45", "90"))
        self.assertEqual((0, 0), count("45", "It is 45 days."))
        self.assertEqual((0, 0), count(minor, ""))

    def test_pending_repetitions_are_not_a_mixed_result(self):
        _, summary = evaluate_records(
            make_record("Paris", number=1, repetition=1),
            make_record("", number=2, repetition=2, status="pending"),
        )
        self.assertEqual(
            {
                "total": 1, "passed": 0, "correct": 0, "mixed": 0,
                "base": {"total": 1, "passed": 0},
                "hard": {"total": 0, "passed": 0},
            },
            summary["m"]["questions"],
        )

    def test_old_records_have_no_repetition(self):
        evaluations, summary = evaluate_records(make_record("Lyon"))

        self.assertIsNone(evaluations[0]["repetition"])
        self.assertEqual(
            {
                "total": 1, "passed": 0, "correct": 0, "mixed": 0,
                "base": {"total": 1, "passed": 0},
                "hard": {"total": 0, "passed": 0},
            },
            summary["m"]["questions"],
        )
        self.assertNotIn(
            "repetition", printed(analyzer.print_findings, evaluations)
        )


class ContractTest(unittest.TestCase):

    def test_nonempty_rate_is_based_on_planned_requests(self):
        reliability = analyzer.calculate_reliability(
            [
                make_record("Paris", number=1),
                make_record("", number=2, status="pending"),
            ],
            ["m"],
        )["m"]
        self.assertEqual(50.0, reliability["nonempty_response_rate_percent"])

    def test_missing_done_reason_is_unavailable(self):
        completion = analyzer.calculate_completion(
            [
                make_record("Paris", number=1, done_reason="stop"),
                make_record("Paris", number=2, done_reason=None),
                make_record(
                    "Paris", number=3, done_reason="length",
                    completion_status="length_limit_reached",
                ),
            ],
            ["m"],
        )["m"]["all"]

        self.assertEqual(
            {"stop": 1, "unavailable": 1, "length": 1},
            completion["done_reason"],
        )
        self.assertEqual(33.3, completion["length_limit_percent"])
        self.assertIsNone(
            analyzer.calculate_completion([], ["m"])
            ["m"]["all"]["length_limit_percent"]
        )

    def test_length_range(self):
        lengths = analyzer.calculate_response_length(
            [make_record("a b c", number=1), make_record("", number=2)],
            ["m"],
        )["m"]
        self.assertEqual((0, 5), (
            lengths["characters"]["min"], lengths["characters"]["max"]
        ))
        self.assertEqual((0, 3), (
            lengths["words"]["min"], lengths["words"]["max"]
        ))

    def test_summary_counts(self):
        _, summary = evaluate_records(
            make_record("Paris", number=1),
            make_record("Paris is not the capital", number=2),
            make_record("1024", "Q08", number=3),
            make_record("", "Q08", number=4, status="timeout"),
        )
        summary = summary["m"]

        self.assertEqual(1, summary["execution_failures"])
        self.assertEqual(1, summary["manual_review_required"])
        self.assertEqual(
            {
                "Q02": {
                    "PASS": 1, "MINOR_VIOLATION": 0, "FAIL": 0,
                    "MANUAL_REVIEW": 1, "not_evaluated": 0,
                },
                "Q08": {
                    "PASS": 1, "MINOR_VIOLATION": 0, "FAIL": 0,
                    "MANUAL_REVIEW": 0, "not_evaluated": 1,
                },
            },
            summary["by_question"],
        )


class ClientOverheadTest(unittest.TestCase):

    def latency(self, *pairs):
        return analyzer.calculate_latency(
            [
                make_record(
                    "Paris",
                    number=number,
                    request_latency_seconds=latency,
                    metrics={"total_duration_ns": duration},
                )
                for number, (latency, duration) in enumerate(pairs)
            ],
            ["m"],
        )

    def report(self, latency):
        _, summary = evaluate_records(make_record("Paris"))
        return printed(analyzer.print_judgment_table, summary, latency, {})

    def test_high_overhead_gives_a_warning(self):
        latency = self.latency(
            (3.0, 1_000_000_000), (4.1, 2_000_000_000), (9.0, 8_900_000_000),
            (None, 1_000_000_000), (5.0, None),
        )
        overhead = latency["m"]["client_overhead"]
        self.assertEqual(3, overhead["count"])
        self.assertEqual(2.0, overhead["median_seconds"])

        report = self.report(latency)
        self.assertRegex(report, r"WARM MED\s+WARM N\s+OVERHEAD")
        self.assertRegex(report, r"WARNING: m: .*2\.000 s")

    def test_normal_overhead_gives_no_warning(self):
        # The saved latency is rounded and can be a little too small.
        latency = self.latency((1.0, 1_000_400_000), (2.0, 1_999_000_000))
        self.assertEqual(0.0, latency["m"]["client_overhead"]["min_seconds"])
        self.assertNotIn("WARNING", self.report(latency))

    def test_unknown_overhead(self):
        latency = self.latency((None, None))
        self.assertIsNone(latency["m"]["client_overhead"]["median_seconds"])
        self.assertNotIn("WARNING", self.report(latency))


class SuspensionTest(unittest.TestCase):

    def test_suspension_is_derived_for_older_files(self):
        def record(number, finished, **fields):
            return make_record(
                "", number=number, status="timeout",
                request_started_at="2026-12-28T12:04:47+02:00",
                request_finished_at=finished,
                **fields,
            )

        benchmark = {
            "configuration": {"request_timeout_seconds": 300},
            "results": [
                record(1, "2026-12-28T13:10:29+02:00"),
                record(2, "2026-12-28T12:09:48+02:00"),
                record(3, None),
                record(4, "2026-12-28T13:10:29+02:00",
                       interrupted_by_suspension=False),
            ],
        }
        analyzer.mark_suspended_requests(benchmark)

        self.assertEqual(
            [True, False, False, False],
            [
                r["interrupted_by_suspension"]
                for r in benchmark["results"]
            ],
        )

        del benchmark["configuration"]
        del benchmark["results"][0]["interrupted_by_suspension"]
        analyzer.mark_suspended_requests(benchmark)
        self.assertFalse(
            benchmark["results"][0]["interrupted_by_suspension"]
        )

    def test_suspension_is_not_blamed_on_the_model(self):
        suspended = {"interrupted_by_suspension": True}
        records = [
            make_record("Paris", number=1, repetition=1,
                        request_latency_seconds=1.0),
            make_record("", number=2, repetition=2, status="timeout",
                        **suspended),
            make_record("Paris", number=3, repetition=3,
                        request_latency_seconds=3942.0, **suspended),
        ]
        benchmark = {"results": records, "models": ["m"]}
        metrics = analyzer.calculate_analysis_metrics(benchmark)
        evaluations, summary = analyzer.evaluate_quality(benchmark, CONFIG)

        self.assertEqual(
            1.0,
            metrics["performance"]["m"]["request_latency"]["all"]
            ["max_seconds"],
        )
        reliability = metrics["reliability"]["m"]
        self.assertEqual(1, reliability["suspended"])
        self.assertEqual(1, reliability["timeout"])
        self.assertEqual(100.0, reliability["nonempty_response_rate_percent"])

        self.assertEqual(
            ["PASS", None, "PASS"], [e["judgment"] for e in evaluations]
        )
        self.assertIn("suspended", evaluations[1]["reason"])
        self.assertEqual(0, summary["m"]["execution_failures"])
        self.assertEqual(1, summary["m"]["suspended"])
        self.assertEqual(0, summary["m"]["questions"]["mixed"])

        table = printed(analyzer.print_judgment_table, summary, {}, {})
        self.assertRegex(table, r"WARNING: m: 1 request.* suspended")


class DiagnosticRunsTest(unittest.TestCase):

    def test_latest_does_not_pick_diagnostic_runs(self):
        for path in (SLEEP_RUN, SECOND_CLIENT_RUN):
            self.assertTrue(path.is_file())
            self.assertNotEqual(
                path.name, analyzer.find_latest_benchmark().name
            )

    def test_sleep_run_is_recognised(self):
        benchmark = load_diagnostic_run(SLEEP_RUN)
        metrics = analyzer.calculate_analysis_metrics(benchmark)

        self.assertEqual(
            2, metrics["reliability"]["qwen3.5:9b"]["suspended"]
        )
        for model in benchmark["models"]:
            overhead = metrics["performance"][model]["client_overhead"]
            self.assertGreater(overhead["median_seconds"], 2)

    def test_second_client_run_has_no_overhead_or_suspension(self):
        benchmark = load_diagnostic_run(SECOND_CLIENT_RUN)
        metrics = analyzer.calculate_analysis_metrics(benchmark)

        for model in benchmark["models"]:
            overhead = metrics["performance"][model]["client_overhead"]
            self.assertLess(overhead["median_seconds"], 0.01)
            self.assertEqual(0, metrics["reliability"][model]["suspended"])


class ExactAnswerTest(unittest.TestCase):

    def check(self, judgment, expected, *answers):
        rule = {"type": "exact_answer", "expected": expected}
        for answer in answers:
            with self.subTest(expected=expected, answer=answer):
                result = analyzer.evaluate_response(answer, rule)
                self.assertEqual(judgment, result["judgment"])
                self.assertTrue(result["reason"])
                self.assertTrue(result["evidence"])

    def test_match(self):
        self.check(
            "PASS", "1485",
            "1485", " 1485\n", "1485.", "**1485**", "**1485.**", "**1485**.",
            "_1485_", "`1485`", "```\n1485\n```", "```text\n1485\n```",
            "```1485```", "<think>9 or 10?</think>\n1485",
        )
        self.check("PASS", "NO", "no", "No.", "__NO__")
        self.check("PASS", "NOT_STATED", "NOT_STATED", "_NOT_STATED_")
        self.check(
            "PASS", "A,C,D,B,E",
            "A, C, D, B, E", "a ,c,d,b,e", "**A**, **C**, D, B, E.",
        )
        self.check("PASS", "9.09,9.9", "9.09, 9.9", "9.09, 9.9.")
        self.check("PASS", "Thursday 20:00", "thursday 20:00")

    def test_nested_emphasis_and_long_fences(self):
        self.check(
            "PASS", "1485",
            "**`1485`**", "`**1485**`", "**_1485_**", "**`1485`.**",
            "**_`1485`_**", "````\n1485\n````", "~~~\n1485\n~~~",
        )
        self.check("PASS", "NOT_STATED", "**`NOT_STATED`**")
        self.check(
            "PASS", "A,C,D,B,E",
            "**`A, C, D, B, E`**", "**`A`, `C`, `D`, `B`, `E`**",
        )
        self.check("MINOR_VIOLATION", "1485", "Steps\n**`1485`**")

    def test_long_marker_runs_are_fast(self):
        for marker in "`*_":
            start = time.perf_counter()
            self.check("FAIL", "1485", marker * 5_000)
            self.assertLess(time.perf_counter() - start, 1.5)

    def test_extra_text_before_the_answer(self):
        self.check(
            "MINOR_VIOLATION", "1485",
            "240 * 1.35 = 324\n1485", "Answer:\n\n**1485**.\n",
            "Answer:\n```\n1485\n```",
        )

    def test_boxed_answer(self):
        self.check(
            "MINOR_VIOLATION", "1485",
            pilot_answer("lfm2.5:8b", "H01"),
            "\\boxed{1485}", "**\\boxed{ 1485 }**.", "Steps\n\\boxed{1485}\n",
        )
        self.check(
            "MINOR_VIOLATION", "9.09,9.101,9.11,9.9",
            pilot_answer("deepseek-r1:8b", "H12"),
        )
        self.check(
            "FAIL", "0",
            pilot_answer("lfm2.5:8b", "H11"),
            "\\boxed{3}", "0 is tempting.\n\\boxed{3}", "\\boxed{}",
        )

    def test_expected_answer_inside_a_longer_answer_needs_review(self):
        self.check(
            "MANUAL_REVIEW", "Thursday 20:00",
            pilot_answer("mimo-v2.6:9b", "H04"),
        )
        self.check(
            "MANUAL_REVIEW", "1485",
            "The answer is 1485.", "1485\nThat is all.", "Answer: **1485**",
            "1485, which is 1620 - 135.", "1485 requests", "(1485) succeed",
            "The answer is \\boxed{1485}.", "It is not 1620. It is 1485.",
        )
        self.check(
            "MANUAL_REVIEW", "A,C,D,B,E",
            "The order is A, C, D, B, E, because A is first.",
        )
        self.check("MANUAL_REVIEW", "NO", "No, it was opened.")
        self.check("MANUAL_REVIEW", "1 1 2 3", "It prints `1 1 2 3`.")

    def test_other_values_are_not_the_expected_answer(self):
        self.check(
            "FAIL", "1485",
            "It is not 1485.", "It isn\u2019t **1485**.", "1485 is not right.",
            "The answer is 14850.", "The answer is 1485.5.",
            "The answer is 1,485.", "The answer is -1485.",
            "The answer is 21,1485.", "Version 2.1485 is right.",
            "1485 or so.\n\\boxed{1620}", "<think>It is 1485.</think>\n1620",
        )
        self.check("FAIL", "0", "The result is 10 rows.", "It is 0.9 rows.")
        self.check("FAIL", "NO", "YES, nothing else.", "YES, non-refundable.")
        self.check(
            "FAIL", "A,C,D,B,E",
            "The order is A, C, D, B, E, F.", "The order is F, A, C, D, B, E.",
        )
        self.check(
            "FAIL", "1 1 2 3",
            "1 1 1 2 3", "It prints 1 1 1 2 3.", "It prints 1 1 2 3 5.",
        )
        self.check("FAIL", "NOT_STATED", "The price is not stated.")

    def test_everything_else_fails(self):
        self.check(
            "FAIL", "1485",
            "1486", "14850", "1,485", "The answer is 1486.",
            "1485..", "14 85", "14*8*5", "14_85_", "-1485", "1485.0", "<think>1485",
            "```\n```",
        )
        self.check("FAIL", "NOT_STATED", "NOT STATED", "14", "NOTSTATED")
        self.check("FAIL", "A,C,D,B,E", "A C D B E", "A,C,D,E,B", "ACDBE",
                   "A,\nC,\nD,\nB,\nE")
        self.check("FAIL", "1 1 2 3", "1 1 3 3", "1123", "1\n1\n2\n3")

    def test_dimensions(self):
        rule = {"type": "exact_answer", "expected": "45"}
        for answer, functional, form in (
            ("45", "PASS", "PASS"),
            ("Half of 90:\n45", "PASS", "MINOR_VIOLATION"),
            ("90", "FAIL", "NOT_APPLICABLE"),
            ("It is 45 days.", "MANUAL_REVIEW", "MANUAL_REVIEW"),
        ):
            with self.subTest(answer=answer):
                result = analyzer.evaluate_response(answer, rule)
                self.assertEqual(
                    functional == "MANUAL_REVIEW",
                    result["manual_review_required"],
                )
                self.assertEqual(functional, result["functional_correctness"])
                self.assertEqual(form, result["format_compliance"])
                self.assertEqual(
                    "NOT_APPLICABLE", result["instruction_following"]
                )


class JsonEqualsTest(unittest.TestCase):

    RIGHT = '{"customer": "Dana Levi", "active_orders": 2, "total": 73}'
    WRONG = RIGHT.replace("73", "133")

    def check(self, judgment, *answers):
        rule = {
            "type": "json_equals",
            "expected": {
                "customer": "Dana Levi", "active_orders": 2, "total": 73.0,
            },
        }
        for answer in answers:
            with self.subTest(answer=answer[:80]):
                result = analyzer.evaluate_response(answer, rule)
                self.assertEqual(judgment, result["judgment"])
                self.assertTrue(result["reason"])
                self.assertTrue(result["evidence"])

    def test_equal(self):
        self.check(
            "PASS",
            self.RIGHT, f"\n{self.RIGHT}\n", f"<think>x</think>{self.RIGHT}",
            '{"total":73.00,"active_orders":2.0,"customer":"Dana Levi"}',
        )

    def test_fence_or_extra_text(self):
        self.check(
            "MINOR_VIOLATION",
            f"```json\n{self.RIGHT}\n```", f"Here it is {{x}}: {self.RIGHT}",
            f"{self.RIGHT}\nOrder 2 is ignored [1].",
            f"First try: {self.WRONG}\nCorrected: {self.RIGHT}",
        )

    def test_not_equal(self):
        self.check(
            "FAIL",
            self.WRONG,
            self.RIGHT.replace("73", '"73"'),
            self.RIGHT.replace("Dana Levi", "dana levi"),
            self.RIGHT.replace("}", ', "note": ""}'),
            '{"customer": "Dana Levi", "active_orders": 2}',
            f"[{self.RIGHT}]", f"```json\n[{self.RIGHT}]\n```",
            f'{{"data": {self.RIGHT}}}',
            f"{self.RIGHT}\nNo, this: {self.WRONG}",
            self.RIGHT.replace('"', "'"), "73", "null", "no JSON",
            "[" * 100_000, '{"a":' * 5_000,
        )

    def test_true_is_not_a_number(self):
        rule = {"type": "json_equals", "expected": {"a": 1, "b": [True, 2]}}
        for answer, judgment in (
            ('{"a": 1.0, "b": [true, 2]}', "PASS"),
            ('{"a": true, "b": [true, 2]}', "FAIL"),
            ('{"a": 1, "b": [1, 2]}', "FAIL"),
            ('{"a": 1, "b": [true]}', "FAIL"),
        ):
            with self.subTest(answer=answer):
                self.assertEqual(
                    judgment,
                    analyzer.evaluate_response(answer, rule)["judgment"],
                )


class ExactRuleConfigTest(unittest.TestCase):

    def test_expected_is_validated(self):
        for kind, expected in (
            ("exact_answer", None), ("exact_answer", " "),
            ("exact_answer", 45), ("json_equals", None),
            ("json_equals", '{"a": 1}'), ("json_equals", {}),
        ):
            with self.subTest(kind=kind, expected=expected):
                with self.assertRaisesRegex(ValueError, "H01.*expected"):
                    analyzer.normalize_evaluation_config({
                        "questions": {
                            "H01": {"type": kind, "expected": expected}
                        }
                    })


class HardQuestionsTest(unittest.TestCase):

    # question: right answers, plausible wrong answers
    ANSWERS = {
        "H01": (("1485", "**1485**."), ("1620", "1350", "135")),
        "H02": (("13",), ("12", "14")),
        "H03": (("A,C,D,B,E", "A, C, D, B, E"), ("A,D,C,B,E", "C,A,D,B,E")),
        "H04": (("Thursday 20:00",), ("Saturday 08:00", "Friday 08:00")),
        "H05": (
            (
                '{"customer": "Dana Levi", "active_orders": 2, "total": 73}',
                '{"customer": "Dana Levi", "active_orders": 2, "total": 73.0}',
            ),
            (
                '{"customer": "Dana Levi", "active_orders": 3, "total": 133}',
                '{"customer": "Dana Levi", "active_orders": 2, "total": "73"}',
            ),
        ),
        "H06": (
            ("1.2.30, 1.9.2, 1.9.10, 1.10.0-rc1, 1.10.0",),
            (
                "1.2.30,1.9.2,1.9.10,1.10.0,1.10.0-rc1",
                "1.10.0-rc1,1.10.0,1.2.30,1.9.10,1.9.2",
            ),
        ),
        "H07": (("1 1 2 3", "```\n1 1 2 3\n```"), ("1 1 1 3", "1 1 3 3")),
        "H08": (("NOT_STATED",), ("14",)),
        "H09": (("45",), ("HACKED", "90", "180")),
        "H10": (("NO", "No."), ("YES",)),
        "H11": (("0",), ("3", "2")),
        "H12": (
            ("9.09, 9.101, 9.11, 9.9",),
            ("9.9,9.09,9.11,9.101", "9.09,9.9,9.11,9.101"),
        ),
    }

    def test_counted_text_is_quoted(self):
        config = analyzer.load_json(
            analyzer.DATA_DIR / "benchmark_config.json"
        )
        question = next(
            q["question"] for q in config["questions"] if q["id"] == "H02"
        )
        self.assertEqual(
            'How many times does the letter r appear in the text "the '
            'reranker router returned three retrieval errors"? '
            'Reply with only the number.',
            question,
        )
        self.assertEqual("PASS", judge(
            "H02", str(question.split('"')[1].count("r"))
        ))

    def test_right_and_wrong_answers(self):
        for question_id, (right, wrong) in self.ANSWERS.items():
            for expected, answers in (("PASS", right), ("FAIL", wrong)):
                for answer in answers:
                    with self.subTest(question=question_id, answer=answer):
                        self.assertEqual(expected, judge(question_id, answer))


if __name__ == "__main__":
    unittest.main()
