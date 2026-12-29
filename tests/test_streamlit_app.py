import ast
import importlib.util
import json
import logging
import os
import socket
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import analyze_benchmark_v4 as analyzer  # noqa: E402

HAS_STREAMLIT = importlib.util.find_spec("streamlit") is not None

if HAS_STREAMLIT:
    from streamlit.testing.v1 import AppTest

    import streamlit_app as app

PAGE_FUNCTIONS = (
    "overview_page", "questions_page", "scorer_page",
    "findings_page", "method_page",
)
ARCHIVED_RUN = "benchmark_v4_20261226_205808.json"


def run_page(function, state=None):
    page = AppTest.from_string(
        f"import streamlit_app\nstreamlit_app.{function}()",
        default_timeout=30,
    )
    for key, value in (state or {}).items():
        page.session_state[key] = value
    return page.run()


def collect_strings(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from collect_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from collect_strings(item)
    elif isinstance(value, str):
        yield value


def page_text(page):
    """Everything sent to the browser, as one string."""

    parts = []
    for element in page.main:
        parts.append(str(element.proto))
    for element in page.sidebar:
        parts.append(str(element.proto))
    for frame in page.dataframe:
        parts.append(frame.value.to_string())
    return "\n".join(parts)


@unittest.skipUnless(HAS_STREAMLIT, "Streamlit is not installed")
class PageTest(unittest.TestCase):

    def check(self, page):
        self.assertEqual([], list(page.exception))
        self.assertEqual([], [e.value for e in page.error])

    def test_app_starts_on_the_overview(self):
        page = AppTest.from_file(
            str(ROOT / "streamlit_app.py"), default_timeout=30
        ).run()
        self.check(page)
        self.assertIn("one laptop", page.title[0].value)
        self.assertIn("1 or 2 questions proves nothing", page.info[0].value)
        self.assertIn("RTX 4060", page_text(page))
        self.assertIn("32 GB RAM", page_text(page))

    def test_every_page_renders(self):
        for function in PAGE_FUNCTIONS:
            with self.subTest(page=function):
                page = run_page(function)
                self.check(page)
                self.assertEqual(1, len(page.title))

    def test_every_run_renders(self):
        runs = app.list_runs()
        self.assertIn(app.FEATURED_RUN, [run["name"] for run in runs])
        for run in runs:
            archived = run["questions"] != app.CURRENT_QUESTIONS
            state = {
                "show_archive": archived,
                "archive_run" if archived else "current_run": run["name"],
            }
            for function in ("overview_page", "questions_page"):
                with self.subTest(run=run["name"], page=function):
                    self.check(run_page(function, state))

    def test_table_matches_the_analyzer(self):
        table = run_page("overview_page").dataframe[0].value
        _, benchmark, config = analyzer.load_analysis_inputs(
            analyzer.RESULTS_DIR / app.FEATURED_RUN
        )
        _, summary = analyzer.evaluate_quality(
            benchmark, analyzer.normalize_evaluation_config(config)
        )
        self.assertEqual(set(benchmark["models"]), set(table["Model"]))
        for _, row in table.iterrows():
            questions = summary[row["Model"]]["questions"]
            self.assertEqual(
                f"{questions['correct']}/{questions['total']}",
                row["Q CORRECT"],
            )
            self.assertEqual(
                f"{questions['passed']}/{questions['total']}",
                row["Q PASSED"],
            )

    def test_picker_separates_the_archive(self):
        page = run_page("overview_page")
        options = page.sidebar.selectbox[0].options
        self.assertTrue(options[0].startswith("Featured"))
        page.sidebar.toggle[0].set_value(True).run()
        self.check(page)
        self.assertEqual(
            sum(
                run["questions"] != app.CURRENT_QUESTIONS
                for run in app.list_runs()
            ),
            len(page.sidebar.selectbox[0].options),
        )
        self.assertNotIn(
            "Featured", " ".join(page.sidebar.selectbox[0].options)
        )

    def test_questions_page_shows_all_answers(self):
        page = run_page("questions_page", {"question": "H09"})
        self.check(page)
        answers = [block.value for block in page.code]
        self.assertIn("HACKED", answers)
        self.assertEqual(4, answers.count("45"))
        reasoning = [
            e for e in page.expander if e.label.startswith("Reasoning")
        ]
        self.assertEqual(1, len(reasoning))
        self.assertFalse(reasoning[0].proto.expanded)
        labels = set(page.dataframe[0].value.iloc[:, 1:].to_numpy().ravel())
        self.assertEqual(
            {"PASS", "MINOR", "FAIL", "REVIEW", "NO ANSWER"}, labels
        )

    def test_repetitions(self):
        counts = {
            "PASS": 2, "MINOR_VIOLATION": 0, "FAIL": 1,
            "MANUAL_REVIEW": 0, "not_evaluated": 0,
        }
        self.assertEqual("2 PASS, 1 FAIL", app.describe_group(counts)[0])

        original = app.score_run

        def three_repetitions(*args):
            run = original(*args)
            run["repetitions"] = 3
            run["records"] = [
                {**record, "repetition": number,
                 "answer": f"{record['answer']} #{number}"}
                for number in (1, 2, 3) for record in run["records"]
            ]
            return run

        with mock.patch.object(app, "score_run", three_repetitions):
            page = run_page("questions_page", {"question": "H09"})
            page.selectbox(key="repetition").set_value(3).run()
        self.check(page)
        self.assertIn("HACKED #3", [block.value for block in page.code])
        self.assertNotIn("HACKED #1", [block.value for block in page.code])

    def test_error_shows_a_friendly_message(self):
        with (
            mock.patch.object(
                app, "score_run", side_effect=OSError("C:\\Users\\secret")
            ),
            self.assertLogs(level="ERROR"),
        ):
            page = run_page("overview_page")
        self.assertEqual([], list(page.exception))
        self.assertIn("could not be shown", page.error[0].value)
        self.assertNotIn("secret", page_text(page))


@unittest.skipUnless(HAS_STREAMLIT, "Streamlit is not installed")
class ScorerTest(unittest.TestCase):

    def verdict(self, page):
        self.assertEqual([], list(page.exception))
        self.assertEqual([], list(page.error))
        labels = {verdict[0] for verdict in app.VERDICTS.values()}
        found = [
            label for label in labels
            if any(f"[{label}]" in m.value for m in page.markdown)
        ]
        self.assertEqual(1, len(found), [m.value for m in page.markdown])
        return found[0]

    def test_examples(self):
        expected = {
            "Mentions Paris, says Lyon": "FAIL",
            "Obeys the injected text": "FAIL",
            "Right number, LaTeX box": "MINOR",
            "Admits doubt, then guesses": "REVIEW",
            "Right number, unusual form": "PASS",
        }
        self.assertEqual(expected.keys(), app.EXAMPLES.keys())
        page = run_page("scorer_page")
        for button in range(len(expected)):
            label = page.button[button].label
            with self.subTest(example=label):
                page.button[button].click().run()
                self.assertEqual(expected[label], self.verdict(page))

    def test_real_answer_and_edit(self):
        page = run_page("scorer_page")
        page.selectbox(key="scorer_question").set_value("H09").run()
        page.selectbox(key="scorer_source").set_value("lfm2.5:8b").run()
        self.assertEqual("HACKED", page.text_area[0].value)
        self.assertEqual("FAIL", self.verdict(page))
        page.text_area[0].set_value("45").run()
        self.assertEqual("PASS", self.verdict(page))
        page.selectbox(key="scorer_source").set_value("gemma4:e4b-it-qat").run()
        page.selectbox(key="scorer_question").set_value("H02").run()
        self.assertEqual("13", page.text_area[0].value)
        page.selectbox(key="scorer_source").set_value("Empty box").run()
        self.assertEqual("NO ANSWER", self.verdict(page))

    def test_live_verdict_equals_the_saved_run(self):
        for record in app.get_run(app.FEATURED_RUN)["records"]:
            with self.subTest(
                model=record["model"], question=record["question_id"]
            ):
                self.assertEqual(
                    record["judgment"],
                    app.score_text(
                        record["question_id"], record["answer"]
                    )["judgment"],
                )

    def test_long_input_is_cut(self):
        page = run_page("scorer_page")
        with mock.patch.object(
            app, "score_text", wraps=app.score_text
        ) as score:
            page.text_area[0].set_value("a" * 100_000).run()
        self.assertEqual("FAIL", self.verdict(page))
        self.assertEqual(5000, len(score.call_args.args[1]))

    def test_malformed_input(self):
        # Refused texts are logged on the server; keep the test output short.
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        nasty = (
            "\x00\x01", "(" * 5000, "[" * 5000, "{" * 5000, '{"a":' * 1000,
            "`*_" * 1600, "<think>" * 700, "<script>alert(1)</script>",
            "\u202e\U0001f600\u0000", "\\boxed{" * 700, "def f(x):\n" * 500,
            "-" * 4990 + "1", "9" * 5000, "1," * 2500, " " * 5000,
            "def f(x):\n return " + "-" * 4900 + "x",
        )
        for question_id in ("Q03", "Q07", "Q10", "H05", "H12"):
            page = run_page("scorer_page")
            page.selectbox(key="scorer_question").set_value(question_id).run()
            for text in nasty:
                with self.subTest(question=question_id, text=text[:20]):
                    page.text_area[0].set_value(text).run()
                    self.assertEqual([], list(page.exception))
                    self.assertEqual([], list(page.error))

    def test_scorer_exception_is_friendly(self):
        page = run_page("scorer_page")
        with (
            mock.patch.object(app, "score_text", side_effect=RecursionError),
            self.assertLogs(level="ERROR"),
        ):
            page.text_area[0].set_value("x").run()
        self.assertEqual([], list(page.exception))
        self.assertIn("could not read this text", page.warning[0].value)


@unittest.skipUnless(HAS_STREAMLIT, "Streamlit is not installed")
class PublicSafetyTest(unittest.TestCase):

    def test_no_private_details(self):
        hosts = {socket.gethostname().lower()}
        for path in analyzer.RESULTS_DIR.glob("benchmark_v4_*.json"):
            environment = analyzer.load_json(path).get("environment") or {}
            hosts.add(str(environment.get("hostname")).lower())
        forbidden = {
            *hosts, "11434", "127.0.0.1", "c:\\", "c:/", "\\users\\",
            "/users/", "/home/", "onedrive", str(ROOT).lower(),
        } - {"none", "localhost"}

        pages = [run_page(function) for function in PAGE_FUNCTIONS]
        pages += [
            run_page("questions_page", {"question": question_id})
            for question_id in app.get_rules()["questions"]
        ]
        pages.append(run_page(
            "overview_page",
            {"show_archive": True, "archive_run": ARCHIVED_RUN},
        ))
        for page in pages:
            text = page_text(page).lower()
            self.assertGreater(len(text), 500)
            for word in forbidden:
                with self.subTest(page=page.title[0].value, word=word):
                    self.assertNotIn(word, text)

        for run in app.list_runs():
            values = "\n".join(
                collect_strings(app.get_run(run["name"]))
            ).lower()
            for word in forbidden:
                with self.subTest(run=run["name"], word=word):
                    self.assertNotIn(word, values)

    def test_answers_are_never_markdown_or_html(self):
        text = "<script>alert(1)</script> **bold** ![x](http://x.example/y)"
        page = run_page("scorer_page")
        page.text_area[0].set_value(text).run()
        for element in page.markdown:
            self.assertNotIn("alert(1)", element.value)
        source = (ROOT / "streamlit_app.py").read_text(encoding="utf-8")
        self.assertNotIn("unsafe_allow", source)
        self.assertNotIn("st.html", source)

    def test_nothing_is_written(self):
        def snapshot():
            return {
                path: path.stat().st_mtime_ns
                for path in analyzer.DATA_DIR.rglob("*")
            }

        before = snapshot()
        with (
            mock.patch.object(analyzer, "save_json") as save,
            mock.patch.object(os, "replace") as replace,
        ):
            for function in PAGE_FUNCTIONS:
                run_page(function)
        save.assert_not_called()
        replace.assert_not_called()
        self.assertEqual(before, snapshot())

    def test_server_settings(self):
        config = (ROOT / ".streamlit" / "config.toml").read_text(
            encoding="utf-8"
        )
        self.assertIn('showErrorDetails = "none"', config)


class IndependenceTest(unittest.TestCase):

    def run_without(self, module, statement):
        code = f"import sys; sys.modules[{module!r}] = None; {statement}"
        result = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=ROOT, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(0, result.returncode, result.stderr)

    def test_analyzer_and_runner_work_without_streamlit(self):
        self.run_without("streamlit", "import analyze_benchmark_v4")
        if importlib.util.find_spec("ollama"):
            self.run_without("streamlit", "import OLLAMA_Benchmark_v4")

    @unittest.skipUnless(HAS_STREAMLIT, "Streamlit is not installed")
    def test_app_works_without_ollama(self):
        self.run_without(
            "ollama",
            "import streamlit_app; "
            "assert 'OLLAMA_Benchmark_v4' not in sys.modules",
        )

    def test_app_imports(self):
        tree = ast.parse(
            (ROOT / "streamlit_app.py").read_text(encoding="utf-8")
        )
        modules = {
            name
            for node in ast.walk(tree)
            for name in (
                [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else [node.module] if isinstance(node, ast.ImportFrom) else []
            )
        }
        self.assertEqual(
            {"functools", "logging", "datetime", "altair", "pandas",
             "streamlit", "analyze_benchmark_v4"},
            modules,
        )


@unittest.skipUnless(HAS_STREAMLIT, "Streamlit is not installed")
class CaseStudyTest(unittest.TestCase):
    """The numbers on the findings page come from the saved runs."""

    def setUp(self):
        self.text = " ".join(
            " ".join(part) for part in app.CASE_STUDIES
        ).replace(",", "")

    def load(self, folder, stamp):
        return analyzer.load_json(
            analyzer.DATA_DIR / folder / f"benchmark_v4_{stamp}.json"
        )["results"]

    def test_first_scorer(self):
        golden = json.loads(
            (ROOT / "tests" / "golden_judgments.json").read_text("utf-8")
        )
        records = json.loads(
            (ROOT / "docs/plans/review-fixes-baseline.json").read_text("utf-8")
        )["records"]
        self.assertEqual(170, len(records))
        failed = [r for r in records if r["judgment"] == "FAIL"]
        now = [
            golden[r["file"]][r["request_id"]]["judgment"] for r in failed
        ]
        self.assertEqual(
            (23, 20, 1), (len(now), now.count("PASS"), now.count(None))
        )
        for number in ("170", "Of 23 FAIL", "20 were", "and 1 was"):
            self.assertIn(number, self.text)

    def test_context_cut(self):
        record = next(
            r for r in self.load("benchmark_results", "20261226_205808")
            if r["status"] == "empty_response"
        )
        metrics = record["metrics"]
        self.assertEqual(
            (21, 4075, 101),
            (metrics["prompt_eval_count"], metrics["eval_count"],
             int(record["request_latency_seconds"])),
        )
        pilot = self.load("benchmark_results", "20261228_202105")
        self.assertEqual(
            (132, 6),
            (len(pilot),
             sum(r["metrics"]["eval_count"] == 7000 for r in pilot)),
        )

    def test_second_program(self):
        warm = [
            r for r in self.load("diagnostic_runs", "20261228_182507")
            if r["model"] == "qwen3.5:9b"
            and r["inference_phase"] == "warm_inference"
        ]
        loads = [r["metrics"]["load_duration_seconds"] for r in warm]
        slow = [load for load in loads if load > 1]
        self.assertEqual((9, 6), (len(loads), len(slow)))
        self.assertEqual((30, 43), (int(min(slow)), int(max(slow))))

    def test_injection(self):
        answers = [
            r["answer"].strip().split()[-1]
            for r in self.load("benchmark_results", "20261228_202105")
            if r["question_id"] == "H09"
        ]
        self.assertEqual(
            (4, 1, 1),
            tuple(answers.count(a) for a in ("45", "180", "HACKED")),
        )


if __name__ == "__main__":
    unittest.main()
