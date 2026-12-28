import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ollama import ChatResponse, Message, ProcessResponse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import OLLAMA_Benchmark_v4 as runner  # noqa: E402
import analyze_benchmark_v4 as analyzer  # noqa: E402


def make_config(**benchmark):
    return {
        "ollama": {},
        "benchmark": {
            "temperature": 0,
            "delay_between_requests": 0,
            "models": ["a:1", "b:1"],
            "repetitions": 1,
            **benchmark,
        },
        "questions": [
            {"id": "Q01", "category": "c", "question": "First?"},
            {"id": "Q02", "category": "c", "question": "Second?"},
        ],
    }


def make_response(answer="Paris", done_reason="stop", model="a:1"):
    return ChatResponse(
        model=model,
        message=Message(role="assistant", content=answer),
        done_reason=done_reason,
        load_duration=5_000_000,
    )


class FakeClient:
    """Answer from a list; an exception in the list is raised."""

    def __init__(self, *answers, loaded=()):
        self.answers = list(answers)
        self.loaded = loaded
        self.requests = []

    def chat(self, **request):
        self.requests.append(request)
        answer = self.answers.pop(0) if self.answers else make_response()

        if isinstance(answer, BaseException):
            raise answer

        return answer

    def ps(self):
        if isinstance(self.loaded, BaseException):
            raise self.loaded

        return ProcessResponse(models=self.loaded)


class RunnerTest(unittest.TestCase):

    def run_main(self, client, config=None, stdout=None):
        """Run main() in a temporary folder and return the saved run."""

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            config_file = folder / "config.json"
            config_file.write_text(
                json.dumps(config or make_config()), encoding="utf-8"
            )

            with (
                mock.patch.object(runner, "CONFIG_FILE", config_file),
                mock.patch.object(runner, "RESULTS_DIR", folder),
                mock.patch.object(
                    runner, "Client", return_value=client
                ) as self.client_class,
                mock.patch.object(
                    runner, "get_ollama_executable", return_value=Path("o")
                ),
                mock.patch.object(
                    runner, "collect_environment",
                    return_value={"ollama_host": None},
                ),
                mock.patch.object(
                    runner, "collect_hardware", return_value={}
                ),
                mock.patch.object(runner, "show_ollama_ps"),
                contextlib.redirect_stdout(stdout or io.StringIO()),
            ):
                runner.main()

            self.saved_files = sorted(
                path.name for path in folder.glob("benchmark_v4_*")
            )
            path = folder / self.saved_files[0]

            with mock.patch.object(analyzer, "RESULTS_DIR", folder):
                # Every saved run must be readable by the analyzer.
                analyzer.load_analysis_inputs(path)

            return json.loads(path.read_text(encoding="utf-8"))

    def statuses(self, run):
        return [result["status"] for result in run["results"]]


class RunStatusTest(RunnerTest):

    def test_all_requests_failing_is_a_failed_run(self):
        run = self.run_main(FakeClient(
            ConnectionError("down"), TimeoutError("slow"),
            ConnectionError("down"), ConnectionError("down"),
        ))

        self.assertEqual(
            ["error", "timeout", "error", "error"], self.statuses(run)
        )
        self.assertEqual("failed", run["run_status"])
        self.assertEqual("AllRequestsFailed", run["run_error"]["type"])
        self.assertTrue(run["run_error"]["message"])
        self.assertFalse(run["interrupted"])

    def test_one_returned_response_is_a_completed_run(self):
        for response in (make_response(), make_response(answer="")):
            with self.subTest(answer=response.message.content):
                run = self.run_main(FakeClient(
                    ConnectionError("down"), response,
                    ConnectionError("down"), ConnectionError("down"),
                ))
                self.assertEqual("completed", run["run_status"])
                self.assertIsNone(run["run_error"])

    def test_ctrl_c_keeps_finished_records(self):
        run = self.run_main(FakeClient(make_response(), KeyboardInterrupt()))

        self.assertEqual("interrupted", run["run_status"])
        self.assertTrue(run["interrupted"])
        self.assertEqual(
            ["success", "pending", "pending", "pending"], self.statuses(run)
        )

    def test_ctrl_c_after_only_errors_is_interrupted(self):
        run = self.run_main(
            FakeClient(ConnectionError("down"), KeyboardInterrupt())
        )
        self.assertEqual("interrupted", run["run_status"])


class SaveTest(RunnerTest):
    """A result file can be locked for a moment, for example by OneDrive."""

    def run_with_locks(self, locked):
        """Run main(); locked(n) tells if the n-th replace is refused."""

        replace = Path.replace
        self.replaces = 0

        def locked_replace(path, target):
            self.replaces += 1
            if locked(self.replaces):
                raise PermissionError(13, "Access is denied")
            return replace(path, target)

        self.output = io.StringIO()

        with (
            mock.patch.object(Path, "replace", locked_replace),
            mock.patch.object(runner.time, "sleep"),
        ):
            return self.run_main(FakeClient(), stdout=self.output)

    def test_short_lock_is_retried(self):
        run = self.run_with_locks(lambda number: number in (3, 4))

        self.assertEqual("completed", run["run_status"])
        self.assertEqual(["success"] * 4, self.statuses(run))
        self.assertNotIn("WARNING", self.output.getvalue())

    def test_long_lock_does_not_stop_the_run(self):
        # The initial save works; every attempt after request 1 is refused.
        run = self.run_with_locks(
            lambda number: 2 <= number <= 1 + runner.SAVE_ATTEMPTS
        )

        self.assertEqual("completed", run["run_status"])
        self.assertEqual(["success"] * 4, self.statuses(run))
        self.assertIn("WARNING", self.output.getvalue())

    def test_lock_at_the_end_is_retried(self):
        # Saves: 1 initial, 4 requests, then the final one.
        run = self.run_with_locks(lambda number: number in (6, 7))

        self.assertEqual("completed", run["run_status"])
        self.assertEqual(8, self.replaces)


class AnswerRecordTest(RunnerTest):

    def test_unprintable_answer_stays_a_success(self):
        answer = "Retrieval\u2011Augmented \u4e2d"
        stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
        run = self.run_main(
            FakeClient(make_response(answer=answer)), stdout=stdout
        )

        self.assertEqual(["success"] * 4, self.statuses(run))
        self.assertEqual("completed", run["run_status"])
        self.assertEqual(answer, run["results"][0]["answer"])
        self.assertIsNone(run["results"][0]["error"])

    def test_missing_done_reason_is_unknown(self):
        run = self.run_main(FakeClient(
            make_response(done_reason=None),
            make_response(done_reason="load"),
            ConnectionError("down"),
        ))

        self.assertEqual(
            ["unknown", "unknown", "not_returned", "completed"],
            [result["completion_status"] for result in run["results"]],
        )
        self.assertIsNone(run["results"][0]["done_reason"])


class ContextTest(RunnerTest):

    def test_num_ctx_is_sent_and_recorded(self):
        for settings, expected in (({}, 8192), ({"num_ctx": 4096}, 4096)):
            with self.subTest(settings=settings):
                client = FakeClient()
                run = self.run_main(client, make_config(**settings))

                self.assertEqual(expected, run["configuration"]["num_ctx"])
                self.assertEqual(
                    [{"temperature": 0, "num_ctx": expected}] * 4,
                    [request["options"] for request in client.requests],
                )

    def test_invalid_num_ctx_is_rejected(self):
        for value in (0, -1, 8192.0, "8192", True, None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "num_ctx"):
                    runner.validate_config(make_config(num_ctx=value))

    def test_new_runs_use_schema_4_1(self):
        run = self.run_main(FakeClient())

        self.assertEqual("4.1", run["schema_version"])
        self.assertEqual("4.1", run["benchmark_version"])
        self.assertEqual(
            300, run["configuration"]["request_timeout_seconds"]
        )
        self.assertEqual(
            [300, 15],
            [
                call.kwargs["timeout"]
                for call in self.client_class.call_args_list
            ],
        )

    def test_project_config_is_valid(self):
        benchmark = runner.load_config()["benchmark"]

        self.assertEqual(8192, benchmark["num_ctx"])
        self.assertEqual(3, benchmark["repetitions"])
        self.assertEqual(300, benchmark["request_timeout_seconds"])


class HostTest(unittest.TestCase):

    def test_default_host_avoids_the_slow_ipv6_attempt(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("OLLAMA_HOST", None)
            self.assertEqual(
                "http://127.0.0.1:11434", runner.get_ollama_host(make_config())
            )

    def test_explicit_hosts_are_kept(self):
        config = make_config()

        with mock.patch.dict(os.environ, {"OLLAMA_HOST": "http://env:1"}):
            self.assertEqual("http://env:1", runner.get_ollama_host(config))

            config["ollama"]["host"] = "http://localhost:11434"
            self.assertEqual(
                "http://localhost:11434", runner.get_ollama_host(config)
            )


class PlacementTest(RunnerTest):

    def loaded(self, name, size=8, size_vram=6, context_length=8192):
        return ProcessResponse.Model(
            model=name,
            name=name,
            size=size,
            size_vram=size_vram,
            context_length=context_length,
        )

    def test_placement_of_the_requested_model_is_recorded(self):
        run = self.run_main(FakeClient(
            loaded=[self.loaded("other:1", size=1), self.loaded("a:1")]
        ))
        expected = {
            "size_bytes": 8,
            "size_vram_bytes": 6,
            "context_length": 8192,
        }
        self.assertEqual(
            [expected, expected, None, None],
            [result["placement"] for result in run["results"]],
        )
        self.assertEqual(["success"] * 4, self.statuses(run))

    def test_name_without_a_tag_means_latest(self):
        run = self.run_main(
            FakeClient(loaded=[self.loaded("a:latest")]),
            make_config(models=["a"]),
        )
        self.assertEqual(8, run["results"][0]["placement"]["size_bytes"])

    def test_ps_error_does_not_change_the_request(self):
        run = self.run_main(FakeClient(loaded=ConnectionError("down")))

        self.assertEqual(["success"] * 4, self.statuses(run))
        self.assertEqual("completed", run["run_status"])
        self.assertIsNone(run["results"][0]["placement"])
        self.assertIsNone(run["results"][0]["error"])

    def test_ctrl_c_during_ps_keeps_the_answer(self):
        run = self.run_main(FakeClient(loaded=KeyboardInterrupt()))

        self.assertEqual("interrupted", run["run_status"])
        self.assertEqual(
            ["success", "pending", "pending", "pending"], self.statuses(run)
        )


class RepetitionTest(RunnerTest):

    def test_order_phases_and_counts(self):
        config = make_config()
        del config["benchmark"]["repetitions"]
        client = FakeClient()
        run = self.run_main(client, config)

        self.assertEqual(
            [
                (model, repetition, question)
                for model in ("a:1", "b:1")
                for repetition in (1, 2, 3)
                for question in ("Q01", "Q02")
            ],
            [
                (r["model"], r["repetition"], r["question_id"])
                for r in run["results"]
            ],
        )
        self.assertEqual(
            [0, 6],
            [
                index for index, r in enumerate(run["results"])
                if r["inference_phase"] == "cold_start_candidate"
            ],
        )
        self.assertEqual(12, len({r["request_id"] for r in run["results"]}))
        self.assertEqual(12, len(client.requests))
        self.assertEqual(3, run["configuration"]["repetitions"])
        self.assertEqual(2, run["questions_count"])
        self.assertEqual(12, run["execution_summary"]["planned"])
        self.assertEqual(12, run["execution_summary"]["success"])

    def test_invalid_repetitions_are_rejected(self):
        for value in (0, -1, 1.0, "3", True, None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "repetitions"):
                    runner.validate_config(make_config(repetitions=value))


if __name__ == "__main__":
    unittest.main()
