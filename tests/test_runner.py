import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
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

        def create_client(host, timeout):
            # Only the client with the long timeout may be used for chat.
            if timeout == runner.PS_TIMEOUT:
                return SimpleNamespace(ps=client.ps)

            return SimpleNamespace(chat=client.chat)

        with tempfile.TemporaryDirectory() as folder:
            folder = self.folder = Path(folder)
            config_file = folder / "config.json"
            config_file.write_text(
                json.dumps(config or make_config()), encoding="utf-8"
            )

            with (
                mock.patch.object(runner, "CONFIG_FILE", config_file),
                mock.patch.object(runner, "RESULTS_DIR", folder),
                mock.patch.object(
                    runner, "Client", side_effect=create_client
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
        self.assertNotIn("WARNING: result not saved", self.output.getvalue())

    def test_long_lock_does_not_stop_the_run(self):
        # The initial save works; every attempt after request 1 is refused.
        run = self.run_with_locks(
            lambda number: 2 <= number <= 1 + runner.SAVE_ATTEMPTS
        )

        self.assertEqual("completed", run["run_status"])
        self.assertEqual(["success"] * 4, self.statuses(run))
        self.assertIn("WARNING: result not saved", self.output.getvalue())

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

    def test_failing_console_does_not_change_the_status(self):

        class BrokenConsole(io.StringIO):
            def write(self, text):
                if "Paris" in text:
                    raise OSError("console closed")
                return super().write(text)

        run = self.run_main(FakeClient(), stdout=BrokenConsole())

        self.assertEqual("success", run["results"][0]["status"])
        self.assertEqual("Paris", run["results"][0]["answer"])
        self.assertIsNone(run["results"][0]["error"])

    def test_answer_is_on_disk_before_placement_is_read(self):
        client = FakeClient()
        ps = client.ps
        saved = []

        def observed_ps():
            path, = self.folder.glob("benchmark_v4_*.json")
            run = json.loads(path.read_text(encoding="utf-8"))
            saved.append(self.statuses(run).count("success"))
            return ps()

        client.ps = observed_ps
        self.run_main(client)

        # The first call is the check at the start of the run.
        self.assertEqual([0, 1, 2, 3, 4], saved)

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
        for settings, expected in (({}, 8192), ({"num_ctx": 9000}, 9000)):
            with self.subTest(settings=settings):
                client = FakeClient()
                run = self.run_main(client, make_config(**settings))

                self.assertEqual(expected, run["configuration"]["num_ctx"])
                self.assertEqual(
                    [{
                        "temperature": 0,
                        "num_ctx": expected,
                        "num_predict": 7000,
                    }] * 4,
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
        self.assertEqual(7000, benchmark["num_predict"])
        self.assertEqual(3, benchmark["repetitions"])
        self.assertEqual(300, benchmark["request_timeout_seconds"])
        self.assertEqual(6, len(benchmark["models"]))

    def test_every_project_question_has_a_rule(self):
        questions = runner.load_config()["questions"]
        rules = analyzer.load_json(analyzer.CONFIG_PATH)["questions"]

        self.assertEqual(
            [f"Q{n:02}" for n in range(1, 11)]
            + [f"H{n:02}" for n in range(1, 13)],
            [question["id"] for question in questions],
        )
        self.assertEqual(
            {question["id"]: question["category"] for question in questions},
            {name: rule["category"] for name, rule in rules.items()},
        )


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


class PrivacyTest(unittest.TestCase):

    def test_computer_name_is_not_saved(self):
        with (
            mock.patch("socket.gethostname", return_value="my-computer"),
            mock.patch("platform.node", return_value="my-computer"),
            mock.patch.object(
                runner, "get_command_output", return_value="0.1"
            ),
        ):
            environment = runner.collect_environment(
                Path("ollama"), {"ollama": {"host": "http://127.0.0.1:11434"}}
            )
        # The field stays, as the result contract lists it.
        self.assertIsNone(environment["hostname"])
        self.assertNotIn("my-computer", json.dumps(environment))

    def test_directory_can_use_an_environment_variable(self):
        with tempfile.TemporaryDirectory() as folder:
            executable = Path(folder) / "Ollama" / "ollama.exe"
            executable.parent.mkdir()
            executable.touch()
            for directory in ("${OLLAMA_TEST}/Ollama", f"{folder}/Ollama"):
                config = {"ollama": {
                    "directory": directory, "executable": "ollama.exe",
                }}
                with mock.patch.dict(os.environ, {"OLLAMA_TEST": folder}):
                    self.assertEqual(
                        executable, runner.get_ollama_executable(config)
                    )

    def test_config_has_no_personal_path(self):
        config = json.loads(runner.CONFIG_FILE.read_text(encoding="utf-8"))
        self.assertNotIn("users", config["ollama"]["directory"].lower())


class SleepTest(RunnerTest):

    AWAKE = 0x80000003  # continuous, system and display required
    NORMAL = 0x80000000

    def run_with_states(self, client, system="Windows"):
        with (
            mock.patch.object(
                runner.platform, "system", return_value=system
            ),
            mock.patch.object(
                runner, "set_execution_state", return_value=1
            ) as self.set_state,
        ):
            run = self.run_main(client)

        self.states = [call.args[0] for call in self.set_state.call_args_list]
        return run

    def test_sleep_is_prevented_only_during_the_run(self):
        client = FakeClient()
        chat = client.chat
        states_during_chat = []

        def observed_chat(**request):
            states_during_chat.append(self.set_state.call_args.args[0])
            return chat(**request)

        client.chat = observed_chat
        self.run_with_states(client)

        self.assertEqual([self.AWAKE] * 4, states_during_chat)
        self.assertEqual([self.AWAKE, self.NORMAL], self.states)

    def test_normal_sleep_is_restored_after_any_end(self):
        for answer in (KeyboardInterrupt(), ConnectionError("down")):
            with self.subTest(answer=answer):
                self.run_with_states(FakeClient(answer))
                self.assertEqual([self.AWAKE, self.NORMAL], self.states)

        with self.assertRaises(SystemExit):
            self.run_with_states(FakeClient(SystemExit()))

        self.assertEqual(self.NORMAL, self.set_state.call_args.args[0])

    def test_other_systems_are_not_touched(self):
        run = self.run_with_states(FakeClient(), system="Linux")

        self.assertEqual([], self.states)
        self.assertEqual("completed", run["run_status"])

    @unittest.skipUnless(sys.platform == "win32", "Windows only")
    def test_windows_accepts_the_flags(self):
        self.assertTrue(runner.set_execution_state(self.AWAKE))
        self.assertEqual(
            self.AWAKE, runner.set_execution_state(self.NORMAL)
        )


class SuspensionTest(RunnerTest):

    def run_with_durations(self, *pairs):
        """Each pair is the wall time of a request and its answer."""

        now = [1000.0]
        client = FakeClient(*(answer for _, answer in pairs))
        durations = [duration for duration, _ in pairs]
        chat = client.chat

        def slow_chat(**request):
            now[0] += durations.pop(0) if durations else 1
            return chat(**request)

        client.chat = slow_chat
        self.output = io.StringIO()

        with mock.patch.object(runner.time, "time", lambda: now[0]):
            return self.run_main(client, stdout=self.output)

    def test_wall_time_and_suspension_are_recorded(self):
        run = self.run_with_durations(
            (3942.3, TimeoutError("slow")),
            (300.4, TimeoutError("slow")),
            (3942.3, make_response()),
            (2.5, ConnectionError("down")),
        )
        self.assertEqual(
            ["timeout", "timeout", "success", "error"], self.statuses(run)
        )
        self.assertEqual(
            [3942.3, 300.4, 3942.3, 2.5],
            [result["wall_time_seconds"] for result in run["results"]],
        )
        self.assertEqual(
            [True, False, True, False],
            [r["interrupted_by_suspension"] for r in run["results"]],
        )
        self.assertIsNone(run["results"][0]["request_latency_seconds"])
        self.assertIn("WARNING: the computer was", self.output.getvalue())

    def test_unsent_requests_have_no_wall_time(self):
        run = self.run_main(FakeClient(make_response(), KeyboardInterrupt()))

        self.assertIsNone(run["results"][2]["wall_time_seconds"])
        self.assertFalse(run["results"][2]["interrupted_by_suspension"])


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
        client = FakeClient()
        client.ps = mock.Mock(
            side_effect=[ProcessResponse(models=[]), KeyboardInterrupt()]
        )
        run = self.run_main(client)

        self.assertEqual("interrupted", run["run_status"])
        self.assertEqual(
            ["success", "pending", "pending", "pending"], self.statuses(run)
        )


class OtherModelsTest(RunnerTest):

    def run_with_loaded(self, *loaded, answers=(), config=None):
        """Each item is what ps() returns: names, or an exception."""

        client = FakeClient(*answers)
        client.ps = mock.Mock(side_effect=[
            names if isinstance(names, BaseException)
            else ProcessResponse(models=[
                ProcessResponse.Model(model=name, name=name, size=8)
                for name in names
            ])
            for names in loaded
        ])
        output = io.StringIO()
        run = self.run_main(client, config, stdout=output)
        self.assertEqual("completed", run["run_status"])

        return [
            line for line in output.getvalue().splitlines()
            if line.startswith("WARNING")
        ]

    def test_expected_models_give_no_warning(self):
        self.assertEqual([], self.run_with_loaded(
            ["b:1"], ["a:1"], ["a:1"], ["b:1"], ["b:1"]
        ))

    def test_name_without_a_tag_means_latest(self):
        self.assertEqual([], self.run_with_loaded(
            *[["a:latest"]] * 3, config=make_config(models=["a"])
        ))

    def test_foreign_model_at_the_start(self):
        warning, = self.run_with_loaded(
            ["a:1", "x:1"], ["a:1"], ["a:1"], ["b:1"], ["b:1"]
        )
        self.assertIn("x:1", warning)
        self.assertNotIn("a:1", warning)
        self.assertIn("not in the config", warning)

    def test_different_model_after_a_request(self):
        warning, = self.run_with_loaded(
            [], ["a:1", "x:1"], ["a:1"], ["b:1"], ["b:1"]
        )
        self.assertIn("x:1", warning)

    def test_requested_model_is_gone(self):
        other, gone = self.run_with_loaded(
            [], ["x:1"], ["a:1"], ["b:1"], ["b:1"]
        )
        self.assertIn("x:1", other)
        self.assertIn("a:1 is no longer loaded", gone)

    def test_failed_request_does_not_need_a_loaded_model(self):
        self.assertEqual([], self.run_with_loaded(
            [], [], ["a:1"], ["b:1"], ["b:1"],
            answers=[ConnectionError("down")],
        ))

    def test_unknown_loaded_models_give_no_warning(self):
        self.assertEqual([], self.run_with_loaded(
            *[ConnectionError("down")] * 5
        ))


class OutputLimitTest(RunnerTest):

    def test_num_predict_is_sent_and_recorded(self):
        for settings, expected in (({}, 7000), ({"num_predict": 50}, 50)):
            with self.subTest(settings=settings):
                client = FakeClient()
                run = self.run_main(client, make_config(**settings))

                self.assertEqual(expected, run["configuration"]["num_predict"])
                self.assertEqual(
                    [expected] * 4,
                    [r["options"]["num_predict"] for r in client.requests],
                )

    def test_invalid_num_predict_is_rejected(self):
        for value in (0, -1, 7000.0, "7000", True, None, 8192, 9000):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "num_predict"):
                    runner.validate_config(make_config(num_predict=value))

        with self.assertRaisesRegex(ValueError, "num_predict"):
            runner.validate_config(make_config(num_ctx=4096))

        runner.validate_config(make_config(num_ctx=4096, num_predict=4095))

    def test_capped_answers_are_not_evaluated(self):
        run = self.run_main(FakeClient(
            make_response(answer="Paris", done_reason="length"),
            make_response(answer="", done_reason="length"),
        ))
        config = analyzer.normalize_evaluation_config(
            analyzer.load_json(analyzer.CONFIG_PATH)
        )
        evaluations, _ = analyzer.evaluate_quality(run, config)

        self.assertEqual("length", run["results"][0]["done_reason"])
        self.assertEqual(
            ["success", "empty_response"], self.statuses(run)[:2]
        )
        for evaluation in evaluations[:2]:
            self.assertEqual(
                "length_limit_reached", evaluation["completion_status"]
            )
            self.assertEqual("not_evaluated", evaluation["evaluation_status"])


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
