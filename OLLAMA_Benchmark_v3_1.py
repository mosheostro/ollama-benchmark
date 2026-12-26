import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

from ollama import Client


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

CONFIG_FILE = (
    BASE_DIR
    / "OLAMA_Benchmark"
    / "benchmark_config.json"
)

RESULTS_DIR = (
    BASE_DIR
    / "OLAMA_Benchmark"
    / "benchmark_results"
)


# ============================================================
# CONSTANTS
# ============================================================

BENCHMARK_VERSION = "3.1"

DEFAULT_TIMEOUT = 180
DEFAULT_KEEP_ALIVE = "10m"
DEFAULT_SAVE_AFTER_REQUEST = True

NANOSECONDS_PER_SECOND = 1_000_000_000


# ============================================================
# CONFIGURATION
# ============================================================

def load_config():
    with CONFIG_FILE.open("r", encoding="utf-8") as file:
        return json.load(file)


def get_ollama_executable(config):
    ollama_config = config["ollama"]

    directory = Path(ollama_config["directory"])
    executable = ollama_config["executable"]

    ollama_path = directory / executable

    if not ollama_path.exists():
        raise FileNotFoundError(
            f"Ollama executable not found: {ollama_path}"
        )

    return ollama_path


# ============================================================
# OLLAMA MONITORING
# ============================================================

def show_ollama_ps(ollama_path):

    result = subprocess.run(
        [str(ollama_path), "ps"],
        capture_output=True,
        text=True,
        timeout=15,
    )

    print("\n--- ollama ps ---")

    print(
        result.stdout.strip()
        or "(no models loaded)"
    )

    print("-----------------")


# ============================================================
# METRICS
# ============================================================

def nanoseconds_to_seconds(value):

    if value is None:
        return None

    return round(
        value / NANOSECONDS_PER_SECOND,
        6,
    )


def calculate_tokens_per_second(
    token_count,
    duration_ns,
):

    if not token_count or not duration_ns:
        return None

    duration_seconds = (
        duration_ns / NANOSECONDS_PER_SECOND
    )

    if duration_seconds <= 0:
        return None

    return round(
        token_count / duration_seconds,
        3,
    )


def extract_metrics(response):

    metrics = {
        "total_duration_ns": response.total_duration,
        "load_duration_ns": response.load_duration,
        "prompt_eval_count": response.prompt_eval_count,
        "prompt_eval_duration_ns": response.prompt_eval_duration,
        "eval_count": response.eval_count,
        "eval_duration_ns": response.eval_duration,
        "done_reason": response.done_reason,
    }

    metrics["total_duration_seconds"] = (
        nanoseconds_to_seconds(
            response.total_duration
        )
    )

    metrics["load_duration_seconds"] = (
        nanoseconds_to_seconds(
            response.load_duration
        )
    )

    metrics["prompt_eval_duration_seconds"] = (
        nanoseconds_to_seconds(
            response.prompt_eval_duration
        )
    )

    metrics["generation_duration_seconds"] = (
        nanoseconds_to_seconds(
            response.eval_duration
        )
    )

    metrics["prompt_tokens_per_second"] = (
        calculate_tokens_per_second(
            response.prompt_eval_count,
            response.prompt_eval_duration,
        )
    )

    metrics["generation_tokens_per_second"] = (
        calculate_tokens_per_second(
            response.eval_count,
            response.eval_duration,
        )
    )

    return metrics


# ============================================================
# COMPLETION CLASSIFICATION
# ============================================================

def classify_completion(done_reason, answer):

    if done_reason == "length":
        return "length_limit_reached"

    if done_reason == "stop":
        return "completed"

    if answer.strip():
        return "unknown"

    return "unknown"


# ============================================================
# MODEL REQUEST
# ============================================================

def ask_model(
    client,
    model,
    question,
    temperature,
    keep_alive,
):

    start = time.perf_counter()

    response = client.chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": question,
            }
        ],
        options={
            "temperature": temperature,
        },
        keep_alive=keep_alive,
    )

    elapsed = time.perf_counter() - start

    message = response.message

    answer = message.content or ""
    thinking = message.thinking or ""

    done_reason = response.done_reason

    metrics = extract_metrics(response)

    completion_status = classify_completion(
        done_reason,
        answer,
    )

    return {
        "answer": answer,
        "thinking": thinking,
        "done_reason": done_reason,
        "completion_status": completion_status,
        "request_latency_seconds": round(elapsed, 3),
        "metrics": metrics,
        "model_returned": response.model,
        "created_at": response.created_at,
    }


# ============================================================
# RESULT STORAGE
# ============================================================

def save_results(results_file, results):

    results["updated_at"] = datetime.now().isoformat()

    temporary_file = results_file.with_suffix(".tmp")

    with temporary_file.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=2,
        )

    temporary_file.replace(results_file)


# ============================================================
# MAIN
# ============================================================

def main():

    config = load_config()

    ollama_path = get_ollama_executable(config)

    benchmark_config = config["benchmark"]

    models = benchmark_config["models"]

    temperature = benchmark_config["temperature"]

    delay = benchmark_config["delay_between_requests"]

    timeout = benchmark_config.get(
        "request_timeout_seconds",
        DEFAULT_TIMEOUT,
    )

    keep_alive = benchmark_config.get(
        "keep_alive",
        DEFAULT_KEEP_ALIVE,
    )

    save_after_request = benchmark_config.get(
        "save_after_each_request",
        DEFAULT_SAVE_AFTER_REQUEST,
    )

    questions = config["questions"]

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    results_file = (
        RESULTS_DIR
        / f"benchmark_v3_1_{timestamp}.json"
    )

    # --------------------------------------------------------
    # CLIENT
    # --------------------------------------------------------

    client = Client(
        timeout=timeout,
    )

    # --------------------------------------------------------
    # RESULT STRUCTURE
    # --------------------------------------------------------

    results = {
        "benchmark_version": BENCHMARK_VERSION,

        "started_at": datetime.now().isoformat(),

        "finished_at": None,

        "temperature": temperature,

        "models": models,

        "questions_count": len(questions),

        "configuration": {
            "request_timeout_seconds": timeout,
            "keep_alive": keep_alive,
            "save_after_each_request": save_after_request,
            "delay_between_requests": delay,
        },

        "results": [],
    }

    # --------------------------------------------------------
    # HEADER
    # --------------------------------------------------------

    print("=" * 75)
    print("OLLAMA LLM BENCHMARK V3.1")
    print("=" * 75)

    print(f"\nModels: {', '.join(models)}")
    print(f"Questions: {len(questions)}")
    print(f"Temperature: {temperature}")
    print(f"Timeout: {timeout} seconds")
    print(f"Keep alive: {keep_alive}")
    print(f"Save after request: {save_after_request}")

    print(f"\nResults: {results_file}")

    save_results(
        results_file,
        results,
    )

    # --------------------------------------------------------
    # MODEL-FIRST EXECUTION
    # --------------------------------------------------------

    interrupted = False

    try:

        for model in models:

            print("\n" + "#" * 75)
            print(f"STARTING MODEL: {model}")
            print("#" * 75)

            first_request = True

            for question in questions:

                print("\n" + "=" * 75)

                print(
                    f"{question['id']} | "
                    f"{question['category']}"
                )

                print("=" * 75)

                print(
                    f"\nQuestion:\n"
                    f"{question['question']}"
                )

                print("\nBefore request:")

                try:

                    show_ollama_ps(ollama_path)

                except Exception as error:

                    print(
                        f"Could not read ollama ps: {error}"
                    )

                result = {
                    "question_id": question["id"],

                    "category": question["category"],

                    "model": model,

                    "question": question["question"],

                    "temperature": temperature,

                    "inference_phase": (
                        "cold_start_candidate"
                        if first_request
                        else "warm_inference"
                    ),

                    "status": "pending",

                    "answer": "",

                    "thinking": "",

                    "done_reason": None,

                    "completion_status": "unknown",

                    "request_latency_seconds": None,

                    "metrics": {},

                    "error": None,
                }

                try:

                    request_data = ask_model(
                        client=client,
                        model=model,
                        question=question["question"],
                        temperature=temperature,
                        keep_alive=keep_alive,
                    )

                    answer = request_data["answer"]

                    result["answer"] = answer

                    result["thinking"] = (
                        request_data["thinking"]
                    )

                    result["done_reason"] = (
                        request_data["done_reason"]
                    )

                    result["completion_status"] = (
                        request_data["completion_status"]
                    )

                    result["request_latency_seconds"] = (
                        request_data[
                            "request_latency_seconds"
                        ]
                    )

                    result["metrics"] = (
                        request_data["metrics"]
                    )

                    result["model_returned"] = (
                        request_data["model_returned"]
                    )

                    result["created_at"] = (
                        request_data["created_at"]
                    )

                    if answer.strip():

                        result["status"] = "success"

                    else:

                        result["status"] = "empty_response"

                    first_request = False

                    print(
                        f"\nRequest latency: "
                        f"{request_data['request_latency_seconds']:.3f} sec"
                    )

                    print(
                        f"Generation speed: "
                        f"{result['metrics']['generation_tokens_per_second']} tokens/sec"
                    )

                    print(
                        f"Load duration: "
                        f"{result['metrics']['load_duration_seconds']} sec"
                    )

                    print(
                        f"Completion status: "
                        f"{result['completion_status']}"
                    )

                    print(
                        f"Thinking length: "
                        f"{len(result['thinking'])} characters"
                    )

                    print("\nAnswer:")
                    print(answer or "(EMPTY RESPONSE)")

                except Exception as error:

                    error_type = type(error).__name__

                    result["status"] = "timeout" if (
                        "timeout" in error_type.lower()
                    ) else "error"

                    result["error"] = {
                        "type": error_type,
                        "message": str(error),
                    }

                    print(
                        f"\n{result['status'].upper()}: "
                        f"{error}"
                    )

                results["results"].append(result)

                # Save immediately after every request.

                if save_after_request:

                    save_results(
                        results_file,
                        results,
                    )

                    print("\nResult saved.")

                print("\nAfter request:")

                try:

                    show_ollama_ps(ollama_path)

                except Exception as error:

                    print(
                        f"Could not read ollama ps: {error}"
                    )

                time.sleep(delay)

    except KeyboardInterrupt:

        interrupted = True

        print("\n\nBenchmark interrupted by user.")

    finally:

        results["finished_at"] = (
            datetime.now().isoformat()
        )

        results["interrupted"] = interrupted

        save_results(
            results_file,
            results,
        )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("BENCHMARK FINISHED")
    print("=" * 75)

    print(
        f"\nCompleted requests: "
        f"{len(results['results'])}"
    )

    print(
        f"Total questions: "
        f"{len(models) * len(questions)}"
    )

    print("\nResults saved to:")
    print(results_file)


if __name__ == "__main__":
    main()
    