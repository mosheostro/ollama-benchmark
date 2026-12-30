"""
OLLAMA LLM BENCHMARK V4

Purpose:
    Execute controlled inference benchmarks against local Ollama models
    and collect structured performance, execution, and environment data.

Responsibilities:
    - Load and validate benchmark configuration.
    - Collect system environment and hardware information.
    - Execute inference requests against configured Ollama models.
    - Measure request latency and inference performance metrics.
    - Record model responses, completion status, and execution errors.
    - Persist benchmark results using the V4 JSON schema.
    - Preserve partial results when execution is interrupted.

Architecture:
    This module is responsible only for benchmark execution
    and objective data collection.

    It does not evaluate response quality, correctness,
    instruction compliance, or model capabilities.

    Quality evaluation and analytical reporting are handled
    separately by analyze_benchmark_v4.py.

Compatibility:
    Benchmark V4 uses schema version 4.1.
    It does not support legacy V2 or V3 result formats.
"""

import json
import os
import platform
import re
import subprocess
import sys
import time
import uuid
import math
from urllib.parse import urlsplit, urlunsplit

from contextlib import contextmanager
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from ollama import Client


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "OLAMA_Benchmark"

CONFIG_FILE = DATA_DIR / "benchmark_config.json"

RESULTS_DIR = DATA_DIR / "benchmark_results"


# ============================================================
# VERSIONS
# ============================================================

BENCHMARK_VERSION = "4.1"
SCHEMA_VERSION = "4.1"


# ============================================================
# CONSTANTS
# ============================================================

# Not "localhost": Windows tries IPv6 first, and every new connection
# to an Ollama server that listens on IPv4 then takes 2 seconds.
DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_TIMEOUT = 300
DEFAULT_NUM_CTX = 8192

# The default of Ollama is unlimited: a model that never stops thinking
# would then end in a timeout and lose its metrics.
DEFAULT_NUM_PREDICT = 7000

PS_TIMEOUT = 15
DEFAULT_REPETITIONS = 3

# A request that takes this much longer than its timeout
# was running while the computer was suspended.
SUSPENSION_MARGIN_SECONDS = 60

# SetThreadExecutionState flags of Windows.
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002

SAVE_ATTEMPTS = 5
SAVE_RETRY_SECONDS = 1
DEFAULT_KEEP_ALIVE = "10m"
DEFAULT_SAVE_AFTER_REQUEST = True

DEFAULT_RETAIN_THINKING = False

NANOSECONDS_PER_SECOND = 1_000_000_000


# ============================================================
# STATUS DEFINITIONS
# ============================================================

RUN_STATUSES = {
    "running",
    "completed",
    "interrupted",
    "failed",
}

REQUEST_STATUSES = {
    "pending",
    "success",
    "empty_response",
    "timeout",
    "error",
}

COMPLETION_STATUSES = {
    "completed",
    "length_limit_reached",
    "unknown",
    "not_returned",
}

INFERENCE_PHASES = {
    "cold_start_candidate",
    "warm_inference",
}

# ============================================================
# CONFIGURATION
# ============================================================

def validate_config(config):

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object.")

    if "ollama" not in config:
        raise ValueError("Missing 'ollama' configuration.")

    if "benchmark" not in config:
        raise ValueError("Missing 'benchmark' configuration.")

    if "questions" not in config:
        raise ValueError("Missing 'questions' configuration.")

    ollama_config = config["ollama"]
    benchmark = config["benchmark"]
    questions = config["questions"]

    if not isinstance(ollama_config, dict):
        raise ValueError("'ollama' must be an object.")
    
    ollama_host = ollama_config.get("host")

    if ollama_host is not None:
        if not isinstance(ollama_host, str) or not ollama_host.strip():
            raise ValueError("'ollama.host' must be a non-empty string.")
    
    if not isinstance(benchmark, dict):
        raise ValueError("'benchmark' must be an object.")

    models = benchmark.get("models")

    if not isinstance(models, list) or not models:
        raise ValueError("'models' must be a non-empty list.")

    if not all(
        isinstance(model, str) and model.strip()
        for model in models
    ):
        raise ValueError("Every model must have a non-empty name.")

    if len(models) != len(set(models)):
        raise ValueError("Duplicate model names are not allowed.")

    if not isinstance(questions, list) or not questions:
        raise ValueError("'questions' must be a non-empty list.")

    question_ids = set()

    for question in questions:

        if not isinstance(question, dict):
            raise ValueError("Every question must be an object.")

        question_id = question.get("id")
        category = question.get("category")
        question_text = question.get("question")

        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError("Every question must have a valid ID.")

        if question_id in question_ids:
            raise ValueError(f"Duplicate question ID: {question_id}")

        question_ids.add(question_id)

        if not isinstance(category, str) or not category.strip():
            raise ValueError(
                f"Question {question_id} has an invalid category."
            )

        if not isinstance(question_text, str) or not question_text.strip():
            raise ValueError(
                f"Question {question_id} has an invalid question text."
            )

    temperature = benchmark.get("temperature")

    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature < 0
    ):
        raise ValueError("'temperature' must be a non-negative number.")

    timeout = benchmark.get(
        "request_timeout_seconds",
        DEFAULT_TIMEOUT,
    )

    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("'request_timeout_seconds' must be positive.")

    num_ctx = benchmark.get("num_ctx", DEFAULT_NUM_CTX)

    if (
        isinstance(num_ctx, bool)
        or not isinstance(num_ctx, int)
        or num_ctx <= 0
    ):
        raise ValueError("'num_ctx' must be a positive integer.")

    num_predict = benchmark.get("num_predict", DEFAULT_NUM_PREDICT)

    if (
        isinstance(num_predict, bool)
        or not isinstance(num_predict, int)
        or not 0 < num_predict < num_ctx
    ):
        raise ValueError(
            f"'num_predict' ({num_predict}) must be a positive integer "
            f"smaller than 'num_ctx' ({num_ctx})."
        )

    repetitions = benchmark.get("repetitions", DEFAULT_REPETITIONS)

    if (
        isinstance(repetitions, bool)
        or not isinstance(repetitions, int)
        or repetitions <= 0
    ):
        raise ValueError("'repetitions' must be a positive integer.")

    delay = benchmark.get("delay_between_requests")

    if (
        isinstance(delay, bool)
        or not isinstance(delay, (int, float))
        or not math.isfinite(delay)
        or delay < 0
    ):
        raise ValueError("'delay_between_requests' must be non-negative.")

    keep_alive = benchmark.get(
        "keep_alive",
        DEFAULT_KEEP_ALIVE,
    )

    if not isinstance(keep_alive, str) or not keep_alive.strip():
        raise ValueError("'keep_alive' must be a non-empty string.")

    save_after_request = benchmark.get(
        "save_after_each_request",
        DEFAULT_SAVE_AFTER_REQUEST,
    )

    if not isinstance(save_after_request, bool):
        raise ValueError("'save_after_each_request' must be boolean.")

    retain_thinking = benchmark.get(
        "retain_thinking",
        DEFAULT_RETAIN_THINKING,
    )

    if not isinstance(retain_thinking, bool):
        raise ValueError("'retain_thinking' must be boolean.")


def load_config():

    if not CONFIG_FILE.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {CONFIG_FILE}"
        )

    with CONFIG_FILE.open("r", encoding="utf-8") as file:
        config = json.load(file)

    validate_config(config)

    return config


def get_ollama_host(config):

    ollama_config = config["ollama"]

    return (
        ollama_config.get("host")
        or os.environ.get("OLLAMA_HOST")
        or DEFAULT_HOST
    )
    
    
def get_ollama_executable(config):

    ollama_config = config["ollama"]

    directory = ollama_config.get("directory")
    executable = ollama_config.get("executable")

    if not directory or not executable:
        raise ValueError(
            "Ollama directory and executable must be configured."
        )

    # The directory may contain a variable such as %LOCALAPPDATA%.
    ollama_path = Path(os.path.expandvars(directory)) / executable

    if not ollama_path.is_file():
        raise FileNotFoundError(
            f"Ollama executable not found: {ollama_path}"
        )

    return ollama_path


# ============================================================
# ENVIRONMENT
# ============================================================

def get_package_version(package_name):

    try:
        return version(package_name)

    except PackageNotFoundError:
        return None


def get_command_output(command, timeout=10):

    try:

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

        if result.returncode == 0:
            return result.stdout.strip()

    except Exception:
        pass

    return None


def sanitize_ollama_host(host):

    if not host:
        return None

    try:
        parsed = urlsplit(host)

        hostname = parsed.hostname

        if hostname is None:
            return "[unparseable-host]"

        port = parsed.port

        # Preserve IPv6 address formatting.
        if ":" in hostname:
            hostname = f"[{hostname}]"

        netloc = hostname

        if port is not None:
            netloc = f"{netloc}:{port}"

        return urlunsplit((
            parsed.scheme,
            netloc,
            parsed.path,
            "",
            "",
        ))

    except ValueError:
        return "[unparseable-host]"


def sanitize_error_message(error):
    message = str(error)

    # Redact credentials in URLs:
    # scheme://username:password@host
    message = re.sub(
        r'(?i)(https?://)([^/\s:@]+):([^@\s/]+)@',
        r'\1[REDACTED]@',
        message,
    )

    # Redact common sensitive URL parameters.
    message = re.sub(
        r'(?i)([?&](?:token|api_key|apikey|password|secret)=)[^&\s]+',
        r'\1[REDACTED]',
        message,
    )

    return message


def collect_environment(ollama_path, config):

    ollama_version = get_command_output(
        [str(ollama_path), "--version"]
    )

    ollama_host = get_ollama_host(config)

    return {
        "os": platform.system(),
        "os_version": platform.version(),
        "os_release": platform.release(),
        "python_version": platform.python_version(),
        "ollama_cli_version": ollama_version,
        "ollama_sdk_version": get_package_version("ollama"),
        "hostname": None,
        "ollama_host": sanitize_ollama_host(ollama_host),
    }


# ============================================================
# HARDWARE
# ============================================================

def get_cpu_information():

    return {
        "name": platform.processor() or None,
        "logical_cores": os.cpu_count(),
        "physical_cores": None,
    }


def get_memory_information():

    try:

        if platform.system() == "Windows":

            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):

                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            memory_status = MEMORYSTATUSEX()

            memory_status.dwLength = ctypes.sizeof(
                MEMORYSTATUSEX
            )

            success = ctypes.windll.kernel32.GlobalMemoryStatusEx(
                ctypes.byref(memory_status)
            )

            if success:

                return {
                    "total_bytes": memory_status.ullTotalPhys
                }

    except Exception:
        pass

    return {
        "total_bytes": None
    }


def get_gpu_information():

    output = get_command_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )

    if not output:
        return []

    gpus = []

    for line in output.splitlines():

        parts = [
            part.strip()
            for part in line.split(",")
        ]

        if len(parts) != 2:
            continue

        try:

            memory_mib = float(parts[1])

            gpus.append({
                "name": parts[0],
                "vendor": "NVIDIA",
                "memory_bytes": int(
                    memory_mib * 1024 * 1024
                ),
            })

        except ValueError:
            continue

    return gpus


def collect_hardware():

    cpu = get_cpu_information()
    memory = get_memory_information()
    gpus = get_gpu_information()

    expected_fields = [
        cpu["name"],
        cpu["logical_cores"],
        cpu["physical_cores"],
        memory["total_bytes"],
        gpus if gpus else None,
    ]

    available_count = sum(
        value is not None
        for value in expected_fields
    )

    if available_count == len(expected_fields):
        collection_status = "complete"

    elif available_count > 0:
        collection_status = "partial"

    else:
        collection_status = "unavailable"

    notes = []

    if cpu["physical_cores"] is None:
        notes.append(
            "Physical CPU core count was not available."
        )

    if memory["total_bytes"] is None:
        notes.append(
            "Total system RAM could not be collected."
        )

    if not gpus:
        notes.append(
            "GPU information was unavailable through nvidia-smi."
        )

    return {
        "cpu": cpu,
        "memory": memory,
        "gpus": gpus,
        "collection_status": collection_status,
        "collection_notes": notes,
    }

# ============================================================
# SLEEP PREVENTION
# ============================================================

def set_execution_state(flags):
    """Return the previous state, or 0 when Windows refuses."""

    import ctypes

    function = ctypes.windll.kernel32.SetThreadExecutionState
    function.argtypes = [ctypes.c_uint32]
    function.restype = ctypes.c_uint32

    return function(flags)


@contextmanager
def prevent_sleep():
    """
    Keep Windows awake during a run. The display stays on too, because
    a Modern Standby computer goes to standby when its display turns off.
    """

    if platform.system() != "Windows":
        yield
        return

    if not set_execution_state(
        ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
    ):
        print("\nWARNING: Windows may go to sleep during this run.")

    try:
        yield

    finally:
        set_execution_state(ES_CONTINUOUS)

# ============================================================
# OLLAMA MONITORING
# ============================================================

def show_ollama_ps(ollama_path):

    try:

        result = subprocess.run(
            [str(ollama_path), "ps"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )

        print("\n--- ollama ps ---")

        if result.returncode == 0:

            print(
                result.stdout.strip()
                or "(no models loaded)"
            )

        else:

            print(
                result.stderr.strip()
                or "Could not retrieve Ollama process information."
            )

        print("-----------------")

    except subprocess.TimeoutExpired:

        print("\nOllama monitoring timed out.")

    except OSError as error:

        print(
            f"\nOllama monitoring unavailable: {sanitize_error_message(error)}"
        )


def get_full_name(model):
    return model if ":" in model else f"{model}:latest"


def get_loaded_models(ps_client):
    """Return the models that Ollama has loaded, or None when unknown."""

    try:
        return list(ps_client.ps().models)

    except Exception as error:
        print(f"\nLoaded models unavailable: {sanitize_error_message(error)}")

    return None


def get_placement(loaded_models, model):
    """
    Return how much of the loaded model is in GPU memory,
    or None when that is not known.
    """

    for loaded in loaded_models or []:

        if get_full_name(model) in (loaded.model, loaded.name):

            return {
                "size_bytes": loaded.size,
                "size_vram_bytes": loaded.size_vram,
                "context_length": loaded.context_length,
            }

    return None


def get_other_models(loaded_models, expected_models):
    """Return the names of the loaded models that are not expected."""

    expected = {get_full_name(model) for model in expected_models}

    return [
        str(loaded.model or loaded.name)
        for loaded in loaded_models or []
        if expected.isdisjoint((loaded.model, loaded.name))
    ]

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

    if token_count is None or duration_ns is None:
        return None

    if token_count <= 0 or duration_ns <= 0:
        return None

    duration_seconds = (
        duration_ns / NANOSECONDS_PER_SECOND
    )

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

def classify_completion(done_reason):

    if done_reason == "length":
        completion_status = "length_limit_reached"

    elif done_reason == "stop":
        completion_status = "completed"

    else:
        completion_status = "unknown"

    if completion_status not in COMPLETION_STATUSES:
        raise ValueError(
            f"Unknown completion status: {completion_status}"
        )

    return completion_status
    

# ============================================================
# REQUEST EXECUTION
# ============================================================

def ask_model(
    client,
    model,
    question,
    temperature,
    num_ctx,
    num_predict,
    keep_alive,
    retain_thinking=False,
):

    request_started_at = datetime.now().astimezone().isoformat()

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
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        },
        keep_alive=keep_alive,
    )

    elapsed = time.perf_counter() - start

    request_finished_at = datetime.now().astimezone().isoformat()

    message = response.message

    answer = message.content or ""
    thinking = message.thinking or ""

    done_reason = response.done_reason

    metrics = extract_metrics(response)

    completion_status = classify_completion(
        done_reason,
    )
    
    created_at = response.created_at

    if created_at is not None and not isinstance(created_at, str):
        created_at = created_at.isoformat()
    
    return {
        "answer": answer,

        "thinking": (
            thinking
            if retain_thinking
            else None
        ),

        "thinking_length_chars": len(thinking),

        "done_reason": done_reason,

        "completion_status": completion_status,

        "request_started_at": request_started_at,

        "request_finished_at": request_finished_at,

        "request_latency_seconds": round(elapsed, 3),

        "metrics": metrics,

        "model_returned": response.model,

        "created_at": created_at,
    }

# ============================================================
# RESULT STORAGE
# ============================================================
def create_request_record(
    model,
    question,
    temperature,
    repetition,
    inference_phase,
):
    if inference_phase not in INFERENCE_PHASES:
        raise ValueError(
            f"Unknown inference phase: {inference_phase}"
        )
    return {
        "request_id": str(uuid.uuid4()),

        "question_id": question["id"],

        "category": question["category"],

        "model": model,

        "question": question["question"],

        "repetition": repetition,

        "temperature": temperature,

        "inference_phase": inference_phase,

        "status": "pending",

        "answer": "",

        "thinking": None,

        "thinking_length_chars": 0,

        "done_reason": None,

        "completion_status": "not_returned",

        "request_started_at": None,

        "request_finished_at": None,

        "request_latency_seconds": None,

        "wall_time_seconds": None,

        "interrupted_by_suspension": False,

        "metrics": {},

        "placement": None,

        "model_returned": None,

        "created_at": None,

        "error": None,
    }


def write_results(results_file, run_data):

    temporary_file = results_file.with_suffix(".tmp")

    with temporary_file.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            run_data,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

        file.flush()
        os.fsync(file.fileno())

    temporary_file.replace(results_file)


def save_results(results_file, run_data):
    """
    Save the run. Another program, such as OneDrive, can lock the
    file for a moment, so a refused write is tried again.
    """

    for attempt in range(1, SAVE_ATTEMPTS + 1):

        try:
            write_results(results_file, run_data)
            return

        except PermissionError:

            if attempt == SAVE_ATTEMPTS:
                raise

            time.sleep(SAVE_RETRY_SECONDS)

# ============================================================
# EXECUTION SUMMARY
# ============================================================

def build_execution_summary(results, planned_count):

    status_counts = {
        "pending": 0,
        "success": 0,
        "empty_response": 0,
        "timeout": 0,
        "error": 0,
    }

    for result in results:

        status = result["status"]

        if status not in REQUEST_STATUSES:
            raise ValueError(f"Unknown request status: {status}")

        if status not in status_counts:
            raise ValueError(f"Missing status counter: {status}")

        status_counts[status] += 1

    attempted = (
        status_counts["success"]
        + status_counts["empty_response"]
        + status_counts["timeout"]
        + status_counts["error"]
    )

    return {
        "planned": planned_count,
        "attempted": attempted,
        "success": status_counts["success"],
        "empty_response": status_counts["empty_response"],
        "timeout": status_counts["timeout"],
        "error": status_counts["error"],
        "pending": status_counts["pending"],
    }

def create_all_request_records(
    models,
    questions,
    temperature,
    repetitions,
):

    results = []

    for model in models:

        # The whole question list is repeated, so that identical
        # prompts are not sent back to back.
        for repetition in range(1, repetitions + 1):

            for index, question in enumerate(questions):

                inference_phase = (
                    "cold_start_candidate"
                    if repetition == 1 and index == 0
                    else "warm_inference"
                )

                result = create_request_record(
                    model=model,
                    question=question,
                    temperature=temperature,
                    repetition=repetition,
                    inference_phase=inference_phase,
                )

                results.append(result)

    return results

# ============================================================
# BENCHMARK RUN STRUCTURE
# ============================================================

def create_run_structure(
    config,
    environment,
    hardware,
):

    benchmark_config = config["benchmark"]

    models = benchmark_config["models"]
    questions = config["questions"]

    temperature = benchmark_config["temperature"]

    repetitions = benchmark_config.get(
        "repetitions",
        DEFAULT_REPETITIONS,
    )

    planned_count = len(models) * len(questions) * repetitions

    retain_thinking = benchmark_config.get(
        "retain_thinking",
        DEFAULT_RETAIN_THINKING,
    )

    results = create_all_request_records(
        models=models,
        questions=questions,
        temperature=temperature,
        repetitions=repetitions,
    )

    return {
        "schema_version": SCHEMA_VERSION,

        "benchmark_version": BENCHMARK_VERSION,

        "run_id": str(uuid.uuid4()),

        "run_status": "running",
        
        "run_error": None,

        "started_at": datetime.now().astimezone().isoformat(),

        "finished_at": None,

        "interrupted": False,

        "temperature": temperature,

        "models": models,

        "questions_count": len(questions),

        "configuration": {
            "request_timeout_seconds": benchmark_config.get(
                "request_timeout_seconds",
                DEFAULT_TIMEOUT,
            ),
            "num_ctx": benchmark_config.get(
                "num_ctx",
                DEFAULT_NUM_CTX,
            ),
            "num_predict": benchmark_config.get(
                "num_predict",
                DEFAULT_NUM_PREDICT,
            ),
            "repetitions": repetitions,
            "keep_alive": benchmark_config.get(
                "keep_alive",
                DEFAULT_KEEP_ALIVE,
            ),
            "delay_between_requests": benchmark_config[
                "delay_between_requests"
            ],
            "save_after_each_request": benchmark_config.get(
                "save_after_each_request",
                DEFAULT_SAVE_AFTER_REQUEST,
            ),
            "retain_thinking": retain_thinking,
            "models": models,
            "question_ids": [
                question["id"]
                for question in questions
            ],
            "ollama_host": environment["ollama_host"],
        },

        "environment": environment,

        "hardware": hardware,

        "execution_summary": build_execution_summary(
            results,
            planned_count,
        ),

        "results": results,
    }

# ============================================================
# BENCHMARK LIFECYCLE
# ============================================================

def run_benchmark(
    client,
    ps_client,
    ollama_path,
    run,
    results_file,
    delay,
    keep_alive,
    save_after_request,
    retain_thinking,
):

    results = run["results"]

    interrupted = False

    try:

        other_models = get_other_models(
            get_loaded_models(ps_client),
            run["configuration"]["models"],
        )

        if other_models:
            print(
                f"\nWARNING: loaded but not in the config: "
                f"{', '.join(other_models)}. Another program may be using "
                f"Ollama, latency can be unreliable."
            )

        for index, result in enumerate(results):

            model = result["model"]

            print("\n" + "#" * 75)
            print(f"MODEL: {model}")
            print(f"QUESTION: {result['question_id']}")
            print(
                f"REPETITION: {result['repetition']} of "
                f"{run['configuration']['repetitions']}"
            )
            print(f"PHASE: {result['inference_phase']}")
            print("#" * 75)

            print(f"\nQuestion:\n{result['question']}")

            print("\nBefore request:")

            try:
                show_ollama_ps(ollama_path)

            except Exception as error:
                print(f"Could not read ollama ps: {error}")

            result["request_started_at"] = datetime.now().astimezone().isoformat()

            wall_start = time.time()

            try:

                request_data = ask_model(
                    client=client,
                    model=model,
                    question=result["question"],
                    temperature=result["temperature"],
                    num_ctx=run["configuration"]["num_ctx"],
                    num_predict=run["configuration"]["num_predict"],
                    keep_alive=keep_alive,
                    retain_thinking=retain_thinking,
                )

                result.update(request_data)

                if result["answer"].strip():
                    result["status"] = "success"
                else:
                    result["status"] = "empty_response"

            except Exception as error:

                error_type = type(error).__name__

                is_timeout = any(
                    "timeout" in cls.__name__.lower()
                    for cls in type(error).__mro__
                )

                result["status"] = (
                    "timeout" if is_timeout else "error"
                )

                result["error"] = {
                    "type": error_type,
                    "message": sanitize_error_message(error),
                    "stage": "request",
                }

                print(
                    f"\n{result['status'].upper()}: {sanitize_error_message(error)}"
                )

            # Printing is outside "try": it must not turn an answer into an error.
            else:

                print(
                    f"\nRequest latency: "
                    f"{result['request_latency_seconds']} sec"
                )

                print(
                    f"Completion status: "
                    f"{result['completion_status']}"
                )

                print("\nAnswer:")
                print(result["answer"] or "(EMPTY RESPONSE)")

            finally:

                result["request_finished_at"] = (
                    datetime.now().astimezone().isoformat()
                )

                result["wall_time_seconds"] = round(
                    time.time() - wall_start,
                    3,
                )

                result["interrupted_by_suspension"] = (
                    result["wall_time_seconds"]
                    > run["configuration"]["request_timeout_seconds"]
                    + SUSPENSION_MARGIN_SECONDS
                )

            if result["interrupted_by_suspension"]:
                print(
                    "\nWARNING: the computer was suspended "
                    "during this request."
                )

            run["execution_summary"] = build_execution_summary(
                results,
                len(results),
            )

            if save_after_request:

                try:
                    save_results(results_file, run)
                    print("\nResult saved.")

                # The next save writes all results again.
                except OSError as error:
                    print(
                        f"\nWARNING: result not saved yet: "
                        f"{sanitize_error_message(error)}"
                    )

            # After saving: a hanging server must not delay the answer.
            # The next save, at the latest the final one, adds the placement.
            loaded_models = get_loaded_models(ps_client)
            result["placement"] = get_placement(loaded_models, model)

            other_models = get_other_models(loaded_models, [model])

            if other_models:
                print(
                    f"\nWARNING: other models are loaded: "
                    f"{', '.join(other_models)}. They can slow down or "
                    f"evict {model}."
                )

            if (
                loaded_models is not None
                and result["placement"] is None
                and result["status"] in {"success", "empty_response"}
            ):
                print(
                    f"\nWARNING: {model} is no longer loaded after its "
                    f"request. Another program may be using Ollama."
                )

            print("\nAfter request:")

            try:
                show_ollama_ps(ollama_path)

            except Exception as error:
                print(f"Could not read ollama ps: {error}")

            if index < len(results) - 1 and delay > 0:
                time.sleep(delay)

    except KeyboardInterrupt:

        interrupted = True

        run["run_status"] = "interrupted"
        run["interrupted"] = True

        print("\n\nBenchmark interrupted by user.")

    except Exception as error:

        run["run_status"] = "failed"

        run["run_error"] = {
            "type": type(error).__name__,
            "message": sanitize_error_message(error),
            "stage": "benchmark_lifecycle",
        }

        print(f"\nFATAL BENCHMARK ERROR: {sanitize_error_message(error)}")

    finally:

        run["finished_at"] = datetime.now().astimezone().isoformat()

        run["interrupted"] = interrupted

        if run["run_status"] not in RUN_STATUSES:
            run["run_error"] = {
                "type": "ValueError",
                "message": f"Unknown run status: {run['run_status']}",
                "stage": "status_validation",
            }

            run["run_status"] = "failed"

        if run["run_status"] == "running":

            if all(
                result["status"] in {"timeout", "error"}
                for result in results
            ):
                run["run_status"] = "failed"

                run["run_error"] = {
                    "type": "AllRequestsFailed",
                    "message": "Every request ended in a timeout or error.",
                    "stage": "requests",
                }

            else:
                run["run_status"] = "completed"

        run["execution_summary"] = build_execution_summary(
            results,
            len(results),
        )

        save_results(results_file, run)

    print("\n" + "=" * 75)
    print("BENCHMARK FINISHED")
    print("=" * 75)

    print(f"\nRun status: {run['run_status']}")

    print("\nExecution summary:")
    print(run["execution_summary"])

    print("\nResults saved to:")
    print(results_file)



# ============================================================
# MAIN
# ============================================================

def main():

    # A redirected Windows console cannot encode every character.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    # --------------------------------------------------------
    # CONFIGURATION
    # --------------------------------------------------------

    config = load_config()

    benchmark_config = config["benchmark"]

    models = benchmark_config["models"]
    questions = config["questions"]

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

    retain_thinking = benchmark_config.get(
        "retain_thinking",
        DEFAULT_RETAIN_THINKING,
    )

    # --------------------------------------------------------
    # OLLAMA ENVIRONMENT
    # --------------------------------------------------------

    ollama_path = get_ollama_executable(config)

    environment = collect_environment(
        ollama_path,
        config,
    )

    hardware = collect_hardware()

    ollama_host = get_ollama_host(config)


    
    # --------------------------------------------------------
    # RUN STRUCTURE
    # --------------------------------------------------------

    run = create_run_structure(
        config=config,
        environment=environment,
        hardware=hardware,
    )

    # --------------------------------------------------------
    # RESULTS FILE
    # --------------------------------------------------------

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    results_file = (
        RESULTS_DIR
        / f"benchmark_v4_{timestamp}.json"
    )

    suffix = 1

    while results_file.exists():

        results_file = (
            RESULTS_DIR
            / f"benchmark_v4_{timestamp}_{suffix}.json"
        )

        suffix += 1

    # --------------------------------------------------------
    # HEADER
    # --------------------------------------------------------

    print("=" * 75)
    print("OLLAMA LLM BENCHMARK V4")
    print("=" * 75)

    print(f"\nRun ID: {run['run_id']}")
    print(f"Models: {', '.join(models)}")
    print(f"Questions: {len(questions)}")
    print(f"Repetitions: {run['configuration']['repetitions']}")
    print(f"Temperature: {temperature}")
    print(f"Context: {run['configuration']['num_ctx']} tokens")
    print(f"Output limit: {run['configuration']['num_predict']} tokens")
    print(f"Timeout: {timeout} seconds")
    print(f"Keep alive: {keep_alive}")
    print(f"Save after request: {save_after_request}")
    print(f"Retain thinking: {retain_thinking}")
    print(f"Ollama host: {sanitize_ollama_host(ollama_host)}")
    print(f"\nResults: {results_file}")

    # --------------------------------------------------------
    # INITIAL SAVE
    # --------------------------------------------------------

    save_results(
        results_file,
        run,
    )


    # --------------------------------------------------------
    # OLLAMA CLIENT INITIALIZATION
    # --------------------------------------------------------

    try:
        client = Client(
            host=ollama_host,
            timeout=timeout,
        )

        # A separate client, so that a hanging server is not
        # waited for with the long inference timeout again.
        ps_client = Client(
            host=ollama_host,
            timeout=PS_TIMEOUT,
        )

    except Exception as error:

        run["run_status"] = "failed"
        run["run_error"] = {
            "type": type(error).__name__,
            "message": sanitize_error_message(error),
            "stage": "client_initialization",
        }

        run["finished_at"] = datetime.now().astimezone().isoformat()

        save_results(
            results_file,
            run,
        )

        print("\nBENCHMARK INITIALIZATION FAILED")
        print(f"Error: {type(error).__name__}: {sanitize_error_message(error)}")
        print(f"Results saved to: {results_file}")

        return

    # --------------------------------------------------------
    # BENCHMARK EXECUTION
    # --------------------------------------------------------

    with prevent_sleep():
        run_benchmark(
            client=client,
            ps_client=ps_client,
            ollama_path=ollama_path,
            run=run,
            results_file=results_file,
            delay=delay,
            keep_alive=keep_alive,
            save_after_request=save_after_request,
            retain_thinking=retain_thinking,
        )


if __name__ == "__main__":
    main()