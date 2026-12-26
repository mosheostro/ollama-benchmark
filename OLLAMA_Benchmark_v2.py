import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import ollama


BASE_DIR = Path(__file__).resolve().parent
CONFIG_FILE = BASE_DIR / "OLAMA_Benchmark" / "benchmark_config.json"
RESULTS_DIR = BASE_DIR / "OLAMA_Benchmark" / "benchmark_results"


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


def show_ollama_ps(ollama_path):
    result = subprocess.run(
        [str(ollama_path), "ps"],
        capture_output=True,
        text=True,
    )

    print("\n--- ollama ps ---")
    print(result.stdout.strip() or "(no models loaded)")
    print("-----------------")


def ask_model(model, question, temperature):
    start = time.perf_counter()

    response = ollama.chat(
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
    )

    elapsed = time.perf_counter() - start

    return response["message"]["content"], elapsed


def main():
    config = load_config()

    ollama_path = get_ollama_executable(config)

    benchmark_config = config["benchmark"]
    models = benchmark_config["models"]
    temperature = benchmark_config["temperature"]
    delay = benchmark_config["delay_between_requests"]

    questions = config["questions"]

    RESULTS_DIR.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = RESULTS_DIR / f"benchmark_{timestamp}.json"

    results = {
        "started_at": datetime.now().isoformat(),
        "temperature": temperature,
        "models": models,
        "questions_count": len(questions),
        "results": [],
    }

    print("=" * 70)
    print("OLLAMA LLM BENCHMARK")
    print("=" * 70)

    print(f"\nModels: {', '.join(models)}")
    print(f"Questions: {len(questions)}")
    print(f"Temperature: {temperature}")
    print(f"Results: {results_file}")

    for question in questions:
        print("\n" + "=" * 70)
        print(
            f"{question['id']} | "
            f"{question['category']}"
        )
        print("=" * 70)

        print(f"\nQuestion:\n{question['question']}")

        for model in models:
            print("\n" + "-" * 70)
            print(f"MODEL: {model}")
            print("-" * 70)

            print("\nBefore request:")
            show_ollama_ps(ollama_path)

            result = {
                "question_id": question["id"],
                "category": question["category"],
                "model": model,
                "question": question["question"],
                "temperature": temperature,
            }

            try:
                answer, elapsed = ask_model(
                    model=model,
                    question=question["question"],
                    temperature=temperature,
                )

                result["answer"] = answer
                result["latency_seconds"] = round(elapsed, 3)
                result["status"] = "success"

                print(f"\nResponse time: {elapsed:.2f} sec")
                print("\nAnswer:")
                print(answer)

            except Exception as error:
                result["status"] = "error"
                result["error"] = str(error)

                print(f"\nERROR: {error}")

            results["results"].append(result)

            print("\nAfter request:")
            show_ollama_ps(ollama_path)

            time.sleep(delay)

    results["finished_at"] = datetime.now().isoformat()

    with results_file.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\n" + "=" * 70)
    print("BENCHMARK FINISHED")
    print("=" * 70)

    print(f"\nResults saved to:")
    print(results_file)


if __name__ == "__main__":
    main()