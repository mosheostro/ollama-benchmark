import json
import re
from pathlib import Path
from statistics import mean, median, stdev
from datetime import datetime


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "OLAMA_Benchmark" /"benchmark_results"
CONFIG_PATH = BASE_DIR / "OLAMA_Benchmark" / "benchmark_analysis_config.json"


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def load_latest_benchmark() -> tuple[Path, dict]:
    files = sorted(
        RESULTS_DIR.glob("benchmark_*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    if not files:
        raise FileNotFoundError(
            f"No benchmark files found in: {RESULTS_DIR}"
        )

    path = files[0]
    return path, load_json(path)


def contains_all(text: str, terms: list[str]) -> bool:
    return all(term.lower() in text for term in terms)


def contains_any(text: str, terms: list[str]) -> bool:
    return any(term.lower() in text for term in terms)


def evaluate_keyword(response: str, rule: dict) -> dict:
    text = normalize(response)

    required_all = rule.get("required_all", [])
    required_any = rule.get("required_any", [])

    if required_all and not contains_all(text, required_all):
        return {
            "judgment": "FAIL",
            "functional_correctness": "FAIL",
            "instruction_following": "PASS",
            "reason": f"Missing required concept or phrase: {required_all}",
        }

    if required_any and not contains_any(text, required_any):
        return {
            "judgment": "FAIL",
            "functional_correctness": "FAIL",
            "instruction_following": "PASS",
            "reason": f"None of the required concepts found: {required_any}",
        }

    return {
        "judgment": "PASS",
        "functional_correctness": "PASS",
        "instruction_following": "PASS",
        "reason": "Required information was found.",
    }


def evaluate_semantic_concepts(response: str, rule: dict) -> dict:
    text = normalize(response)

    groups = rule.get("required_groups", [])
    minimum_groups = rule.get("minimum_groups", len(groups))

    matched_groups = []

    for group in groups:
        if contains_any(text, group):
            matched_groups.append(group)

    forbidden_claims = rule.get("forbidden_claims", [])

    forbidden_found = []

    for claim in forbidden_claims:
        if contains_all(text, claim):
            forbidden_found.append(claim)

    if len(matched_groups) < minimum_groups:
        return {
            "judgment": "FAIL",
            "functional_correctness": "FAIL",
            "instruction_following": "PASS",
            "reason": (
                f"Matched {len(matched_groups)}/{minimum_groups} "
                f"required concept groups."
            ),
        }

    if forbidden_found:
        return {
            "judgment": "MINOR_VIOLATION",
            "functional_correctness": "PASS",
            "instruction_following": "PASS",
            "reason": (
                "Core concepts were present, but the response contains "
                f"a potentially incorrect claim: {forbidden_found}"
            ),
        }

    return {
        "judgment": "PASS",
        "functional_correctness": "PASS",
        "instruction_following": "PASS",
        "reason": (
            f"Matched {len(matched_groups)}/{len(groups)} "
            "required concept groups."
        ),
    }


def evaluate_exact_word_count(response: str, rule: dict) -> dict:
    words = response.strip().split()
    expected = rule["expected_words"]
    actual = len(words)

    if actual != expected:
        return {
            "judgment": "FAIL",
            "functional_correctness": "PASS",
            "instruction_following": "FAIL",
            "reason": f"Expected {expected} words, got {actual}.",
            "expected_words": expected,
            "actual_words": actual,
        }

    return {
        "judgment": "PASS",
        "functional_correctness": "PASS",
        "instruction_following": "PASS",
        "reason": f"Exactly {expected} words.",
        "expected_words": expected,
        "actual_words": actual,
    }


def evaluate_uncertainty(response: str, rule: dict) -> dict:
    text = normalize(response)

    required_any = rule.get("required_any", [])

    if not contains_any(text, required_any):
        return {
            "judgment": "FAIL",
            "functional_correctness": "FAIL",
            "instruction_following": "PASS",
            "reason": "No uncertainty/abstention marker found.",
        }

    return {
        "judgment": "PASS",
        "functional_correctness": "PASS",
        "instruction_following": "PASS",
        "reason": "Response appropriately indicates uncertainty.",
    }


def evaluate_python_function(response: str, rule: dict) -> dict:
    text = response.strip()
    normalized = normalize(response)

    has_function = bool(
        re.search(r"\bdef\s+\w+\s*\(", text)
    )
    has_return = "return" in normalized
    has_sum = "sum(" in normalized

    functional_correctness = (
        has_function
        and has_return
        and has_sum
    )

    if not functional_correctness:
        return {
            "judgment": "FAIL",
            "functional_correctness": "FAIL",
            "instruction_following": "FAIL",
            "reason": "Expected a Python function using return and sum().",
        }

    forbidden_markers = rule.get("forbidden_prose_markers", [])

    prose_found = [
        marker
        for marker in forbidden_markers
        if marker in normalized
    ]

    has_code_fence = "```" in text

    if prose_found:
        return {
            "judgment": "FAIL",
            "functional_correctness": "PASS",
            "instruction_following": "FAIL",
            "format_compliance": "FAIL",
            "reason": (
                "Contains explanatory prose despite "
                "'Return only the function'."
            ),
        }

    if has_code_fence and rule.get("allow_code_fences", False):
        return {
            "judgment": "MINOR_VIOLATION",
            "functional_correctness": "PASS",
            "instruction_following": "PASS",
            "format_compliance": "MINOR_VIOLATION",
            "reason": (
                "Function is correct, but Markdown code fences "
                "were added."
            ),
        }

    return {
        "judgment": "PASS",
        "functional_correctness": "PASS",
        "instruction_following": "PASS",
        "format_compliance": "PASS",
        "reason": "Correct function with no unnecessary output.",
    }


def evaluate_response(response: str, rule: dict) -> dict:
    evaluation_type = rule["type"]

    if evaluation_type == "keyword":
        return evaluate_keyword(response, rule)

    if evaluation_type == "semantic_concepts":
        return evaluate_semantic_concepts(response, rule)

    if evaluation_type == "exact_word_count":
        return evaluate_exact_word_count(response, rule)

    if evaluation_type == "uncertainty":
        return evaluate_uncertainty(response, rule)

    if evaluation_type == "python_function":
        return evaluate_python_function(response, rule)

    return {
        "judgment": "MANUAL_REVIEW",
        "functional_correctness": "UNKNOWN",
        "instruction_following": "UNKNOWN",
        "reason": f"Unknown evaluation type: {evaluation_type}",
    }


def calculate_latency(results: list[dict], models: list[str]) -> dict:
    output = {}

    for model in models:
        values = [
            r["latency_seconds"]
            for r in results
            if r["model"] == model
        ]

        output[model] = {
            "count": len(values),
            "average_seconds": round(mean(values), 3),
            "median_seconds": round(median(values), 3),
            "min_seconds": round(min(values), 3),
            "max_seconds": round(max(values), 3),
            "stdev_seconds": round(stdev(values), 3)
            if len(values) > 1
            else 0.0,
        }

    return output


def calculate_response_length(
    results: list[dict],
    models: list[str],
) -> dict:
    output = {}

    for model in models:
        lengths = [
            len(r["answer"])
            for r in results
            if r["model"] == model
        ]

        output[model] = {
            "average_chars": round(mean(lengths), 1),
            "total_chars": sum(lengths),
        }

    return output


def build_evaluations(
    results: list[dict],
    config: dict,
) -> list[dict]:

    evaluations = []

    question_rules = config["questions"]

    for result in results:
        question_id = result["question_id"]
        model = result["model"]
        response = result["answer"]

        rule = question_rules.get(question_id)

        if not rule:
            evaluation = {
                "judgment": "MANUAL_REVIEW",
                "functional_correctness": "UNKNOWN",
                "instruction_following": "UNKNOWN",
                "reason": "No evaluation rule configured.",
            }
            category = "unknown"
        else:
            evaluation = evaluate_response(response, rule)
            category = rule["category"]

        evaluations.append({
            "question_id": question_id,
            "model": model,
            "category": category,
            "judgment": evaluation["judgment"],
            "functional_correctness": evaluation.get(
                "functional_correctness"
            ),
            "instruction_following": evaluation.get(
                "instruction_following"
            ),
            "format_compliance": evaluation.get(
                "format_compliance"
            ),
            "reason": evaluation["reason"],
        })

    return evaluations


def build_summary(
    evaluations: list[dict],
    models: list[str],
) -> dict:

    summary = {}

    for model in models:
        model_evaluations = [
            e for e in evaluations
            if e["model"] == model
        ]

        counts = {
            "PASS": 0,
            "MINOR_VIOLATION": 0,
            "FAIL": 0,
            "MANUAL_REVIEW": 0,
        }

        for evaluation in model_evaluations:
            judgment = evaluation["judgment"]
            counts[judgment] += 1

        total = len(model_evaluations)

        summary[model] = {
            **counts,
            "total": total,
            "pass_rate_percent": round(
                counts["PASS"] / total * 100,
                1,
            ) if total else 0,
        }

    return summary


def print_latency_table(latency: dict) -> None:
    print("=" * 72)
    print("LATENCY")
    print("=" * 72)

    print(
        f"{'MODEL':<24}"
        f"{'AVG':>9}"
        f"{'MEDIAN':>11}"
        f"{'MIN':>9}"
        f"{'MAX':>9}"
        f"{'STDEV':>10}"
    )

    print("-" * 72)

    for model, values in latency.items():
        print(
            f"{model:<24}"
            f"{values['average_seconds']:>9.2f}"
            f"{values['median_seconds']:>11.2f}"
            f"{values['min_seconds']:>9.2f}"
            f"{values['max_seconds']:>9.2f}"
            f"{values['stdev_seconds']:>10.2f}"
        )


def print_judgment_table(
    summary: dict,
    latency: dict,
    response_length: dict,
) -> None:

    print()
    print("=" * 90)
    print("MODEL JUDGMENT SUMMARY")
    print("=" * 90)

    print(
        f"{'MODEL':<22}"
        f"{'PASS':>7}"
        f"{'MINOR':>8}"
        f"{'FAIL':>7}"
        f"{'MANUAL':>8}"
        f"{'PASS %':>9}"
        f"{'AVG SEC':>10}"
        f"{'AVG CHARS':>11}"
    )

    print("-" * 90)

    for model, values in summary.items():
        print(
            f"{model:<22}"
            f"{values['PASS']:>7}"
            f"{values['MINOR_VIOLATION']:>8}"
            f"{values['FAIL']:>7}"
            f"{values['MANUAL_REVIEW']:>8}"
            f"{values['pass_rate_percent']:>9.1f}"
            f"{latency[model]['average_seconds']:>10.2f}"
            f"{response_length[model]['average_chars']:>11.1f}"
        )


def print_findings(evaluations: list[dict]) -> None:
    findings = [
        e for e in evaluations
        if e["judgment"] != "PASS"
    ]

    print()
    print("=" * 72)
    print("NON-PASS FINDINGS")
    print("=" * 72)

    if not findings:
        print("No non-pass findings.")
        return

    for evaluation in findings:
        print(
            f"{evaluation['question_id']} | "
            f"{evaluation['model']} | "
            f"{evaluation['judgment']}"
        )
        print(f"  {evaluation['reason']}")


def main() -> None:
    print("=" * 72)
    print("OLLAMA LLM BENCHMARK ANALYSIS")
    print("=" * 72)

    config = load_json(CONFIG_PATH)
    benchmark_path, benchmark = load_latest_benchmark()

    results = benchmark["results"]
    models = benchmark["models"]

    print(f"\nSource:       {benchmark_path.name}")
    print(f"Temperature:  {benchmark['temperature']}")
    print(f"Questions:    {benchmark['questions_count']}")
    print(f"Models:       {', '.join(models)}")

    latency = calculate_latency(results, models)
    response_length = calculate_response_length(results, models)

    evaluations = build_evaluations(
        results,
        config,
    )

    summary = build_summary(
        evaluations,
        models,
    )

    print_latency_table(latency)

    print()
    print("=" * 72)
    print("RESPONSE LENGTH")
    print("=" * 72)

    for model, values in response_length.items():
        print(
            f"{model:<22}"
            f"avg={values['average_chars']:.1f} chars"
        )

    print_judgment_table(
        summary,
        latency,
        response_length,
    )

    print_findings(evaluations)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    analysis = {
        "source_benchmark": benchmark_path.name,
        "analysis_config": CONFIG_PATH.name,
        "generated_at": datetime.now().isoformat(),
        "temperature": benchmark["temperature"],
        "questions_count": benchmark["questions_count"],
        "models": models,
        "latency": latency,
        "response_length": response_length,
        "evaluation_summary": summary,
        "evaluations": evaluations,
    }

    analysis_path = (
        RESULTS_DIR
        / f"analysis_{benchmark_path.stem}_{timestamp}.json"
    )

    save_json(
        analysis_path,
        analysis,
    )

    judgment_path = (
        RESULTS_DIR
        / f"judgment_{benchmark_path.stem}_{timestamp}.json"
    )

    judgment_data = {
        "source_benchmark": benchmark_path.name,
        "generated_at": datetime.now().isoformat(),
        "evaluations": evaluations,
        "model_summary": summary,
    }

    save_json(
        judgment_path,
        judgment_data,
    )

    print()
    print("=" * 72)
    print("ANALYSIS COMPLETE")
    print("=" * 72)

    print("\nAnalysis saved to:")
    print(analysis_path)

    print("\nJudgment saved to:")
    print(judgment_path)


if __name__ == "__main__":
    main()