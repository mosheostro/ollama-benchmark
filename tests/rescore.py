"""Re-score the saved V4 runs in memory and compare with golden_judgments.json.

Usage (from the project root):
    python -B tests/rescore.py           list changes against the golden file
    python -B tests/rescore.py --write   also update the golden file

Nothing is ever written to benchmark_results/.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import analyze_benchmark_v4 as analyzer  # noqa: E402

GOLDEN_PATH = ROOT / "tests" / "golden_judgments.json"

DIMENSIONS = (
    "evaluation_status",
    "judgment",
    "functional_correctness",
    "instruction_following",
    "format_compliance",
)


def load_golden() -> dict:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def score_saved_runs(files) -> dict:
    config = analyzer.normalize_evaluation_config(
        analyzer.load_json(analyzer.CONFIG_PATH)
    )
    scored = {}

    for name in files:
        benchmark = analyzer.load_json(analyzer.RESULTS_DIR / name)
        evaluations, _ = analyzer.evaluate_quality(benchmark, config)
        scored[name] = {
            e["request_id"]: {
                "model": e["model"],
                "question_id": e["question_id"],
                **{key: e[key] for key in DIMENSIONS},
            }
            for e in evaluations
        }

    return scored


def write_golden(scored: dict) -> None:
    lines = []

    for name, records in scored.items():
        body = ",\n".join(
            f"  {json.dumps(request_id)}: {json.dumps(record)}"
            for request_id, record in records.items()
        )
        lines.append(f"{json.dumps(name)}: {{\n{body}\n}}")

    GOLDEN_PATH.write_text(
        "{\n" + ",\n".join(lines) + "\n}\n",
        encoding="utf-8",
    )


def main() -> None:
    golden = load_golden()
    scored = score_saved_runs(golden)
    changes = 0

    for name, records in scored.items():
        for request_id, record in records.items():
            before = golden[name][request_id]
            if record != before:
                changes += 1
                diff = ", ".join(
                    f"{key}: {before[key]} -> {record[key]}"
                    for key in DIMENSIONS
                    if before[key] != record[key]
                )
                print(f"{name[13:28]} {record['model']} {record['question_id']} | {diff}")

    print(f"{changes} changed of {sum(map(len, scored.values()))}")

    if "--write" in sys.argv:
        write_golden(scored)
        print("Golden file updated.")


if __name__ == "__main__":
    main()
