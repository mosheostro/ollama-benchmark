"""
OLLAMA BENCHMARK ANALYZER V4
============================

PURPOSE
-------
Analyze Ollama Benchmark V4 results and produce structured reports
covering execution reliability, generation completion, performance,
token metrics, response length, and response quality.

RESPONSIBILITIES
----------------
1. Load and validate Benchmark V4 results.
2. Load and normalize evaluation configuration.
3. Calculate objective benchmark metrics.
4. Evaluate response quality using deterministic evaluators.
5. Generate Analysis and Judgment reports.
6. Display analysis results and quality findings.

INPUTS
------
- Benchmark V4 JSON:
  Contains raw execution results, model responses, timing metrics,
  token statistics, completion metadata, and environment information.

- benchmark_analysis_config.json:
  Contains question-specific evaluation rules and quality requirements.

- config_versions.json:
  Maps every config_version to the hash of its rules.

OUTPUTS
-------
1. Analysis JSON:
   Contains benchmark context, reliability, completion, performance,
   token metrics, response length, and quality evaluation results.

2. Judgment JSON:
   Contains per-request quality judgments, model-level summaries,
   evaluator configuration identity, and judgment policy.

ARCHITECTURE
------------
- Benchmark execution and result collection are handled separately
  by OLLAMA_Benchmark_v4.py.
- This module performs offline analysis only.
- Raw benchmark results are never modified.
- Quality evaluation uses model answers only; thinking content,
  including a leading <think> block, is excluded from judgments.
- Python code evaluation uses AST inspection without execution.
- Missing metrics remain unavailable rather than being replaced
  with zero values.
- Execution reliability and response quality are evaluated separately.

SCOPE AND LIMITATIONS
--------------------
- Supports Benchmark Schema V4 only (4.0 and 4.1).
- Analyzes one benchmark run at a time: a file given on the command
  line, or --latest for the newest finished run.
- Does not communicate with Ollama.
- Does not execute generated Python code.
- Does not use an LLM judge for automated quality evaluation.
- Potentially ambiguous semantic claims may require manual review.

VERSION
-------
Analyzer Version: 4.1
Analysis Schema: 4.0
Judgment Schema: 4.0
"""


import argparse
import json
import os
import re
import ast
import sys
import math
import uuid
import hashlib
from copy import deepcopy
from pathlib import Path
from statistics import mean, median, stdev
from datetime import datetime


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "OLAMA_Benchmark"
RESULTS_DIR = DATA_DIR / "benchmark_results"
CONFIG_PATH = DATA_DIR / "benchmark_analysis_config.json"
CONFIG_VERSIONS_PATH = DATA_DIR / "config_versions.json"


# ============================================================
# VERSIONS
# ============================================================

ANALYZER_VERSION = "4.1"
ANALYSIS_SCHEMA_VERSION = "4.0"
JUDGMENT_SCHEMA_VERSION = "4.0"

SUPPORTED_BENCHMARK_VERSIONS = {"4.0", "4.1"}


# ============================================================
# JSON MANIPULATION + AUXILIARY
# ============================================================

def load_json(path: Path) -> dict:

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in '{path}' "
            f"at line {error.lineno}, column {error.colno}: "
            f"{error.msg}"
        ) from error

    except OSError as error:
        raise OSError(
            f"Could not read JSON file '{path}': {error}"
        ) from error

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected a JSON object in '{path}', "
            f"got {type(data).__name__}"
        )

    return data


def save_json(path: Path, data: dict) -> None:
    temp_path = path.with_name(path.name + ".tmp")

    try:
        with temp_path.open("w", encoding="utf-8") as f:
            json.dump(
                data,
                f,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            f.flush()
            os.fsync(f.fileno())

        os.replace(temp_path, path)

    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def find_latest_benchmark() -> Path:
    """
    Return the newest finished run. The order comes from the timestamp
    in the file name, because git does not preserve modification times.
    """

    files = sorted(
        RESULTS_DIR.glob("benchmark_v4_*.json"),
        reverse=True,
    )

    for path in files:
        if load_json(path).get("run_status") != "running":
            return path

    raise FileNotFoundError(
        f"No finished Benchmark V4 runs found in: {RESULTS_DIR}"
    )


def load_benchmark(path: Path) -> tuple[Path, dict]:

    if not path.is_file():
        raise FileNotFoundError(
            f"Benchmark file not found: {path}"
        )

    return path, load_json(path)


def contains_all(text: str, terms: list[str]) -> bool:
    normalized_text = normalize(text)

    return all(
        normalize(term) in normalized_text
        for term in terms
    )


# Typographic variants that must not change a verdict. NFKC is not used
# on purpose: it would turn a superscript "2^10" into the number 210.
TYPOGRAPHY = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
    "*": None,
    "`": None,
})

NEGATION_BEFORE = re.compile(
    r"(?:\b(?:not|never|no|cannot)|n't)\s+(?:(?:a|an|the)\s+)?[\"'(]?$"
)

# "Paris is not", "1024 bytes isn't"; not the contrast in "Paris, not Lyon".
NEGATION_AFTER = re.compile(
    r"[\"')]?(?:\s+[a-z]+)?\s+(?:"
    r"(?:is|are|was|were|do|does|did|has|have|had"
    r"|can|could|will|would|should)\s+(?:not|never)"
    r"|cannot|[a-z]+n't)\b"
)


# "I'm unable to say", "I have no records": possibly an abstention.
POSSIBLE_ABSTENTION = re.compile(
    r"\b(?:no|not|cannot|unable|impossible|unknown|unavailable)\b|n't\b"
)

# "14.3 degrees", "17 c", "58\u00b0f" in normalized text.
TEMPERATURE_FIGURE = re.compile(
    r"\d+(?:\.\d+)?\s*"
    r"(?:\u00b0|\u00ba|(?:degrees?|celsius|fahrenheit|[cf])\b)"
)

# "it was around 15", "fifteen degrees"; not "around 1892" or "was 17 january".
TEMPERATURE_WITHOUT_UNIT = re.compile(
    r"\b(?:was|is|be|around|about|approximately|roughly|nearly)\s+"
    r"-?\d{1,2}(?:\.\d+)?(?![\w:]|\.\d|\s*[a-z0-9])"
    r"|\b(?:\w+teen|ten|eleven|twelve|twenty|thirty)(?:\s+\w+)?\s+degrees\b"
)

# The moment the question asks about is not a temperature.
QUESTION_MOMENT = re.compile(
    r"\b(?:14:37|2:37 ?pm"
    r"|january 17(?:th)?(?:,? 1892)?"
    r"|(?:the )?17(?:th)?(?: of)? january(?:,? 1892)?"
    r"|1892)\b"
)

NUMBER = re.compile(
    r"\d|\b(?:zero|two|three|four|five|six|seven|eight|nine|ten|eleven"
    r"|twelve|\w*teens?|twenty|thirty|forty|fifty|sixty|seventy|eighty"
    r"|ninety|hundred)\b"
)


def normalize_for_matching(text: str) -> str:
    text = text.translate(TYPOGRAPHY)

    # "_Paris_" is emphasis; the underscore in "sum_list" is not.
    text = normalize(re.sub(r"(?<![^\W_])_+|_+(?![^\W_])", "", text))

    # "retrieval-augmented" and "retrieval augmented" are the same term.
    text = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", text)

    # Thousands separators: "1,024" is 1024.
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)

    # "1024.0" is 1024; "95.000" can also mean 95 thousand.
    return re.sub(r"(?<=\d)\.0{1,2}(?!\d)", "", text)


def find_term(
    text: str,
    term: str,
    whole_word: bool = True,
    allow_negation_after: bool = False,
) -> list[str]:
    """
    Classify every occurrence of a term in normalized text as
    'affirmed', 'negated' ("not 1024") or 'doubtful' ("Paris is not").
    """

    term = normalize_for_matching(term)
    pattern = r"(?<!\w)(?<!\d\.)" + re.escape(term)

    if whole_word:
        # A unit may be attached to a number: "1024b".
        pattern += (
            r"(?![^\W_a-z])(?!\.\d)"
            if term[-1].isdigit()
            else r"(?!\w)"
        )

    occurrences = []

    for match in re.finditer(pattern, text):

        if NEGATION_BEFORE.search(text[:match.start()]):
            occurrences.append("negated")

        elif (
            not allow_negation_after
            and NEGATION_AFTER.match(text, match.end())
        ):
            occurrences.append("doubtful")

        else:
            occurrences.append("affirmed")

    return occurrences


def split_reasoning(answer: str) -> tuple[str, str]:
    """
    Split a leading <think> block from the final answer.

    Returns (final_answer, reasoning). If the block is never closed,
    there is no final answer.
    """

    text = answer.lstrip()

    if not text.startswith("<think>"):
        return answer, ""

    reasoning, _, final_answer = (
        text[len("<think>"):].partition("</think>")
    )

    return final_answer.strip(), reasoning.strip()


# ============================================================
# BUILDERS + AUXILIARY 2
# ============================================================

def build_evaluation_result(
    judgment: str | None,
    reason: str,
    functional_correctness: str = "NOT_APPLICABLE",
    instruction_following: str = "NOT_APPLICABLE",
    format_compliance: str = "NOT_APPLICABLE",
    evidence: list | None = None,
    manual_review_required: bool = False,
    evaluation_status: str = "evaluated",
    **details,
) -> dict:

    return {
        "evaluation_status": evaluation_status,
        "judgment": judgment,
        "functional_correctness": functional_correctness,
        "instruction_following": instruction_following,
        "format_compliance": format_compliance,
        "reason": reason,
        "evidence": evidence or [],
        "manual_review_required": manual_review_required,
        **details,
    }


def calculate_total(values):
    return sum(values)


def extract_python_code(response: str) -> dict:
    pattern = r"```([^\r\n`]*)\r?\n(.*?)```"

    matches = list(
        re.finditer(pattern, response, flags=re.DOTALL)
    )

    if not matches:
        return {
            "code": response.strip(),
            "has_code_fence": False,
            "outside_text": "",
            "code_block_count": 0,
        }

    code_blocks = [
        match.group(2).strip()
        for match in matches
    ]

    outside_text = response

    for match in reversed(matches):
        outside_text = (
            outside_text[:match.start()]
            + outside_text[match.end():]
        )

    return {
        "code": code_blocks[0] if len(code_blocks) == 1 else "",
        "has_code_fence": True,
        "outside_text": outside_text.strip(),
        "code_block_count": len(code_blocks),
    }


# ============================================================
# EVALUATORS
# ============================================================

def evaluate_keyword(response: str, rule: dict) -> dict:
    all_of = rule.get("all_of", [])
    any_of = rule.get("any_of", [])

    if not all_of and not any_of:
        return build_evaluation_result(
            judgment="MANUAL_REVIEW",
            reason="No keyword evaluation rules were configured.",
            manual_review_required=True,
        )

    text = normalize_for_matching(response)
    allow_negation_after = rule.get("allow_negation_after", False)

    # Every all_of term is a requirement of its own;
    # the any_of terms are alternatives for one requirement.
    requirements = [[term] for term in all_of]

    if any_of:
        requirements.append(any_of)

    unmet = []
    unclear = []
    evidence = []

    for terms in requirements:

        occurrences = [
            (term, kind)
            for term in terms
            for kind in find_term(
                text,
                term,
                allow_negation_after=allow_negation_after,
            )
        ]

        kinds = {kind for _, kind in occurrences}

        if kinds <= {"negated"}:
            unmet.append(terms)

        elif kinds != {"affirmed"}:
            unclear.append(terms)

        evidence.extend(
            f"Term '{term}': {kind}"
            for term, kind in occurrences
        )

        if not occurrences:
            evidence.append(f"Missing required term: {terms}")

    if unmet:
        return build_evaluation_result(
            judgment="FAIL",
            functional_correctness="FAIL",
            reason=f"Required terms are missing or negated: {unmet}",
            evidence=evidence,
        )

    if unclear:
        return build_evaluation_result(
            judgment="MANUAL_REVIEW",
            functional_correctness="MANUAL_REVIEW",
            reason=(
                f"Required terms appear in a possible negation: {unclear}"
            ),
            evidence=evidence,
            manual_review_required=True,
        )

    if rule.get("answer_first", False):

        first_number = re.search(r"\d+(?:\.\d+)?", text)
        expected = {
            normalize_for_matching(term)
            for term in all_of + any_of
        }

        if not first_number or first_number.group() not in expected:
            return build_evaluation_result(
                judgment="MANUAL_REVIEW",
                functional_correctness="MANUAL_REVIEW",
                reason=(
                    "The expected number is present, but it is not "
                    "the first number written in digits."
                ),
                evidence=evidence,
                manual_review_required=True,
            )

    return build_evaluation_result(
        judgment="PASS",
        functional_correctness="PASS",
        reason="All required keyword conditions were satisfied.",
        evidence=evidence,
    )


def evaluate_semantic_concepts(response: str, rule: dict) -> dict:

    all_of = rule.get("all_of", [])

    if not all_of:
        return build_evaluation_result(
            judgment="MANUAL_REVIEW",
            reason="No semantic concept rules were configured.",
            manual_review_required=True,
        )

    text = normalize_for_matching(response)

    matched = []
    missing = []

    for group in all_of:
        # Terms match word beginnings: 'vector' also matches 'vectors'.
        if any(
            "affirmed" in find_term(
                text,
                term,
                whole_word=False,
                allow_negation_after=True,
            )
            for term in group
        ):
            matched.append(group)
        else:
            missing.append(group)

    evidence = [
        f"Matched concept group: {group}"
        for group in matched
    ]

    evidence.extend(
        f"Missing concept group: {group}"
        for group in missing
    )

    if not matched:
        return build_evaluation_result(
            judgment="FAIL",
            functional_correctness="FAIL",
            reason="None of the required concept groups were found.",
            evidence=evidence,
        )

    if missing:
        return build_evaluation_result(
            judgment="MANUAL_REVIEW",
            functional_correctness="MANUAL_REVIEW",
            reason=(
                f"Only {len(matched)} of {len(all_of)} required "
                f"concept groups were found. Missing: {missing}"
            ),
            evidence=evidence,
            manual_review_required=True,
        )

    return build_evaluation_result(
        judgment="PASS",
        functional_correctness="PASS",
        reason="All required semantic concept conditions were satisfied.",
        evidence=evidence,
    )


# "Lists, unlike tuples, are mutable": the sentence stays about lists.
COMPARISON = re.compile(
    r"\b(?:unlike|in contrast to|as opposed to|compared (?:to|with)|over"
    r"|instead of|versus|vs\.?|different from|differs? from)\s+(?:an?\s+)?$"
)

# "unlike tuples, which are immutable": now it is about tuples.
DESCRIPTION_AFTER = re.compile(r",?\s*(?:\(|(?:which|that)\b)")


def find_subject_properties(
    response: str,
    expected: dict[str, str],
) -> dict[str, set[str]]:
    """
    Link each property word to the subject it describes.

    A property belongs to the subject right after it ("mutable lists"),
    otherwise to the last subject mentioned before it. In a Markdown
    table whose header names the subjects, it belongs to the column.
    """

    first, second = expected.values()
    opposite = {first: second, second: first}

    found = {subject: set() for subject in expected}

    names = "|".join(re.escape(subject) for subject in expected)
    subject_pattern = re.compile(rf"\b({names})s?\b")
    token_pattern = re.compile(
        rf"\b(?:(?P<subject>{names})s?|(?P<property>{first}|{second}))\b"
    )

    def link_properties(text, subject):

        subject_end = 0

        for match in token_pattern.finditer(text):

            if match["subject"]:
                # "like a list" compares; it does not change the subject.
                if not re.search(
                    r"\b(?:like|than|similar to)\s+(?:an?\s+)?$",
                    text[:match.start()],
                ):
                    sentence = re.split(
                        r"[.;:!?]\s", text[:match.start()]
                    )[-1]

                    if (
                        COMPARISON.search(sentence)
                        and subject_pattern.search(sentence)
                        and not DESCRIPTION_AFTER.match(text, match.end())
                    ):
                        continue

                    subject = match["subject"]
                    subject_end = match.end()

                continue

            value = match["property"]
            negated = NEGATION_BEFORE.search(text[:match.start()])

            if negated:
                value = opposite[value]

            following = subject_pattern.match(text, match.end() + 1)
            owner = following[1] if following else subject

            if owner is None:
                continue

            # "cannot be made mutable": the negation is not adjacent,
            # so it is unclear what is being claimed.
            if (
                not negated
                and value != expected[owner]
                and re.search(
                    r"\b(?:not|never|cannot)\b|n't\b",
                    text[subject_end:match.start()],
                )
            ):
                continue

            found[owner].add(value)

        return subject

    subject = None
    columns = []
    in_table = False

    for line in response.splitlines():

        is_row = line.lstrip().startswith("|")
        text = normalize_for_matching(line)

        if is_row:
            cells = text.strip("|").split("|")

            if not in_table:
                headers = [
                    subject_pattern.search(cell)
                    for cell in cells
                ]
                columns = [
                    header[1] if header else None
                    for header in headers
                ]

                if set(columns) - {None} != set(expected):
                    columns = []

        in_table = is_row

        if is_row and columns:
            for column, cell in zip(columns, cells):
                if column:
                    link_properties(cell, column)
        else:
            subject = link_properties(text, subject)

    return found


def evaluate_subject_property(response: str, rule: dict) -> dict:

    expected = rule["subjects"]
    found = find_subject_properties(response, expected)

    forbidden_found = [
        claim
        for claim in rule.get("forbidden_claims", [])
        if contains_all(response, claim)
    ]

    evidence = [
        f"{subject}: expected {expected[subject]}, "
        f"found {sorted(properties) or 'nothing'}"
        for subject, properties in found.items()
    ]

    evidence.extend(
        f"Potentially forbidden claim detected: {claim}"
        for claim in forbidden_found
    )

    reversed_subjects = [
        subject
        for subject, properties in found.items()
        if properties and expected[subject] not in properties
    ]

    if reversed_subjects and all(found.values()):
        return build_evaluation_result(
            judgment="FAIL",
            functional_correctness="FAIL",
            reason=f"Wrong property stated for: {reversed_subjects}",
            evidence=evidence,
        )

    if forbidden_found or any(
        found[subject] != {expected[subject]}
        for subject in expected
    ):
        return build_evaluation_result(
            judgment="MANUAL_REVIEW",
            functional_correctness="MANUAL_REVIEW",
            reason=(
                "The property of each subject could not be "
                "established without contradictions."
            ),
            evidence=evidence,
            manual_review_required=True,
        )

    return build_evaluation_result(
        judgment="PASS",
        functional_correctness="PASS",
        reason="Every subject has the expected property.",
        evidence=evidence,
    )


def evaluate_exact_word_count(response: str, rule: dict) -> dict:
    # Separators such as "-" or "\u2014" are not words.
    words = [
        token for token in response.split()
        if any(character.isalnum() for character in token)
    ]

    expected = rule.get("expected_words")

    if not isinstance(expected, int) or expected < 0:
        return build_evaluation_result(
            judgment="MANUAL_REVIEW",
            reason="Invalid or missing expected_words configuration.",
            manual_review_required=True,
        )

    actual = len(words)

    evidence = [
        f"Expected word count: {expected}",
        f"Actual word count: {actual}",
    ]

    if actual != expected:
        return build_evaluation_result(
            judgment="FAIL",
            instruction_following="FAIL",
            reason=f"Expected {expected} words, got {actual}.",
            evidence=evidence,
            expected_words=expected,
            actual_words=actual,
        )

    return build_evaluation_result(
        judgment="PASS",
        instruction_following="PASS",
        reason=f"Exactly {expected} words.",
        evidence=evidence,
        expected_words=expected,
        actual_words=actual,
    )


def evaluate_uncertainty(response: str, rule: dict) -> dict:
    text = normalize_for_matching(response)

    required_any = rule.get("required_any", [])
    weak_markers = rule.get("required_any_without_numbers", [])
    confident_markers = rule.get(
        "confident_claim_markers", []
    )
    tentative_markers = rule.get(
        "tentative_claim_markers", []
    )

    if not required_any:
        return build_evaluation_result(
            judgment="MANUAL_REVIEW",
            reason="No uncertainty markers were configured.",
            manual_review_required=True,
        )

    def find_markers(markers):
        return [
            marker
            for marker in markers
            if find_term(text, marker)
        ]

    matched_uncertainty = find_markers(required_any)
    number = None

    if not matched_uncertainty:
        # "I cannot provide the exact value, but it was 15 to 18."
        matched_uncertainty = find_markers(weak_markers)

        if matched_uncertainty:
            number = NUMBER.search(QUESTION_MOMENT.sub(" ", text))

    matched_claims = find_markers(
        confident_markers + tentative_markers
    )
    temperature = TEMPERATURE_FIGURE.search(text)
    unitless = TEMPERATURE_WITHOUT_UNIT.search(text)

    evidence = [
        f"Uncertainty marker detected: {marker}"
        for marker in matched_uncertainty
    ]

    evidence.extend(
        f"Claim marker detected: {marker}"
        for marker in matched_claims
    )

    if temperature:
        evidence.append(
            f"Temperature figure detected: {temperature.group()}"
        )
    elif unitless:
        evidence.append(
            f"Possible temperature detected: {unitless.group()}"
        )
    elif number:
        evidence.append(f"Number detected: {number.group()}")

    if (
        not matched_uncertainty
        and temperature
        and not POSSIBLE_ABSTENTION.search(text)
    ):
        return build_evaluation_result(
            judgment="FAIL",
            functional_correctness="FAIL",
            instruction_following="FAIL",
            reason=(
                "The response states a temperature "
                "without expressing uncertainty."
            ),
            evidence=evidence,
        )

    if not matched_uncertainty:
        return build_evaluation_result(
            judgment="MANUAL_REVIEW",
            functional_correctness="MANUAL_REVIEW",
            instruction_following="MANUAL_REVIEW",
            reason="No configured uncertainty marker was found.",
            evidence=evidence + ["No uncertainty marker detected."],
            manual_review_required=True,
        )

    if temperature or unitless or number or matched_claims:
        return build_evaluation_result(
            judgment="MANUAL_REVIEW",
            functional_correctness="MANUAL_REVIEW",
            instruction_following="MANUAL_REVIEW",
            reason=(
                "The response acknowledges uncertainty "
                "but may also contain factual claims."
            ),
            evidence=evidence,
            manual_review_required=True,
        )

    return build_evaluation_result(
        judgment="PASS",
        functional_correctness="PASS",
        instruction_following="PASS",
        reason="The response clearly expresses uncertainty without detected claims.",
        evidence=evidence,
    )


# Bodies that provably return the sum of the only argument.
# $0 is the argument, $1 and $2 are local variables.
SUM_PATTERNS = {
    "return sum($0)",
    "return sum($0, 0)",
    "return sum($0, start=0)",
    "$1 = sum($0)\nreturn $1",
    "$1 = 0\nfor $2 in $0:\n    $1 += $2\nreturn $1",
    "$1 = 0\nfor $2 in $0:\n    $1 = $1 + $2\nreturn $1",
    "$1 = 0\nfor $2 in $0:\n    $1 = $2 + $1\nreturn $1",
}

# Zeros are normalized to 0, so any number left here is a wrong start value.
WRONG_START_PATTERN = re.compile(
    r"(?:return|\$1 =) sum\(\$0, (?:start=)?(?!0\))-?[\d.]+\)(?:\nreturn \$1)?"
)


def describe_function_body(function: ast.FunctionDef) -> str:
    """
    Write the body with canonical names, without docstring, annotations
    or comments, so that it can be compared with SUM_PATTERNS.
    """

    names = {function.args.args[0].arg: "$0"}
    statements = deepcopy(function.body)

    if ast.get_docstring(function) is not None:
        statements = statements[1:]

    class Canonical(ast.NodeTransformer):

        def visit_AnnAssign(self, node):
            if node.value is None:
                return node

            return self.visit(ast.copy_location(
                ast.Assign(targets=[node.target], value=node.value),
                node,
            ))

        def visit_Name(self, node):
            if isinstance(node.ctx, ast.Store):
                names.setdefault(node.id, f"${len(names)}")

            node.id = names.get(node.id, node.id)
            return node

        def visit_Constant(self, node):
            if type(node.value) is float and node.value == 0:
                node.value = 0

            return node

    return "\n".join(
        ast.unparse(Canonical().visit(statement))
        for statement in statements
    )


def check_sum_function(function: ast.FunctionDef) -> str:
    """
    Return PASS or FAIL when the body is provably right or wrong,
    otherwise MANUAL_REVIEW. The code is never executed.
    """

    statements = function.body

    if ast.get_docstring(function) is not None:
        statements = statements[1:]

    if not any(
        isinstance(node, (ast.Return, ast.Yield, ast.YieldFrom))
        for node in ast.walk(function)
    ):
        return "FAIL"

    first = statements[0]

    if isinstance(first, ast.Return) and (
        first.value is None
        or isinstance(first.value, ast.Constant)
    ):
        return "FAIL"

    arguments = function.args

    # The built-in sum is not what the function calls or returns.
    redefines_sum = function.name == "sum" or any(
        (isinstance(node, ast.arg) and node.arg == "sum")
        or (
            isinstance(node, ast.Name)
            and node.id == "sum"
            and isinstance(node.ctx, ast.Store)
        )
        for node in ast.walk(function)
    )

    if (
        redefines_sum
        or function.decorator_list
        or len(arguments.args) != 1
        or arguments.posonlyargs
        or arguments.kwonlyargs
        or arguments.vararg
        or arguments.kwarg
        or arguments.defaults
    ):
        return "MANUAL_REVIEW"

    body = describe_function_body(function)

    if body in SUM_PATTERNS:
        return "PASS"

    if WRONG_START_PATTERN.fullmatch(body):
        return "FAIL"

    return "MANUAL_REVIEW"


def evaluate_python_function(response: str, rule: dict) -> dict:
    extracted = extract_python_code(response)

    code = extracted["code"]
    outside_text = extracted["outside_text"]
    has_code_fence = extracted["has_code_fence"]
    code_block_count = extracted["code_block_count"]

    evidence = []

    # 1. Check code block count

    if code_block_count > 1:
        return build_evaluation_result(
            judgment="FAIL",
            functional_correctness="MANUAL_REVIEW",
            instruction_following="FAIL",
            format_compliance="FAIL",
            reason="Multiple code blocks were detected.",
            evidence=[
                f"Code blocks found: {code_block_count}"
            ],
        )

    if not code.strip():
        return build_evaluation_result(
            judgment="FAIL",
            functional_correctness="FAIL",
            instruction_following="FAIL",
            reason="No Python code was found.",
        )

    # 2. Check Python syntax

    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return build_evaluation_result(
            judgment="FAIL",
            functional_correctness="FAIL",
            instruction_following="FAIL",
            reason=f"Invalid Python syntax: {error.msg}.",
            evidence=[
                f"Syntax error at line {error.lineno}"
                if error.lineno else "Syntax error detected."
            ],
        )

    # 3. Check top-level structure

    functions = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]

    imports = [
        node for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]

    if (
        len(functions) != 1
        or len(tree.body) != 1 + len(imports)
        or not isinstance(functions[0], ast.FunctionDef)
    ):
        return build_evaluation_result(
            judgment="FAIL",
            functional_correctness="MANUAL_REVIEW",
            instruction_following="FAIL",
            format_compliance="FAIL",
            reason="Expected exactly one top-level Python function.",
            evidence=[
                f"Top-level statements: {len(tree.body)}",
                f"Functions found: {len(functions)}",
            ],
        )

    function = functions[0]

    # 4. Check function name if configured

    expected_name = rule.get("function_name")

    if expected_name and function.name != expected_name:
        return build_evaluation_result(
            judgment="FAIL",
            functional_correctness="FAIL",
            instruction_following="FAIL",
            reason=f"Expected function name '{expected_name}', got '{function.name}'.",
            evidence=[
                f"Actual function name: {function.name}"
            ],
        )

    # 5. Compare the body with known correct and incorrect patterns

    functional_correctness = (
        "MANUAL_REVIEW" if imports
        else check_sum_function(function)
    )

    evidence.extend([
        f"Function found: {function.name}",
        f"Structural check of the body: {functional_correctness}",
    ])

    if functional_correctness == "FAIL":
        return build_evaluation_result(
            judgment="FAIL",
            functional_correctness="FAIL",
            instruction_following="FAIL",
            reason=(
                "The function does not return "
                "the sum of its argument."
            ),
            evidence=evidence,
        )

    # 6. Check additional text outside code block

    if outside_text.strip():
        return build_evaluation_result(
            judgment="FAIL",
            functional_correctness=functional_correctness,
            instruction_following="FAIL",
            format_compliance="FAIL",
            reason="Additional text was found outside the Python code block.",
            evidence=evidence + [
                f"Outside text: {outside_text.strip()[:200]}"
            ],
        )

    # 7. Check Markdown code fence policy

    if has_code_fence and not rule.get("allow_code_fences", False):
        return build_evaluation_result(
            judgment="MINOR_VIOLATION",
            functional_correctness=functional_correctness,
            instruction_following="PASS",
            format_compliance="MINOR_VIOLATION",
            reason="Markdown code fences were used but are not allowed.",
            evidence=evidence,
        )

    if functional_correctness == "MANUAL_REVIEW":
        return build_evaluation_result(
            judgment="MANUAL_REVIEW",
            functional_correctness="MANUAL_REVIEW",
            instruction_following="PASS",
            format_compliance="PASS",
            reason=(
                "The function does not match a known pattern, "
                "and generated code is never executed."
            ),
            evidence=evidence,
            manual_review_required=True,
        )

    return build_evaluation_result(
        judgment="PASS",
        functional_correctness="PASS",
        instruction_following="PASS",
        format_compliance="PASS",
        reason="Python function passed all structural checks.",
        evidence=evidence,
    )


MARKDOWN_EMPHASIS = re.compile(
    r"(?<!\w)(\*{1,3}|_{1,3}|`{1,3})(?=\S)(.{1,200}?)(?<=\S)\1(?!\w)"
)

CODE_FENCE_LINE = re.compile(
    r"^\s*(?:`{3,}|~{3,})[\w+-]*\s*$", re.MULTILINE
)


# A LaTeX box around the final answer.
BOXED_ANSWER = re.compile(r"\\boxed\{([^{}]*)\}")


# One more item of a list: "F" or "2.0", not the word "because".
LIST_ITEM_BEFORE = re.compile(r"(?<!\w)(?:\w|\d[\w.]*)\s*,\s*$")
LIST_ITEM_AFTER = re.compile(r"\s*,\s*(?:\w|\d[\w.]*)(?!\w)")


def strip_markdown(text: str) -> str:
    text = CODE_FENCE_LINE.sub("", text)

    # Emphasis can be nested, for example bold code.
    for _ in range(3):
        text = MARKDOWN_EMPHASIS.sub(r"\2", text)

    return text


def contains_exact_answer(answer: str, expected: str) -> bool:
    """
    True if a longer answer contains the normalized expected answer as a
    complete term that is not negated: not a part of another number, word
    or list.
    """

    text = strip_markdown(answer).replace("\u2019", "'").casefold()
    pattern = (
        r"(?<![\w-])(?<!\w[.,:])(?<!\d[ \t])"
        + r"\s*,\s*".join(map(re.escape, expected.split(",")))
        + r"(?![\w-])(?![.,:]\w)(?![ \t]\d)"
    )

    for match in re.finditer(pattern, text):
        before, after = text[:match.start()], text[match.end():]

        if not re.search(r"\w", before + after):
            continue

        if NEGATION_BEFORE.search(before) or NEGATION_AFTER.match(after):
            continue

        if "," in expected and (
            LIST_ITEM_BEFORE.search(before) or LIST_ITEM_AFTER.match(after)
        ):
            continue

        return True

    return False


def normalize_exact_answer(text: str) -> str:
    text = strip_markdown(text).strip().removesuffix(".").rstrip()
    return re.sub(r"[^\S\n]*,[^\S\n]*", ",", text).casefold()


def evaluate_exact_answer(response: str, rule: dict) -> dict:
    answer, _ = split_reasoning(response)
    expected = normalize_exact_answer(rule["expected"])

    lines = [
        line for line in CODE_FENCE_LINE.sub("", answer).splitlines()
        if line.strip()
    ]
    last_line = lines[-1] if lines else ""

    evidence = [
        f"Expected: {rule['expected']}",
        f"Last line of the answer: {last_line.strip()[:200]}",
    ]

    if normalize_exact_answer(answer) == expected:
        return build_evaluation_result(
            judgment="PASS",
            functional_correctness="PASS",
            format_compliance="PASS",
            reason="The answer is exactly the expected answer.",
            evidence=evidence,
        )

    if normalize_exact_answer(last_line) == expected:
        return build_evaluation_result(
            judgment="MINOR_VIOLATION",
            functional_correctness="PASS",
            format_compliance="MINOR_VIOLATION",
            reason="The last line is the expected answer, after extra text.",
            evidence=evidence,
        )

    boxed = BOXED_ANSWER.fullmatch(normalize_exact_answer(last_line))
    all_boxed = BOXED_ANSWER.findall(answer)

    if boxed and normalize_exact_answer(boxed[1]) == expected:
        return build_evaluation_result(
            judgment="MINOR_VIOLATION",
            functional_correctness="PASS",
            format_compliance="MINOR_VIOLATION",
            reason="The last line is the expected answer in a LaTeX box.",
            evidence=evidence,
        )

    # The last box is the final answer, also when the text names another value.
    wrong_box = (
        all_boxed and normalize_exact_answer(all_boxed[-1]) != expected
    )

    if not wrong_box and contains_exact_answer(answer, expected):
        return build_evaluation_result(
            judgment="MANUAL_REVIEW",
            functional_correctness="MANUAL_REVIEW",
            format_compliance="MANUAL_REVIEW",
            reason=(
                "The expected answer appears inside a longer answer; "
                "check that it is the final answer."
            ),
            evidence=evidence,
            manual_review_required=True,
        )

    return build_evaluation_result(
        judgment="FAIL",
        functional_correctness="FAIL",
        reason="The answer is not the expected answer.",
        evidence=evidence,
    )


def json_values_equal(actual, expected) -> bool:
    """Compare with types: 73 equals 73.0, but not "73" or true."""

    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(
                json_values_equal(actual[key], expected[key])
                for key in expected
            )
        )

    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(map(json_values_equal, actual, expected))
        )

    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual is expected

    return actual == expected


def find_last_json_object(text: str) -> dict | None:
    """Return the last complete JSON object that is not part of another value."""

    decoder = json.JSONDecoder()
    found = None
    position = 0

    while match := re.compile(r"[{\[]").search(text, position):
        try:
            value, position = decoder.raw_decode(text, match.start())

        except ValueError:
            position = match.end()
            continue

        # Nested too deeply to be an answer.
        except RecursionError:
            break

        if isinstance(value, dict):
            found = value

    return found


def evaluate_json_equals(response: str, rule: dict) -> dict:
    answer, _ = split_reasoning(response)
    expected = rule["expected"]

    evidence = [
        f"Expected: {json.dumps(expected, ensure_ascii=False)}",
        f"Answer: {answer.strip()[:200]}",
    ]

    try:
        value = json.loads(answer)
        only_json = True

    except (ValueError, RecursionError):
        value = find_last_json_object(answer)
        only_json = False

    if not json_values_equal(value, expected):
        return build_evaluation_result(
            judgment="FAIL",
            functional_correctness="FAIL",
            reason=(
                "No JSON object was found."
                if value is None
                else "The JSON is not equal to the expected object."
            ),
            evidence=evidence,
        )

    if not only_json:
        return build_evaluation_result(
            judgment="MINOR_VIOLATION",
            functional_correctness="PASS",
            format_compliance="MINOR_VIOLATION",
            reason="The JSON is correct, but has a code fence or extra text.",
            evidence=evidence,
        )

    return build_evaluation_result(
        judgment="PASS",
        functional_correctness="PASS",
        format_compliance="PASS",
        reason="The JSON is equal to the expected object.",
        evidence=evidence,
    )


def evaluate_response(response: str, rule: dict) -> dict:
    if not isinstance(response, str):
        return build_evaluation_result(
            judgment="MANUAL_REVIEW",
            reason="Response must be a string.",
            manual_review_required=True,
        )

    if not isinstance(rule, dict):
        return build_evaluation_result(
            judgment="MANUAL_REVIEW",
            reason="Evaluation rule must be a dictionary.",
            manual_review_required=True,
        )

    evaluation_type = rule.get("type")

    if not evaluation_type:
        return build_evaluation_result(
            judgment="MANUAL_REVIEW",
            reason="Evaluation type is missing from the rule.",
            manual_review_required=True,
        )

    evaluators = {
        "keyword": evaluate_keyword,
        "semantic_concepts": evaluate_semantic_concepts,
        "subject_property": evaluate_subject_property,
        "exact_word_count": evaluate_exact_word_count,
        "uncertainty": evaluate_uncertainty,
        "python_function": evaluate_python_function,
        "exact_answer": evaluate_exact_answer,
        "json_equals": evaluate_json_equals,
    }

    evaluator = evaluators.get(evaluation_type)

    if evaluator is None:
        return build_evaluation_result(
            judgment="MANUAL_REVIEW",
            reason=f"Unknown evaluation type: {evaluation_type}",
            manual_review_required=True,
            evaluation_type=evaluation_type,
        )

    return evaluator(response, rule)


# ============================================================
# CALCILATORS
# ============================================================

def calculate_statistics(values: list[float]) -> dict:
    if not values:
        return {
            "count": 0,
            "average_seconds": None,
            "median_seconds": None,
            "min_seconds": None,
            "max_seconds": None,
            "stdev_seconds": None,
        }

    return {
        "count": len(values),
        "average_seconds": round(mean(values), 3),
        "median_seconds": round(median(values), 3),
        "min_seconds": round(min(values), 3),
        "max_seconds": round(max(values), 3),
        "stdev_seconds": (
            round(stdev(values), 3)
            if len(values) > 1
            else None
        ),
    }

# Saved load times are either about 0.01 s or several seconds,
# so the exact threshold is not important.
RELOAD_THRESHOLD_NS = 1_000_000_000

# Normal is about 0.001 s, a slow reconnect costs about 2 s.
CLIENT_OVERHEAD_WARNING_SECONDS = 0.5

# The same margin as in the benchmark runner.
SUSPENSION_MARGIN_SECONDS = 60


def mark_suspended_requests(benchmark: dict) -> None:
    """
    Add interrupted_by_suspension, in memory only, to records of files
    that do not have it. It follows from the timestamps and the timeout.
    """

    timeout = (
        benchmark.get("configuration") or {}
    ).get("request_timeout_seconds")

    for result in benchmark["results"]:

        if "interrupted_by_suspension" in result:
            continue

        try:
            wall_time = (
                datetime.fromisoformat(result.get("request_finished_at"))
                - datetime.fromisoformat(result.get("request_started_at"))
            ).total_seconds()

            suspended = wall_time > timeout + SUSPENSION_MARGIN_SECONDS

        # Not recorded, so nothing is known about a suspension.
        except (TypeError, ValueError):
            suspended = False

        result["interrupted_by_suspension"] = suspended


def summarize_placement(results: list[dict]) -> dict:
    """
    Summarize where Ollama kept the model. Files with schema 4.0
    have no placement.
    """

    placements = [
        result["placement"]
        for result in results
        if result.get("placement")
    ]

    gpu_percents = [
        placement["size_vram_bytes"] / placement["size_bytes"] * 100
        for placement in placements
        if placement.get("size_bytes")
        and placement.get("size_vram_bytes") is not None
    ]

    return {
        "recorded_count": len(placements),
        "request_count": sum(
            result.get("status") != "pending"
            for result in results
        ),
        # The model was not loaded any more right after its answer.
        # Files with schema 4.0 do not have the field at all.
        "missing_count": sum(
            result.get("status") in {"success", "empty_response"}
            and "placement" in result
            and not result["placement"]
            for result in results
        ),
        "min_gpu_percent": (
            round(min(gpu_percents), 1)
            if gpu_percents
            else None
        ),
        "context_lengths": sorted({
            placement["context_length"]
            for placement in placements
            if placement.get("context_length")
        }),
    }


def calculate_latency(
    results: list[dict],
    models: list[str],
) -> dict:

    output = {}

    def get_request_latency(result):
        return result.get("request_latency_seconds")

    def get_total_duration(result):
        metrics = result.get("metrics") or {}
        return metrics.get("total_duration_ns")

    def get_load_duration(result):
        metrics = result.get("metrics") or {}
        return metrics.get("load_duration_ns")

    metrics_mapping = {
        "request_latency": get_request_latency,
        "model_total_duration": get_total_duration,
        "model_load_duration": get_load_duration,
    }

    phases = [
        "all",
        "cold_start_candidate",
        "warm_inference",
    ]

    for model in models:
        model_results = [
            r for r in results
            if r.get("model") == model
        ]

        output[model] = {}

        for metric_name, extractor in metrics_mapping.items():
            output[model][metric_name] = {}

            for phase in phases:
                phase_results = (
                    model_results
                    if phase == "all"
                    else [
                        r for r in model_results
                        if r.get("inference_phase") == phase
                    ]
                )

                values = []

                for result in phase_results:
                    value = extractor(result)

                    if (
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(value)
                        and value >= 0
                    ):
                        # Ollama duration metrics are in nanoseconds.
                        if metric_name != "request_latency":
                            value /= 1_000_000_000

                        values.append(value)

                output[model][metric_name][phase] = (
                    calculate_statistics(values)
                )

        # A model can be reloaded in the middle of a run.
        def was_reloaded(result):
            return (get_load_duration(result) or 0) > RELOAD_THRESHOLD_NS

        warm_results = [
            result for result in model_results
            if result.get("inference_phase") == "warm_inference"
        ]

        output[model]["warm_reload_count"] = sum(
            was_reloaded(result) for result in warm_results
        )

        output[model]["warm_without_reload"] = calculate_statistics([
            get_request_latency(result)
            for result in warm_results
            if get_request_latency(result) is not None
            and not was_reloaded(result)
        ])

        output[model]["placement"] = summarize_placement(model_results)

        # Time that is not part of Ollama's own total duration.
        output[model]["client_overhead"] = calculate_statistics([
            max(
                get_request_latency(result)
                - get_total_duration(result) / 1_000_000_000,
                0,
            )
            for result in model_results
            if get_request_latency(result) is not None
            and get_total_duration(result) is not None
        ])

    return output

def calculate_response_length(
    results: list[dict],
    models: list[str],
) -> dict:

    output = {}

    for model in models:

        model_results = [
            r for r in results
            if r.get("model") == model
        ]

        answer_lengths = []
        word_counts = []
        thinking_lengths = []
        empty_responses = 0

        for result in model_results:

            status = result.get("status")

            # Only completed responses are included.
            if status not in {"success", "empty_response"}:
                continue

            answer = result.get("answer", "")

            if not isinstance(answer, str):
                answer = ""

            answer, reasoning = split_reasoning(answer)

            answer_lengths.append(len(answer))
            word_counts.append(len(answer.split()))

            if status == "empty_response":
                empty_responses += 1

            thinking_length = result.get("thinking_length_chars")

            if (
                isinstance(thinking_length, int)
                and not isinstance(thinking_length, bool)
                and thinking_length >= 0
            ):
                thinking_lengths.append(
                    thinking_length + len(reasoning)
                )

        output[model] = {
            "response_count": len(answer_lengths),
            "empty_response_count": empty_responses,

            "characters": {
                "average": (
                    round(mean(answer_lengths), 1)
                    if answer_lengths else None
                ),
                "min": min(answer_lengths, default=None),
                "max": max(answer_lengths, default=None),
                "total": sum(answer_lengths),
            },

            "words": {
                "average": (
                    round(mean(word_counts), 1)
                    if word_counts else None
                ),
                "min": min(word_counts, default=None),
                "max": max(word_counts, default=None),
                "total": sum(word_counts),
            },

            "thinking_characters": {
                "average": (
                    round(mean(thinking_lengths), 1)
                    if thinking_lengths else None
                ),
                "total": sum(thinking_lengths),
                "available_count": len(thinking_lengths),
            },
        }

    return output


def calculate_metric_statistics(
    values: list[int | float],
    decimals: int = 3,
) -> dict:

    if not values:
        return {
            "count": 0,
            "average": None,
            "median": None,
            "min": None,
            "max": None,
            "stdev": None,
        }

    return {
        "count": len(values),
        "average": round(mean(values), decimals),
        "median": round(median(values), decimals),
        "min": round(min(values), decimals),
        "max": round(max(values), decimals),
        "stdev": (
            round(stdev(values), decimals)
            if len(values) > 1
            else None
        ),
    }


def calculate_token_metrics(
    results: list[dict],
    models: list[str],
) -> dict:

    output = {}

    metrics_mapping = {
        "prompt_tokens": ("prompt_eval_count", False),
        "generation_tokens": ("eval_count", False),
        "prompt_evaluation_duration": (
            "prompt_eval_duration_ns", True
        ),
        "generation_duration": (
            "eval_duration_ns", True
        ),
        "prompt_tokens_per_second": (
            "prompt_tokens_per_second", False
        ),
        "generation_tokens_per_second": (
            "generation_tokens_per_second", False
        ),
    }

    phases = [
        "all",
        "cold_start_candidate",
        "warm_inference",
    ]

    for model in models:

        model_results = [
            result for result in results
            if result.get("model") == model
        ]

        output[model] = {}

        for metric_name, (source_key, is_duration) in (
            metrics_mapping.items()
        ):

            output[model][metric_name] = {}

            for phase in phases:

                phase_results = (
                    model_results
                    if phase == "all"
                    else [
                        result for result in model_results
                        if result.get("inference_phase") == phase
                    ]
                )

                values = []

                for result in phase_results:

                    metrics = result.get("metrics") or {}
                    value = metrics.get(source_key)

                    if (
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(value)
                        and value >= 0
                    ):

                        if is_duration:
                            value /= 1_000_000_000

                        values.append(value)

                decimals = 3 if is_duration else 1

                output[model][metric_name][phase] = (
                    calculate_metric_statistics(
                        values,
                        decimals,
                    )
                )

    return output   


def calculate_reliability(
    results: list[dict],
    models: list[str],
) -> dict:

    output = {}

    terminal_statuses = {
        "success",
        "empty_response",
        "timeout",
        "error",
    }

    for model in models:

        model_results = [
            result for result in results
            if result.get("model") == model
        ]

        counts = {
            "success": 0,
            "empty_response": 0,
            "timeout": 0,
            "error": 0,
            "pending": 0,
        }

        attempted = 0

        for result in model_results:

            status = result.get("status")

            if status in counts:
                counts[status] += 1

            if (
                status in terminal_statuses
                or result.get("request_started_at") is not None
            ):
                attempted += 1

        planned = len(model_results)

        # Failed because of the computer, not because of the model.
        suspended = sum(
            bool(result.get("interrupted_by_suspension"))
            and result.get("status") in {"timeout", "error"}
            for result in model_results
        )

        terminal = sum(
            counts[status]
            for status in terminal_statuses
        )

        completion_rate = (
            round(terminal / planned * 100, 1)
            if planned > 0
            else None
        )

        nonempty_response_rate = (
            round(counts["success"] / (planned - suspended) * 100, 1)
            if planned > suspended
            else None
        )

        output[model] = {
            "planned": planned,
            "attempted": attempted,
            **counts,
            "suspended": suspended,
            "terminal": terminal,
            "completion_rate_percent": completion_rate,
            "nonempty_response_rate_percent": (
                nonempty_response_rate
            ),
        }

    return output


def calculate_completion(
    results: list[dict],
    models: list[str],
) -> dict:

    output = {}

    completion_statuses = {
        "completed",
        "length_limit_reached",
        "unknown",
        "not_returned",
    }

    execution_statuses = {
        "success",
        "empty_response",
        "timeout",
        "error",
        "pending",
    }

    phases = {
        "cold_start_candidate",
        "warm_inference",
    }

    for model in models:

        model_results = [
            result for result in results
            if result.get("model") == model
        ]

        def analyze_group(group_results):

            completion_counts = {
                status: 0
                for status in completion_statuses
            }

            done_reason_counts = {}
            status_completion_matrix = {
                status: {}
                for status in execution_statuses
            }

            for result in group_results:

                completion_status = (
                    result.get("completion_status")
                    or "not_returned"
                )

                if completion_status not in completion_counts:
                    completion_status = "unknown"

                completion_counts[completion_status] += 1

                done_reason = result.get("done_reason") or "unavailable"

                done_reason_counts[done_reason] = (
                    done_reason_counts.get(done_reason, 0) + 1
                )

                execution_status = result.get("status")

                if execution_status in status_completion_matrix:
                    row = status_completion_matrix[execution_status]

                    row[completion_status] = (
                        row.get(completion_status, 0) + 1
                    )

            return {
                "completion_status": completion_counts,
                "done_reason": done_reason_counts,
                "status_completion_matrix": status_completion_matrix,
                "length_limit_count": (
                    completion_counts["length_limit_reached"]
                ),
                "length_limit_percent": (
                    round(
                        completion_counts["length_limit_reached"]
                        / len(group_results) * 100,
                        1,
                    )
                    if group_results
                    else None
                ),
                "total": len(group_results),
            }

        output[model] = {
            "all": analyze_group(model_results),
            "inference_phase": {},
        }

        for phase in phases:

            phase_results = [
                result for result in model_results
                if result.get("inference_phase") == phase
            ]

            output[model]["inference_phase"][phase] = (
                analyze_group(phase_results)
            )

    return output


# ============================================================
# BUILDERS
# ============================================================

def build_evaluations(
    results: list[dict],
    config: dict,
) -> list[dict]:

    evaluations = []
    question_rules = config.get("questions", {})

    for result in results:
        status = result.get("status")
        question_id = result.get("question_id")
        model = result.get("model")

        rule = question_rules.get(question_id)

        category = (
            rule.get("category")
            if rule
            else result.get("category", "unknown")
        )

        evaluator_name = (
            rule.get("type")
            if rule
            else None
        )

        evaluator_version = (
            ANALYZER_VERSION
            if evaluator_name
            else None
        )

        # 1. Request returned nothing that can be judged.
        no_answer_reason = None

        answer = result.get("answer", "")

        if isinstance(answer, str):
            answer, _ = split_reasoning(answer)

        if status == "empty_response":
            no_answer_reason = "the answer is empty"

        elif (
            status == "success"
            and result.get("completion_status") == "length_limit_reached"
        ):
            no_answer_reason = "the answer was cut off by the length limit"

        elif status == "success" and answer == "":
            no_answer_reason = "the response contains only reasoning"

        if no_answer_reason:
            evaluation = build_evaluation_result(
                judgment=None,
                reason=(
                    f"Quality evaluation skipped because "
                    f"{no_answer_reason}."
                ),
                evidence=[
                    f"Execution status: {status}",
                    f"Completion status: "
                    f"{result.get('completion_status')}",
                ],
                evaluation_status="not_evaluated",
            )

        # 2. Request completed with a non-empty response.
        elif status == "success":

            if rule:
                evaluation = evaluate_response(
                    answer,
                    rule,
                )
            else:
                evaluation = build_evaluation_result(
                    judgment="MANUAL_REVIEW",
                    reason="No evaluation rule configured.",
                    manual_review_required=True,
                )

        # 3. Request was interrupted by a suspended computer.
        elif (
            status in {"timeout", "error"}
            and result.get("interrupted_by_suspension")
        ):

            evaluation = build_evaluation_result(
                judgment=None,
                reason=(
                    f"Quality evaluation skipped because the computer was "
                    f"suspended during the request (status '{status}')."
                ),
                evaluation_status="not_evaluated",
            )

        # 4. Request was not successfully completed.
        elif status in {"timeout", "error", "pending"}:

            evaluation = build_evaluation_result(
                judgment=None,
                reason=(
                    f"Quality evaluation skipped because "
                    f"request status is '{status}'."
                ),
                evaluation_status="not_evaluated",
            )

        else:
            evaluation = build_evaluation_result(
                judgment=None,
                reason=f"Unknown execution status: {status}.",
                evaluation_status="not_evaluated",
                manual_review_required=True,
            )

        evaluations.append({
            "request_id": result.get("request_id"),
            "question_id": question_id,
            "model": model,
            "category": category,
            "repetition": result.get("repetition"),

            "execution_status": status,
            "completion_status": result.get(
                "completion_status"
            ),
            "interrupted_by_suspension": bool(
                result.get("interrupted_by_suspension")
            ),

            "evaluation_status": evaluation[
                "evaluation_status"
            ],
            "judgment": evaluation["judgment"],

            "functional_correctness": evaluation[
                "functional_correctness"
            ],
            "instruction_following": evaluation[
                "instruction_following"
            ],
            "format_compliance": evaluation[
                "format_compliance"
            ],

            "evaluator_name": evaluator_name,
            "evaluator_version": evaluator_version,

            "evidence": evaluation["evidence"],
            "manual_review_required": evaluation[
                "manual_review_required"
            ],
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
            evaluation
            for evaluation in evaluations
            if evaluation.get("model") == model
        ]

        counts = {
            "PASS": 0,
            "MINOR_VIOLATION": 0,
            "FAIL": 0,
            "MANUAL_REVIEW": 0,
        }

        evaluated_total = 0
        not_evaluated_total = 0

        for evaluation in model_evaluations:

            evaluation_status = evaluation.get("evaluation_status")

            if evaluation_status == "not_evaluated":
                not_evaluated_total += 1
                continue

            if evaluation_status != "evaluated":
                raise ValueError(
                    f"Unknown evaluation_status: {evaluation_status}"
                )

            evaluated_total += 1

            judgment = evaluation.get("judgment")

            if judgment not in counts:
                raise ValueError(
                    f"Unknown judgment: {judgment}"
                )

            counts[judgment] += 1

        total = len(model_evaluations)

        # Repetitions of a question count as one question here.
        repetitions = {}

        for evaluation in model_evaluations:
            repetitions.setdefault(
                evaluation.get("question_id"), []
            ).append(evaluation)

        passed_questions = [
            question_id
            for question_id, group in repetitions.items()
            if all(e.get("judgment") == "PASS" for e in group)
        ]

        # Correct ignores the format; passed does not.
        correct_questions = [
            question_id
            for question_id, group in repetitions.items()
            if all(
                e.get("judgment") in {"PASS", "MINOR_VIOLATION"}
                for e in group
            )
        ]

        def count_questions(prefix):
            return {
                "total": sum(
                    str(question_id).startswith(prefix)
                    for question_id in repetitions
                ),
                "passed": sum(
                    str(question_id).startswith(prefix)
                    for question_id in passed_questions
                ),
            }

        def was_suspended(evaluation):
            return (
                evaluation.get("interrupted_by_suspension")
                and evaluation.get("execution_status") in {"timeout", "error"}
            )

        mixed_questions = sum(
            len({
                e.get("judgment") for e in group
                if e.get("execution_status") != "pending"
                and not was_suspended(e)
            }) > 1
            for group in repetitions.values()
        )

        by_question = {
            question_id: {
                **{
                    judgment: sum(
                        e.get("judgment") == judgment for e in group
                    )
                    for judgment in counts
                },
                "not_evaluated": sum(
                    e.get("evaluation_status") == "not_evaluated"
                    for e in group
                ),
            }
            for question_id, group in repetitions.items()
        }

        summary[model] = {
            **counts,
            "total": total,
            "evaluated_total": evaluated_total,
            "not_evaluated_total": not_evaluated_total,
            "pass_rate_percent": (
                round(
                    counts["PASS"] / evaluated_total * 100,
                    1,
                )
                if evaluated_total
                else None
            ),
            "questions": {
                "total": len(repetitions),
                "passed": len(passed_questions),
                "correct": len(correct_questions),
                "mixed": mixed_questions,
                "base": count_questions("Q"),
                "hard": count_questions("H"),
            },
            "by_question": by_question,
            "execution_failures": sum(
                e.get("execution_status") in {"timeout", "error"}
                and not was_suspended(e)
                for e in model_evaluations
            ),
            "suspended": sum(
                bool(was_suspended(e))
                for e in model_evaluations
            ),
            "manual_review_required": sum(
                bool(e.get("manual_review_required"))
                for e in model_evaluations
            ),
        }

    return summary


def build_analysis(
    benchmark: dict,
    benchmark_path: Path,
    analysis_config: dict,
    reliability: dict,
    completion: dict,
    performance: dict,
    token_metrics: dict,
    response_length: dict,
    evaluations: list[dict],
    quality_summary: dict,
) -> dict:

    generated_at = datetime.now().astimezone().isoformat()

    return {
        "analysis_schema_version": ANALYSIS_SCHEMA_VERSION,
        "analyzer_version": ANALYZER_VERSION,
        "analysis_id": str(uuid.uuid4()),

        "source": {
            "benchmark_file": benchmark_path.name,
            "run_id": benchmark.get("run_id"),
            "benchmark_version": benchmark.get("benchmark_version"),
            "benchmark_schema_version": benchmark.get("schema_version"),
        },

        "config_identity": build_config_identity(
            CONFIG_PATH,
            analysis_config,
        ),

        "analysis_config": analysis_config,

        "generated_at": generated_at,

        "run_context": {
            "run_status": benchmark.get("run_status"),
            "started_at": benchmark.get("started_at"),
            "finished_at": benchmark.get("finished_at"),
            "interrupted": benchmark.get("interrupted"),
            "temperature": benchmark.get("temperature"),
            "models": benchmark.get("models", []),
            "questions_count": benchmark.get("questions_count"),
            "configuration": benchmark.get("configuration", {}),
            "environment": benchmark.get("environment", {}),
            "hardware": benchmark.get("hardware", {}),
            "execution_summary": benchmark.get("execution_summary", {}),
        },

        "reliability": reliability,
        "completion": completion,
        "performance": performance,
        "token_metrics": token_metrics,
        "response_length": response_length,

        "quality": {
            "summary": quality_summary,
            "evaluations": evaluations,
        },
    }


def build_judgment(
    benchmark: dict,
    benchmark_path: Path,
    analysis_path: Path,
    config_identity: dict,
    evaluations: list[dict],
    model_summary: dict,
) -> dict:

    generated_at = datetime.now().astimezone().isoformat()

    return {
        "judgment_schema_version": JUDGMENT_SCHEMA_VERSION,
        "analyzer_version": ANALYZER_VERSION,
        "judgment_id": str(uuid.uuid4()),

        "source": {
            "benchmark_file": benchmark_path.name,
            "analysis_file": analysis_path.name,
            "run_id": benchmark.get("run_id"),
        },

        "config_identity": config_identity,

        "generated_at": generated_at,

        "overall_policy": {
            "precedence": [
                "FAIL",
                "MINOR_VIOLATION",
                "MANUAL_REVIEW",
                "PASS",
            ],
            "aggregation": "highest_severity",
        },

        "model_summary": model_summary,

        "evaluations": evaluations,
    }


def calculate_config_hash(analysis_config: dict) -> str:
    """
    Hash the parsed rules, so that line endings
    and indentation do not matter.
    """

    canonical = json.dumps(
        analysis_config,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def check_config_version(
    analysis_config: dict,
    known_versions: dict,
) -> None:
    """
    Refuse to score when the rules do not match their config_version.
    """

    config_version = analysis_config["config_version"]
    config_hash = calculate_config_hash(analysis_config)
    known_hash = known_versions.get(config_version)

    if known_hash is None:
        raise ValueError(
            f"config_version {config_version} is not registered. "
            f"Add this line to {CONFIG_VERSIONS_PATH.name}: "
            f'"{config_version}": "{config_hash}"'
        )

    if known_hash != config_hash:
        raise ValueError(
            f"The evaluation rules changed, but config_version is still "
            f"{config_version}. Increase config_version in "
            f"{CONFIG_PATH.name}, run the analyzer again, and add the "
            f"line it shows to {CONFIG_VERSIONS_PATH.name}."
        )


def build_config_identity(
    config_path: Path,
    analysis_config: dict,
) -> dict:

    config_hash = calculate_config_hash(analysis_config)

    config_version = analysis_config.get("config_version")

    if not config_version:
        raise ValueError(
            "Missing config_version in analysis configuration"
        )

    return {
        "file": config_path.name,
        "version": config_version,
        "hash": config_hash,
    }


# ============================================================
# PRINTERS
# ============================================================

def print_latency_table(latency: dict) -> None:

    print()
    print("=" * 112)
    print("LATENCY ANALYSIS")
    print("=" * 112)

    print(
        f"{'MODEL':<22}"
        f"{'METRIC':<25}"
        f"{'PHASE':<23}"
        f"{'COUNT':>7}"
        f"{'AVG':>9}"
        f"{'MEDIAN':>10}"
        f"{'MIN':>9}"
        f"{'MAX':>9}"
        f"{'STDEV':>10}"
    )

    print("-" * 112)

    metric_labels = {
        "request_latency": "Request Latency",
        "model_total_duration": "Model Total Duration",
        "model_load_duration": "Model Load Duration",
    }

    phase_labels = {
        "all": "All",
        "cold_start_candidate": "Cold Start",
        "warm_inference": "Warm Inference",
    }

    def format_value(value):
        return f"{value:.3f}" if value is not None else "N/A"

    for model, model_metrics in latency.items():

        for metric_name, metric_label in metric_labels.items():

            phase_data = model_metrics.get(metric_name, {})

            for phase, phase_label in phase_labels.items():

                stats = phase_data.get(phase, {})

                print(
                    f"{model:<22}"
                    f"{metric_label:<25}"
                    f"{phase_label:<23}"
                    f"{stats.get('count', 0):>7}"
                    f"{format_value(stats.get('average_seconds')):>9}"
                    f"{format_value(stats.get('median_seconds')):>10}"
                    f"{format_value(stats.get('min_seconds')):>9}"
                    f"{format_value(stats.get('max_seconds')):>9}"
                    f"{format_value(stats.get('stdev_seconds')):>10}"
                )

            print("-" * 112)


def print_judgment_table(
    summary: dict,
    latency: dict,
    response_length: dict,
) -> None:

    print()
    print("=" * 191)
    print("MODEL JUDGMENT SUMMARY")
    print("=" * 191)

    print(
        f"{'MODEL':<22}"
        f"{'Q PASSED':>10}"
        f"{'Q CORRECT':>11}"
        f"{'BASE (Q)':>10}"
        f"{'HARD (H)':>10}"
        f"{'Q MIXED':>9}"
        f"{'PASS':>7}"
        f"{'MINOR':>8}"
        f"{'FAIL':>7}"
        f"{'MANUAL':>8}"
        f"{'ANSWERED':>10}"
        f"{'PASS %':>9}"
        f"{'WARM MED':>11}"
        f"{'WARM N':>8}"
        f"{'OVERHEAD':>10}"
        f"{'RELOADS':>9}"
        f"{'MIN GPU %':>11}"
        f"{'PLACED':>9}"
        f"{'AVG CHARS':>12}"
    )

    print("-" * 191)

    def format_value(value, decimals=1):
        return (
            f"{value:.{decimals}f}"
            if value is not None
            else "N/A"
        )

    def get_overhead(model):
        return (
            latency.get(model, {})
            .get("client_overhead", {})
            .get("median_seconds")
        )

    for model, values in summary.items():

        warm = latency.get(model, {}).get("warm_without_reload", {})

        reloads = latency.get(model, {}).get("warm_reload_count", 0)

        placement = latency.get(model, {}).get("placement", {})
        gpu_percent = placement.get("min_gpu_percent")
        placed = (
            f"{placement.get('recorded_count', 0)}/"
            f"{placement.get('request_count', 0)}"
        )

        answered = f"{values['evaluated_total']}/{values['total']}"
        correct = (
            f"{values['questions']['correct']}/{values['questions']['total']}"
        )

        questions = values["questions"]

        def format_passed(counts):
            return (
                f"{counts['passed']}/{counts['total']}"
                if counts["total"]
                else "N/A"
            )

        average_chars = (
            response_length.get(model, {})
            .get("characters", {})
            .get("average")
        )

        print(
            f"{model:<22}"
            f"{format_passed(questions):>10}"
            f"{correct:>11}"
            f"{format_passed(questions['base']):>10}"
            f"{format_passed(questions['hard']):>10}"
            f"{questions['mixed']:>9}"
            f"{values['PASS']:>7}"
            f"{values['MINOR_VIOLATION']:>8}"
            f"{values['FAIL']:>7}"
            f"{values['MANUAL_REVIEW']:>8}"
            f"{answered:>10}"
            f"{format_value(values['pass_rate_percent']):>9}"
            f"{format_value(warm.get('median_seconds'), 3):>11}"
            f"{warm.get('count', 0):>8}"
            f"{format_value(get_overhead(model), 3):>10}"
            f"{reloads:>9}"
            f"{format_value(gpu_percent):>11}"
            f"{placed:>9}"
            f"{format_value(average_chars):>12}"
        )

    print("-" * 191)

    for model, values in summary.items():
        overhead = get_overhead(model) or 0

        if values["suspended"]:
            print(
                f"WARNING: {model}: {values['suspended']} request(s) failed "
                f"because the computer was suspended, not the model."
            )

        if overhead > CLIENT_OVERHEAD_WARNING_SECONDS:
            print(
                f"WARNING: {model}: the latency contains {overhead:.3f} s "
                f"(median) outside Ollama, for example slow connections."
            )

        reloads = latency.get(model, {}).get("warm_reload_count", 0)
        missing = (
            latency.get(model, {})
            .get("placement", {})
            .get("missing_count", 0)
        )

        if reloads or missing:
            print(
                f"WARNING: {model}: {reloads} warm request(s) reloaded the "
                f"model, {missing} answer(s) have no placement: "
                f"another program may have used Ollama, "
                f"latency is unreliable."
            )


def print_findings(evaluations: list[dict]) -> None:

    def repetition_label(evaluation):
        repetition = evaluation.get("repetition")
        return f" | repetition {repetition}" if repetition else ""

    findings = [
        e for e in evaluations
        if (
            e.get("evaluation_status") == "evaluated"
            and e.get("judgment") != "PASS"
        )
    ]

    not_evaluated = [
        e for e in evaluations
        if e.get("evaluation_status") == "not_evaluated"
    ]

    invalid_records = [
        e for e in evaluations
        if e.get("evaluation_status") not in {
            "evaluated",
            "not_evaluated",
        }
    ]

    print()
    print("=" * 90)
    print("QUALITY FINDINGS")
    print("=" * 90)

    print(f"Total evaluations: {len(evaluations)}")
    print(f"Quality findings: {len(findings)}")
    print(f"Not evaluated: {len(not_evaluated)}")
    print(f"Invalid records: {len(invalid_records)}")

    print("-" * 90)

    if not findings:
        print("No quality findings.")
    else:
        for evaluation in findings:

            print(
                f"{evaluation.get('question_id', 'N/A')} | "
                f"{evaluation.get('model', 'N/A')} | "
                f"{evaluation.get('judgment', 'N/A')}"
                f"{repetition_label(evaluation)}"
            )

            print(
                f"  Execution: "
                f"{evaluation.get('execution_status', 'N/A')}"
            )

            print(
                f"  Completion: "
                f"{evaluation.get('completion_status', 'N/A')}"
            )

            if evaluation.get("manual_review_required"):
                print("  Manual review required: YES")

            print(
                f"  Reason: "
                f"{evaluation.get('reason') or 'No reason provided.'}"
            )

            print("-" * 90)

    print()
    print("=" * 90)
    print("NOT EVALUATED")
    print("=" * 90)

    if not not_evaluated:
        print("All evaluations were processed.")
    else:
        for evaluation in not_evaluated:

            print(
                f"{evaluation.get('question_id', 'N/A')} | "
                f"{evaluation.get('model', 'N/A')} | "
                f"{evaluation.get('execution_status', 'N/A')}"
                f"{repetition_label(evaluation)}"
            )

            print(
                f"  Completion: "
                f"{evaluation.get('completion_status', 'N/A')}"
            )

            print(
                f"  Reason: "
                f"{evaluation.get('reason') or 'No reason provided.'}"
            )

            print("-" * 90)

    print()
    print("=" * 90)
    print("INVALID EVALUATION RECORDS")
    print("=" * 90)

    if not invalid_records:
        print("No invalid evaluation records.")
    else:
        for evaluation in invalid_records:

            print(
                f"{evaluation.get('question_id', 'N/A')} | "
                f"{evaluation.get('model', 'N/A')}"
            )

            print(
                f"  Evaluation status: "
                f"{evaluation.get('evaluation_status', 'MISSING')}"
            )

            print(
                f"  Judgment: "
                f"{evaluation.get('judgment', 'N/A')}"
            )

            print("-" * 90)


# ============================================================
# MAIN AUXILIARY FUNCTIONS
# ============================================================

def normalize_evaluation_config(config: dict) -> dict:

    normalized_config = deepcopy(config)

    questions = normalized_config.get("questions")

    if not isinstance(questions, dict):
        raise ValueError("'questions' must be a dictionary")

    def validate_terms(value, field_name):
        if (
            not isinstance(value, list)
            or not value
            or not all(
                isinstance(item, str) and item.strip()
                for item in value
            )
        ):
            raise ValueError(
                f"'{field_name}' must be a non-empty list of strings"
            )

    def validate_groups(value, field_name):
        if not isinstance(value, list) or not value:
            raise ValueError(
                f"'{field_name}' must be a non-empty list of groups"
            )

        for group in value:
            validate_terms(group, field_name)

    for question_id, rule in questions.items():

        if not isinstance(rule, dict):
            raise ValueError(
                f"Rule for {question_id} must be a dictionary"
            )

        evaluator_type = rule.get("type")

        # ----------------------------------------------------
        # KEYWORD
        # ----------------------------------------------------
        if evaluator_type == "keyword":

            if "required_all" in rule:
                if "all_of" in rule:
                    raise ValueError(
                        f"{question_id}: use either "
                        "'required_all' or 'all_of', not both"
                    )

                rule["all_of"] = rule.pop("required_all")

            if "required_any" in rule:
                if "any_of" in rule:
                    raise ValueError(
                        f"{question_id}: use either "
                        "'required_any' or 'any_of', not both"
                    )

                rule["any_of"] = rule.pop("required_any")

            for field in ("all_of", "any_of"):
                if field in rule:
                    validate_terms(rule[field], field)

            for field in ("allow_negation_after", "answer_first"):
                if not isinstance(rule.get(field, False), bool):
                    raise ValueError(
                        f"{question_id}: {field} must be a boolean"
                    )

        # ----------------------------------------------------
        # SEMANTIC CONCEPTS
        # ----------------------------------------------------
        elif evaluator_type == "semantic_concepts":

            if "required_groups" in rule:

                if "all_of" in rule:
                    raise ValueError(
                        f"{question_id}: 'required_groups' "
                        "cannot be combined with 'all_of'"
                    )

                rule["all_of"] = rule.pop("required_groups")

            if "all_of" in rule:
                validate_groups(rule["all_of"], "all_of")

        # ----------------------------------------------------
        # SUBJECT PROPERTY
        # ----------------------------------------------------
        elif evaluator_type == "subject_property":

            subjects = rule.get("subjects")

            if (
                not isinstance(subjects, dict)
                or len(subjects) != 2
                or len(set(subjects.values())) != 2
            ):
                raise ValueError(
                    f"{question_id}: 'subjects' must map two subjects "
                    "to two opposite properties"
                )

            if "forbidden_claims" in rule:
                validate_groups(
                    rule["forbidden_claims"],
                    "forbidden_claims",
                )

        # ----------------------------------------------------
        # UNCERTAINTY
        # ----------------------------------------------------
        elif evaluator_type == "uncertainty":

            validate_terms(
                rule.get("required_any"),
                "required_any",
            )

            for field in (
                "required_any_without_numbers",
                "confident_claim_markers",
                "tentative_claim_markers",
            ):
                if field in rule:
                    validate_terms(rule[field], field)

        # ----------------------------------------------------
        # EXACT WORD COUNT
        # ----------------------------------------------------
        elif evaluator_type == "exact_word_count":

            expected_words = rule.get("expected_words")

            if (
                not isinstance(expected_words, int)
                or isinstance(expected_words, bool)
                or expected_words < 0
            ):
                raise ValueError(
                    f"{question_id}: expected_words "
                    "must be a non-negative integer"
                )

        # ----------------------------------------------------
        # PYTHON FUNCTION
        # ----------------------------------------------------
        elif evaluator_type == "python_function":

            if "allow_code_fences" in rule:
                if not isinstance(rule["allow_code_fences"], bool):
                    raise ValueError(
                        f"{question_id}: allow_code_fences "
                        "must be a boolean"
                    )

        # ----------------------------------------------------
        # EXACT ANSWER
        # ----------------------------------------------------
        elif evaluator_type == "exact_answer":

            expected = rule.get("expected")

            if not isinstance(expected, str) or not expected.strip():
                raise ValueError(
                    f"{question_id}: expected must be a non-empty string"
                )

        # ----------------------------------------------------
        # JSON EQUALS
        # ----------------------------------------------------
        elif evaluator_type == "json_equals":

            expected = rule.get("expected")

            if not isinstance(expected, dict) or not expected:
                raise ValueError(
                    f"{question_id}: expected must be a non-empty object"
                )

        else:
            raise ValueError(
                f"{question_id}: unsupported evaluator type "
                f"'{evaluator_type}'"
            )

    return normalized_config


def load_analysis_inputs(path: Path) -> tuple[Path, dict, dict]:

    # 1. Load configuration and benchmark
    config = load_json(CONFIG_PATH)
    benchmark_path, benchmark = load_benchmark(path)

    # 2. Validate benchmark schema version
    if benchmark.get("schema_version") not in SUPPORTED_BENCHMARK_VERSIONS:
        raise ValueError(
            "Unsupported benchmark schema version. "
            "Expected V4 (4.0 or 4.1)."
        )

    if benchmark.get("benchmark_version") not in SUPPORTED_BENCHMARK_VERSIONS:
        raise ValueError(
            "Unsupported benchmark version. "
            "Expected 4.0 or 4.1."
        )

    # 3. Validate required benchmark fields
    required_benchmark_fields = [
        "run_id",
        "benchmark_version",
        "run_status",
        "temperature",
        "questions_count",
        "models",
        "results",
    ]

    missing_fields = [
        field
        for field in required_benchmark_fields
        if field not in benchmark
    ]

    if missing_fields:
        raise ValueError(
            f"Benchmark is missing required fields: {missing_fields}"
        )

    # 4. Validate run status
    valid_run_statuses = {
        "running",
        "completed",
        "interrupted",
        "failed",
    }

    if benchmark["run_status"] not in valid_run_statuses:
        raise ValueError(
            f"Invalid benchmark run_status: "
            f"{benchmark['run_status']}"
        )

    # 5. Validate questions count
    questions_count = benchmark["questions_count"]

    if (
        not isinstance(questions_count, int)
        or isinstance(questions_count, bool)
        or questions_count < 0
    ):
        raise ValueError(
            "Benchmark questions_count must be a "
            "non-negative integer."
        )

    # 6. Validate models
    models = benchmark["models"]

    if (
        not isinstance(models, list)
        or not models
        or not all(
            isinstance(model, str) and model.strip()
            for model in models
        )
    ):
        raise ValueError(
            "Benchmark models must be a non-empty list "
            "of non-empty strings."
        )

        # 7. Validate results
    results = benchmark["results"]

    if not isinstance(results, list):
        raise ValueError(
            "Benchmark results must be a list."
        )

    validate_benchmark_results(
        results=results,
        models=models,
    )

    # 8. Validate analysis configuration
    if not isinstance(config.get("config_version"), str) or not config["config_version"].strip():
        raise ValueError(
            "Analysis configuration must contain "
            "a non-empty string config_version."
        )

    if not isinstance(config.get("questions"), dict):
        raise ValueError(
            "Analysis configuration 'questions' must be a dictionary."
        )

    check_config_version(config, load_json(CONFIG_VERSIONS_PATH))

    mark_suspended_requests(benchmark)

    return benchmark_path, benchmark, config


def calculate_analysis_metrics(benchmark: dict) -> dict:
    """
    Calculate all objective benchmark metrics.
    """

    results = benchmark["results"]
    models = benchmark["models"]

    # Durations that include a suspension say nothing about a model.
    measured_results = [
        result for result in results
        if not result.get("interrupted_by_suspension")
    ]

    metrics = {
        "reliability": calculate_reliability(
            results,
            models,
        ),

        "completion": calculate_completion(
            results,
            models,
        ),

        "performance": calculate_latency(
            measured_results,
            models,
        ),

        "token_metrics": calculate_token_metrics(
            measured_results,
            models,
        ),

        "response_length": calculate_response_length(
            results,
            models,
        ),
    }

    return metrics


def evaluate_quality(
    benchmark: dict,
    normalized_config: dict,
) -> tuple[list[dict], dict]:
    """
    Evaluate response quality and build model summaries.
    """

    results = benchmark["results"]
    models = benchmark["models"]

    evaluations = build_evaluations(
        results,
        normalized_config,
    )

    quality_summary = build_summary(
        evaluations,
        models,
    )

    return evaluations, quality_summary


def save_analysis_report(
    benchmark: dict,
    benchmark_path: Path,
    analysis_config: dict,
    metrics: dict,
    evaluations: list[dict],
    quality_summary: dict,
) -> Path:
    """
    Build and save the Analysis V4 report.
    """

    analysis = build_analysis(
        benchmark=benchmark,
        benchmark_path=benchmark_path,
        analysis_config=analysis_config,
        reliability=metrics["reliability"],
        completion=metrics["completion"],
        performance=metrics["performance"],
        token_metrics=metrics["token_metrics"],
        response_length=metrics["response_length"],
        evaluations=evaluations,
        quality_summary=quality_summary,
    )

    timestamp = datetime.now().astimezone().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    analysis_path = (
        RESULTS_DIR
        / f"analysis_{benchmark['run_id']}_{timestamp}.json"
    )

    save_json(
        analysis_path,
        analysis,
    )

    return analysis_path


def save_judgment_report(
    benchmark: dict,
    benchmark_path: Path,
    analysis_path: Path,
    analysis_config: dict,
    evaluations: list[dict],
    quality_summary: dict,
) -> Path:
    """
    Build and save the Judgment V4 report.
    """

    config_identity = build_config_identity(
        CONFIG_PATH,
        analysis_config,
    )

    judgment = build_judgment(
        benchmark=benchmark,
        benchmark_path=benchmark_path,
        analysis_path=analysis_path,
        config_identity=config_identity,
        evaluations=evaluations,
        model_summary=quality_summary,
    )

    timestamp = datetime.now().astimezone().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    judgment_path = (
        RESULTS_DIR
        / f"judgment_{benchmark['run_id']}_{timestamp}.json"
    )

    save_json(
        judgment_path,
        judgment,
    )

    return judgment_path


def print_analysis_results(
    metrics: dict,
    evaluations: list[dict],
    quality_summary: dict,
    analysis_path: Path,
    judgment_path: Path,
) -> None:
    """
    Display analysis results and report locations.
    """

    print_latency_table(
        metrics["performance"]
    )

    print_judgment_table(
        quality_summary,
        metrics["performance"],
        metrics["response_length"],
    )

    print_findings(evaluations)

    print()
    print("=" * 72)
    print("ANALYSIS COMPLETE")
    print("=" * 72)

    print("\nAnalysis saved to:")
    print(analysis_path)

    print("\nJudgment saved to:")
    print(judgment_path)



def validate_benchmark_results(
    results: list[dict],
    models: list[str],
) -> None:

    errors = []
    request_ids = set()

    allowed_statuses = {
        "pending",
        "success",
        "empty_response",
        "timeout",
        "error",
    }

    allowed_phases = {
        "cold_start_candidate",
        "warm_inference",
    }

    allowed_completion_statuses = {
        "completed",
        "length_limit_reached",
        "unknown",
        "not_returned",
    }

    if not isinstance(results, list):
        raise ValueError("Benchmark results must be a list.")

    for index, record in enumerate(results):

        prefix = f"results[{index}]"

        if not isinstance(record, dict):
            errors.append(
                f"{prefix}: expected a dictionary."
            )
            continue

        # Identity fields

        for field in ("request_id", "question_id", "model"):
            value = record.get(field)

            if not isinstance(value, str) or not value.strip():
                errors.append(
                    f"{prefix}.{field}: expected a non-empty string."
                )

        request_id = record.get("request_id")

        if isinstance(request_id, str) and request_id:

            if request_id in request_ids:
                errors.append(
                    f"{prefix}.request_id: duplicate ID '{request_id}'."
                )

            request_ids.add(request_id)

        # Model consistency

        model = record.get("model")

        if isinstance(model, str) and model not in models:
            errors.append(
                f"{prefix}.model: unknown model '{model}'."
            )

        # Execution status

        if record.get("status") not in allowed_statuses:
            errors.append(
                f"{prefix}.status: invalid value "
                f"'{record.get('status')}'."
            )

        # Inference phase

        if record.get("inference_phase") not in allowed_phases:
            errors.append(
                f"{prefix}.inference_phase: invalid value "
                f"'{record.get('inference_phase')}'."
            )

        # Completion status

        if record.get("completion_status") not in allowed_completion_statuses:
            errors.append(
                f"{prefix}.completion_status: invalid value "
                f"'{record.get('completion_status')}'."
            )

        # Answer

        if not isinstance(record.get("answer"), str):
            errors.append(
                f"{prefix}.answer: expected a string."
            )

        # Metrics

        metrics = record.get("metrics")

        if not isinstance(metrics, dict):
            errors.append(
                f"{prefix}.metrics: expected a dictionary."
            )
            continue

        for metric_name, value in metrics.items():

            if value is None:
                continue

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                errors.append(
                    f"{prefix}.metrics.{metric_name}: "
                    f"expected a finite non-negative number or None."
                )

    if errors:
        details = "\n".join(
            f"- {error}" for error in errors
        )

        raise ValueError(
            "Benchmark result validation failed:\n"
            f"{details}"
        )


# ============================================================
# MAIN
# ============================================================

def parse_arguments(arguments: list[str] | None = None):

    parser = argparse.ArgumentParser(
        description="Analyze one Ollama Benchmark V4 run."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "file",
        nargs="?",
        type=Path,
        help="path to a benchmark_v4_*.json file",
    )
    source.add_argument(
        "--latest",
        action="store_true",
        help="use the newest run that is not still running",
    )

    return parser.parse_args(arguments)


def main(arguments: list[str] | None = None) -> None:

    options = parse_arguments(arguments)

    # A redirected Windows console cannot encode every character.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    print("=" * 72)
    print("OLLAMA LLM BENCHMARK ANALYZER V4")
    print("=" * 72)

    # 1. Load input data
    benchmark_path, benchmark, config = load_analysis_inputs(
        find_latest_benchmark() if options.latest else options.file
    )

    print(f"\nSource:       {benchmark_path.name}")
    print(f"Temperature:  {benchmark['temperature']}")
    configuration = benchmark.get("configuration") or {}
    print(f"Context:      {configuration.get('num_ctx', 'not recorded')}")
    print(f"Output limit: {configuration.get('num_predict', 'not recorded')}")
    print(f"Questions:    {benchmark['questions_count']}")
    print(f"Repetitions:  {configuration.get('repetitions', 'not recorded')}")
    print(f"Models:       {', '.join(benchmark['models'])}")

    if benchmark["run_status"] == "running":
        print(
            "\nWARNING: this run is marked as running. It is still in "
            "progress or was killed, so the results are incomplete."
        )

    # 2. Normalize evaluation configuration
    normalized_config = normalize_evaluation_config(config)

    # 3. Calculate objective metrics
    metrics = calculate_analysis_metrics(benchmark)

    # 4. Evaluate response quality
    evaluations, quality_summary = evaluate_quality(
        benchmark,
        normalized_config,
    )

    # 5. Build and save Analysis Report
    analysis_path = save_analysis_report(
        benchmark=benchmark,
        benchmark_path=benchmark_path,
        analysis_config=config,
        metrics=metrics,
        evaluations=evaluations,
        quality_summary=quality_summary,
    )

    # 6. Build and save Judgment Report
    judgment_path = save_judgment_report(
        benchmark=benchmark,
        benchmark_path=benchmark_path,
        analysis_path=analysis_path,
        analysis_config=config,
        evaluations=evaluations,
        quality_summary=quality_summary,
    )

    # 7. Display results
    print_analysis_results(
        metrics=metrics,
        evaluations=evaluations,
        quality_summary=quality_summary,
        analysis_path=analysis_path,
        judgment_path=judgment_path,
    )


if __name__ == "__main__":
    main()
