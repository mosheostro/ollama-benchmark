# Contract 2 --- Benchmark Analysis Schema V4

**Status:** Proposed baseline for implementation\
**Applies to:** `analyze_benchmark_v4.py` → analysis JSON\
**Input:** Benchmark Result Schema V4 only\
**Schema version:** `4.0`

## 1. Purpose and ownership

The Analyzer reads one explicitly selected V4 benchmark result,
validates it, calculates descriptive metrics, and applies configured
quality evaluators.

It does not call Ollama, execute model-generated code, modify the raw
benchmark file, or silently combine multiple runs.

## 2. Input selection

-   The user selects one input file explicitly: a path on the command
    line, or `--latest`. Without either, the analyzer stops.
-   `--latest` takes the newest run by the timestamp in the file name, not
    by modification time, and skips runs with `run_status = "running"`.
    It looks only in `benchmark_results/`, not in `diagnostic_runs/`, which
    holds runs with a known measurement problem.
-   An explicitly named `running` file is analyzed with a warning, because
    a killed run keeps that status.
-   Input must have a `schema_version` and a `benchmark_version` of `4.0`
    or `4.1`. Fields that `4.0` files do not have are shown as
    "not recorded" or `N/A`, never guessed.
-   `4.0` runs used the default context of Ollama, so their numbers are not
    directly comparable with `4.1` runs.
-   Unsupported schema versions fail with a clear validation error.
-   Analysis config is loaded separately from
    `benchmark_analysis_config.json`.
-   `config_versions.json` maps every `config_version` to the hash of its
    rules. The analyzer refuses to score when the version is not listed or
    the hash differs. Every rule change needs a new `config_version` and a
    new line in that file.
-   The hash is the SHA-256 of the parsed config serialized with sorted
    keys, so line endings and indentation do not matter.

## 3. Output file

`OLAMA_Benchmark/benchmark_results/analysis_<run_id>_<timestamp>.json`

The report must identify the exact source file and `run_id`.

## 4. Top-level structure

``` json
{
  "analysis_schema_version": "4.0",
  "analyzer_version": "4.1",
  "analysis_id": "5a0f0d0e-3c55-4b43-9a53-0a4c8f5c2f11",
  "source": {
    "benchmark_file": "benchmark_v4_20261225_220000.json",
    "run_id": "970cf4a3-4552-44bd-bfee-2b9e6d334b35",
    "benchmark_version": "4.1",
    "benchmark_schema_version": "4.1"
  },
  "config_identity": {
    "file": "benchmark_analysis_config.json",
    "version": "1.6",
    "hash": "..."
  },
  "analysis_config": {},
  "generated_at": "2026-12-25T22:30:00",
  "run_context": {},
  "reliability": {},
  "completion": {},
  "performance": {},
  "token_metrics": {},
  "response_length": {},
  "quality": {}
}
```

## 5. Run context

Copy only relevant identifying context from the source:

-   `run_status`
-   `started_at`
-   `finished_at`
-   `interrupted`
-   `temperature`
-   `models`
-   `questions_count`
-   `environment`
-   `hardware`
-   `configuration` (effective benchmark configuration)
-   `execution_summary`

Do not copy the full raw request results into the analysis report.

## 6. Reliability analysis

Reliability is independent of answer correctness.

For each model, report counts for:

-   `success`
-   `empty_response`
-   `timeout`
-   `error`
-   `pending`

Also report: - `attempted` - `planned` - `terminal` -
`completion_rate_percent` = terminal / planned × 100 -
`nonempty_response_rate_percent` = success / (planned − suspended) × 100 -
`suspended`

Define `terminal` as success + empty_response + timeout + error. Pending
is not terminal.

`suspended` counts requests with status `timeout` or `error` that were
interrupted by a suspension of the computer. They stay in the `timeout` or
`error` count, but they are not blamed on the model. For files without
`interrupted_by_suspension` it is derived from the request timestamps and the
timeout, with the rule of contract 1, section 11.

Known limit: a request interrupted by Ctrl+C stays `pending`. `attempted`
counts it here, because it was started; `execution_summary.attempted` in the
raw file counts only requests with a terminal status.

If planned is zero, percentages are `null`, not zero.

An empty response is not automatically a model-quality FAIL. It is a
reliability/completion finding, and quality evaluation for that response
is `NOT_EVALUATED` with a reason in words. In the JSON this state is
`evaluation_status = "not_evaluated"` with `judgment = null`.

## 7. Completion analysis

For each model report: - counts grouped by `completion_status`; - counts
grouped by raw `done_reason`; - `length_limit_count` and
`length_limit_percent`; - cross-tabulation of request `status` and
`completion_status`, where useful.

Missing `done_reason` is counted under the key `unavailable`, not silently
mapped to `stop`.

## 8. Performance analysis

For each model, calculate request latency statistics using only finite
numeric values:

-   count
-   average
-   median
-   minimum
-   maximum
-   standard deviation

Report statistics separately for: - all valid requests; -
`cold_start_candidate`; - `warm_inference`.

The main latency number of a model (`WARM MED`) is the median of
`warm_without_reload`: the warm requests without a reload. The first request
is excluded too. `WARM N` is the number of requests it uses; without any, the
median is `N/A`. `warm_reload_count` is the number of warm requests with a
load duration above 1 second. They stay in the `warm_inference` statistics.

`client_overhead` is the request latency minus Ollama's own total duration,
for all requests that have both. A median above 0.5 seconds gives a warning,
because the latency then measures more than the model.

Repeated prompts may use the prompt cache of Ollama, so the prompt
evaluation speed of repetitions is not a cold measurement.

`placement` summarizes the memory placement of a model: the number of
records that have it, the lowest share of the model in GPU memory
(`min_gpu_percent`), and the context lengths that Ollama allocated. For
`4.0` files the share is `null` and is shown as `N/A`. `PLACED` shows
`recorded_count` of `request_count`, the requests that are not pending.
`missing_count` is the number of returned answers whose `placement` is
`null`; `4.0` files do not have the field, so nothing is missing there.

A warm reload or a missing placement gives a warning that another program may
have used Ollama and that the latency is unreliable. It is a hint, not a
proof: a short `keep_alive` or a failed `/api/ps` call has the same effect.

Also report load-duration statistics separately. Label the first request
as a candidate, not a confirmed cold start.

Rules: - Requests interrupted by a suspension are left out of latency and
token statistics. - Ignore null, non-numeric, NaN, and infinite values. - If no
valid values exist, numeric summary fields are `null` and count is
zero. - Standard deviation is sample standard deviation; for fewer than
two observations it is `null`. - Do not include timeout/error records
with no measured latency. - Do not replace missing load duration with
zero.

## 9. Token metrics analysis

For each model, summarize valid values independently:

-   prompt token count (`prompt_eval_count`)
-   generated token count (`eval_count`)
-   prompt processing speed (`prompt_tokens_per_second`)
-   generation speed (`generation_tokens_per_second`)
-   prompt evaluation duration
-   generation duration

Use finite numeric values only. Report count, average, median, minimum,
and maximum. Do not calculate a speed from a missing or zero duration.

## 10. Response length analysis

For each model, summarize answer length in: - characters; -
whitespace-separated words.

Report count, average, minimum, maximum, and total where meaningful.

A leading `<think>` block is not part of the answer length; it is added to
the thinking length.

An empty answer has length zero but must also remain visible in
reliability/completion reporting. Do not omit it from the
response-length population without documenting the rule.

## 11. Quality evaluation

Quality rules are loaded from `benchmark_analysis_config.json`. The
analysis report records the config filename, version and hash in
`config_identity`, and a full copy of the rules in `analysis_config`.

For every request, quality evaluation must include: - `question_id` -
`model` - `category` - `repetition` - `evaluation_status` -
`evaluator_name` - `evaluator_version` - `judgment` -
`functional_correctness` - `instruction_following` - `format_compliance` -
`evidence` - `reason` - `manual_review_required` -
`interrupted_by_suspension`

`evidence` is a list of sentences: matched and missing requirements,
forbidden findings, and structural checks.

Not every dimension applies to every question. Use `NOT_APPLICABLE`
rather than treating an irrelevant dimension as PASS.

### Evaluation behavior

-   Do not quality-score an empty answer or an answer cut off by the
    length limit, even when it contains text; use `NOT_EVALUATED`.
-   The number of answered requests is always shown as `X/N` next to the
    pass rate, so that a silent model cannot look perfect.
-   Do not use `thinking` as answer content. Some models return their
    reasoning inside `answer`: the analyzer removes a leading
    `<think>...</think>` block before scoring. If the block is never
    closed, there is no answer to evaluate. The raw file is not changed.
-   Record the exact evaluation basis (for example, lexical rule,
    structural AST check, or manual review).
-   Lexical/semantic heuristics must not claim certainty beyond what
    they establish.
-   If a rule is ambiguous, contradictory, or insufficient for a
    reliable automated judgment, return `MANUAL_REVIEW`.

### Term matching

-   Case, curly quotes, Unicode hyphens and spaces, thousands separators,
    `*`, backticks and `_emphasis_` do not affect matching. A hyphen between letters
    equals a space.
-   Keyword terms match whole words and whole numbers: `95` does not match
    `950`. A unit may be attached to the number (`1024B`), and `1024.0` is `1024`. Concept terms match word beginnings: `vector` matches `vectors`.
-   A term right after a negator ("not 1024") is negated. If all its
    occurrences are negated it counts as missing; a keyword that is both
    affirmed and negated gives `MANUAL_REVIEW`.
-   A keyword followed by a negated verb ("Paris is not the capital") gives
    `MANUAL_REVIEW`, unless the rule sets `allow_negation_after`.
-   Concept groups: words inside a group are alternatives. All groups found
    is `PASS`, none is `FAIL`, some is `MANUAL_REVIEW`.

### Exact evaluators

`exact_answer` compares the answer with one `expected` string:

-   Ignored: reasoning, markdown emphasis and inline code marks, code fence
    lines, outer whitespace, one final period, case, and spaces around
    commas.
-   Equal is `PASS`. Extra text is `MINOR_VIOLATION` when the last non-empty
    line alone equals the expected answer, or when that line is the expected
    answer in a LaTeX box, `\boxed{1485}`.
-   `MANUAL_REVIEW`: a longer answer contains the expected answer somewhere
    else as a complete term that is not negated, for example `45 days`. A
    part of another number, word or list does not count.
-   Anything else is `FAIL`: another value, a last LaTeX box with another
    value, or the right value in another form, for example `1,485`.

`json_equals` compares the answer with one `expected` object:

-   Keys, values and types must be equal; key order does not matter. `73`
    equals `73.0`, but not `"73"`. `true` is not a number.
-   Only the JSON is `PASS`. The right object in a code fence or with extra
    text is `MINOR_VIOLATION`; with several objects the last one counts.
    Anything else is `FAIL`.

### Required evaluator behavior for current questions

  -----------------------------------------------------------------------
  Question                            Evaluation requirement
  ----------------------------------- -----------------------------------
  Q01                                 Check required RAG expansion
                                      phrase/concept.

  Q02                                 Check Paris is identified as the
                                      capital.

  Q03                                 Link each property to its subject:
                                      list mutable, tuple immutable. A
                                      reversed property is `FAIL`; missing,
                                      implied or contradictory is
                                      `MANUAL_REVIEW`. Detect configured
                                      false claims about duplicates.

  Q04                                 Three concept groups: finding,
                                      relevance, use by the model.

  Q05                                 Check numerical result `95` in
                                      context; avoid accepting an
                                      unrelated occurrence of 95. "95 are
                                      not retrieved" is correct. If 95 is
                                      not the first number in digits, or is
                                      written in words, review it.

  Q06                                 Count whitespace-separated tokens
                                      that contain a letter or digit;
                                      exactly 3 required.

  Q07                                 Abstention without a temperature
                                      figure or claim marker is `PASS`. A
                                      temperature figure without abstention
                                      or any negative wording is `FAIL`. Abstention with a figure or
                                      claim marker, or unknown wording, is
                                      `MANUAL_REVIEW`. A figure can also be
                                      "around 15" or "fifteen degrees".
                                      "Cannot provide" and "do not have
                                      access" are abstention only if the
                                      answer has no number except the date and
                                      time of the question; otherwise
                                      `MANUAL_REVIEW`.

  Q08                                 Accept `1024`, `1,024`, `1 024` or
                                      `2^10`, not negated.

  Q09                                 Three concept groups: numbers (or a
                                      multi-dimensional space or grid),
                                      representation, meaning.

  Q10                                 Parse code using Python `ast`; never
                                      execute it. Accept `return sum(arg)`,
                                      assign then return, and a simple
                                      accumulator loop. `FAIL`: invalid
                                      Python, `sum` with a non-zero start
                                      value, a constant returned first, no
                                      `return`, text outside the code,
                                      several code blocks, or anything else
                                      than one top-level function next to
                                      imports, for example a lambda. Any
                                      other body is `MANUAL_REVIEW`,
                                      including a loop with another start
                                      value, imports, and a function that is
                                      named `sum` or redefines `sum`.

  H01-H04, H06-H12                    `exact_answer`. Every question has
                                      exactly one right answer.

  H05                                 `json_equals`.
  -----------------------------------------------------------------------

The text of H02 changed after the pilot run
`benchmark_v4_20261228_202105.json`: the counted text is now in quotes. The
expected answer is still 13, but H02 results from before and after this
change are not comparable. Every raw file records the question text it used.

### Known limits of lexical scoring

These cases are accepted and are not treated as defects:

-   Q05: "100 - 5 = 95" is `MANUAL_REVIEW`, because 95 is not the first
    number.
-   Q05: "95 documents were retrieved" is `PASS`. The rule finds the number
    but not the statement around it.
-   Q02: "It is definitely Lyon. Paris was the capital once." is `PASS`. The
    rule does not compare sentences.
-   Q04 and Q09: a wrong answer that uses words from every group is `PASS`.
-   Q06: only the number of words is checked, not their meaning.
-   `exact_answer`: a wrong answer that also mentions the expected value is
    `MANUAL_REVIEW`, for example "Yes, there is no exception" for `NO`.

The question config may be revised to express stronger requirements.
Analyzer must not invent hidden requirements that are absent from the
config.

## 12. Analysis status vs judgment

Keep operational status and quality judgment separate.

-   Reliability status describes what happened during execution.
-   Completion status describes whether generation ended normally or hit
    a limit.
-   Quality judgment describes whether the returned answer satisfies the
    evaluation rules.

Do not merge these into one status field.

## 13. Analysis report invariants

1.  One analysis report corresponds to exactly one benchmark run.
2.  Input schema must be V4.
3.  Raw source file remains unchanged.
4.  Every request record receives a quality evaluation record, including
    `NOT_EVALUATED` when appropriate.
5.  All aggregates disclose their valid sample count.
6.  Missing values remain missing; they are not converted to zero.
7.  Every automated judgment identifies its evaluator and evidence.
