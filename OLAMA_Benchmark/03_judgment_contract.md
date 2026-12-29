# Contract 3 --- Judgment Schema V4

**Status:** Proposed baseline for implementation\
**Applies to:** `analyze_benchmark_v4.py` → judgment JSON\
**Schema version:** `4.0`

## 1. Purpose

The Judgment report presents the quality conclusions in a compact,
auditable form. It is derived from one V4 benchmark run and the
configured evaluation rules.

It is not a replacement for the raw benchmark data or the detailed
Analysis report.

## 2. Output file

`OLAMA_Benchmark/benchmark_results/judgment_<run_id>_<timestamp>.json`

## 3. Top-level structure

``` json
{
  "judgment_schema_version": "4.0",
  "analyzer_version": "4.1",
  "judgment_id": "0b1f8a53-8c0e-4a37-8f6b-6d7a1f0f7c55",
  "source": {
    "benchmark_file": "benchmark_v4_20261225_220000.json",
    "run_id": "970cf4a3-4552-44bd-bfee-2b9e6d334b35",
    "analysis_file": "analysis_<run_id>_<timestamp>.json"
  },
  "config_identity": {
    "file": "benchmark_analysis_config.json",
    "version": "1.6",
    "hash": "..."
  },
  "generated_at": "2026-12-25T22:30:00",
  "overall_policy": {},
  "model_summary": {},
  "evaluations": []
}
```

## 4. Judgment vocabulary

The following values are allowed for an evaluated answer:

  -----------------------------------------------------------------------
  Judgment                            Meaning
  ----------------------------------- -----------------------------------
  `PASS`                              Available evidence satisfies all
                                      configured requirements.

  `MINOR_VIOLATION`                   Core requirement is satisfied, but
                                      a limited non-critical deviation
                                      exists.

  `FAIL`                              Evidence shows a configured
                                      requirement was not satisfied, or a
                                      material incorrect claim was
                                      detected.

  `MANUAL_REVIEW`                     Automated evaluation cannot
                                      reliably determine correctness.
  -----------------------------------------------------------------------

`NOT_EVALUATED` is an evaluation state, not a quality judgment. Use it
when there is no complete answer to evaluate: an empty response, an answer
cut off by the length limit, or a request that never returned a response.

In the JSON it is recorded as `evaluation_status = "not_evaluated"` with
`judgment = null`. Evaluated records have `evaluation_status = "evaluated"`.

## 5. Per-request evaluation record

``` json
{
  "request_id": "48504083-fb44-4ce7-8d75-6f7993ea05e9",
  "question_id": "Q01",
  "category": "ambiguous_acronym",
  "model": "qwen3.5:9b",
  "repetition": 1,
  "execution_status": "success",
  "completion_status": "completed",
  "evaluation_status": "evaluated",
  "judgment": "PASS",
  "functional_correctness": "PASS",
  "instruction_following": "NOT_APPLICABLE",
  "format_compliance": "NOT_APPLICABLE",
  "evaluator_name": "keyword",
  "evaluator_version": "4.1",
  "evidence": ["Term 'retrieval-augmented generation': affirmed"],
  "manual_review_required": false,
  "reason": "All required keyword conditions were satisfied."
}
```

### Required fields

  -----------------------------------------------------------------------
  Field                               Meaning
  ----------------------------------- -----------------------------------
  `request_id`                        Links evaluation to the exact
                                      benchmark request.

  `question_id`                       Question being evaluated.

  `category`                          Question category.

  `model`                             Model that produced the response.

  `repetition`                        Number of the repetition, or `null`
                                      for `4.0` files.

  `execution_status`                  Original Benchmark status.

  `completion_status`                 Original completion classification.

  `evaluation_status`                 `evaluated` or `not_evaluated`.

  `judgment`                          One of the four quality judgments,
                                      or `null` when not evaluated.

  `functional_correctness`            `PASS`, `FAIL`, `MANUAL_REVIEW`, or
                                      `NOT_APPLICABLE`.

  `instruction_following`             Same vocabulary.

  `format_compliance`                 Same vocabulary, plus
                                      `MINOR_VIOLATION`.

  `evaluator_name`                    Evaluator name/type.

  `evaluator_version`                 Version of evaluator logic, equal to
                                      `analyzer_version`.

  `evidence`                          List of sentences: matched, missing,
                                      and forbidden evidence.

  `manual_review_required`            Boolean.

  `interrupted_by_suspension`         Boolean, from the benchmark record.

  `reason`                            Concise explanation.
  -----------------------------------------------------------------------

A dimension that the evaluator did not check is `NOT_APPLICABLE`, never
`PASS`. Lexical evaluators do not check instruction following, and the word
count evaluator does not check functional correctness.

For `NOT_EVALUATED`, set all dimensions to `NOT_APPLICABLE`,
`manual_review_required` to false unless review is specifically needed,
and explain why no quality score was produced.

## 6. Overall judgment policy

The overall judgment is derived from the per-request evaluation. Do not
average categorical judgments.

Recommended precedence:

1.  If a material requirement is demonstrably violated → `FAIL`.
2.  Else if a configured minor deviation exists → `MINOR_VIOLATION`.
3.  Else if evidence is insufficient or contradictory → `MANUAL_REVIEW`.
4.  Else if all applicable requirements pass → `PASS`.

When more than one condition applies, use the most severe applicable
result: `FAIL` \> `MINOR_VIOLATION` \> `MANUAL_REVIEW` \> `PASS`.

`NOT_EVALUATED` is excluded from quality pass-rate denominators and
reported separately.

## 7. Per-model summary

For each model, report:

-   `PASS`
-   `MINOR_VIOLATION`
-   `FAIL`
-   `MANUAL_REVIEW`
-   `evaluated_total`
-   `not_evaluated_total`
-   `total` (all requests)
-   `pass_rate_percent`
-   `questions`: `total`, `passed`, `correct`, `mixed`, `base`, `hard`
-   `by_question`: the four judgments and `not_evaluated` per question ID
-   `execution_failures`: requests with status `timeout` or `error`, without
    the suspended ones
-   `suspended`: requests that failed because the computer was suspended
-   `manual_review_required`: records that need a manual review

Define:

`evaluated_total = PASS + MINOR_VIOLATION + FAIL + MANUAL_REVIEW`

`pass_rate_percent = PASS / evaluated_total × 100`

If `evaluated_total` is zero, pass rate is `null`.

`questions.passed` out of `questions.total` (`Q PASSED`) is the main quality
number. It covers all planned questions, so a question without an answer
counts against the model, whatever the cause.

`questions` counts distinct questions, so that repetitions do not look like
independent evidence:

-   `total`: distinct question IDs.
-   `passed` (`Q PASSED`): questions with `PASS` in every repetition: correct
    and in the requested format.
-   `correct` (`Q CORRECT`): questions with `PASS` or `MINOR_VIOLATION` in
    every repetition: correct, the format is ignored. `MANUAL_REVIEW` does not
    count until a person has reviewed it.
-   `mixed`: questions whose repetitions have different outcomes. Not
    evaluated is an outcome; pending and suspended repetitions are ignored.
-   `base` and `hard`: `total` and `passed` of the questions whose ID starts
    with `Q` and with `H`. A group without questions is shown as `N/A`.

The pass rate covers only evaluated answers and is always shown together with `evaluated_total` out of the
total number of requests.

Do not count an empty response as a quality FAIL merely because there is
no text to evaluate. It remains a reliability/completion problem and a
`NOT_EVALUATED` quality result.

## 8. Evidence and auditability

Every non-PASS result must include a reason and relevant evidence.

-   `FAIL`: identify the missing requirement or detected contradiction.
-   `MINOR_VIOLATION`: identify the deviation and why it is minor.
-   `MANUAL_REVIEW`: explain what the evaluator could not determine.
-   `NOT_EVALUATED`: explain why no answer was available.

For lexical evaluators, record matched terms/groups and missing
terms/groups. For AST evaluation, record structural checks, not
execution output.

## 9. Relationship to Analysis report

The Judgment report may repeat concise per-request quality results and
model summaries, but detailed performance metrics belong in the Analysis
report.

Both reports must reference the same: - benchmark `run_id`; - source
benchmark filename; - analysis configuration identity; - analyzer
version.

## 10. Contract invariants

1.  Judgment is derived from one V4 run only.
2.  Every judgment record maps to a `request_id`.
3.  Execution status and quality judgment remain separate.
4.  `NOT_EVALUATED` is never counted as PASS or FAIL. Its question is not
    passed.
5.  Pass-rate denominator is explicitly defined.
6.  Every non-PASS result is explainable from recorded evidence.
