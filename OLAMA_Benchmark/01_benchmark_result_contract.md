# Contract 1 --- Benchmark Result Schema V4

**Status:** Proposed baseline for implementation\
**Applies to:** `OLLAMA_Benchmark_v4.py` → raw benchmark JSON\
**Schema version:** `4.1`

## 1. Purpose and ownership

The Benchmark is responsible for executing requests against Ollama and
recording observations. It must not evaluate answer quality or assign
quality judgments.

The raw result is the source of truth for one benchmark run. The
Analyzer reads it and must never modify it.

## 2. File naming and location

Raw result files:

`OLAMA_Benchmark/benchmark_results/benchmark_v4_<YYYYMMDD_HHMMSS>.json`

The timestamp is generated when the run starts. A run must not overwrite
an existing result file. If a name collision occurs, append a unique
suffix.

## 3. Top-level structure

``` json
{
  "schema_version": "4.1",
  "benchmark_version": "4.1",
  "run_id": "970cf4a3-4552-44bd-bfee-2b9e6d334b35",
  "run_status": "running",
  "run_error": null,
  "started_at": "2026-12-25T22:00:00",
  "finished_at": null,
  "interrupted": false,
  "temperature": 0,
  "models": ["qwen3.5:9b"],
  "questions_count": 10,
  "configuration": {},
  "environment": {},
  "hardware": {},
  "execution_summary": {},
  "results": []
}
```

### Required top-level fields

  --------------------------------------------------------------------------------
  Field                 Type                           Required Meaning
  --------------------- ----------------- --------------------- ------------------
  `schema_version`      string                              Yes Version of this
                                                                JSON contract.

  `benchmark_version`   string                              Yes Benchmark
                                                                application
                                                                version; `4.1`.

  `run_id`              string                              Yes Unique identifier
                                                                for this run.

  `run_status`          string                              Yes `running`,
                                                                `completed`,
                                                                `interrupted`, or
                                                                `failed`.

  `run_error`           object/null                         Yes Structured error of
                                                                a `failed` run
                                                                (section 10), or
                                                                null.

  `started_at`          string                              Yes ISO 8601 start
                                                                timestamp.

  `finished_at`         string/null                         Yes ISO 8601 finish
                                                                timestamp, or null
                                                                while running.

  `interrupted`         boolean                             Yes Whether the user
                                                                interrupted the
                                                                run.

  `temperature`         number                              Yes Effective
                                                                temperature used
                                                                for requests.

  `models`              array\[string\]                     Yes Models configured
                                                                for this run, in
                                                                execution order.

  `questions_count`     integer                             Yes Number of distinct
                                                                configured
                                                                questions, without
                                                                repetitions.

  `configuration`       object                              Yes Effective
                                                                execution
                                                                settings.

  `environment`         object                              Yes Runtime/software
                                                                environment
                                                                observations.

  `hardware`            object                              Yes Hardware
                                                                observations,
                                                                possibly
                                                                unavailable.

  `execution_summary`   object                              Yes Counts and
                                                                run-level
                                                                execution
                                                                information.

  `results`             array\[object\]                     Yes One record per
                                                                planned request.
  --------------------------------------------------------------------------------

`run_status` is `running` while the run is in progress. On normal
completion it becomes `completed`; after Ctrl+C it becomes
`interrupted`; on an unrecoverable run-level failure it becomes
`failed`.

A run in which every request ended in `timeout` or `error` is also
`failed`, with `run_error.type = "AllRequestsFailed"`. One returned
response, even an empty one, makes the run `completed`.

## 4. Configuration object

Record the effective values actually used, not merely defaults.

Recommended fields:

  ----------------------------------------------------------------------------------
  Field                              Type                    Meaning
  ---------------------------------- ----------------------- -----------------------
  `request_timeout_seconds`          number                  Ollama request timeout.

  `num_ctx`                          integer                 Context window in tokens,
                                                             sent with every request.

  `num_predict`                      integer                 Most tokens a model may
                                                             generate, thinking
                                                             included. Smaller than
                                                             `num_ctx`. Sent with every
                                                             request.

  `repetitions`                      integer                 How often each model gets
                                                             each question.

  `keep_alive`                       string/number           Effective keep-alive
                                                             setting.

  `delay_between_requests`           number                  Delay in seconds applied
                                                             between requests.

  `save_after_each_request`          boolean                 Whether each request
                                                             result is persisted
                                                             immediately.

  `retain_thinking`                  boolean                 Whether the thinking text
                                                             is stored (section 13).

  `models`                           array\[string\]         Effective model list.

  `question_ids`                     array\[string\]         Question IDs included
                                                             in this run.

  `ollama_host`                      string/null             Endpoint host,
                                                             excluding secrets.
  ----------------------------------------------------------------------------------

The host is `ollama.host` from the config, else `OLLAMA_HOST`, else
`http://127.0.0.1:11434`. The default is not `localhost`: on Windows every new
connection to it first tries IPv6, which adds about 2 seconds to a request.

Do not store credentials, API keys, or other secrets.

## 5. Environment object

Recommended fields:

  -------------------------------------------------------------------------
  Field                     Type                    Meaning
  ------------------------- ----------------------- -----------------------
  `os`                      string/null             Operating system name.

  `os_version`              string/null             Operating system version.

  `os_release`              string/null             Operating system release.

  `python_version`          string/null             Python runtime version.

  `ollama_cli_version`      string/null             Version reported by the
                                                    installed Ollama CLI.

  `ollama_sdk_version`      string/null             Installed Python SDK
                                                    version.

  `hostname`                string/null             Not collected any more:
                                                    always `null` in new
                                                    results.

  `ollama_host`             string/null             Endpoint host, excluding
                                                    secrets.
  -------------------------------------------------------------------------

If a value cannot be collected, use `null`. An unavailable environment
field must not abort the benchmark.

## 6. Hardware object

Recommended structure:

``` json
{
  "cpu": {
    "name": null,
    "logical_cores": null,
    "physical_cores": null
  },
  "memory": {
    "total_bytes": null
  },
  "gpus": [
    {
      "name": null,
      "vendor": null,
      "memory_bytes": null
    }
  ],
  "collection_status": "partial",
  "collection_notes": []
}
```

Rules:

-   Hardware collection is best-effort and must not prevent a benchmark
    run.
-   Numeric measurements use bytes for memory.
-   `gpus` is an array to support machines with multiple GPUs.
-   `collection_status` is `complete`, `partial`, or `unavailable`.
-   Missing values are `null`, not guessed or inferred.
-   `collection_notes` records why a field could not be collected.

## 7. Execution summary object

Recommended fields:

  ----------------------------------------------------------------------------------------
  Field                    Type                    Meaning
  ------------------------ ----------------------- ---------------------------------------
  `planned`                integer                 `number_of_models × questions_count ×
                                                   repetitions`.

  `attempted`              integer                 Requests with a terminal status:
                                                   success, empty_response, timeout
                                                   or error.

  `success`                integer                 Requests with a non-empty answer.

  `empty_response`         integer                 Requests returning no answer text.

  `timeout`                integer                 Requests classified as timeout.

  `error`                  integer                 Other request errors.

  `pending`                integer                 Requests left pending, if any.
  ----------------------------------------------------------------------------------------

All records are created as `pending` before the first request, so an
interrupted run shows what was not done.

The summary is recalculated and persisted after each request and at
finalization. Counts must be derived from `results`, not maintained as
an independent conflicting source.

## 8. Request result object

Each element of `results` represents one repetition of one question for one
model. For every model the whole question list is sent once per repetition
(Q01-Q10 and H01-H12, then Q01-Q10 and H01-H12 again), so identical prompts are not sent back to
back.

``` json
{
  "request_id": "48504083-fb44-4ce7-8d75-6f7993ea05e9",
  "question_id": "Q01",
  "category": "ambiguous_acronym",
  "model": "qwen3.5:9b",
  "question": "Explain what RAG is in one short paragraph.",
  "repetition": 1,
  "temperature": 0,
  "inference_phase": "cold_start_candidate",
  "status": "success",
  "answer": "RAG means retrieval-augmented generation...",
  "thinking": null,
  "thinking_length_chars": 1234,
  "done_reason": "stop",
  "completion_status": "completed",
  "request_started_at": "2026-12-25T22:00:01",
  "request_finished_at": "2026-12-25T22:00:08",
  "request_latency_seconds": 7.123,
  "wall_time_seconds": 7.124,
  "interrupted_by_suspension": false,
  "metrics": {},
  "placement": null,
  "model_returned": "qwen3.5:9b",
  "created_at": "2026-12-25T22:00:08Z",
  "error": null
}
```

### Required request fields

  -----------------------------------------------------------------------------
  Field                       Type                    Allowed values / meaning
  --------------------------- ----------------------- -------------------------
  `request_id`                string                  Unique within the run.

  `question_id`               string                  ID from benchmark
                                                      question config.

  `category`                  string                  Category from question
                                                      config.

  `model`                     string                  Model requested.

  `question`                  string                  Exact prompt sent to the
                                                      model.

  `repetition`                integer                 Number of the repetition,
                                                      starting at 1.

  `temperature`               number                  Effective temperature for
                                                      this request.

  `inference_phase`           string                  `cold_start_candidate` or
                                                      `warm_inference`.

  `status`                    string                  `pending`, `success`,
                                                      `empty_response`,
                                                      `timeout`, or `error`.

  `answer`                    string                  Final user-facing
                                                      content; empty string if
                                                      absent.

  `thinking`                  string/null             Diagnostic field, subject
                                                      to the retention decision
                                                      below.

  `thinking_length_chars`     integer/null            Character count, even if
                                                      full thinking is not
                                                      retained.

  `done_reason`               string/null             Raw Ollama completion
                                                      reason, if returned.

  `completion_status`         string                  `completed`,
                                                      `length_limit_reached`,
                                                      `unknown`, or
                                                      `not_returned`.

  `request_started_at`        string/null             ISO 8601 timestamp.

  `request_finished_at`       string/null             ISO 8601 timestamp.

  `request_latency_seconds`   number/null             Wall-clock request
                                                      duration.

  `wall_time_seconds`         number/null             Time from start to finish
                                                      by the system clock, also
                                                      for failed requests; null
                                                      when it was not sent.

  `interrupted_by_suspension` boolean                 The computer slept during
                                                      the request (section 11).

  `metrics`                   object                  Ollama performance
                                                      metrics.

  `placement`                 object/null             Memory placement of the
                                                      model after the request.

  `model_returned`            string/null             Model identifier returned
                                                      by Ollama.

  `created_at`                string/null             Timestamp returned by
                                                      Ollama, if available.

  `error`                     object/null             Structured error, or
                                                      null.
  -----------------------------------------------------------------------------

### Status semantics

-   `pending`: record created but request has not reached a terminal
    outcome.
-   `success`: request returned non-empty answer text.
-   `empty_response`: request returned normally but answer text is
    empty.
-   `timeout`: request failed due to timeout.
-   `error`: other request-level failure.

A response with `done_reason = "length"` and empty answer is normally
`empty_response` plus `completion_status = "length_limit_reached"`. Do
not collapse these two dimensions.

### Completion semantics

-   `completed`: Ollama reports normal stop (`done_reason = "stop"`).
-   `length_limit_reached`: Ollama reports `done_reason = "length"`, because
    `num_predict` or the context window was used up.
-   `unknown`: a response was received but the reason is missing or not
    recognized.
-   `not_returned`: no response metadata was received, for example after
    timeout/error.

Do not infer a completion reason from answer length alone.

A problem while printing an answer to the console must not change the
status of its request.

## 9. Metrics object

Store raw Ollama values and derived values separately.

  --------------------------------------------------------------------------------
  Field                            Type                    Meaning
  -------------------------------- ----------------------- -----------------------
  `total_duration_ns`              integer/null            Total Ollama duration.

  `load_duration_ns`               integer/null            Model load duration.

  `prompt_eval_count`              integer/null            Prompt tokens
                                                           evaluated.

  `prompt_eval_duration_ns`        integer/null            Prompt evaluation
                                                           duration.

  `eval_count`                     integer/null            Generated tokens.

  `eval_duration_ns`               integer/null            Generation duration.

  `total_duration_seconds`         number/null             Derived seconds.

  `load_duration_seconds`          number/null             Derived seconds.

  `prompt_eval_duration_seconds`   number/null             Derived seconds.

  `generation_duration_seconds`    number/null             Derived seconds.

  `prompt_tokens_per_second`       number/null             Prompt tokens divided
                                                           by prompt evaluation
                                                           seconds.

  `generation_tokens_per_second`   number/null             Generated tokens
                                                           divided by generation
                                                           seconds.
  --------------------------------------------------------------------------------

Rules:

-   Raw duration fields remain in nanoseconds.
-   Derived rates are `null` when the count/duration is missing or
    duration is zero.
-   Never substitute request wall latency for Ollama generation
    duration.
-   Do not duplicate `done_reason` inside metrics; it belongs to the
    request record.

### Placement object

Read from the Ollama API (`/api/ps`) right after the request, with the same
host as the request:

-   `size_bytes`: total memory of the loaded model.
-   `size_vram_bytes`: the part of it in GPU memory. If it is smaller than
    `size_bytes`, a part of the model runs on the CPU.
-   `context_length`: context window that Ollama really allocated.

The answer is saved before the placement is read; the next save adds it.
`placement` is `null` when the API call fails or the model is not listed.
This never changes the request status.

The runner uses the same call to warn on the console, without stopping and
without a field in the file:

-   at the start, if a model outside the config is loaded;
-   after a request, if a different model is loaded. This can also be an
    earlier model of the same run that still fits in memory;
-   after a returned answer, if the requested model is no longer loaded.

## 10. Error object

``` json
{
  "type": "ReadTimeout",
  "message": "Request timed out",
  "stage": "request"
}
```

The same structure is used for `run_error`. `type` and `message` are required when `error` is non-null. `stage` is
recommended. Do not store secrets or full environment dumps in error
messages.

## 11. Persistence and interruption rules

-   Create the output file before the first model request.
-   Persist after every request when `save_after_each_request` is true.
-   Use atomic replacement (`.tmp` then replace) to avoid partially
    written JSON.
-   A write that is refused because the file is locked is tried again for a
    few seconds. If saving after a request still fails, the run continues
    with a warning, and the next save writes all results.
-   On Windows, idle sleep is prevented during a run and allowed again at its
    end. The display stays on, because a Modern Standby computer goes to
    standby when its display turns off. Closing the lid, the power button and
    a low battery can still suspend the computer.
-   `interrupted_by_suspension` is true when `wall_time_seconds` exceeds
    `request_timeout_seconds` by more than 60 seconds: an awake client would
    have stopped waiting. `status` keeps what was observed, for example
    `timeout`. A shorter suspension is not detected.
-   On Ctrl+C, preserve completed records, mark the run `interrupted`,
    set `finished_at`, recalculate summary, and save.
-   A run-level failure must preserve already collected records and mark
    the run `failed`.
-   Never silently convert pending requests into errors.

## 12. Cold/warm interpretation

`cold_start_candidate` means only that this was the first request for a
model in the run. It is not proof of a cold model load.

Analyzer must use `load_duration_ns` / `load_duration_seconds` as
evidence when interpreting actual loading overhead. Benchmark records
the phase label and measured load duration; it does not declare a
confirmed cold start.

## 13. Thinking retention

`thinking` is diagnostic model output, not the answer and not a
quality-evaluation input.

Recommended default: retain `thinking_length_chars` and set `thinking`
to `null` unless full diagnostic retention is explicitly enabled in
configuration. If full retention is enabled, document that choice in the
run configuration. Never use thinking text to score answer quality.

## 14. Contract invariants

1.  `schema_version` must equal `4.1`. Files with `4.0` have no `num_ctx`,
    `placement` or `repetition` and stay readable. The first `4.1` files
    have no `num_predict`, `wall_time_seconds` or
    `interrupted_by_suspension` and stay readable too.
2.  Every request has a unique `request_id` within `run_id`.
3.  `status` and `completion_status` are independent.
4.  Empty answers are represented as `""`, not `null`.
5.  Missing measurements are `null`, not zero.
6.  `execution_summary` must agree with the request records.
7.  Analyzer must not rewrite this file.
