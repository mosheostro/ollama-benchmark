# Review fixes for Benchmark V4: findings and implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans or superpowers:subagent-driven-development to implement this plan commit by commit, after the owner approves it.

**Status:** approved by the owner, with changes A and B (section 4) and the decisions in section 10. Commits 1-16 are done, followed by an independent review (section 12) and fixes from the first real run (section 13). The accepted limits of lexical scoring are listed in C2 section 11.
**Baseline:** commit `a738e96`. Saved judgments: [`review-fixes-baseline.json`](review-fixes-baseline.json).

**Goal:** make verdicts trustworthy and runs reproducible without losing the ability to read existing 4.0 result files.

**Approach:** fix the analyzer first, because it can be checked against saved runs. Then fix the runner, checked with a fake client. Evaluators stay deterministic. When a lexical rule cannot decide, the verdict is `MANUAL_REVIEW`.

**Tech stack:** Python 3.14, `ollama` 0.6.3, standard-library `unittest`. `pytest` is not installed in `.venv`, so using `unittest` avoids a new dependency.

## 1. How the claims were checked

- Both V4 scripts, both configs and all three contracts were read in full.
- All 13 `benchmark_v4_*.json` files (170 records) were re-scored in memory with the current code. The analyzer's save functions were not called.
- Every F1 example was run through `evaluate_response`.
- Runner behaviour was reproduced with a fake client that wrote only to a temporary folder.
- The evaluator design in section 4 was tried in a throwaway script outside the repo, against the examples and all saved answers. It is not project code.

Baseline verdicts: 133 PASS, 23 FAIL, 3 MANUAL_REVIEW, 11 not evaluated.

## 2. Findings

`R` is `OLLAMA_Benchmark_v4.py`, `A` is `analyze_benchmark_v4.py`, and `C1`, `C2`, `C3` are the contracts.

| # | Verdict | Location | Evidence |
|---|---|---|---|
| F1 | CONFIRMED | A:155-203, 279, 358, 514, 697-754 | All 13 examples reproduce. Causes are listed below. |
| F2 | CONFIRMED | R:750-752, 1009-1032 | `options` holds only `temperature`; no saved run contains `num_ctx`. The qwen Q06 record has 21 + 4075 = 4096 tokens, `length`, an empty answer and 101 s latency. Ollama documents a 4k default below 24 GiB of VRAM; this machine has 8 GB. |
| F3 | CONFIRMED | A:1368-1385 | Empty response gives FAIL. C2 §6 and §11 and C3 §4 and §7 require `NOT_EVALUATED`. One saved record is affected: qwen Q06. |
| F4 | CONFIRMED | A:163-175, 2071 | It has already happened. Four judgments were written between 20:58:51 and 21:04:31 for a run that finished at 21:08:17. |
| F5 | PARTIAL | A:1613-1633, 96 | Version 1.0 covers two rule sets (hashes `d8f7850bac` and `ee21c3c204`). The hash does depend on line endings, but with `core.autocrlf=true`, as here, a checkout restores CRLF and the hash is stable. It changes on an LF checkout (`e18ea9a34d`). |
| F6 | CONFIRMED | R:571-609 | `ollama ps` output is printed and never stored. |
| F7 | PARTIAL | A:1736-1741 | True for the console headline. The analysis JSON already separates cold and warm. Load time is also not always the main distortion; see below. |
| F8 | CONFIRMED | R:927-954 | One request per model and question, so one question is worth 10 points. |
| F9 | CONFIRMED | R:1207-1208 | A fake client that always fails still produces `completed`. No tests exist. The contract does not define this case, so it is a contract gap rather than a violation. |
| F10 | CONFIRMED | A:1355-1359, 966-984 | All 100 successful lfm2.5 answers contain `<think>`, and all report `thinking_length_chars = 0`. |

No finding was rejected outright.

### Where the reviewer is wrong or incomplete

- **F1, Q10.** The code follows C2 §11, which demands a return expression that calls `sum`. The contract is wrong too, so both must change.
- **F5 is understated.** Evaluator code also changed under an unchanged `ANALYZER_VERSION`: the 20:40 and 20:54 reports for the same run contain different Q10 checks.
- **F7, qwen.** The average is 30.4 s and the warm median 18.3 s, but the warm *average* is still 29.3 s. The gap comes mainly from long answers and the 101 s truncated Q06, not from loading.
- **F7, "first request excluded" is not enough.**
  - In run `040008`, mimo reloaded in the middle of the run after a server disconnect. Q07 is labelled `warm_inference` but has 9.1 s of load and 20.1 s latency.
  - When the model was already loaded, the first request still took about 2 s longer than Ollama's own total. The cause is a new connection to `localhost` (section 13).
- **F8.** Repeats at temperature 0 are not always identical. lfm2.5 gave the same bytes in all 10 runs, but mimo's Q01 and Q03 differ between its two runs. Repeats can therefore reveal unstable verdicts.
- **F9.** That run failed because of a runner bug (`'str' object has no attribute 'isoformat'`), since fixed at R:775. It says nothing about the model.
- **F10 is understated.** lfm2.5's two FAILs (Q06, Q10) are both false. Its Q01 PASS is also accidental: the real answer uses a Unicode hyphen, and only the reasoning text matches the rule. **Stripping reasoning before fixing hyphens would turn 10 PASSes into FAILs, so commit order matters.**

### Causes behind F1

| Cause | Detail |
|---|---|
| Substring matching | `95` matches `950`; `mutable` matches `immutable`. |
| OR inside `required_groups` | `["list","mutable"]` passes on either word. `forbidden_claims` has the same JSON shape but means AND. |
| No negation or Unicode handling | "not Paris" passes; curly apostrophes and U+2011 hyphens fail. |
| Q10 scans only for a matching `return` | Unreachable code and a non-zero `start` are ignored. |
| `forbidden_prose_markers` | Validated at A:2052 and never used. It is also redundant: any text outside the code block already fails. |

### Issues the reviewer missed

| # | Location | Issue |
|---|---|---|
| N1 | R:1089-1141 | **Good answers can be recorded as errors.** Printing the answer happens inside the request `try`. When stdout is redirected on Windows (cp1252), U+2011 raises `UnicodeEncodeError` and the status becomes `error`, although the answer was received. Reproduced. No saved run is affected. |
| N2 | A:344-353, 495, 505 | `instruction_following: PASS` is reported for checks never made, such as "in two sentences". Q06 reports `functional_correctness: PASS` for any three words. C2 §11 requires `NOT_APPLICABLE`. |
| N3 | Config, Q03 | The third forbidden claim flags a *correct* statement: "Both allow duplicates" gives MANUAL_REVIEW. |
| N4 | A:1192-1196 | The non-empty rate divides by attempted requests; C2 §6 says planned. |
| N5 | R:711-712 | A response without `done_reason` is stored as `not_returned`; C1 §8 says `unknown`. |
| N6 | A:1271 | A missing `done_reason` is reported as the string `unknown`; C2 §7 says null/unavailable. |
| N7 | A:1541 | The analysis report has no config hash, although C3 §9 requires both reports to share the config identity. |
| N8 | R:571 | `ollama ps` runs through the CLI, which ignores `ollama.host` from the config. |
| N9 | A:623, 670 | `UNKNOWN` is used as a dimension value but is not in C3's vocabulary. |
| N10 | All contracts | Many field names differ, for example `planned` / `planned_requests`, `gpus` / `gpu`, `config_identity.hash` / `analysis_config.sha256`, `evaluator_name` / `evaluator`. C3 §7's counts by question are missing. |

## 3. Constraints

- Work on branch `review-fixes`. No push, no merge, no commits to `main`.
- `benchmark_results/`, V1-V3, `.venv` and `venv` are never modified. Tests write only to temporary folders.
- No Ollama, no real benchmark, no new dependencies, no UI work.
- V4 scripts and JSON configs keep CRLF in the working tree; contracts keep LF.
- Generated code is parsed, never executed.

## 4. Design

### Evaluators (F1, N2, N3)

**Text matching.** A new `normalize_for_matching(text)` is used only for matching.
- It maps curly apostrophes and Unicode hyphens and spaces to ASCII, treats a hyphen between letters as a space, drops `*` and backticks, and turns `1,024` into `1024`.
- It must not use NFKC, which turns `2¹⁰` into `210`.
- Keyword terms need word and number boundaries. Q04 and Q09 terms need only a boundary at the start, so `vector` still matches `vectors`.

**Negation before the term.** A term is negated when a negator comes directly before it, with at most an article between them. "not 1024" is negated; "not retrieved: 95" is not.

**Negation after the term (change B).** A keyword followed by a negated verb, with at most one word between them, is doubtful and gives MANUAL_REVIEW: "Paris is not the capital", "Paris isn't the capital". A contrast such as "Paris, not Lyon" is unaffected. Q05 sets `allow_negation_after: true`, because "95 are not retrieved" and "95 documents are not retrieved" are correct answers.

| Question | PASS | FAIL | MANUAL_REVIEW |
|---|---|---|---|
| Q01, Q02, Q08 | Term present, never negated | Absent, or negated before every occurrence | Mixed, or negated after the term |
| Q04, Q09 | All concept groups matched | No group matched | Some groups matched |
| Q05 | As above, and the first number in the answer is 95 | As above | 95 is present but is not the first number |
| Q03 | list is mutable **and** tuple is immutable | Either property is reversed | Missing, contradictory or paraphrased |
| Q07 | Abstains, with no temperature figure or claim marker | A temperature figure without abstention | Abstains but gives a figure or marker, or uses unknown wording |
| Q10 | `return sum(arg)`; assign then return; accumulator loop | `start` is a non-zero constant; a constant is returned first; no `return`; existing format failures | Any other structure |

- **Q03** becomes a new evaluator type, `subject_property`, configured as `{"list": "mutable", "tuple": "immutable"}`. A property binds to the noun right after it ("immutable tuples"), otherwise to the nearest earlier subject, including across bullet lines. Table cells bind by column header. "Unlike tuples, lists are mutable" gives MANUAL_REVIEW, because the tuple property is only implied.
- **Q04 and Q09 (change A)** get three required groups each, matched as OR inside a group and AND between groups:
  - Q04: finding (`find`, `fetch`, `search`...), relevance (`relevant`, `related`...), use by the model (`ground`, `generat`, `response`...).
  - Q09: numbers (`vector`, `number`, `numeric`...), representation (`represent`, `capture`, `convert`...), meaning (`meaning`, `semantic`, `similar`...).
  - All saved Q04 and Q09 answers match all three groups. "Retrieval deletes documents and hides information." matches none (FAIL). "Embeddings are numbers that represent the price of a GPU." matches two (MANUAL_REVIEW).
  - `minimum_groups` and `any_of` for this evaluator type are no longer used and are removed.
- **Q05** gets the config field `answer_first: true`. All saved answers start with 95.
- **Q07:** a confident marker such as "certainly" now gives MANUAL_REVIEW instead of FAIL.
- **Q08** also accepts `1 024`, `2^10` and `2¹⁰`.
- **Q10** matches the whole function body. Imports next to the function give MANUAL_REVIEW.
- Dimensions that were not checked become `NOT_APPLICABLE`; `UNKNOWN` becomes `MANUAL_REVIEW`.
- `forbidden_prose_markers` and Q03's third forbidden claim are removed from the config.

**Known limits, accepted:** Q04 and Q09 remain keyword checks, so a wrong answer that uses words from every group still passes. Q06 checks only the word count, as the contract says.

### Reasoning and unanswered requests (F3, F10)

- `split_reasoning(answer) -> tuple[str, str]` returns `(final_answer, reasoning)`. It acts only on a `<think>` at the start of the answer. If the tag is never closed, the final answer is empty.
- It is used for scoring and for answer length. The removed text is added to the thinking length.
- An answer that is empty, reasoning only, or `length_limit_reached` becomes `not_evaluated`, with a reason.
- The summary table shows `ANSWERED 9/10` next to `PASS %`. The pass-rate formula stays as in C3 §7.

### Rule versions (F5, N7)

- The hash is SHA-256 of the parsed config, serialised as JSON with sorted keys, so line endings and indentation do not matter.
- A tracked file, `OLAMA_Benchmark/config_versions.json`, maps each `config_version` to its hash. The analyzer refuses to score when the version is missing or the hash differs, and prints the entry to add.
- `config_version` becomes 1.1 and `ANALYZER_VERSION` becomes 4.1. The lock cannot see evaluator *code* changes; the golden test covers those.
- Both reports carry the config identity.

### Analyzer input and latency (F4, F7)

- `analyze_benchmark_v4.py FILE` or `--latest`; with neither, it prints usage and exits. `--latest` sorts by the timestamp in the file name and skips `running` files.
- An explicitly named `running` file is analyzed with a clear warning, because a killed run keeps that status forever.
- The headline becomes `WARM MED`: the median of `warm_inference`. A `RELOADS` column counts warm requests with more than 1 s of load. Saved loads are either about 0.01 s or above 6 s, so the threshold is not sensitive.

### Runner (F2, F6, F8, F9, N1, N5)

- **Schema 4.1.** `schema_version` and `benchmark_version` become 4.1, and file names do not change. The analyzer accepts 4.0 and 4.1. Fields missing from 4.0 files are shown as "not recorded".
- **`num_ctx`:** a positive integer, default 8192, sent with every request and saved in `configuration`.
- **Timeout:** 8192 tokens at 40.3 tokens/s need about 203 s, plus about 10 s of load. With a 180 s timeout, qwen would time out near 7,000 tokens and lose all its metrics. I recommend 300 s.
- **`repetitions`:** default 3, saved per record as `repetition`. The order is Q01-Q10, repeated three times per model, so that identical prompts are not sent back to back. Only the first request per model is `cold_start_candidate`.
- **Distinct questions** are reported separately from requests: total, passed (every repetition PASS) and mixed.
- **Placement:** after each request, `client.ps()` fills `placement` with `size_bytes`, `size_vram_bytes` and `context_length` for that model. Any exception gives `placement: null` and the run continues.
- **Failed runs:** if every request ended in `timeout` or `error`, `run_status` is `failed` and `run_error.type` is `AllRequestsFailed`.
- **N1:** both scripts set stdout to `errors="replace"` at startup.

## 5. Expected verdict changes

From the throwaway check over all 170 saved records:

| Records | Model, question | Change | Reason |
|---|---|---|---|
| 10 | lfm2.5:8b Q06 | FAIL to PASS | Final answer is "Learning from data"; the reasoning was being counted |
| 10 | lfm2.5:8b Q10 | FAIL to PASS | The reasoning was treated as prose outside the code block |
| 1 | qwen3.5:9b Q06 | FAIL to not evaluated | Empty and length-limited |
| 149 | all others | none | |

qwen's pass rate therefore rises from 90% to 100% *of 9 answered*, which is why `9/10` must be shown beside it. Any other change during implementation means stop and report.

## 6. Commits

Every commit starts with failing tests, runs the full suite, re-scores the saved runs and updates the affected contract. Run tests with `.venv/Scripts/python.exe -B -m unittest discover -s tests`.

| # | Commit | Files | Verdict changes |
|---|---|---|---|
| 1 | Test harness and golden judgments from the baseline | `tests/test_analyzer.py`, `tests/rescore.py`, `tests/golden_judgments.json` | none |
| 2 | F3: unanswered requests are not evaluated; show coverage | A, C2, C3 | qwen Q06 |
| 3 | F1: normalisation, boundaries, negation before and after the term (B), tighter Q04 and Q09 groups (A) | A, analysis config, C2 | none |
| 4 | F10: strip reasoning (**must follow commit 3**), plus Q05 `answer_first` | A, analysis config, C2 | lfm Q06, Q10 |
| 5 | F1: Q03 subject and property | A, analysis config, C2 | none |
| 6 | F1: Q07 abstention | A, C2 | none |
| 7 | F1: Q10 AST patterns | A, analysis config, C2 | none |
| 8 | N2, N9: dimensions that were not checked | A, C3 | dimensions only |
| 9 | F5, N7: canonical hash and version lock | A, analysis config, `config_versions.json`, C2, C3 | none |
| 10 | F4: explicit input or `--latest` | A, C2 | none |
| 11 | F7: warm median and reload count | A, C2 | none |
| 11b | Requested at the second approval: Q05 "ninety-five" is not a FAIL; Q06 ignores tokens without a letter or digit; config_version 1.2 | A, analysis config, `config_versions.json`, C2 | none |
| 12 | N1, F9, N5: runner status fixes | R, A, `tests/test_runner.py`, C1 | none |
| 13 | F2: `num_ctx`, timeout, schema 4.1 | R, A, benchmark config, C1, C2 | none |
| 14 | F6: placement from `Client.ps()` | R, A, C1 | none |
| 15 | F8: repetitions and distinct questions | R, A, benchmark config, C1, C2, C3 | none |
| 16 | N4, N6, N10: remaining contract alignment | A, C1, C2, C3 | none |

Deviations in commits 1-11:
- `tests/rescore.py` was added. It lists verdict changes against the golden file and updates it with `--write`.
- Q03 returns FAIL only when both subjects have a property and at least one is reversed. "A tuple is like a list, but immutable" would otherwise be a false FAIL.
- The C3 rule for dimensions of unevaluated requests now says `NOT_APPLICABLE`, as in the code. This is part of N10.

Deviations in commits 12-16:
- Commit 12 also moves the printing of the answer out of the request `try`, so no console problem can change a request status. The run status is printed at the end.
- Commit 14 uses a second client with a 15 s timeout for `ps()`; otherwise a hanging server would be waited for with the 300 s timeout twice. A model name without a tag is looked up as `:latest`.
- Commit 14 adds a `MIN GPU %` column, commit 15 the columns `Q PASSED` and `Q MIXED`.
- N8 is only partly solved: the stored placement uses the configured host, but the printed `ollama ps` still comes from the CLI.

Commit order was checked against the saved runs. Stripping reasoning before commit 3 breaks lfm Q01 (10 PASS to FAIL). Adding Q05 `answer_first` before the stripping sends 10 correct lfm Q05 answers to MANUAL_REVIEW, because the first number in the reasoning is 100. Commit 3 without `answer_first` changes nothing.

`tests/golden_judgments.json` is updated only in the commit that changes a verdict, so `git diff` lists every change.

## 7. Tests

**Analyzer**
- `test_saved_runs_match_golden`: re-scores all saved runs and compares every record.
- `test_f1_examples`: the 13 reviewer examples. Expected FAIL: Q02, Q03, Q05, both Q08 and both wrong Q10 examples. Expected MANUAL_REVIEW: Q07 with 14.3 degrees. Expected PASS: the five correct answers.
- `test_correct_answers_not_failed`: "95 are not retrieved" and "Documents not retrieved: 95" PASS; "Unlike tuples, lists are mutable" is MANUAL_REVIEW.
- `test_concept_groups` (A): neither nonsense example passes; every saved Q04 and Q09 answer keeps PASS.
- `test_negation_after_term` (B): "Paris is not the capital" and "Paris isn't the capital" are MANUAL_REVIEW; "95 are not retrieved" and "95 documents are not retrieved" PASS.
- `test_q03_real_formats`: the saved mimo table, deepseek nested bullets and qwen bullets all PASS.
- `test_q10_unknown_patterns`: reassigned argument, shadowed `sum`, generator expression and imports are MANUAL_REVIEW.
- `test_reasoning`: closed tag, unclosed tag, and a tag in the middle of an answer, which stays untouched.
- `test_unanswered`: empty, reasoning-only and truncated answers are not evaluated; coverage is 9/10.
- `test_config_lock`: CRLF and LF give the same hash; a changed rule under the same version is refused.
- `test_input_selection`: no argument exits; `--latest` ignores mtime and `running` files.
- `test_warm_median`: the first request is excluded; the mimo reload is counted.
- `test_schema_versions`: 4.0 and 4.1 load; 3.1 is refused.

**Runner, with a fake client**
- `num_ctx` is sent and recorded; invalid values are rejected.
- 2 models × 2 questions × 3 repetitions give 12 records, 2 of them cold, in the documented order.
- `ps()` raising, or not listing the model, does not change the request status.
- All requests failing gives `failed`; one success gives `completed`; Ctrl+C gives `interrupted`.
- A U+2011 answer on a cp1252 stdout keeps status `success`.

## 8. Risks

| Risk | Handling |
|---|---|
| New rules reject answers in formats not seen yet | Unknown forms go to MANUAL_REVIEW; expect more manual work with new models |
| MANUAL_REVIEW counts in the pass-rate denominator (C3 §7) | Formula unchanged; the count stays visible in the table |
| `num_ctx` 8192 uses more memory on an 8 GB GPU and may move layers to the CPU | `placement` records it; compare speed before trusting old and new numbers together |
| 4.0 runs used the default context, so they are not comparable with 4.1 runs | The report shows `num_ctx: not recorded` for them |
| Repeated prompts may hit Ollama's prompt cache | Prompt-evaluation speed from repeats is not a cold measurement; noted in C2 |
| Running the analyzer from the IDE without arguments will stop working | Add `--latest` to the run configuration |
| Runs take longer | The last run took 10 minutes for 40 requests; 120 requests need roughly 30-35 minutes |

## 9. Review focus

Inputs most likely to cause trouble in real use:
1. Markdown variants of Q03, such as tables with the columns swapped: they must bind by header.
2. An answer that contains "not" near a correct number: it must not fail.
3. A model that answers nothing: it must never appear as 100% without its coverage.
4. A server disconnect in the middle of a run: the reload must be visible and the run must continue.
5. A 4.0 file without the new fields: it must be analyzed without errors.

## 10. Decisions by the owner

1. `request_timeout_seconds` is raised to 300.
2. Where only field names differ (N10), the contracts follow the code. Where behaviour differs, the code changes.
3. Truncated answers are not evaluated, even when they are not empty.
4. An explicitly named `running` file is analyzed with a warning.
5. Each rule change adds one line to `config_versions.json`.

A verdict change that is not listed in section 5 is reported before it is committed.

## 11. Not verified

- Whether nemotron-3.5-bolt:e4b and deepseek-r1:8b fit in GPU memory at 8192. gemma4:e4b-it-qat and qwen3.5:9b do.
- Whether the sleep prevention keeps this computer out of Modern Standby during a real run. Windows accepts the flags, but the documentation of `SetThreadExecutionState` does not mention Modern Standby. On battery, Windows may still go to standby.
- The warnings about other loaded models against a live server. Only the fake client was used.
- Q03 and Q10 behaviour on answer styles that do not appear in the saved runs.

## 12. Independent review

One reviewer without knowledge of this plan checked the whole diff. Every finding was reproduced before any change.

Fixed, tests first. No saved verdict changed:
- `_Paris_` and `1024B` were FAIL. Underscore emphasis is now ignored, and a unit may be attached to a number.
- Q03 with "unlike", "in contrast to", "over" and similar on both sides was FAIL, and the reversed answer was PASS. A comparison inside a sentence no longer changes its subject.
- Q07 with an abstention in unknown words plus a typical temperature was FAIL. It is now MANUAL_REVIEW.
- A short lock on the result file ended the run. Saving is retried for a few seconds, and a failed save after a request no longer stops the run.

Minor findings. M1, M2 and M4-M7 were fixed later (section 13); M3 stays as a known limit, described in C2:
- M1: the answer is saved after `ps()`, so a hard kill during a hanging `ps()` (up to 15 s) loses that one answer.
- M2: no test notices swapped `client` and `ps_client`, a removed save after each request, or a print moved back into the request `try`.
- M3: `attempted` counts an interrupted request in the analyzer but not in the runner.
- M4: C2 does not mention every FAIL of Q10 (lambda, several statements), that a loop with a wrong start is MANUAL_REVIEW, or that a term both affirmed and negated is MANUAL_REVIEW.
- M5: Q10 `def sum(x): return sum(x)` is PASS although it never ends.
- M6: `"configuration": null` stops the analyzer. The runner never writes it.
- M7: Q04 "provide the model with accurate context" is FAIL, because no word group matches.

## 13. First real run (2026-12-28)

File: `benchmark_v4_20261228_115905.json` (now in `OLAMA_Benchmark/diagnostic_runs/`), two models, two repetitions. `num_ctx`, placement and repetitions worked. Two problems appeared that a fake client cannot show.

**qwen3.5:9b Q06 "timed out" after 3942 s and 11600 s: the computer slept.**
- The System log shows Modern Standby with the reason "Idle Timeout" from 12:06:24 to 13:10:30 and from 13:16:10 to 16:28:11. The computer was on AC power; display and sleep timeouts are both 5 minutes.
- Ollama's `server.log` shows steady generation at about 40 tokens/s until standby, then a stall. The requests were cancelled on wake-up after 3,919 and 4,334 generated tokens, with `truncated = 0`. So the model was still generating and had not reached 8192 tokens.

**Every request took 2.03 s longer than Ollama's own total.**
- Reading the placement raised the idle gap between chat requests from about 3.3 s to 5.3 s or more. httpx closes idle connections after 5 s, so every request connected again.
- New connections to `localhost` took 2.01-2.06 s (8 of 8), to `127.0.0.1` 0.001-0.015 s (8 of 8). `localhost` resolves to `::1` first, where nothing listens.

| Item | Change | Verdict changes |
|---|---|---|
| B1 | Default host `127.0.0.1`; the analyzer reports the median client overhead and warns above 0.5 s | none |
| B2 | No idle sleep during a run; `wall_time_seconds`; `interrupted_by_suspension`, derived from the timestamps for older files | none |
| B3 | `num_predict`, default 7000, smaller than `num_ctx` | none |
| B4 | M1, M2, M4, M6; `1024.0` equals `1024` | none |
| B5 | M7: "model" counts as a use of the context in Q04; config_version 1.3 | none |
| B6 | M5: a Q10 function that is named `sum` or redefines `sum` is MANUAL_REVIEW | none |

Notes:
- The display stays on during a run, because this computer enters standby when its display turns off.
- A suspended request keeps its status but is left out of the latency and token statistics, `execution_failures` and the response rate. A suspension of less than 60 s beyond the timeout is not detected.
- B6 also sends a correct loop to MANUAL_REVIEW when its accumulator variable is called `sum`.
- `num_predict` includes thinking. 7000 tokens at 40 tokens/s take about 175 s, within the 300 s timeout.

## 14. Second real run (2026-12-28)

File: `OLAMA_Benchmark/diagnostic_runs/benchmark_v4_20261228_182507.json`, two models, one repetition. It confirms section 13: overhead 0.002 s, no suspension, and `num_predict` works (qwen3.5:9b Q06 stopped at 7000 tokens with "length", so it does not finish within the limit).

During the run another program used `rt-nemotron-3.5-bolt-e4b` with a 16384 context. Ollama's `server.log` shows that both models did not fit and evicted each other. Six of the nine warm qwen requests contain 30-43 s of load time.

| Item | Change | Verdict changes |
|---|---|---|
| 1 | `WARM MED` leaves out reloads, `WARM N` shows how many requests it uses. For this run: 15.9 s from 3 requests instead of 44.9 s | none |
| 2 | Warning after a reload or a missing placement; `PLACED` next to `MIN GPU %` | none |
| 3 | The runner warns about other loaded models and about an evicted model | none |
| 4 | Both real runs are kept in `diagnostic_runs/` and used by the tests | none |

Known limit: a second program can slow down requests without causing a reload. The remaining warm requests are not guaranteed to be clean, so a run with the warning should be repeated.
