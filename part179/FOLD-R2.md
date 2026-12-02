# Part 179 fold r2: the DeepSeek code review round 2, folded

Review: `/home/elisepc/green/Journal/reviews/cheap-part179-code-ds-r2.md` (findings F1-F6,
SHIP-WITH-FIXES). Design: `PART179-DESIGN.md` v4.6 plus Amendments 1 and 2 (live file
SHA-256 `8d796665…`, 27,518 bytes); the design file was not edited. The worktree is branch
`part179-design-2026-12-02`, base HEAD `0f49c061` (the r1 fold). No commit was made by this
fold, no real model generation, no Arc, no live reader call and no credential file was
touched. All reader transports in the tests are stubs.

Every finding is folded below with the smallest change that makes it real. The registered
command from the worktree root:

```
/home/elisepc/neuron-probe/.venv/bin/python -I -m pytest -q -p no:cacheprovider part179/test_part179.py
84 passed in 9.51s
```

That is **84 passed** (64 test functions; the parametrised 179.1/W1, 179.3 and off-config
guard cases bring the case count to 84), up from 69. No test is skipped.

---

## F1 (MEDIUM): the registered-run guard ignored the pinned generation config

**Found.** `score179.registered_run_status` checked only the trace count and Gate 2. A
200-trace run recorded with `max_new_tokens: 64` (or fp32, sdpa, another model) was
`registered_run.ok == True`, `gates_ok == True`, and its verdicts were read; 179.1/179.2/
179.3 are defined on positions 65-512, so a short run scored nine verdicts on a run the
protocol does not describe.

**Changed.** `score179.REGISTERED_GENERATION` now holds the design's pinned rig: model
`Qwen/Qwen3.5-0.8B`, revision `2fc06364715b967f1860aea9cf38778875588b17`,
`max_new_tokens` 512, batch 16, dtype `bf16`, `attn_implementation` `eager`, and Part 178's
sampler (`presence_penalty` 1.5, `temperature` 0.6, `top_k` 20, `top_p` 0.95).
`_generation_mismatches(summary)` compares every field with the summary (a missing field
is a mismatch, not a pass, and an explicit `registered_run: true` cannot override it) and
`registered_run_status` returns false with the mismatching fields named. `run179._summary`
now records `max_new_tokens` and `batch` in the base summary (not only in the post-run
`run_info`), so every summary the runner writes — including an early-gate-failure summary
— carries the config; `dtype`, `attn_implementation`, model/revision and the sampler
settings were already recorded. Any mismatch makes `gates_ok` false and all nine
predictions `unread`.

**Test.** `test_score_off_config_run_is_nine_unread`, 11 parametrised cases: 64 tokens, an
unrecorded `max_new_tokens`, batch 4, fp32, sdpa, the 4B model, a wrong revision, and each
of the four sampler settings changed. Each asserts `registered_run.ok is False`,
`gates_ok is False`, nine `unread`, and the changed field named in the reason. The existing
pilot/short-run and synthetic-run tests now build a registered-looking summary from
`REGISTERED_GENERATION`, so they still prove the pinned run itself is scorable.

**Review experiment re-run.** `exp/exp_registered_config_held.py` now prints
`registered_run: {'ok': False, … 'max_new_tokens is 64, not 512; batch is 4, not 16; …'}`,
`gates_ok: False`, and all nine `unread` (previously `ok: True`, `gates_ok: True`, with
179.4/179.5 read).

**Sabotage.** `score179.py`: `if mismatches:` → `if False:` → **11 failed**.

## F2 (MEDIUM): `reader179.py --stage all` never collected the reader outcome

**Found.** `main` passed the whole `collect_calibration` payload to
`collect_reader_outcome`, which tested `payload["collected"]`; the top level of that
payload has no such key, so the documented one-command pipeline always wrote
`status: "not collected"` even when calibration passed. Only the manual `--stage outcome`
path (which loads the inner dict) collected it.

**Changed.** New `reader179.calibration_decision(payload)` returns the inner
`payload["calibration"]` dict when given a whole calibration payload, and the payload
itself otherwise. `collect_reader_outcome` normalises through it at entry, and `main` uses
it for the decision it passes and for the printed `calibration` flag. The `--stage all`
and `--stage outcome` shapes now behave identically: collected exactly when calibration
passed, otherwise `not collected` with the calibration reason.

**Test.** `test_reader_stage_all_collects_the_outcome_only_when_calibration_passed` calls
the real `main(["--stage", "all", …])` with a stubbed `transport_for` and a `PieceTokenizer`
(monkeypatched `load_tokenizer`). With a calibration where both readers label all 40 items
the same it asserts `not collected` and the "all 40" reason; with a mixed 20/20 calibration
(kappa 1.0) it asserts `status: "collected"`, 16 items and a `by_arm` table. It also passes
the whole calibration payload straight to `collect_reader_outcome` and gets `collected`.

**Review experiment re-run.** `exp/exp_reader_all_stage2.py` now prints
`outcome status --stage all: collected | reason: None` (previously `not collected`).

**Sabotage.** `reader179.py`: `calibration = calibration_decision(calibration)` →
`calibration = calibration or {}` → **1 failed**.

## F3 (LOW): a missing or invalid key was retried like a flaky network

**Found.** `ask_label` retried any non-ok outcome. A missing `OPENCODE_GO_API_KEY` raised
before the request and was retried twice with 30-second pauses (60 s per item; ~13 hours
for the 800-item outcome), the final reason dropped the useful message, and a 401 took the
same path. The reference reader retries only transport/rate-limit conditions.

**Changed.** `reader179.ReaderConfigError` is raised by `deepseek_key` (no key) and
`anthropic_key` (unreadable key file, empty or missing KEY line). `ask_label` returns
`unread` at once for a `ReaderConfigError` (`reader is not configured: …`, attempts 1, no
sleep) and for any response whose status is not retryable. `_retryable(status)` retries
only a transport failure (`status is None`) or 429/500/502/503/504/529; any other HTTP
status (401, 403, other 4xx) fails at once with `not retried (<status>): <reason>`. The
first meaningful error is reported (`errors[0]`), not the synthetic
"transport returned NoneType" appended after it. Key values were already redacted from
transport errors and remain so; config messages name only the setting.

**Test.** `test_reader_missing_key_or_auth_error_is_not_retried_and_never_shows_the_key`:
with the env key removed, `deepseek_key` raises `ReaderConfigError`, `ask_label` with the
real `deepseek_transport` gives attempts 1, no sleeps, and the reason contains
`OPENCODE_GO_API_KEY`; a 401 gives attempts 1; a raising `ReaderConfigError` gives attempts
1; a 429 gets the two retries and succeeds on the third (sleeps `[30.0, 30.0]`); and an
HTTP 401 body that echoes the key is redacted to `<key>` (the secret is absent from the
whole response JSON).

**Review experiment re-run.** `exp/exp_reader_retry_key.py` now prints
`attempts: 1`, `sleeps: [] => 0 s per item`, reason
`reader is not configured: OPENCODE_GO_API_KEY is not set`, and 0.0 minutes for 800 items
(previously attempts 3, 60 s per item, 800 minutes).

**Sabotages.** `if not _retryable(status):` → `if False:` → **1 failed**; and
`except ReaderConfigError as error:` → `except ZeroDivisionError as error:` (so the config
error is retried as a transport error) → **1 failed**.

## F4 (LOW): a malformed premise or reader file aborted the whole score

**Found.** `score` called `premise_row`/`reader_outcome_row` outside the try that guards
prediction construction; both use `read_json`, so a half-written or corrupt optional file
raised `JSONDecodeError` and no `score.json` was written, even though no verdict depends on
either file.

**Changed.** `score` builds both rows through `_optional_row(builder, path, unreadable)`:
any exception degrades only that row to the pre-existing not-run shape
(`status: "not run"` / `"not collected"`) with
`detail: "unreadable file: <Type>: <message>"`. `score179.write_json` now writes to a
sibling `.tmp` file and `os.replace`s it into place, so an interrupted premise/reader/
score write can no longer leave a half-written JSON in the first place.

**Test.** `test_score_reports_malformed_optional_files_without_aborting` writes
`{not json` as the premise file and `[1,2,` as the reader file, then scores the registered
synthetic run: the premise row is `not run`, the reader row `not collected`, both details
say `unreadable file`, `gates_ok` is true, 179.1 is still read, and `score.json` exists.

**Review experiment re-run.** `exp/exp_bad_reader_file.py` now prints `returned, gates_ok:
True` for both the premise and the reader file (previously both raised `JSONDecodeError`).

**Sabotages.** The premise call reverted to `premise_row(premise_labels)` → **1 failed**;
the reader call reverted to `reader_outcome_row(reader_outcome)` → **1 failed**.

## F5 (LOW): the resume fingerprint did not pin dtype, device or attention

**Found.** `run179.config_fingerprint` hashed only model, revision, `max_new_tokens`,
batch and the design hash. A resume started with `--dtype fp32` kept a bf16 partial run's
rows while the summary described fp32; bf16 and fp32 logits can disagree past the 0.12
Gate 3 margin.

**Changed.** `config_fingerprint` now also hashes `dtype`, `device_class` and
`attn_implementation`. `dtype` and `device` are required keyword-only arguments, so a
caller cannot leave them out; `device_class(device)` ignores an index (`xpu` == `xpu:1`)
but distinguishes `xpu` from `cpu`; `attn` defaults to the module's `ATTN` (`eager`).
`run()` computes the dtype once, passes it to the load, the fingerprint and `arm_config`,
and the resume-refusal message names the added fields.

**Test.** `test_resume_refuses_rows_from_a_different_config` now also asserts that bf16 vs
fp32, xpu vs cpu and eager vs sdpa each move the fingerprint, while `xpu` and `xpu:1` do
not. `test_run_arm_regenerates_a_failed_batch_once` passes the now-required arguments.

**Direct measurement.** bf16 == fp32: False; xpu == cpu: False; eager == sdpa: False;
xpu == xpu:1: True; a five-argument call raises
`TypeError: missing 2 required keyword-only arguments: 'dtype' and 'device'`.
The reviewer's `exp/exp_fingerprint_dtype.py` still calls the old five-argument form, so it
now fails loudly instead of printing a shared fingerprint; the real call site passes both.

**Sabotage.** `run179.py`: the payload's `"dtype": str(dtype), "device_class":
device_class(device)` replaced by fixed values → **1 failed**.

## F6 (LOW): the reader-outcome stage counted failed rows and double-counted resumes

**Found.** `collect_reader_outcome` filtered `arms.jsonl` only by `arm in ARMS`. A failed
row became an item with an empty sentence, and a resumed `(problem, arm)` became two items,
inflating the per-arm `items`/`unread` counts of the descriptive revisits table.

**Changed.** The stage now mirrors `score179.build_tables`: a row must pass
`score179._valid_run_row` (status ok, a real finish reason, `generated_ids`, a `placed_id`,
and a non-empty `prefix_ids`), and only the first valid row per `(problem_id, arm)` is
used. The counts of skipped rows are reported in `skipped_rows` as
`{"invalid": n, "duplicate_slots": n}`.

**Test.** `test_reader_outcome_skips_failed_rows_and_dedupes_a_resumed_slot` appends a
`status: failed` row for `(p0, W)` and a second valid row for `(p1, W)` to a 16-row run,
then builds the items: `items == 16`, `skipped_rows == {"invalid": 1, "duplicate_slots":
1}`, all `(problem, arm)` keys unique, and no empty sentence.

**Review experiment re-run.** `exp/exp_reader_failed_rows.py` now prints `items: 4`,
`duplicated slots: {}`, `empty sentences: 0` (previously 5 items, one duplicated slot, one
empty sentence).

**Sabotages.** Removing the `_valid_run_row` filter → **1 failed**; removing the
`if key in seen` dedupe → **1 failed**.

---

## Sabotage table

Each row is a source-level run: the one-line change was written to the real file,
`part179/__pycache__` was cleared, the named test was run alone with
`/home/elisepc/neuron-probe/.venv/bin/python -I -m pytest part179/test_part179.py::<test>
-q -p no:cacheprovider`, the source was restored from an in-memory copy, and
`part179/__pycache__` was cleared again. All nine runs turned their named test red, and the
full suite was **84 passed** after the restores.

| finding | file: one-line sabotage | test | result |
| --- | --- | --- | --- |
| F1 | `score179.py`: `if mismatches:` → `if False:` | `test_score_off_config_run_is_nine_unread` | red (11 failed) |
| F2 | `reader179.py`: `calibration = calibration_decision(calibration)` → `calibration = calibration or {}` | `test_reader_stage_all_collects_the_outcome_only_when_calibration_passed` | red |
| F3 | `reader179.py`: `if not _retryable(status):` → `if False:` | `test_reader_missing_key_or_auth_error_is_not_retried_and_never_shows_the_key` | red |
| F3 | `reader179.py`: `except ReaderConfigError as error:` → `except ZeroDivisionError as error:` | same | red |
| F4 | `score179.py`: `premise = _optional_row(premise_row, …)` → `premise = premise_row(premise_labels)` | `test_score_reports_malformed_optional_files_without_aborting` | red |
| F4 | `score179.py`: `reader = _optional_row(reader_outcome_row, …)` → `reader = reader_outcome_row(reader_outcome)` | same | red |
| F5 | `run179.py`: fingerprint dtype/device fields replaced by fixed values | `test_resume_refuses_rows_from_a_different_config` | red |
| F6 | `reader179.py`: `if not score179._valid_run_row(row):` → `if False:` | `test_reader_outcome_skips_failed_rows_and_dedupes_a_resumed_slot` | red |
| F6 | `reader179.py`: `if key in seen:` → `if False:` | same | red |

---

## Decisions and limits (nothing declined)

- **All six findings are folded.** Nothing in the review was declined or deferred.
- **F1 is a scorer guard, not a runner change.** `run179._summary` now records
  `max_new_tokens`/`batch` in every summary, but `registered_run` itself still means "200
  traces, no `--limit`"; the scorer is where "registered" is decided, and the explicit
  `registered_run: true` flag can no longer stand in for the pinned config.
- **F2 is fixed at the consumer.** `calibration_decision` normalises both shapes, so a
  direct caller passing a whole `calibration.json` payload cannot silently lose the
  outcome either.
- **F3 classification.** A generic exception raised by a transport (not a
  `ReaderConfigError`) is still treated as a transport failure and retried; only the
  explicitly typed configuration errors and non-retryable HTTP statuses fail at once.
- **F4 atomic writes.** The temp-file + `os.replace` in `write_json` is a root-cause
  addition beyond the row-level catch; it changes no value in any file.
- **F5 device class.** The fingerprint pins the device *class* (`xpu`, `cpu`) as the brief
  asks; the index within a class is deliberately not pinned, since the sampler's
  per-row generators are CPU-side and a card change does not change the registered config.
- **F6 keeps the first valid row.** `build_tables` marks a slot with two valid rows
  unread for the scored verdicts; the reader stage is descriptive, so it keeps one item
  and reports the duplicate count rather than inventing an unread reader label.
- **BUILD.md** was updated: the pinned-config guard (item 32), the resume fingerprint
  (item 37), reader-outcome robustness (items 40-41), the 84-test count and the r2
  sabotage table pointer. The design file itself is untouched.
- **Parent control.** The run's control mailbox was read at start and before this report;
  it held no messages, so nothing was applied or declined.
- **No commit, no real generation, no Arc, no live reader call, no credential file read.**
