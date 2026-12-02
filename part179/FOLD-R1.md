# Part 179 fold r1: the DeepSeek code review, folded

Review: `/home/elisepc/green/Journal/reviews/cheap-part179-code-ds-r1.md` (11 findings,
SHIP-WITH-FIXES). Design: `PART179-DESIGN.md`, registered v4.6 (26,102 bytes, SHA-256
`28d4e9c6c9236864ef8560b0334d724117b7d0db60a72363b1dd127f524192d1`) plus Amendment 1 and
Amendment 2, whose live file hashes to
`8d7966653fd888c84a51942c74f7137473631d886f052100aaaf69152f496f14` (27,518 bytes). The
design was not edited. The worktree is branch `part179-design-2026-12-02`, HEAD `920b4829`
(the Amendment 2 commit). No commit was made by this fold.

Every finding is folded below. For each: what the review found, what changed, and the test
that now guards it. No real model generation, no Arc, no live reader call and no real
R8 cut/outcome was run; the tiny CPU smoke uses the cached tokenizer and random weights as
before. The final registered command gives **69 passed** (59 test functions; the
parametrised 179.1/W1 and 179.3 cases bring the case count to 69).

```
/home/elisepc/neuron-probe/.venv/bin/python -I -m pytest part179/test_part179.py -q -p no:cacheprovider
69 passed
```

---

## Finding 1 (MEDIUM): a 16-trace pilot was scorable, and could return `held`

**Changed.** `run179._summary` now records `limit` (or null), `traces`, `registered_traces`
and `registered_run` (true only when no `--limit` was given and at least 200 traces were
loaded). `score179.registered_run_status(summary)` requires the summary to record at least
200 traces, and then either `gate2_cut_yield.applicable is True and passed is True` or an
explicit `registered_run: true`; otherwise `gates_ok` is false with that reason and every
one of the nine predictions is `unread`. `score.json` gains a `registered_run` object with
`ok`, `reason`, `traces` and `limit`. The runner's `--limit` path therefore cannot
self-declare a registered run: it sets `registered_run` from the actual trace count, not
from a flag handed in.

**Tests.** `test_score_pilot_or_short_run_is_nine_unread` covers three summaries: 16 traces
with Gate 2 `applicable: false` (the review's measured pilot), 200 traces with Gate 2
`applicable: false`, and 199 traces with Gate 2 applicable. All give nine `unread` and a
`registered_run.ok` of false. `_synthetic_run` now writes a registered-looking summary for
the other scorer tests. The tiny smoke's own score now asserts `gates_ok is False` (a
4-trace smoke is a pilot), which is the correct outcome under this guard.

## Finding 2 (LOW/MEDIUM): Gate 5 ran after the full 200×4 generation

**Changed.** `run179.run()` now generates arm `O` on the first 16 prepared rows only, then
`O2` on the same rows with the same seed, slots and batch shape, then calls
`_gate5_check`, and only if it passes does it run the rest of `O` and `W`/`S`/`T`. A
completed chunk is never regenerated (`_run_arm` skips a chunk whose every
(problem, arm) is already valid), so the 16 O rows are the very rows the full run keeps,
not a second generation. At the pinned batch of 16 the head is exactly the first full-run
chunk; at a smaller batch it is the first full-run chunks, so slots and shapes are
unchanged. On a Gate 5 mismatch the summary is written with `gate5_same_token.passed:
false` and `GateFailure` is raised before any `W`/`S`/`T` row exists.

**Tests.** `test_gate5_is_checked_before_the_full_run` (tiny model) perturbs the model's
second `generate` call so O2 differs from O; it asserts `GateFailure`, that
`arms.jsonl` holds only `O` and `O2` rows, and that the summary records the mismatch. The
full smoke additionally asserts O and O2 share `batch_index`, `batch_slot` and
`batch_size`.

## Finding 3 (LOW): the "strict JSON with Infinity" test was a tautology

**Changed.** The test now builds a result containing a real `+inf` bound, writes it through
`score179.write_json`, and reads the raw file. It asserts the file contains the quoted
string `"Infinity"` (Part 165's convention), that no other occurrence of `Infinity` is
present (the line removes the quoted occurrences first), and that the file parses with
`json.loads(..., parse_constant=<reject>)`. It also shows that the identity write (no
`json_safe`) produces a bare `Infinity` that the rejecting parse refuses, so the test
cannot pass under the review's mutation.

**Test.** `test_score_writes_strict_json_with_infinity_string`.

## Finding 4 (LOW): four measured test gaps

**Changed.** Four tests added, each pinning the review's measured case:

- `test_bootstrap_is_paired_for_ratio_and_share` — arm == comparator gives ratio point 1.0
  and interval `[1.0, 1.0]`; the share bootstrap likewise gives difference 0.0 and
  `[0.0, 0.0]`. A fresh denominator draw in either bootstrap turns it red.
- `test_bootstrap_51_undefined_of_2000_is_unread` — 51 `None` of 2,000 resamples is unread
  with `n_undefined == 51`, `n_infinite == 0`; exactly 50 is still read.
- `test_gate6_upper_window_edge_is_position_512` — with `PieceTokenizer`, an opener at
  continuation index 511 (position 512) counts and one at index 512 (position 513) does
  not.
- `test_score_duplicate_row_makes_the_arm_unread` — a duplicated `(p0, W)` row puts `p0`
  in W's `duplicate` list, makes W unread, and makes 179.1 `unread`; 179.3 (S/O) stays
  computable.

All four are in the sabotage table below. The review's fourth mutation
(`if len(valid) > 1:` → `if False:`) is exactly the duplicate sabotage used.

## Finding 5 (LOW): the cut floor was 0-based while the design numbers positions 1-based

**Changed.** Amendment 2 is now the build's reading: `cut179.CUT_FLOOR = 511`, so
"generated position 512" is the 512th generated token (`generated_ids` index 511). Gate 2's
frozen fixtures are updated: "opener at exactly 512" is built with 510 fillers (index 511);
"opener before 512" with 509 fillers (index 510); the onset fixture uses index 511 and the
line/space-start fixtures likewise; "eligible opener after skipped ones" now cuts at 514.
The cut-trace fixture's expected 540 is unchanged: the first opener at/after either floor
is the same one there (the opener at index 510 is before both floors).

**Late window confirmed unchanged.** `score179.LATE_FIRST_INDEX = 64` and
`WINDOW_END = 512` are 0-based indices, i.e. 1-based positions 65 to 512 inclusive (448
scheduled positions). The upper edge is now pinned by
`test_gate6_upper_window_edge_is_position_512` (index 511 counts, 512 does not), and the
lower edge by `test_gate6_late_window_boundary_is_position_65`. The design's "positions 65
to 512" therefore reads identically under Amendment 2.

## Finding 6 (LOW, declared gap): the premise/reader pipeline was not implemented

**Changed.** New `part179/reader179.py`:

- **Premise drawer**: `draw_premise_items` takes shared-prefix rows, refuses any row
  carrying a continuation key (`generated_ids`, `generated_text`, `continuation*`,
  `sentence`, `arms`) with a `ValueError`, dedupes by problem, sorts, and draws 40 with
  seed 179. The item payload is exactly `{problem_id, problem, prefix}` — no arm and no
  continuation. `shared_prefixes_from_arms` is the only path from `arms.jsonl` and projects
  only `problem_id`, `prefix_ids`, `prompt_ids_len`; it never touches a generated id. The
  premise reader is DeepSeek V4.1 Flash; its prompt is the one design question (coherent
  partial solution: yes/no/unclear), and it is not the frozen Appendix A prompt because the
  design does not freeze one.
- **Frozen Appendix A prompt and parser**: `SYSTEM_PROMPT` and `USER_TEMPLATE` are the
  design's two messages, compared whitespace-normalised against the design file by
  `test_reader_prompt_matches_the_frozen_appendix_a`. `parse_label` strips whitespace and
  one optional fenced block, requires a JSON object with exactly one key `label` whose
  value is one of the three strings, and otherwise returns `unread` with the raw reply
  kept.
- **Transport**: `ask_label` retries only transport failures, at most twice with a pause
  (three attempts), and never retries a parsed answer — including a parsed but unwanted
  answer, which is `unread` at once. `deepseek_transport` and `haiku_transport` copy the
  request pattern of `Journal/scripts/research/memory-sidecar/label-two-models.py`: the
  DeepSeek key from `OPENCODE_GO_API_KEY`, the Anthropic key from
  `~/.anthropic-credits.env` read at call time, keys redacted from every error string and
  never printed. Both use temperature 0 and max output 4,000; DeepSeek uses the OpenCode Go
  zen chat-completions endpoint with `thinking: disabled` as in the reference.
- **Calibration**: `calibration_items_from_traces` takes one item per R8 trace (problem,
  text up to the first opener, the first sentence after that opener with the opener
  removed, at most 80 tokens) and draws 40 with seed 179; the design fixes the count and
  the kappa bar but not the draw seed, so 179 is used and recorded. `cohen_kappa` is on
  `revisits` versus not; an unread calibration item never counts as agreement (it counts
  as a disagreement). `calibration_result` is not collected if either reader is all the
  same, or the kappa is undefined, or kappa < 0.6.
- **Two-reader outcome**: `run_two_reader_outcome` asks both readers the frozen prompt for
  each (problem, arm) item; `two_reader_outcome` counts `revisits` only when both readers
  say `revisits`, counts an item with either reader unread as neither, and reports unread
  per arm and per reader.
- **Wiring**: `score179.reader_outcome_row` reads `reader179`'s `reader_outcome.json` (or
  reports `not collected` when absent) and adds a `reader description` row to the outcome
  table and a `reader` object to `score.json`. The premise row already consumed a labels
  file; `reader179` writes that file as `premise.json` for `--premise-labels`. The scorer
  CLI gains `--reader-outcome`, and the reader CLI writes `premise.json`,
  `calibration.json` and `reader_outcome.json` in `--out`.

**Tests (stubbed transports only; no real model call).**
`test_reader_prompt_matches_the_frozen_appendix_a`,
`test_reader_parser_accepts_only_the_frozen_answer`,
`test_reader_transport_retries_twice_and_never_retries_a_parsed_answer`,
`test_premise_drawer_is_seed_179_and_blind_to_arm_and_continuation`,
`test_calibration_draw_and_kappa_rules`,
`test_two_reader_outcome_counts_revisits_only_when_both_and_unread_per_arm`, and
`test_score_reports_reader_outcome_or_not_collected`.

## Finding 7 (LOW): the recorded design hash was the pre-Amendment file

**Changed.** `score179.design_provenance()` records `version`, `sha256` and
`registered_sha256` (the registered v4.6 `28d4e9c6…`), plus `current_path`,
`current_sha256` (the live worktree file, computed at run time) and `amended`. The runner's
summary and the resume fingerprint use the same live hash. The test asserts both hashes and
that `amended` is true in this worktree.

**Test.** `test_score_records_both_design_hashes`.

## Finding 8 (LOW): `gates=False` recorded Gate 3 as passed

**Changed.** `run179.run()` records a skipped Gate 3 as `{"passed": null, "skipped": true,
...}`. `score179.gates_ok` uses `bool(passed)`, so null is refused and all nine predictions
are unread. No CLI path sets `gates=False`; this closes the public `run()` API.

**Test.** `test_run_gates_false_records_gate3_as_none_and_the_scorer_refuses` runs `run()`
with no traces and `gates: False`, asserts the summary records `passed: null`, and asserts
the scorer refuses the directory with nine unread.

## Finding 9 (LOW): resume matched on (problem, arm) alone

**Changed.** `run179.config_fingerprint(model, revision, max_new_tokens, batch,
design_hash)` is a SHA-256 of those five fields. Every written row records
`config_fingerprint`, `design_sha256`, `batch_config` and its `max_new_tokens`.
`_existing_keys(out_path, fingerprint)` accepts only valid rows with that exact
fingerprint; any valid row with a missing or different fingerprint stops the resume with
`ValueError` ("resume refused … use a fresh --out") rather than mixing configs. A row with
no fingerprint (an old-format row) is refused too, which is stricter than the review's
"differs" but cannot silently mix.

**Test.** `test_resume_refuses_rows_from_a_different_config` checks the refusal, the
matching acceptance, and that every one of model, revision, `max_new_tokens`, batch and
design hash moves the fingerprint. The retry test now also asserts every row carries the
fingerprint and batch config.

## Finding 10 (LOW, descriptive): the "placed id absent" W/O ratio used the W∩O intersection

**Changed.** `build_descriptives` now selects rows by W's placed-id flag alone (the design's
"rows where `wait` is absent from the prefix", i.e. W's placed id is not already in the
presence-penalty set). The descriptive is renamed
`W_over_O_when_wait_absent_from_prefix` and records `defined_by` and `n_problems` beside
the estimate.

**Test.** `test_descriptive_wait_absent_subset_uses_ws_flag_alone` builds a run where p0's
O flag is true but W's is false; the subset must have all four problems (the old
intersection would have three).

## Finding 11 (LOW, descriptive): the `thought_length` convention was not stated

**Changed.** Every `late wait count` arm outcome row now carries
`thought_length_convention` ("tokens from the placed token to the first opener after it,
counting that opener's first token (first-opener cont_index + 1); rows with no later opener
are excluded and counted in thought_length_rows") and `thought_length_rows`.

**Test.** `test_outcome_rows_state_the_thought_length_convention`.

## Test hermeticity (review note)

The one-retry test now writes `_retry_test.jsonl` into pytest's `tmp_path`, never the
package directory.

---

## Sabotage table

Each row is a source-level run: the one-line change was written to the real file,
`part179/__pycache__` was cleared, the named test was run alone with
`python -I -m pytest part179/test_part179.py::<test> -q -p no:cacheprovider`, the source was
restored from an in-memory copy, and `part179/__pycache__` was cleared again. All 19 turned
their named test red (`ALL_RED True`); the full suite was **69 passed** after the restores.

| test | one-line sabotage (file: old → new) | result |
| --- | --- | --- |
| `test_bootstrap_is_paired_for_ratio_and_share` | `score179.py`: `numerator = sum(arm[index] for index in indices) / n` → `… for index in _draw_indices(rng, n)) / n` | red |
| `test_bootstrap_51_undefined_of_2000_is_unread` | `score179.py`: `nonfinite = n_infinite + n_undefined` → `nonfinite = n_infinite` | red |
| `test_gate6_upper_window_edge_is_position_512` | `score179.py`: `WINDOW_END = 512` → `513` | red |
| `test_score_duplicate_row_makes_the_arm_unread` | `score179.py`: `if len(valid) > 1:` → `if False:` | red |
| `test_score_pilot_or_short_run_is_nine_unread` | `score179.py`: `registered_ok, registered_reason = registered_run_status(summary)` → `True, None` | red |
| `test_score_writes_strict_json_with_infinity_string` | `score179.py`: `json.dumps(json_safe(value), …)` → `json.dumps(value, …)` | red |
| `test_score_records_both_design_hashes` | `score179.py`: live `current = hashlib.sha256(...)` → `current = DESIGN_SHA256` | red |
| `test_outcome_rows_state_the_thought_length_convention` | `score179.py`: `"thought_length_convention": (` → `"thought_length_convention_removed": (` | red |
| `test_descriptive_wait_absent_subset_uses_ws_flag_alone` | `score179.py`: W flag alone → W flag **and** `not tables["O"][pid]["placed_id_in_prefix"]` | red |
| `test_score_reports_reader_outcome_or_not_collected` | `score179.py`: `reader_outcome_row(reader_outcome)` → `reader_outcome_row(None)` | red |
| `test_reader_prompt_matches_the_frozen_appendix_a` | `reader179.py`: "You label one sentence" → "You label a sentence" | red |
| `test_reader_parser_accepts_only_the_frozen_answer` | `reader179.py`: `if set(payload) != {"label"}:` → `if "label" not in payload:` | red |
| `test_reader_transport_retries_twice_and_never_retries_a_parsed_answer` | `reader179.py`: `MAX_TRANSPORT_RETRIES = 2` → `0` | red |
| `test_premise_drawer_is_seed_179_and_blind_to_arm_and_continuation` | `reader179.py`: `if key in row:` → `if False:` | red |
| `test_calibration_draw_and_kappa_rules` | `reader179.py`: `if len(set(values)) <= 1:` → `if False:` | red |
| `test_two_reader_outcome_counts_revisits_only_when_both_and_unread_per_arm` | `reader179.py`: `all(label == "revisits" …)` → `any(…)` | red |
| `test_gate5_is_checked_before_the_full_run` | `run179.py`: `if not gate5["passed"]:` → `if False:` (before the full arms) | red (5.5 s) |
| `test_run_gates_false_records_gate3_as_none_and_the_scorer_refuses` | `run179.py`: Gate 3 skipped `"passed": None` → `True` | red |
| `test_resume_refuses_rows_from_a_different_config` | `run179.py`: `if recorded is None or str(recorded) != str(fingerprint):` → `if False:` | red |

---

## Decisions and limits (nothing declined)

- **All 11 findings are folded.** Nothing in the review was declined.
- **Calibration seed.** The design fixes 40 calibration items and the 0.6 kappa bar but not
  the draw seed. The fold uses 179 for consistency with the premise draw and states it in
  `reader179.py`; this is a build reading, not a design rule.
- **Premise prompt.** The design freezes only the sentence-label prompt (Appendix A) and
  states the premise question in prose. The premise prompt is therefore composed (yes / no
  / unclear, problem + reasoning so far, no arm), and the same strict parser is used with
  those three values.
- **Reader calls are not executed in this fold.** The transports are built to the
  reference pattern and their retry/parse/key behaviour is unit-tested with stubs; the live
  DeepSeek/Haiku calls remain a run-time step (`reader179.py --stage all`). This is the
  brief's "no real reader calls in this fold", not a scope decline.
- **The premise drawer's input.** `premise.json` is produced from `arms.jsonl` rows through
  `shared_prefixes_from_arms`; the drawer itself refuses any row that still carries a
  continuation. A run with no `arms.jsonl` yields a draw of zero and the premise row says
  so rather than inventing prefixes.
- **`registered_run` override.** A summary may carry `registered_run: true` to stand in for
  Gate 2 applicable-and-passed, as the brief allows; it still must record at least 200
  traces, so an explicit flag cannot make a pilot scorable.
- **BUILD.md** was updated with the fold: the 1-based cut floor, Gate 5 ordering, Gate 3
  skip, the registered-run guard, resume fingerprint, both design hashes, the reader stage,
  the new file and the 69-test count. The design file itself is untouched.
- **No commit, no real generation, no Arc, no live reader call.** The tiny model smoke is
  the same random-weight CPU model as before.
