# Part 224 fold — Alden's exact-code hold on the batch-8 kernel check

Alden's hold (council `open-part224-p161-eager-2026-12-04` #8, 12-04 10:54 CT) on branch `part224` at `bd28c0d4`.
The changes are in the working tree; nothing is committed. No model was loaded, no GPU and no network were used.
The five predictions, every bar, `part224/score224.py` and the historical scorer `tools/part_check.py` are untouched.

## SUMMARY

- `part224/run224.py:1224-1294` — new `_kernel_evidence_problems`: before `part_check.kernel_check` is delegated to,
  each batch-8 side must hold exactly one row for each registered prompt ID (0-7), with a nonempty token sequence of
  nonnegative integers no longer than the record's own `new_tokens`, and one finite margin per token, aligned.
- `part224/run224.py:1355-1364` — the wrapper's old `len(runs["8"]) == 8` row-count check is replaced by that evidence
  check on both sides. The comparison itself is still `part_check.kernel_check`, so its prompt-ID/margin semantics and
  the acceptance of early EOS and finite near-ties are unchanged.
- `part224/run224.py:1318-1324` — `kernel_prelaunch`'s docstring records the hold and the new bar.
- `part224/test_part224.py:682-707` — `_kernel_row` / `_kernel_pair` / `_kernel_broken` fixtures.
- `part224/test_part224.py:803-889` — seven red fixtures and one green-control test (three cases).
- Full suite: `86 passed` (`pytest part224 -q -p no:cacheprovider`, 36.90s) — the 78 of `bd28c0d4` plus the 8 new.

## FINDINGS

### The hold reproduced at `bd28c0d4`

A scratch script on the pre-change tree, using the same synthetic reference/candidate pair as the tests, showed the
four attacks Alden reported:

| case | `bd28c0d4` | after the fix |
| --- | --- | --- |
| intact pair | `passed=True`, no problems | `passed=True`, no problems |
| eight copies of row 0 on both sides | `passed=True`, zero problems (one unique prompt compared) | fails: `holds 8 rows for prompt 0, not exactly one` and `no row for registered prompt 1..7` |
| `tokens: []`, `margins: []` on both sides | `passed=True` (agrees on all 0 positions) | fails: `has [] tokens: an empty sequence is no evidence` |
| NaN reference margin at the divergent position | `passed=True` with the note `near-tie divergence ... reference margin nan` | fails: `has a nonfinite margin at position 1 (nan): a nonfinite margin is a broken record, not a near-tie` |

Early EOS (one token, one margin) and a finite near-tie (reference margin 0.1) still pass; they are the green
controls and were not changed.

### Red/green per test

Red was demonstrated on `bd28c0d4` without editing the tree: `/tmp/alden-red2/run224_old.py` is
`git show bd28c0d4:part224/run224.py` (1348 lines), loaded as `part224.run224` by the pytest plugin `alden_old` (the
plugin prints `alden_old: part224.run224 -> /tmp/alden-red2/run224_old.py (evidence helper present: False)` so a
false green is visible). The test module is the new one in the worktree. That run: **7 failed, 1 passed, 78
deselected** — every red fixture failed, the green control passed, as it must on both revisions. The same selection
on the fixed worktree: **8 passed, 78 deselected**.

| test (`part224/test_part224.py`) | fixture | `bd28c0d4` | after |
| --- | --- | --- | --- |
| `..._refuses_eight_copies_of_one_row` (:803) | 8 rows, all `prompt: 0`, both sides | passed | fails (`8 rows for prompt 0`; `no row for registered prompt 7`) |
| `..._refuses_empty_token_sequences` (:815) | `tokens: []`, `margins: []`, both sides | passed | fails (`empty sequence is no evidence`) |
| `..._refuses_a_missing_prompt_id` (:824) | 8 rows, IDs `0,1,2,4,5,6,7,4` (prompt 3 missing, 4 repeated) | passed (the count is 8) | fails (`no row for registered prompt 3`) |
| `..._refuses_a_duplicate_prompt_id` (:835) | 8 rows, IDs `0..6,6` (prompt 6 twice, 7 missing) | passed (the count is 8) | fails (`holds 2 rows for prompt 6`; `no row for registered prompt 7`) |
| `..._refuses_a_nonfinite_reference_margin` (:847) | `nan` at the divergent position, then at an agreeing position | passed both times (the first as a "near-tie", the second never consulted) | fails (`nonfinite margin at position 1 (nan)`, then position 0) |
| `..._refuses_tokens_past_new_tokens` (:865) | 9 tokens with `new_tokens: 8`, both sides | passed | fails (`more than the record's new_tokens=8`) |
| `..._refuses_margins_not_aligned_to_tokens` (:875) | 2 margins for 3 tokens, both sides | passed | fails (`not aligned to the token sequence`) |
| `..._accepts_intact_early_eos_and_near_tie_evidence` (:885) | intact pair; one-token EOS rows; finite near-tie | passed (control) | passed |

Both sides are exercised in every red fixture: the loop replaces the reference's batch-8 rows, then the candidate's.

### Scope and readings

- Batch 8 only, because batch 8 is the gate (round-3 M-2). Batches 1 and 2 remain informational under `other_batches`
  and are not checked here; they do not gate.
- Margins are checked finite and aligned on both records; only the reference's margins are ever read by
  `kernel_check`, which is why Alden's bar names them. `new_tokens` must be a positive int, because the cap is
  meaningless otherwise (`kernel_check` already fails a missing or differing `new_tokens`).
- A nonfinite margin is rejected wherever it appears in the reference row, not only at the position the comparison
  would consult: a NaN in an agreeing prefix is still a broken record.
- `tools/part_check.py` and `part224/score224.py` are not modified (`git status` shows only `part224/run224.py` and
  `part224/test_part224.py`).

## BLOCKERS

None for the deliverable.

- No real kernel records exist in this worktree (`results/kernel-reference/` and
  `results/part183/kernel-check.json` are absent), so the live CPU/XPU receipt pair could not be exercised here. The
  fix is validated on `tools/kernel_reference.py`-shaped synthetic records, including the intact one; Alden's separate
  fresh CPU/XPU receipt check before launch still has to run where the real records live.
- Residual limitation, stated so it is not mistaken for coverage: a structural check cannot tell eight genuine decodes
  from eight forged copies renumbered 0-7. The wrapper does not check the record's provenance (`tool` /
  `tool_sha256`); it was not added here because no real record is present to anchor it and the existing fixtures do not
  carry `tool`. Alden's reported attack (eight copies of the first row, one unique prompt) is refused.
