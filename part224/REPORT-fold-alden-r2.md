# Part 224 fold r2 — Alden's second hold: a `finish` that agrees with the evidence

Alden's second hold (council `open-part224-p161-eager-2026-12-04` #11, 12-05 01:11 CT) on branch `part224` at
`47598f87`. The changes are in the working tree; nothing is committed. No model was loaded, no GPU and no network were
used. The five predictions, every bar, `part224/score224.py`, the historical scorer `tools/part_check.py` and the
producer `tools/kernel_reference.py` are untouched.

## SUMMARY

- `part224/run224.py:1224-1329` — `_kernel_evidence_problems` now reads the producer's own `finish` and requires it to
  agree with the row's token sequence, on both sides of the batch-8 pair:
  - `:1294-1297` — `finish: "cap"` must hold exactly `new_tokens` tokens (the producer writes `cap` only when the
    decode ran out of positions with no stop token in it, so a short `cap` is a truncated row mislabelled as a cap).
  - `:1298-1306` — `finish: "eos"` must end in one of the record's declared `eos_token_ids` (at most `new_tokens`
    tokens is the existing generic length check at `:1288-1290`); a record with missing, empty or malformed
    `eos_token_ids` is refused once with that reason when an EOS row needs it.
  - `:1307-1309` — any other or missing `finish` is refused, naming the value and the two strings
    `tools/kernel_reference.py:84-95` writes.
- `part224/run224.py:1260-1265` — the record's `eos_token_ids` is validated once (a nonempty list of nonnegative ints);
  it is only reported if an EOS row actually needs it, so an all-`cap` record without it is not refused for that.
- `part224/run224.py:1238-1245`, `:1354-1361` — docstrings record the hold and the new bar.
- `part224/test_part224.py:663-683` — `_kernel_record` carries the producer's `eos_token_ids` (default `(3,)`, the
  token the default rows end in); `:702-709` — `_kernel_broken` passes record-level fields through.
- `part224/test_part224.py:891-975` — five red fixtures (Alden's exact case, a foreign stop token, an unknown finish,
  a missing finish, a record with no declared stop IDs) and one green-control test; `:978-990` — the existing green
  control updated to declare the stop ID its one-token rows end in.
- Full suite: **92 passed** (`pytest part224 -q -p no:cacheprovider`, 31.41 s) — the 86 of `47598f87` plus 6 new.

## FINDINGS

### The hold reproduced at `47598f87`

`tools/kernel_reference.py:84-95` writes `finish` as exactly `'cap'` (no stop token was generated in the
`new_tokens` positions) or `'eos'` (the sequence was cut at the first stop token), and `:220` writes the record-level
`eos_token_ids`. Nothing in the wrapper read either field. A scratch script using the test fixtures reproduced Alden's
exact case on the original code — eight prompt IDs, `new_tokens=8`, `eos_token_ids=[999]`, one token `[7]`,
`finish: "cap"` on every row, on **both** sides:

| case | `47598f87` | after |
| --- | --- | --- |
| Alden's case: 1-token `cap` rows, both sides | `passed=True`, no problems | fails, 16 problems (`finishes 'cap' on a 1-token sequence, not the record's new_tokens=8`) |
| `eos` row ending in 7, declared stops `[999]` | `passed=True` | fails (`finishes 'eos' on token 7, which is not one of the reference record's declared eos_token_ids [999]`) |
| `finish: "length"` | `passed=True` | fails (`has finish 'length', not the 'cap' or 'eos' that tools/kernel_reference.py writes`) |
| row with no `finish` key | `passed=True` | fails (`has finish None, not the 'cap' or 'eos' ...`) |
| record without `eos_token_ids`, or with `[]` | `passed=True` | fails (`the ... record's eos_token_ids is None/[], so an EOS row's stop token cannot be checked against a declared stop ID`) |
| genuine short EOS (2 tokens ending 999) + full-length cap (8 tokens) | `passed=True` | `passed=True`, no problems |

The rule matches the producer exactly: `decode_rows` truncates `ids` at the first stop token and labels the row `eos`;
otherwise the row keeps all `max_new_tokens` ids and is labelled `cap`. Both facts are now required, and the generic
`len(tokens) <= new_tokens` check already covers the EOS side's upper bound.

### Red/green per test

Red was demonstrated with the method the brief prescribes: the edited `run224.py` was copied to
`/tmp/run224_fixed_foldr2.py`, `git show HEAD:part224/run224.py > part224/run224.py` restored the original, and
`pytest part224 -q -k kernel_prelaunch` ran the new tests against it; the fixed file was then copied back, and
`git diff --stat` confirms the change (`part224/run224.py | 47 +++`, `part224/test_part224.py | 111 +++`).

Original run: **5 failed, 14 passed, 73 deselected** — every red fixture failed, both green controls passed. Fixed
tree, full suite: **92 passed**.

| test (`part224/test_part224.py`) | fixture | `47598f87` | after |
| --- | --- | --- | --- |
| `..._refuses_a_cap_row_shorter_than_new_tokens` (:891) | Alden's exact case: IDs 0-7, `new_tokens=8`, `eos [999]`, tokens `[7]`, `finish "cap"`, both sides | passed | fails, per row on both sides |
| `..._refuses_an_eos_row_that_does_not_end_in_a_declared_stop_id` (:904) | tokens `(1,2,7)` `finish "eos"`, declared stops `[999]`, both sides | passed | fails (`finishes 'eos' on token 7 ...`) |
| `..._refuses_an_unknown_finish_value` (:916) | `finish "length"`, last token otherwise a declared stop, both sides | passed | fails (`has finish 'length' ...`) |
| `..._refuses_a_row_with_no_finish` (:927) | `finish` key deleted from every row, both sides | passed | fails (`has finish None ...`) |
| `..._refuses_an_eos_row_when_the_record_declares_no_stop_ids` (:940) | reference without `eos_token_ids`; candidate with `[]`; intact rows | passed | fails (`the reference/candidate record's eos_token_ids is None/[] ...`) |
| `..._accepts_a_short_eos_and_a_full_length_cap` (:961) | intact pair; 2-token EOS ending in declared 999; 8-token `cap`; both sides | passed (control) | passes, no problems |
| `..._accepts_intact_early_eos_and_near_tie_evidence` (:978) | intact pair; one-token EOS ending in declared 7; finite near-tie | passed (control) | passes |

Both sides are exercised in every red fixture: each test loops `("reference", "candidate")` and `_kernel_broken`
replaces that side's batch-8 rows while the other side stays intact. The two green tests pass on both revisions, as
they must.

### Fixture consistency (the brief's "update it if it now fails only because its rows were never consistent")

The old `_kernel_record` built `finish: "eos"` rows of `(1, 2, 3)` and declared no `eos_token_ids` at all, so under
the new rule every default row is an EOS ending in an undeclared token. That is exactly the inconsistency the hold is
about, not a legitimate record: the producer cannot write `eos` without a stop token in `eos_token_ids`. The fixture
now declares `eos_token_ids=(3,)` by default (the token its default rows end in), and the one-token green control
declares `[7]`. No assertion in the existing tests changed; only the fixture gained the field and the green control's
records were given the stop ID their rows end in.

### Scope

Only the batch-8 evidence wrapper changed. The predictions, the bars, `part_check.kernel_check` (still the comparison
of record), `part224/score224.py`, `tools/kernel_reference.py` and every other part are untouched. Batches 1 and 2 are
still compared but do not gate, and their evidence is not checked, as registered.

## BLOCKERS

None.

## SELF-ASSESSMENT

- The rule refuses an EOS row whose record lacks usable `eos_token_ids` only when an EOS row needs it; an all-`cap`
  record without the field passes the evidence check. That matches the brief's "where an EOS row needs them", but a
  reader who expects the field to be mandatory on every record would see it as a gap.
- The unknown/missing-`finish` message reports the raw value (`None`, `'length'`) rather than distinguishing "key
  absent" from "key null"; both are refused, and no test depends on the distinction.
- A `cap` row is checked for exact length only when the record's `new_tokens` is a valid positive int; an invalid
  `new_tokens` is already refused on its own, so the equality is skipped rather than cascading a second message.
- I read the producer rather than the registered card record: no real record was opened, and no model or GPU was
  touched, per the brief.
