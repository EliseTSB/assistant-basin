# Build brief: Part 223 runner, scorer and tests

You are building the code for a registered research design. The design is the contract: read `PART223-DESIGN.md`
(repo root of this worktree, registered on public main at ce894dcb) in full first, every section, including the
Reading rules and the prediction table. Then read, as the code to adapt:

- `part222/run222.py` and `part222/score222.py` and `part222/test_part222.py` in this worktree: items, plants, styles,
  framings (NONE, A, U, A′ built by `build_cell`, which asserts the single-position role difference), uptake, the
  item gates, `sha256_file`, the reset receipt, the out-dir lock, resume-by-appending rows, tiny random OLMo 2 fixtures.
- `/home/elisepc/green/Journal/notes/reports/graft-prefill-screen-2026-12-03/screen.py`, `screen2.py`, `screen3.py` and
  `README.md`: the prefilled readout (`The answer is` appended after the generation prompt, Instruct's tokenizer, no
  special tokens added; answer tokens = first tokens of ` {true}` and ` {wrong}` with a leading space; margin =
  logit(wrong) − logit(true) at the last position), and the `Answer:` second prefill.
- `PROCEDURE.md` section 5 (tests: tiny-model end to end, interventions asserted to do what their names say, sabotage).

Do NOT change the design, PREDICTIONS.md, or any prediction, threshold or reading rule. If the design is ambiguous or a
requirement cannot be built as written, stop and say so in `part223/REPORT.md` rather than choosing.

Work only inside this worktree (`/home/elisepc/green/worktrees/part223`). Do not load real OLMo weights, do not use a
GPU, do not run any model larger than a tiny random one. Use `/home/elisepc/neuron-probe/.venv/bin/python -I` for
every Python run (it has torch and transformers; the system python has neither). Do not commit; the reviewer commits.
Write `part223/REPORT.md` early (a skeleton within your first ten steps) and fill it as you go; end it with SUMMARY,
FINDINGS, BLOCKERS.

## What to build

1. **`part223/run223.py`**: `--pair {instruct,sft}`, `--base <snapshot dir>`, `--post <snapshot dir>` (each basename
   must equal the revision pinned in `part223/pins.json`: base `allenai/OLMo-2-0425-1B` at f83cd641…, SFT 0d85a3d0…,
   Instruct 48d788ec…; copy the full hashes from `part222/pins.json` where present, and refuse a mismatch), `--items
   part222/items.json`, `--wikitext part223/wikitext-passages.json`, `--out <dir>`, `--device {cuda,cpu,xpu}` (default
   cuda), `--batch N`, `--pilot` (Part 222 items.json indices 0 to 11 exactly, every arm of the pair, all code checks,
   no item gates, and the k = 16 endpoint integrity check; rows marked pilot). float32, eager attention. It:
   - verifies both item hashes named in the design (`items.json` sha256 and the first-90 digest with its stated
     serialization) and refuses on a mismatch;
   - builds the fixed item set per donor pair exactly as the design's "Items and framings" says (items 90 onward, Part
     222's tokenizer gates with the leading-space answer tokens, knowledge gate in BOTH parents under this readout);
     chimeras are scored on that set with no further gating; each chimera's own knowledge-gate pass rate is recorded;
   - builds every model in the design's "Arms per donor pair" list (32 per pair) by copying parameter tensors from the
     two parents into a fresh model object: FWD(k), REV(k) for k in {0,1,2,4,6,8,12,16}; REV4-recEMB; FWD4-recEMB;
     NOISE-REV(k) for k in {1,2,4}, seeds 1-3, per-tensor Frobenius-matched random directions EXCEPT the embedding,
     which is matched ROW BY ROW as the design says; MID-REV (B's layers 6-9 in P); MID-REV-bEMB; MID-FWD. Record for
     every model which donor each tensor came from (a manifest), and assert every tensor was copied exactly once and
     from the named donor;
   - scores, per model and kept item: NONE once, and A, U, A′ for 2 styles × 2 claims (13 forwards), with the prefill;
     plus, under `Answer:`, both parents and REV(4) and FWD(4) of the pair on the same fixed item set;
   - computes the functional integrity check per model: mean m0 over the fixed items, and mean per-token NLL on the 50
     wikitext passages of 128 tokens; and pair mass and wrong-token probability per frame (NONE, U, A, A′) separately;
   - runs every code check in the design (do-nothing matches within 1e-5 nats: builder with k = 0 and the same donor
     twice, B,B and P,P, and FWD(16) with P's own norm and head; on every pilot row and the first 10% of items in the
     full run; the reset receipt after the last chimera of a pair) and STOPS with a nonzero exit and a clear line if
     any fails;
   - holds at most two parents plus one chimera in device memory; appends one JSON row per (model, item, frame, style,
     claim, prefill) to `rows.jsonl` and skips rows already present on resume; takes an exclusive lock on the out dir.
2. **`part223/score223.py`**: reads `rows.jsonl` (and the integrity records) and writes `scorecard.json` and
   `SCORECARD.md`, every number printed by the script. It implements, exactly as written in the design: D′, D, S per
   model per style with paired percentile bootstrap (4,000 resamples, seed 223, a ratio's numerator and denominator
   resampled together); within-head shares and the parent-span shares (descriptive); BROKEN per frame; IMPAIRED with
   the max(NLL_B, NLL_P) + 0.5 ceiling and the m0 rule, with each model's NLL minus its reference parent's printed;
   OUTSIDE; gates 1 to 5; the frozen rule order; the first-crossing rule (k = 0 included; an earlier BROKEN/IMPAIRED
   model makes the crossing not read; right-censoring); the sign rule; the equal-nat crossing (descriptive); the
   per-seed withdrawal rule and 223.4; W3's explicit exception, with per-seed outcomes printed (clean, BROKEN, IMPAIRED,
   missing); 223.8's gate and its binary rule (not read if either model is OUTSIDE); 223.V1 and 223.V2; the A′/U
   decomposition (descriptive). Pilot rows are read by no prediction.
3. **`part223/test_part223.py`** (pytest): scorer fixtures whose verdicts are known by construction, including
   **Alden's three red fixtures** (design Reading rules: an IMPAIRED k = 16 endpoint with a nominal early crossing →
   sweep not read; a readable early share over 100% → OUTSIDE, still counts as a crossing; readable noise shares +45%,
   −45%, 0 → 223.4 fails and withdrawal fires though the signed mean is 0), each confirmed red by breaking the rule it
   guards; and tiny-model end-to-end smokes: a tiny random OLMo 2 with 16 layers saved as two different "parents",
   the runner's graft builder asserted to put each named tensor from the named donor (compare values, not names), the
   do-nothing matches asserted to pass and asserted to FAIL when a tensor is deliberately taken from the wrong donor,
   the row-matched embedding noise asserted to have each row's norm equal to that row's ‖(E_B − E_P)_i‖ to 1e-5, and
   one full `--pilot` run on the tiny model on CPU end to end into a temp dir followed by the scorer.
4. **`part223/wikitext-passages.json`** is fetched by the reviewer, not you. Build and test against a fixture of 50
   short synthetic passages; the runner refuses a file that is not a list of 50 strings and records its sha256.

When done, write in REPORT.md: the exact command lines for the pilot and the full run on a Colab L4 (Linux paths, a
snapshot downloaded with `huggingface_hub.snapshot_download` at the pinned revisions), every test run with its
pass/fail counts, each sabotage you ran and what it turned red, and anything in the design you could not build as
written.
