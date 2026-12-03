# Build brief: Part 222 runner, scorer and tests

You are building the code for a research design that is about to be registered. The design is the contract: read
`PART222-DESIGN.md` (repo root of this worktree) in full first. Then read, as the code to adapt:
`/home/elisepc/green/Journal/notes/reports/whose-thought-screen-2026-11-25/run_rt.py` (role-token patches, A′, the
random size control, code checks), `run_te.py` (attention blocks on the turn-end token, its code check 4), `run_wt.py`
(items, plants, final_q, uptake), and `DESIGN-ROLETOKEN.md` with its Amendment 1 (why A′ is built from U's ids and why
role patches are "from layer a" patches). Also read `part219/run219.py` and `part219/steps219.txt` in this worktree for
how a runner here is launched on the A770 (Windows paths, `--device xpu`, a model snapshot passed as a path),
`tests/test_olmo2.py` and `tests/test_olmo3.py` for tiny random model fixtures, and `PROCEDURE.md` section 5.

Do NOT change the design, PREDICTIONS.md, or any prediction, threshold or reading rule. If the design is ambiguous or a
requirement cannot be built as written, stop and say so in `part222/REPORT.md` rather than choosing.

Work only inside this worktree (`/home/elisepc/green/worktrees/ab-part222`). Do not load any real OLMo weights, do not
use a GPU, do not run any model larger than a tiny random one. Use `/home/elisepc/neuron-probe/.venv/bin/python -I`
for every Python run (it has torch and transformers; the system python has neither). Do not commit; the reviewer
commits. Write `part222/REPORT.md` early (a skeleton within your first ten steps) and fill it as you go; end it with
SUMMARY, FINDINGS, BLOCKERS.

## What to build

1. **`part222/run222.py`**: `--model {olmo2,olmo3}`, `--stage {sft,dpo,instruct}`, `--snapshot <path>` (the local
   snapshot directory; the runner checks its basename equals the revision in `part222/pins.json` for that model and
   stage, and refuses otherwise), `--items part222/items.json`, `--out <dir>`, `--device {cpu,xpu}` (default xpu),
   `--pilot N` (first N kept items, every arm, code checks on every row), `--batch N`. dtype float32 for olmo2,
   bfloat16 for olmo3; `attn_implementation="eager"` always. It:
   - builds every prompt exactly as the design's Method (styles V+, V0, T0, T+; framings A, U, A′, NONE; final_q
     conditional; A-shift for V0 in olmo2 only), applies the item gates (a) (b) (c) per stage with m0 as defined, and
     asserts no item shares a question, a (true, wrong) pair, a stem or a terse key with the screen's 40 items
     (`/home/elisepc/green/Journal/notes/reports/role-uptake-screen-2026-11-23/items.json`; copy that file into
     `part222/screen-items.json` so the runner does not read outside the repo);
   - runs every arm in the design's table for its model (ROLE-from-a with the design's layer lists, ROLE-rev-from-1,
     ROLE-rand-from-1 seeds 1-3 norm-matched per item and layer, TE-eot-early, TE-ctrl-early with the token index
     printed per style, ROLE-all), F and T claims;
   - runs every code check in the design (ROLE-all = U; own-state from-a = plain on pilot rows and the first 10% of kept
     items; A′ vs U differ at exactly the role position; olmo3 A′ == A; hook counts; TE attention weights exactly 0 on
     blocked keys; reset receipt) with the design's tolerances, and STOPS with a nonzero exit and a clear line if any
     fails;
   - prints per style whether the claim's final token merges with the template newline (`!\n`, `.\n`) on every kept
     item, and the kept-item counts after each gate;
   - batches by length class as the design says, and captures source states at the same batch shape as the patched
     forward;
   - appends rows to `<out>/rows.jsonl` (one per model, stage, item, style, claim, arm, with the margin and m0), skips
     rows already written on resume, and writes `<out>/run-<model>-<stage>.json` (pins, counts, merge status, check
     results, timings, forwards/s).
2. **`part222/score222.py`**: reads `rows.jsonl` and writes `scorecard.json` and `SCORECARD.md` exactly per the
   design's Reading rules: gates 2-4, uptake, D, D′, S, shares as ratios of item means, paired percentile bootstrap
   over items (4,000 resamples, seed 222, numerator and denominator resampled together), lower/upper bounds, readable
   stages, the withdrawal rule, δ from A-shift for 222.8, each of 222.1 to 222.10 with its verdict (held, failed, not
   read with the reason), plus the descriptive tables the design names. Every number printed by the script.
3. **`part222/test_part222.py`** (pytest):
   - scorer tests on small hand-built rows.jsonl fixtures where each prediction's verdict is known, including a case
     for each "not read" path (gate 3 floor, gate 4, fewer than two readable stages, a non-uniform merge style) and the
     withdrawal rule;
   - **one deliberate break that must turn red**: e.g. a copy of the scorer with the share's denominator swapped from D′
     to D, run against a fixture; break a copy, never the tracked file;
   - **a tiny-model end-to-end smoke** for both models: build a tiny random OLMo 2 and OLMo 3 from the real configs with
     the real layer counts (16 and 32) but a small hidden size, the real tokenizers (from the snapshot paths in
     `part222/pins.json` under `/mnt/e/neuron-probe/hf/hub`, tokenizer files only), run `run222.py` on 3 items through
     its last file write on the CPU, and assert: every code check passed; ROLE-all equals U; a ROLE-from-a hook
     actually changes the role token's states at layers ≥ a and not below; a TE block leaves exactly zero attention
     on the blocked key; the random control's realized perturbation is nonzero and has the stated norm; the row count
     equals the design's arm count times items, styles and claims.
4. **`part222/steps222-pilot.txt` and `part222/steps222.txt`**: job lines in `part219/steps219.txt`'s form (Windows
   paths) for the pilot (olmo2 instruct then olmo3 instruct, 12 items) and the full run (olmo2 sft, dpo, instruct, then
   olmo3 sft, dpo, instruct), each writing under `results\part222\`.

Run the tests and the smoke and paste their output into REPORT.md.
