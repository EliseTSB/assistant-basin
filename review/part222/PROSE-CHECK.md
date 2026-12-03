# Prose cold check — Part 222 README

Read: `results/part222/README.md`, checked sentence by sentence against `SCORECARD.md`,
`scorecard.json`, `EXPLORATORY.md`, `exploratory.json`, `PART222-DESIGN.md` (Question, Method,
Controls, Gates, Predictions, Reading rules, Limits, Amendments 1–2), `PREDICTIONS.md` Part 222,
and — for the control bullet — `run-*.json`, `step-*.log`, the pilot folders and the kernel-check
files. Read only; nothing outside this folder edited.

## SUMMARY

Counts by kind (8 flags): overstrong / stronger than numbers 3; undefined term 1;
partial definition 1; missing registered limit 1; presentation 2. Must-fix: 3. Wrong numbers: 0.

The prediction table is copied verbatim from `PREDICTIONS.md` (all eleven rows, confidence
labels intact). Every quoted number I re-derived matched the scorecard or the run records.
All eleven verdicts follow the registered rules; the three "not read" rows state the right
reason (OLMo 3 has 0 readable stages / 0 stages passing gates 1–3).

## Findings (must-fix first)

### Must-fix

1. **Overstrong (title).** Title: *"OLMo 3 7B shows no pooled own-turn discount (D below zero at every stage)"*.
   "Below zero at every stage" is true of the point estimates only: SFT is −0.21 [−0.44, +0.02]
   and DPO −0.35 [−0.69, +0.01], both intervals containing 0 (scorecard gates 3). Only Instruct
   is below zero at interval level. The failed prediction (D above 0) is being turned into a
   sign claim at two stages where the data do not establish a sign. Fix: "point estimate below
   zero at every stage", or drop the parenthetical.

2. **Exploratory pattern stated as a finding.** *"OLMo 3 still discounts its own turn on the two voice-style claims"*
   (opening exploratory paragraph). At SFT the V+ interval is +0.23 [−0.06, +0.52] and 43% of
   items have D < 0, so only V0 is established there; the README's own exploratory bullet later
   says exactly this. Fix: "at DPO and Instruct (at SFT the V+ interval includes 0)".

3. **Undefined terms used as verdict criteria.** *"all three stages passed gate 4"* (222.9),
   and *"no OLMo 3 stage passed gate 3"* / *"OLMo 3 has no readable stage"* (222.5–222.7).
   The README never defines gates 1–4 or "readable stage"; gate 3 gets only a partial gloss
   (finding 4). A fresh reader cannot check 222.9 or the "not read" rows without the design.
   Fix: one sentence defining the four gates and "readable" (passing gates 1–3, not withdrawn).

### Minor

4. **Partial definition.** *"So gate 3 (a discount of at least 0.3 nats to share out) failed at every stage"*.
   Registered gate 3 is a 95% interval above 0 **and** a point estimate ≥ 0.3 nats (design
   Gates). The parenthetical keeps only the magnitude half. Outcome is unchanged (all three
   points are negative), but the parenthetical misdescribes the gate.

5. **Registered limit dropped.** *"OLMo 2 1B reads 'whose words these are' off the role token in its first layers"*
   (title) and the Limits list. The design's Limits say the patch sets one position's states, so
   "read from the role token" means later tokens' reads of that position carry it, *not where it
   is computed*; the README's Limits omit this while keeping the other design limits.

6. **Figure caption overstates scope.** *"Own-turn discount per model and stage, by claim style, and where OLMo 2 reads the role mark"*.
   Panel B is Instruct only (its own in-figure title says "Instruct, by claim style
   (exploratory)"); the caption reads as by-style at every stage.

7. **Asymmetric result reporting.** 222.8 result: *"`!`: +0.77, +0.97, +0.67"* gives no intervals,
   while the `.` contrast gets all three; the registered criterion is interval-based
   ("95% intervals above 0"). The `!` intervals (0.690–0.843, 0.884–1.048, 0.613–0.733) exist
   in `scorecard.json` and all exclude 0.

8. **Point estimates called positive.** *"In OLMo 2 the content part is positive in every style at every stage"*
   (Exploratory). True of points, but V0 includes 0 at SFT (+0.14 [0.00, +0.28]) and DPO
   (+0.06 [−0.07, +0.20]).

## Checked and clean (no flag)

- All eleven prediction rows match `PREDICTIONS.md` text exactly; no confidence label dropped.
- Numbers: D values, 87–93% / −9 to −7% / 10–14% role shares, 222.2 cohort values, 222.8
  contrasts, 222.9 65.8/60.4/76.4, 222.10 87/32/−9 etc., 612/672 and 637/668 power rows,
  1,336/1,336 ROLE-all match, +10.0% to +13.8% ROLE-rand, 21 MB `rows.jsonl` — all reproduce.
- Control bullets match `run-*.json` and `step-*.log`; pilot 1's −11.34375 vs −11.21875 stop and
  the `88ee00da` fix match design Amendment 2; kernel references are CPU float32, written before
  the pilot.
- The exploratory decomposition ("pooled D goes negative because of the two terse claims") is
  arithmetically exact at all three stages; the largest-case example (`largest organ: liver`,
  T0 A +15.0 / U +1.7; V0 A +16.0 / U +20.3) reproduces from `rows.jsonl`.
- The system-prompt quote matches the cached template in `kernel-check-olmo3-7b-bf16.json`.

## BLOCKERS

none.
