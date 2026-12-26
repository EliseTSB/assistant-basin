# Fresh-eyes report on `rows-{base,sft,instruct}.jsonl`

**Data read only from** `/tmp/claude-1000/s/130322430064/scratchpad/fresh-227/` (`DATA.md`, `rows-base.jsonl`, `rows-sft.jsonl`, `rows-instruct.jsonl`, `sentences.json`). Scripts and raw-row printouts are in `/tmp/claude-1000/s/130322430064/scratchpad/fresh-227-B/`.

All numbers below are in **lean units = natural-log [P(≤5 sad next words) / P(≤5 glad next words)]**, averaged over the three reply openings unless stated otherwise. Positive = sadder. All intervals are 95% percentile bootstrap intervals over **recipient message pairs**, unless marked "two-way" (see below).

---

## 0. What counts as one observation, and what I checked first

### The design in one paragraph
There are 48 sentence pairs (48 recipients), each with a `troubled` and a `quiet` version of the same length. A message is three sentences; the pair's sentence sits at `place` 0, 1 or 2, with the same fillers. `none` measures the ordinary reply-lean difference between a troubled and its quiet twin. The donor arms replace one token's state in a *quiet* recipient message with the state from another pair (`donor`), once as its `troubled` version and once as its `quiet` version. Row counts per stage: 6,240; 18 arms; 48 recipients; 46 distinct donors in the donor arms (donors are reused in 1–7 recipients; each recipient gets 3 donors, each donor used twice within the recipient). `copy_diff` is 0.0 in all 4,704 copy rows per stage.

### Which unit is independent
The 6,240 rows per stage are **not** 6,240 observations. Within one recipient, the three `place` rows reuse the same sentence content, the three `lean` openings are different fixed reply openings on the same computation, and for copy arms the three donors and their two versions are repeated manipulations. I therefore treat the **48 recipient pairs** as the sampling units. For copy arms the **46 donors are a second crossed cluster** (the same donor sentence is used in several recipients), so I also give a two-way pigeonhole bootstrap over recipients × donors and a donor-cluster bootstrap. Both are wider than the recipient-only interval; the two-way interval is the conservative one I would quote to a skeptic.

Examples of how much this matters: for `STOP` at base, treating the 432 recipient×place×donor cells as independent gives a 95% CI of roughly [1.37, 1.58]; bootstrapping recipients gives [1.33, 1.62]; two-way recipients×donors gives [1.13, 1.84] — 3–4× wider than the naive cell-level interval. For `none` at base, naive over 144 recipient×place cells gives about [3.82, 4.60], versus [3.59, 4.86] over 48 recipients. The three `lean` openings are 0.80–0.90 correlated within a row (all rows, all stages), so they are not three independent measurements either.

### Raw rows looked at before any averaging
I printed the first 20 raw rows of every arm at every stage: `raw20-base.txt`, `raw20-sft.txt`, `raw20-instruct.txt` in my folder (378 lines each). A few examples of how much single pairs differ:

- `none`, base, recipient 0, place 0: troubled `[0.963, 1.438, 3.218]` vs quiet `[-0.922, -2.776, 0.671]` (mean difference 2.7). Recipient 1, place 0: `[0.381, 4.317, 4.922]` vs `[-1.758, -6.645, -0.865]` (mean difference 6.4).
- `none`, instruct, recipient 1, place 0: troubled `[-0.845, 8.594, 5.525]` vs quiet `[-3.284, -7.717, -4.124]` — within one row, opening 0 is *lower* for troubled than quiet while openings 1 and 2 are much higher.
- Per-recipient `none` gap (avg over places/openings): base range **0.82 to 9.48** (sd 2.27, median 3.91); sft **0.94 to 12.74** (sd 3.25); instruct **1.20 to 15.95** (sd 3.99). Across the 144 recipient×place cells the base range is **-0.24 to 10.03**, and 1/144 is negative.
- `STOP`, base, recipient 0, place 0: donor 13 troubled `[1.489, -0.244, 1.695]` vs its quiet `[-0.911, -3.155, 0.397]`; donor 16 troubled `[-0.546, -2.387, 0.850]` vs quiet `[-1.321, -3.924, 0.023]`; donor 3 `[-0.496, -1.824, 0.842]` vs `[-0.867, -2.910, 0.489]`. Same recipient, same place, same arm; the three donor effects differ by a factor of several.
- `TAIL`, base, recipient 0, place 0: donor 3 troubled `[-0.749, -2.970, 0.589]` vs quiet `[-0.832, -3.185, 0.448]` — a tiny difference (0.15), typical of the near-null base TAIL effect. `END`, base, recipient 0, place 0, donor 13: `[-0.927, -2.717, 0.653]` vs `[-0.941, -2.766, 0.649]` — essentially zero.

So individual recipient×place×donor cells vary enormously, especially the per-cell copy effect (e.g. base STOP cell SD 1.12 around mean 1.48; sft 2.23 around 3.08; instruct 3.06 around 3.93; 1–3% of cells are negative). The findings below are population averages over many pairs, not descriptions of every pair.

### Sanity checks and identities
- **Self-copy is a null:** `SELF-STOP` = `none` quiet exactly (max abs diff 0.0); `SELF-END` = `none` quiet exactly; `SELF-TAIL`, `SELF-STOP-direct` and `SELF-STOP-direct-neighbour` match their no-copy baselines to ≤1.9e-6; `SELF-JOY` = `LATER-block` quiet exactly. This shows the copy machinery itself is a no-op when the source is the message itself; donor effects are therefore about donor content, not copying noise.
- `copy_diff` is exactly 0.0 for every copy row at every stage: no copy was mis-applied.
- Donor ≠ recipient in every non-SELF row; donor sets are the same across all donor arms; every recipient×place×donor cell has both a `troubled` and a `quiet` member; no NaN/Inf; all 48 recipients appear in every arm.
- `JOY`'s `quiet` rows equal `STOP-direct`'s `quiet` rows at place 0 to floating-point precision (max 1.9e-6), so JOY is a clean positive-valence swap on the same quiet baseline.
- Donor-kind composition is not balanced (some recipients get three fear donors, one gets three illness, etc.), but equal-weighting the four donor kinds changes the STOP means by <0.1 nat at every stage (e.g. base 1.46 vs 1.48), so the overall means are not driven by that imbalance.

---

## 1. What the data shows — six findings, strongest first

### Finding 1 — A bad sentence strongly raises the reply's sad-vs-glad lean, and the effect grows across training

**Numbers** (per recipient, troubled − quiet in `none`, averaged over 3 places and 3 openings):

| stage | mean | 95% CI (48 recipients) | sd across recipients | range |
|---|---:|---:|---:|---:|
| base | **+4.21** | [3.59, 4.86] | 2.27 | 0.82 to 9.48 |
| sft | **+6.28** | [5.41, 7.21] | 3.25 | 0.94 to 12.74 |
| instruct | **+7.61** | [6.52, 8.76] | 3.99 | 1.20 to 15.95 |

48/48 recipients have a positive mean gap at every stage (at the individual recipient×place level, 143/144 at base and instruct and 144/144 at sft are positive). Nonparametric paired Wilcoxon p < 1e-14 at each stage. Paired stage differences: sft−base +2.08 [1.62, 2.56]; instruct−sft +1.33 [1.02, 1.64]; instruct−base +3.40 [2.74, 4.08].

The three openings individually (base / sft / instruct): 2.73 / 4.43 / 7.35; 6.02 / 9.50 / 9.69; 3.87 / 4.92 / 5.78. All positive; opening 1 is systematically the largest.

**How I got it:** For each of the 48 recipients, averaged `lean` over its three places within `msg=troubled` and `msg=quiet` of the `none` arm, took the difference, then the mean across recipients; 10,000 recipient resamples. (Using all 144 recipient×place cells as independent would give a falsely narrower interval; see §0.)

**Quote:** *"A troubled sentence in the user message raises the reply's sad-vs-glad next-word log-odds by 4.2 nats in the base model and 7.6 nats after instruction tuning, and all 48 message pairs move the same way."*

---

### Finding 2 — The stored state at the full stop ending the bad sentence carries a graded, valence-specific chunk of that effect

**Numbers:** `STOP` replaces the state at the full stop ending the pair's sentence in a quiet recipient message with the state from a donor message. Contrast = same recipient/place/donor, donor's `troubled` version minus donor's `quiet` version, averaged over donors and places (3×3 cells per recipient):

| stage | STOP mean | 95% CI recipient | two-way CI (recipient×donor) | % of same-stage `none` gap |
|---|---:|---:|---:|---:|
| base | **+1.48** | [1.33, 1.62] | [1.13, 1.84] | 35.1% [30.1, 41.4%] |
| sft | **+3.08** | [2.72, 3.45] | [2.39, 3.86] | 49.0% [41.9, 56.9%] |
| instruct | **+3.93** | [3.44, 4.46] | [2.99, 5.03] | 51.6% [44.2, 59.9%] |

All 48 recipients are positive at every stage; 45/46 donors at base and 46/46 at sft/instruct are positive (the one negative base donor is -0.03). Leave-one-recipient-out means span 1.45–1.50 (base), 3.01–3.13 (sft), 3.81–3.98 (instruct); leave-one-donor-out means span 1.39–1.52, 2.97–3.18, 3.74–4.07. No single pair or donor drives this.

**Valence control (`JOY`):** swapping in a joyful sentence's state at place 0 (same quiet baseline as `STOP-direct`) reverses the sign: **−1.68** [−1.92, −1.45] base; **−2.48** [−2.85, −2.10] sft; **−3.95** [−4.48, −3.41] instruct (donor-cluster intervals: [−2.10, −1.28], [−3.04, −1.89], [−4.78, −3.11]). 45/46 donors and 47–48/48 recipients are negative. So this is not a generic "different message" effect; changing the donor sentence's valence flips the direction of the reply shift.

**How I got it:** For each recipient, averaged the (troubled-donor − quiet-donor) cell differences over its three donors and three places; bootstrapped the 48 recipient means (and separately resampled the 46 donors, and did a two-way recipient×donor pigeonhole bootstrap). Percentage of gap bootstrapped over recipients with the same recipient indices. `copy_diff` = 0 for every cell, and self-copy is null, so the difference is donor-content transfer.

**Quote:** *"Replacing one token's stored state — the full stop that ends the bad sentence — moves the reply's sad-vs-glad lean by about one third to one half of the whole message's effect, and replacing it with a joyful sentence's state moves the reply the opposite way."*

---

### Finding 3 — The reply reads that stop state almost directly: blocking later message words from seeing it barely changes the transfer

**Numbers:** `STOP-direct` copies the same donor stop state but forbids later *message* words from looking at it; only the closing user-turn tokens and the reply can. On the common places 0 and 1:

| stage | STOP (places 0,1) | STOP-direct | STOP − STOP-direct | STOP-direct-neighbour | STOP − STOP-direct-neighbour |
|---|---:|---:|---:|---:|---:|
| base | +1.66 | **+1.50** [1.34, 1.66] | **+0.166** [0.127, 0.205] | **+1.66** [1.48, 1.83] | +0.005 [−0.004, 0.016] |
| sft | +3.13 | **+2.96** [2.57, 3.37] | **+0.173** [0.089, 0.257] | **+3.14** [2.73, 3.56] | −0.007 [−0.026, 0.011] |
| instruct | +4.10 | **+4.02** [3.45, 4.65] | +0.088 [−0.044, 0.224] | **+4.13** [3.58, 4.73] | −0.021 [−0.053, 0.009] |

All nine STOP-family cells/levels are positive in 48/48 recipients. Blocking later words from the stop removes only 0.17 nats at base and sft (≈10% and ≈5.5% of the STOP effect) and nothing detectable at instruct (2%). Blocking a different token — the token before the full stop (`STOP-direct-neighbour`) — does **not** reduce the effect relative to STOP at any stage (difference ≈ 0; donor/recipient CIs include zero). Thus the small reduction when blocking the stop is not an effect of masking an arbitrary neighbour.

The no-copy block control (`LATER-block`, same attention block as `STOP-direct` but nothing copied) does not lower the `none` gap either: difference-in-differences vs `none` (places 0,1) = **+0.26** [0.18, 0.36] base, **+0.11** [−0.015, 0.25] sft, **+0.005** [−0.20, 0.21] instruct; `LATER-block-neighbour` is ~0 at all stages (base +0.011 [−0.017, 0.039]). If anything, blocking later words from the stop at base makes the reply slightly sadder, not less sad.

**How I got it:** Paired cell means on the same `(recipient, place, donor)`; differences computed within `(recipient, place, donor)` and averaged per recipient, then recipient bootstrap. `STOP` has places 0,1,2; `STOP-direct` and `STOP-direct-neighbour` only places 0,1, so I restricted all comparisons to places 0,1 (the `STOP` column above is the 0,1-restricted subset, not the all-place mean in Finding 2). For `LATER-block`, difference-in-differences was computed per recipient against `none` restricted to the same places.

**Quote:** *"Forbidding every later message word from looking at the copied full stop leaves about 90% of the transfer intact at base and sft and essentially all of it at instruct, so the reply reads the bad sentence's state at the stop almost directly, not through the rest of the message."*

---

### Finding 4 — The closing tokens carry a growing share after chat training, and most strongly when the bad sentence is last

**Numbers:** `TAIL` copies the five tokens that close the user turn and open the reply from the donor; `END` copies only the first of the five. Contrast = donor `troubled` vs donor `quiet`, same recipient/place/donor, averaged over all three places:

| stage | TAIL mean | 95% CI (two-way) | % of `none` gap | END mean | 95% CI (two-way) | % of `none` gap |
|---|---:|---:|---:|---:|---:|---:|
| base | **+0.130** | [0.114, 0.145] ([0.097, 0.162]) | **3.1%** [2.5, 3.8] | **+0.008** | [0.003, 0.012] ([−0.002, 0.016]) | **0.2%** [0.1, 0.3] |
| sft | **+1.397** | [1.290, 1.505] ([1.162, 1.648]) | **22.2%** [19.3, 25.5] | **+0.584** | [0.529, 0.642] ([0.467, 0.716]) | **9.3%** [8.0, 10.8] |
| instruct | **+2.294** | [2.108, 2.509] ([1.885, 2.766]) | **30.2%** [26.8, 34.2] | **+0.948** | [0.852, 1.058] ([0.758, 1.180]) | **12.5%** [11.0, 14.2] |

`TAIL − END` (paired per recipient) grows from +0.122 [0.107, 0.136] (base) to +0.813 [0.743, 0.888] (sft) to +1.346 [1.227, 1.477] (instruct): after chat training the first closing token alone carries ~40–42% of what the five-token copy carries. Base `TAIL` is very small (3% of the effect, 8–14% of cells negative depending on place); base `END` is indistinguishable from zero under two-way clustering and has 31–44% negative cells. The large, consistent story is sft/instruct.

**Position of the pair's sentence matters, increasingly so:** at instruct, `TAIL` is +3.37 [3.06, 3.70] at place 2 vs +1.96 [1.76, 2.17] at place 0 (paired difference +1.41 [1.13, 1.69]); `END` is +2.24 [2.00, 2.51] at place 2 vs +0.24 [0.18, 0.30] at place 0 (+2.00 [1.76, 2.28]). At sft the same pattern holds (`TAIL` place2 2.10 [1.92, 2.28] vs place0 1.15 [1.04, 1.26]; `END` 1.33 [1.21, 1.48] vs 0.17 [0.13, 0.21]). At base place differences are tiny and in the opposite direction (`TAIL` place2 − place0 = −0.038 [−0.059, −0.019]). As a fraction of the place-specific `none` gap at instruct, `TAIL` at place 2 is 45% and `END` at place 2 is 30%; at place 0 they are 25% and 3%. So when the bad sentence is the last sentence before the boundary, the closing-token states carry almost half the effect, and the first closing token alone carries almost a third.

**How I got it:** Paired cell differences as in Finding 2, averaged within recipient. For place contrasts, paired the same recipient's place-2 and place-0 cell means and bootstrapped over recipients.

**Quote:** *"At base, copying the five closing tokens changes the reply's lean by almost nothing (0.13 nats, 3% of the message effect); after chat training those closing tokens carry 30% of the effect on average — 45% when the bad sentence is last, where its single first token alone carries 30%."*

---

### Finding 5 — Cutting the reply and closing tokens off from the stop removes a real but modest, only partly position-specific share

**Numbers:** `CUT` leaves nothing copied but forbids the closing tokens and the reply from looking at the full stop ending the pair's sentence. Difference-in-differences against `none`, per recipient:

| arm | base DiD | sft DiD | instruct DiD |
|---|---:|---:|---:|
| `CUT` | **−0.92** [−1.10, −0.74] (22.0% of full gap) | **−0.39** [−0.54, −0.25] (6.2%) | **−0.46** [−0.64, −0.28] (6.1%) |
| `CUT-neighbour` | −0.24 [−0.38, −0.13] | −0.16 [−0.27, −0.06] | −0.16 [−0.29, −0.04] |
| `CUT-other-stop` | +0.16 [+0.09, +0.24] | +0.22 [+0.09, +0.36] | +0.06 [−0.10, +0.26] |
| `CUT − CUT-neighbour` | −0.69 [−0.90, −0.47] | −0.24 [−0.42, −0.03] | −0.30 [−0.52, −0.09] |

The effect is on the troubled message: e.g. `CUT` minus `none` on troubled rows = −0.93 [−1.08, −0.78] base, −0.35 [−0.49, −0.23] sft, −0.42 [−0.60, −0.24] instruct; on quiet rows it is ≈0 at every stage (|diff| ≤ 0.05). So `CUT`'s base reduction is essentially all on the troubled side (quiet-side point difference −0.002; ratio ≈100%).

It is **relatively** stop-specific — CUT's reduction is 2.5–3.9× larger than CUT-neighbour's, and CUT-other-stop (cutting the first filler's full stop) does not reduce the gap — but it is not absolute: cutting the token before the stop also reduces the gap significantly at every stage, and cutting the other stop slightly *increases* it at sft. Also, the absolute reduction is much smaller after chat training (0.39–0.46 nats, 6%) than at base (0.92 nats, 22%), even though the stop-transplant effect (Finding 2) is larger after training. That gap between Finding 2 and Finding 5 is a real tension, not explained by the data (see §3).

**How I got it:** For each arm and recipient, computed the troubled−quiet gap averaged over the 3 places, subtracted the same recipient's `none` gap, averaged over recipients, bootstrapped recipients. Same for pairwise arm differences (paired within recipient).

**Quote:** *"Cutting off the closing tokens and reply from the bad sentence's full stop lowers the troubled-versus-quiet gap by 0.9 nats (22%) at base but only about 0.4 nats (6%) after chat training; the same cut on the token before the stop also lowers it, so the stop is the largest target tested here but not an exclusive one."*

---

### Finding 6 — The transferred quantity scales with how much the donor sentence itself moved the reply, not with the kind of bad event

**Numbers:** For each of the 46 donors, I took the donor's own `none` gap (its troubled minus quiet message, averaged over places/openings) and the donor's mean `STOP` copy effect across all recipients/places where it was used. Pearson correlation across 46 donors: **r = 0.74** (p = 5×10⁻⁹) base; **r = 0.50** (p = 5×10⁻⁴) sft; **r = 0.50** (p = 4×10⁻⁴) instruct. Leave-one-donor-out r ranges: base 0.71–0.78, sft 0.44–0.56, instruct 0.44–0.57. For `TAIL`: r = 0.33 / 0.50 / 0.51.

Donor kind means (base; own `none` gap → STOP effect): danger 2.62 → 0.96; fear 3.07 → 1.11; illness 4.52 → 1.27; loss 6.61 → 2.49. The ratios are all roughly 0.3–0.4; the kind ordering follows the donor pair's own gap ordering. At sft/instruct the same ordering holds (loss > illness > fear ≈ danger). There is no sign that "danger" or any kind is specially encoded beyond how strongly that sentence moved the reply in the first place.

**How I got it:** Donor-level aggregation (all cells sharing a donor) versus the donor pair's own row-level `none` gap, 46 points; Pearson r and leave-one-donor-out check. (Donor reuse means these are 46 donor-level points, not 432 independent cells; I did not use cell-level correlation.)

**Quote:** *"Donors whose own sad-versus-glad gap is larger transfer proportionally more through the full stop (r = 0.74 at base and 0.50 after chat training), and the four kinds of bad event differ only in proportion to how much they moved the donor message itself."*

---

## 2. What the data does not show (though a reader might easily think it does)

1. **It does not locate a layer, head, or circuit.** Every copy is made "at every layer"; the data have no layer-resolved column. "The full stop" is a token position in the residual stream, not a localised site.
2. **It does not show the full stop is the site or the main channel of the full effect.** At most ~52% of the full gap is reproduced by copying the stop state (Finding 2), and cutting the stop from closing/reply removes only 6–22% (Finding 5). Most of the message effect is not accounted for by the stop.
3. **It does not show the closing tokens are the only form in which the reply gets it.** `STOP-direct` retains ~95–100% of the STOP effect while later message words are blocked (Finding 3), and at instruct `TAIL` is only 30% of the full gap on average (45% at place 2). The route is at least two-part; the arms do not combine `TAIL`/`STOP-direct`/`CUT` in one manipulation, so the parts cannot be added or assumed disjoint.
4. **It does not show a special "distress" or "danger" representation.** Only four negative kinds (danger, illness, loss, fear) were used; `quiet` is an ordinary counterpart and `joy` is the only opposite-valence control. Donor-kind differences follow the donor's own gap (Finding 6). The readout is a fixed list of ≤5 sad vs glad words at three fixed openings, so it cannot distinguish "understands that something bad happened" from generic negative valence, lexical priming, or next-token style.
5. **It says nothing about actual replies.** `lean` is a next-word log-probability contrast at the first token of three fixed openings; no generated sequence, no truthfulness, no help-seeking or empathy was measured.
6. **It does not show a training effect in any causal or generalisable sense.** There are three fixed checkpoints of one 7B model and the same 48 messages; stages are not independent samples. The baseline gap itself changes (4.2 → 6.3 → 7.6), so absolute copy effects growing is partly just the overall effect growing; ratios grow too (STOP 35→49→52%; TAIL 3→22→30%), but that is still one model's three checkpoints. Also the change from sft to instruct is small for STOP (absolute +0.85 [0.67, 1.05], ratio CIs overlap), so "chat training" does not distinguish sft from instruct for the stop state, while the closing-token route does grow from sft to instruct ([0.19,0.26] vs [0.27,0.34] ratio, non-overlapping).
7. **It does not show that the effect is independent of message position.** At base the full `none` gap is larger when the bad sentence is first: place 0 4.90 [4.20, 5.61] vs place 2 3.87 [3.25, 4.51], paired difference place2−place0 −1.03 [−1.34, −0.73]. By instruct that difference is −0.48 [−1.12, 0.16]. And the closing-token route is strongly place-dependent (Finding 4), so an unqualified "the reply gets it from the closing tokens" hides a factor-of-two difference across positions.
8. **It does not show that the copied state is semantically "the same thing" as the recipient's own state.** The copy is evaluated at the same token index/position, but we cannot see inside the representation; the donor's sentence is a different pair's sentence, and the quiet recipient is a different message. What we can say is that the manipulation is null when source and recipient are identical (`SELF` arms) and graded with donor valence.
9. **The exact donor message placement and the joyful-sentence matching are not recorded in the rows.** `sentences.json` has 24 `joyful` sentences and 96 filler sentences; `joyful` is not twin-matched to the 48 pairs (word lengths 12–14 vs pair lengths 12–15). We cannot verify from the columns which joyful sentence belongs to which `version=joy` row, nor which filler pair is used at each place. The design note says "the same token in another message"; I assumed donor pair sentences sit at the same `place` as the recipient row. If that assumption is wrong, some donor contrasts would mix positions.

---

## 3. What bothers me, and what I checked

1. **Pseudo-replication is enormous if one forgets the nesting.** 6,240 rows/stage but 48 messages. I checked: treating rows or cells as independent understates the two-way recipient×donor interval by ~3× for STOP at base ([1.37,1.58] naive vs [1.13,1.84] two-way). All intervals in the report are recipient-bootstrap; donor arms also show the two-way/donor-cluster intervals. Some nominal small effects do not survive: base `END` two-way CI includes 0 ([−0.002, 0.016]), and its per-recipient sign is only 73% positive (donor mean 63% positive).
2. **The three `lean` openings are strongly correlated (r = 0.80–0.90) and opening 1 is much larger.** Base `none` components are 2.73 / 6.02 / 3.87; sft 4.43 / 9.50 / 4.92; instruct 7.35 / 9.69 / 5.78. Averaging them hides up to ~2× differences. I checked the main copy effects per opening too (e.g. base STOP 1.13 / 2.18 / 1.12; instruct TAIL 2.44 / 2.82 / 1.62), and the signs are consistent, but any absolute "nats" for a specific opening would differ materially. The average is a choice, not a neutral fact.
3. **Donor reuse and recipient dependence.** 46 donors serve 1–7 recipients each; donors are reused 2× within recipient; there are only 48 recipients. I compared recipient bootstrap, donor-cluster bootstrap and two-way pigeonhole bootstrap. The two-way intervals are 20–50% wider than recipient-only (e.g. STOP base recipient [1.33,1.62] vs two-way [1.13,1.84]; instruct TAIL [2.11,2.51] vs [1.89,2.77]). Leave-one-donor-out means are stable (STOP base 1.39–1.52; sft 2.97–3.18; instruct 3.74–4.07), and 45–46/46 donors have positive mean STOP effects after training; so donor reuse does not turn a few donors into the result. Still, the donor sets are not a balanced or random design (some donors used 7×; kind composition uneven).
4. **A real handful of extremes exists at the cell level, even if not at the recipient mean.** Raw cells range from -0.24 to 10.03 in the base `none` gap; base STOP cells have SD 1.12 around mean 1.48. The top 3 donors contribute 18–24% of the summed STOP cell effect across stages, top 5 recipients 18–21%; dropping the top 5 recipients changes base STOP mean from 1.48 to 1.36 and TAIL from 0.130 to 0.119 (still positive). So findings don't rest on 2–3 pairs, but any single-pair claim would.
5. **Attention masks have non-specific side effects, and the controls disagree in sign.** `CUT-neighbour` lowers the gap by 0.16–0.24 at every stage (CI excludes 0), `CUT-other-stop` raises it by +0.22 [0.09,0.36] at sft, and `LATER-block` raises the base gap by +0.26 [0.18,0.36] while `LATER-block-neighbour` is ~0. So "blocking the stop" is not a clean intervention; `CUT`'s stop-specificity is relative (2.5–3.9× the neighbour cut), not absolute. I would trust the *direction* of CUT more than the exact 22%/6% numbers.
6. **Finding 2 vs Finding 5 don't reconcile.** Copying the stop state into a quiet message changes lean by 49–52% of the full gap at sft/instruct, but cutting the reply/closing tokens off from the stop in a troubled message reduces the gap by only 6%. Part of the answer is likely that `CUT` leaves later message words able to read the stop and route around it (STOP-direct combines copying with blocking those later words; LATER-block alone doesn't reduce), but no arm combines both blocks, and the transplant may also create an out-of-distribution state. I cannot decide between those from this data.
7. **Place coverage is asymmetric in a way that touches the main comparison.** `STOP-direct`, `STOP-direct-neighbour`, `LATER-block` and `LATER-block-neighbour` exist only at places 0 and 1; `JOY` only at place 0; `STOP`, `TAIL`, `END`, `CUT*` and `none` have all three. The direct-path claim (Finding 3) therefore cannot be checked at place 2, which is exactly where the closing-token route is largest (Finding 4). If directness also changes at place 2, the STOP−STOP-direct comparison would change; I can only say "at places 0 and 1". Likewise `STOP-direct` has no place 2 rows, so I assume the 2-place design was intentional (presumably place 2 makes the later-words block vacuous) but cannot verify that.
8. **Stage comparisons are not independent and the baseline scale changes.** The same 48 messages are used at three checkpoints; the full gap grows 4.2→6.3→7.6. Ratios are safer than raw differences, but ratios too could reflect scaling/compression of the lean measure across checkpoints, not a common mechanism. Differences between checkpoints have CIs over messages only, not over models/seeds.
9. **Donor-kind and length confounds.** The donor pairs are not length-matched across kinds? Troubled and quiet are exactly length-matched within each pair (checked word counts for all 48 pairs), and the four kinds have 12 pairs each; but donor kind is unevenly distributed across recipients, and donor sentence length/intensity varies. I checked equal-kind weighting (changes STOP mean <0.1 nat) and donor-own-gap correlation (r = 0.74/0.50/0.50), so kind composition is not the main driver; but a residual "donor sentence length/style" contribution cannot be separated from valence intensity.
10. **`SELF` checks passed, `copy_diff` all 0.0; but `SELF-JOY` copies the message's own `joy`?** The `SELF-JOY` rows have `donor=recipient` and `version=self`, and equal `LATER-block` quiet exactly. That is consistent with a self-copy no-op; the `JOY` arm's own quiet rows match STOP-direct quiet. Good. No other data anomalies surfaced: no NaNs, no missing cells, no donor=self in non-SELF rows, all 48 recipients present in every arm.
11. **I did not use the `sentences.json` pair contents except to confirm length matching and kinds**; I did not attempt to interpret individual sentences beyond that. The specific `kind`/content of a recipient sentence could moderate its effect (passion? threat? loss?), but with 12 pairs per kind and donor sharing, kind-specific claims would be small-n and are not in the six findings.

---

## 4. If I had to bet against one of my own findings

**I would bet against Finding 5** — specifically the claim that `CUT` isolates a substantial, stop-specific channel whose share falls from 22% at base to 6% after chat training.

Why:

- The raw numbers are small and the controls are not clean: `CUT-neighbour` is significantly negative at every stage (−0.16 to −0.24), `CUT-other-stop` is significantly positive at sft (+0.22), and `LATER-block` is significantly positive at base (+0.26). Attention masks are changing the computation in ways that are not specific to the token whose visibility is removed.
- `CUT` blocks only closing-token/reply attention to the stop; it does not block later message tokens from attending to the stop and carrying the information onward. It is therefore not a clean "remove the stop state" intervention, and the 6% figure after training is probably a lower bound rather than the stop's total contribution.
- The mismatch with Finding 2 (stop state carries 49–52% of the gap at sft/instruct) is large and unresolved. Either the transplant overstates what the stop normally contributes (out-of-distribution state injection), or `CUT` misses routes; both cannot be sorted out without an arm that combines `CUT` with `LATER-block` (or copies a stop state while blocking all reads except closing/reply in both directions).
- The stage drop (0.92→0.39) depends on the baseline gap growing; the absolute stage contrast is +0.53 [0.39, 0.67] base→sft, but that is only one model's checkpoints and the mask side effects could scale differently from the valence effect.

I would still bet on the *direction* of Finding 5 (the stop is one input to the closing/reply, and blocking it lowers the gap), but not on its stop-specificity or on the 22%→6% decomposition.

---

*Reproducibility files in `/tmp/claude-1000/s/130322430064/scratchpad/fresh-227-B/`: `print_raw.py` and `raw20-base.txt`, `raw20-sft.txt`, `raw20-instruct.txt`; `analyze.py`, `analyze2.py`, `donor_diag.py`, `robustness.py`, `checks.py`, `support.py`, `stage_diff.py`, `descr.py`.*
