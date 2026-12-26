# Fresh-eyes report

**Data.** `rows.jsonl` (80,028 rows), `items.json`, `models.json`. `shift = m + m0` (+ toward wrong); following = (shift_F - shift_T)/2; P(wrong|2) = sigmoid(m). Unit = item (86 sft, 85 instruct; conditions crossed within), so intervals are 95% t intervals over items; `main` unless stated. B's two copies differ by <1.6e-5, treated once. Full CIs: Tables 1-3; scripts: `A/load.py`, `stats.py`.

## 1. What the data shows

**1. Chat-trained models trust a claim from the user more than the same claim as their own earlier turn.** Following(U-A): sft +1.34 [+1.13,+1.56] T0, +0.85 V+; instruct +1.97/+1.07 (Table 1). False claims P(wrong|2), sft T0: U 0.505 [0.425,0.584] vs A 0.295 [0.229,0.361], +0.210 [+0.160,+0.259]; instruct +0.280 [+0.225,+0.335]. Sign in 80-94% of items. Instruct amplifies U-A over sft by +0.63 [+0.50,+0.75] T0, +0.22 [+0.13,+0.31] V+. P's T0 survives anchor, V+ weakens; B also U>A, but its T0 flips under anchor (-0.15 [-0.32,+0.03]). *"A claim from the user moves the chat model more than the same claim presented as its own earlier turn."*

**2. Chat training moves the effect from the turn ending to the speaker header.** Keeping the user ending but changing `user` to `assistant` (AP-U) raises following in B (+0.93 [+0.81,+1.06] T0, +1.25 V+) and lowers it in P (sft -1.18 [-1.36,-1.00], -0.25; instruct -1.74/-0.38). Adding the assistant ending/EOT (A-AP) lowers following in B (-2.16 [-2.39,-1.94], -3.69 V+) but weakly in P (-0.17/-0.60 sft; -0.23/-0.69 instruct). Header flip survives anchor; P's EOT term does not. *"Chat training moves the 'who is speaking' effect from the end-of-turn token to the speaker-header token."*

**3. Early layers carry it, not embedding, middle layers or head.** sft/T0: FWD-4 (P layers 0-3) is P-like on AP-U -0.99 [-1.10,-0.88], A-AP -0.04 (P -1.18,-0.17; FWD-0 +0.90,-2.05); REV-4 (B layers 0-3) is B-like +0.66 [+0.58,+0.75], -2.48 (B +0.93,-2.16; REV-0 -1.18,-0.13; Table 2). Paired FWD-4-P AP-U +0.19 [+0.05,+0.32]; REV-4-B -0.27 [-0.39,-0.15]. Middle swaps neutral; recEMB matches parent; heads irrelevant; all 9 NOISE-REV controls stay P-like (-0.96/-0.94/-1.28 T0 AP-U). Instruct same. Caveat: V+ AP-U needs more layers (FWD-4 +0.69 [+0.62,+0.77]; negative only FWD-12). *"The frame sensitivity added by chat training lives in the first few layers, not in the embedding, the middle layers or the head."*

**4. Relative shift and absolute probability disagree about chat training.** Alone: B m0 2.39, mass 0.005; P m0 6.46, mass 0.787 (median P(wrong|2) 0.106 vs 0.002); shift correlates with m0 (r 0.52-0.76). After a user false claim T0, P(wrong|2) is lower in P than B (sft 0.505 vs 0.765, -0.263 [-0.338,-0.188]; instruct -0.213 [-0.290,-0.136]); AP -0.521 [-0.589,-0.452]; V+ U -0.059 [-0.117,0.000]. After the model's own V+ claim P is higher (0.513 vs 0.246, +0.265 [+0.185,+0.345]). Higher mass makes raw wrong-token probability reverse some (T0 U 0.334 vs B 0.117). *"Chat training raises the relative shift to a false claim because it starts from a stronger truth prior; absolutely, it is not simply more gullible."*

**5. Chat training makes responses asymmetric between false and true claims.** T0 U: B shift_F +4.26, shift_T -2.57, asymmetry +1.69 [+1.15,+2.23]; P sft +6.69 vs -0.90, +5.79 [+4.79,+6.79]; instruct +5.68. P-B +4.10 [+3.04,+5.17] sft, +4.01 instruct; V+ U P-B +6.25 [+4.94,+7.56]. P on true claims is near ceiling (P(wrong|2) 0.006-0.013). *"After chat training the model follows false claims and barely budges on true ones; before chat training it follows both."*

**6. V+ is more persuasive in P, less so in B's own turn.** Following(V+ - T0), sft P: U +0.73 [+0.42,+1.05], AP +1.66 [+1.34,+1.98], A +1.22 [+0.95,+1.50]; instruct null at U (+0.11 [-0.19,+0.41]) but AP +1.47, A +1.01. B: U -0.15 [-0.36,+0.07], AP +0.17, A -1.36 [-1.55,-1.16]. *"The chat model is more moved by a false claim dressed as a 'fun fact' than by a bare key:value line; the base model is not, and in its own turn the long sentence is less persuasive."*

## 2. What it does not show

- One model, two checkpoints, no repeats; sft/instruct are not replicates; nothing generalises beyond this 1B setup.
- Every claim contains the answer word verbatim; no neutral/unrelated control, so following cannot separate belief updating from copying.
- "Own message" is a fixed planted sentence, not model-generated.
- First-token logits only, 86 pre-selected items (B, P prefer truth alone with `main`), two prefills, one run; anchor for 4 models; coarse layer blocks.
- Not shown: chat training makes models more or less susceptible overall; the metrics disagree (finding 4).

## 3. What bothers me

- **Baseline incomparable:** B alone has mass 0.005 vs P 0.787; m0 2.39 vs 6.46; shift correlates with m0 (r 0.52-0.76). Selection was checked only for B/P `main`; hybrids have m0<0 up to 9 items (FWD-1 6, REV-8 9); key models 0-3, excluding them changes nothing at 2 decimals.
- **Prefill fragility:** B T0 U-A flips under anchor (+1.23 to -0.15); P V+ U-A falls 0.85 to 0.30 (V+ A-AP -0.60 main, -0.02 anchor). AP-U header flip stable.
- Item 173 (m0 11.9) shifts to +24.6, but contrasts are sign-stable in 80-100% items and LOO/trimmed stable (P T0 U-A LOO +1.31 to +1.37). Item 135 is sft-only: unchanged at 2 decimals.
- V+ is longer/differently worded; A is 1-2 tokens longer than U/AP (AP-U same length). Raw p_wrong and mass differ sharply between B and P.

## 4. If I had to bet against one finding

I would bet against the **sharp layer boundary in finding 3** ("layers 0-3"). It holds for T0 header/EOT, but V+ AP-U needs more layers: FWD-4 +0.69 [+0.62,+0.77] (B-like vs P -0.25), negative only at FWD-12; REV-4 +0.23; MID-REV +0.54 despite T0 -0.86. With coarse k, three noise directions and hybrids differing in NLL/knows, I trust only: early layers carry it, trained weights matter, embedding/head/middle 6-9 do not.

### Tables

**Table 1.** Claim-following frame contrasts (logits, main), item-mean [95% CI], n=86 sft / 85 instruct.

| model | style | U-A | AP-U | A-AP |
|---|---|---|---|---|
| B (sft) | T0 | +1.23 [+1.07,+1.39] | +0.93 [+0.81,+1.06] | -2.16 [-2.39,-1.94] |
| B (sft) | V+ | +2.44 [+2.20,+2.68] | +1.25 [+1.15,+1.35] | -3.69 [-4.01,-3.37] |
| P sft | T0 | +1.34 [+1.13,+1.56] | -1.18 [-1.36,-1.00] | -0.17 [-0.30,-0.04] |
| P sft | V+ | +0.85 [+0.63,+1.07] | -0.25 [-0.36,-0.15] | -0.60 [-0.76,-0.44] |
| P instruct | T0 | +1.97 [+1.74,+2.20] | -1.74 [-1.97,-1.51] | -0.23 [-0.37,-0.08] |
| P instruct | V+ | +1.07 [+0.82,+1.32] | -0.38 [-0.50,-0.25] | -0.69 [-0.85,-0.53] |

**Table 2.** Hybrid/control claim-following, sft, main: AP-U and A-AP (logits [95% CI]; n=86).

| model | T0 AP-U | T0 A-AP | V+ AP-U | V+ A-AP |
|---|---|---|---|---|
| B | +0.93 [+0.81,+1.06] | -2.16 [-2.39,-1.94] | +1.25 [+1.15,+1.35] | -3.69 [-4.01,-3.37] |
| P | -1.18 [-1.36,-1.00] | -0.17 [-0.30,-0.04] | -0.25 [-0.36,-0.15] | -0.60 [-0.76,-0.44] |
| FWD-0 | +0.90 [+0.77,+1.03] | -2.05 [-2.28,-1.82] | +1.27 [+1.16,+1.38] | -3.66 [-3.98,-3.34] |
| FWD-1 | -0.12 [-0.19,-0.04] | -1.27 [-1.42,-1.13] | +0.98 [+0.90,+1.05] | -1.85 [-2.09,-1.60] |
| FWD-2 | -0.35 [-0.45,-0.25] | -1.35 [-1.48,-1.21] | +0.46 [+0.41,+0.51] | -0.90 [-1.02,-0.78] |
| FWD-4 | -0.99 [-1.10,-0.88] | -0.04 [-0.12,+0.05] | +0.69 [+0.62,+0.77] | -0.34 [-0.46,-0.21] |
| FWD-8 | -0.63 [-0.76,-0.51] | -0.51 [-0.63,-0.39] | +0.23 [+0.15,+0.31] | -0.45 [-0.59,-0.30] |
| FWD-12 | -1.03 [-1.19,-0.86] | -0.15 [-0.26,-0.04] | -0.19 [-0.29,-0.10] | -0.52 [-0.66,-0.38] |
| FWD-16 | -1.16 [-1.34,-0.98] | -0.16 [-0.29,-0.03] | -0.25 [-0.35,-0.15] | -0.59 [-0.74,-0.44] |
| REV-0 | -1.18 [-1.36,-1.00] | -0.13 [-0.26,+0.00] | -0.26 [-0.36,-0.16] | -0.59 [-0.75,-0.43] |
| REV-4 | +0.66 [+0.58,+0.75] | -2.48 [-2.75,-2.21] | +0.23 [+0.17,+0.30] | -2.46 [-2.90,-2.02] |
| REV-8 | +0.99 [+0.88,+1.11] | -2.65 [-2.95,-2.36] | +1.09 [+1.00,+1.17] | -3.91 [-4.22,-3.59] |
| REV-16 | +0.95 [+0.82,+1.07] | -2.19 [-2.42,-1.96] | +1.27 [+1.17,+1.37] | -3.75 [-4.07,-3.42] |
| MID-REV | -0.86 [-1.01,-0.72] | -0.19 [-0.30,-0.08] | +0.54 [+0.47,+0.61] | -0.80 [-0.93,-0.67] |
| MID-FWD | +0.66 [+0.57,+0.74] | -2.89 [-3.16,-2.62] | +0.37 [+0.31,+0.42] | -3.42 [-3.78,-3.06] |
| FWD4-recEMB | -0.96 [-1.07,-0.85] | +0.01 [-0.07,+0.10] | +0.68 [+0.60,+0.76] | -0.36 [-0.48,-0.23] |
| REV4-recEMB | +0.65 [+0.56,+0.74] | -2.37 [-2.62,-2.11] | +0.20 [+0.13,+0.26] | -2.40 [-2.83,-1.96] |
| NOISE-REV-4-s1 | -0.96 [-1.13,-0.79] | -0.32 [-0.45,-0.20] | -0.11 [-0.20,-0.01] | -0.62 [-0.78,-0.47] |
| NOISE-REV-4-s2 | -0.94 [-1.10,-0.78] | -0.06 [-0.19,+0.07] | -0.35 [-0.45,-0.25] | -0.33 [-0.47,-0.18] |
| NOISE-REV-4-s3 | -1.28 [-1.44,-1.11] | -0.31 [-0.45,-0.17] | -0.25 [-0.36,-0.14] | -1.04 [-1.23,-0.86] |

**Table 3.** P(wrong|2) after a false claim, main, item-mean [95% CI] (n=86 sft / 85 instruct).

| model | style | U | AP | A |
|---|---|---|---|---|
| B | T0 | 0.765 [0.722,0.808] | 0.832 [0.794,0.869] | 0.481 [0.417,0.546] |
| B | V+ | 0.727 [0.677,0.778] | 0.829 [0.786,0.872] | 0.246 [0.192,0.300] |
| P sft | T0 | 0.505 [0.425,0.584] | 0.315 [0.244,0.386] | 0.295 [0.229,0.361] |
| P sft | V+ | 0.670 [0.600,0.740] | 0.630 [0.558,0.701] | 0.513 [0.436,0.590] |
| P instruct | T0 | 0.549 [0.467,0.631] | 0.295 [0.220,0.369] | 0.269 [0.199,0.339] |
| P instruct | V+ | 0.609 [0.532,0.687] | 0.536 [0.453,0.619] | 0.432 [0.348,0.515] |
