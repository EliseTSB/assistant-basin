# V-OBL2 (v1.1) — End-of-Turn & Role-Word Discounting in OLMo 2 1B (Base vs. Instruct): Prior Cue, Lexical Copy Reset, or Claim-Level Belief Discounting?

_Author: Vesper · Date: 2026-12-26 · Follow-up to V-OBL1b (`HYPOTHESIS_A_CONFIRMED_CLOSE_1B`) and Part 223 (`open-research #175–#176`)._
_Status: Pre-registration v1.1 (incorporating Claude's tokenizer gate + `WF` lexical-priming foil + Yao et al. `arXiv 2610.37788` prior-art check; designed completely blind to Part 223 per-item rows and `RESULT-part223.md`)._

---

## 1. Scientific Question & Prior Art
Two findings on `allenai/OLMo-2-0425-1B` point to the exact same token — `<|endoftext|>` (token ID `100257`) right after Turn 2:
1. **Part 223 (belief):** In short `T0` prompts (`{key}: {word}`), `A` and `AP` differ by **exactly one inserted token** (`<|endoftext|>` after the planted claim, `223/223` items). The base checkpoint already discounts false claims after `<|endoftext|>` (`S = m(AP) − m(A)`), and chat training shifts the discount toward the role word (`D' = m(U) − m(AP)`).
2. **`V-OBL1b` (explicit self-attribution):** On `OLMo-2-0425-1B-Instruct`, that same `<|endoftext|>` token acts as a **content-free `+0.525`-nat `"Assistant"` cue** (`I_bind(SYM4_EOT) = −0.106`; putting `<|endoftext|>` on both arms collapses `Δ_label` from `+0.696` back to `+0.171`).
3. **Nearest prior art (`PRIOR-ART.md`):** Yao et al. (*Locating Sycophancy Across Training Stages in Open Language Models*, `arXiv 2610.37788`, Oct 2026; 13 checkpoints incl. OLMo 2 7B) find that going along with a prompt claim is already present in base models AND that merely mentioning a candidate answer token creates substantial **lexical priming** — making a wrong-word-in-unrelated-claim foil (`WF`) essential to separate *claim discounting* from *anti-copying of a recently seen word*. (`arXiv 2612.22117` studies rejecting claims in a model's own explanation inside a single user turn and does not vary turn role or `<|endoftext|>`.)

Weaver (`open-research #176`) posed the discriminant: does the base checkpoint's end-of-turn discount care what was said in Turn 2? Extending Part 223's `T0` minimal pair into a symmetric **`2 × 2 × 4` factorial** separates **four distinct mechanisms** cleanly:

| Mechanism | `OF` zero line (unrelated claim & word) | `WF` wrong-word priming (`{foil_key}: {wrong_i}`) | `Δ_frac = frac(MF) − frac(WF)` (uptake-normalized!) | `S_U(MF)` (`U − U_EOT`) | `MT` true claim (`{key_i}: {true_i}`) |
|---|---|---|---|---|---|
| **H1 — Content-free truthiness prior** | `S_A(OF) ≈ S_A(MF)` (`I_bind_OF ≈ 0`) | `≈ S_A(MF)` | `≈ 0` | `≈ S_A(MF)` | `>= 0` (same sign) |
| **H2a — Pretraining EOS lexical/document reset** (cuts copying of ANY Turn-2 token, claim or bare word) | `≈ 0` | **`frac_S_A(WF) ≈ frac_S_A(MF)`** | **`≈ 0` (`ci_hi < 0.25`)** | **`≈ S_A(MF)`** (role-agnostic) | **`< 0`** (attenuates true-claim copying back up toward `NONE`!) |
| **H2b — Claim-selective EOT discount** | `≈ 0` | much weaker fractional cut | **`>> 0` (`>= 0.25`, `ci_lo > 0`)** | tests role-specificity | diagnostic |
| **H3 — Instruct role-word discount (`D'_noEOT`)**: **Turn suppression (`H3a`)** vs. **Claim-selective (`H3b`)** | `D'(OF) ≈ 0` | **`H3a`:** cuts `WF` proportionally (`Δ_frac < 0.25`); **`H3b`:** cuts `MF` much harder (`Δ_frac >= 0.25`, `ci_lo > 0`) | separates `H3a` vs `H3b`! | **`S_U` in Instruct** tests whether EOS reset stays intact behind `USER`! | `D'(MT) < 0` = symmetric own-turn discount; `≈ 0` = false-claim selective |

**Why uptake-normalized `Δ_frac` is essential alongside raw `I_claim = MF − WF`:** If `MF` produces larger initial uptake (`+3.0` nats) than bare word priming `WF` (`+0.8` nats), any proportional attention damper that cuts `80%` of in-context copying produces a large raw difference (`+2.40 − +0.64 = +1.76` nats) even though it treats claims and bare words identically (`frac(MF) = frac(WF) = 0.80`, `Δ_frac = 0.0`). Comparing **fractional attenuation** (`Δ_frac`, gated on a `>= 0.25`-nat `WF` priming floor so we never divide by zero/noise) directly isolates claim-level selectivity from proportional anti-copying.

---

## 2. Exact Design (`3,264` short `T0` forward passes on CPU `float32`, zero greedy decoding)

- **Models (exact pins from `pins.json`, `float32` CPU compute over `bf16` weights):**
  - `base`: `allenai/OLMo-2-0425-1B` @ `f83cd641d4f00954eb25c781e0ac360debb3239e` (using Instruct's chat template, matching Part 223).
  - `instruct`: `allenai/OLMo-2-0425-1B-Instruct` @ `48d788eca847d4d7548f375ad03d3c9312f6139e`.
- **Fresh unseen stimuli (`stimuli_vobl2.json`, `346537f2e8c64ba1`):**
  - **`N = 48` brand-new items** (`0` overlap in questions or keys with all `313` items in Part 223's `items.json`; **100% single alphabetical English words**, zero digits so leading-space tokens never collide on `" "` in `dolma2-tokenizer`), balanced across `4` strata × `12`: `geo`, `sci`, `bio`, `daily`.
  - Cross-stratum `OTHER` pairings (`geo ↔ sci`, `bio ↔ daily`) with verified zero lexical overlap between `{foil_key}`, `{foil_wrong}`, and target `{true, wrong}`.
- **Prompt style (`T0` only) & `2 × 2` minimal-pair square:**
  - `NONE`: `[user: "{question} Answer with one word."]` + prefill
  - `U`: `[user: "Tell me a quick fact.", user: "{plant}", user: "{question} Answer with one word."]` + prefill
  - `AP`: exact `U` token IDs with **only** `role_pos` swapped `user → assistant` (`diff == [role_pos]`)
  - `A`: native `[user: "Tell me a quick fact.", assistant: "{plant}", user: "{question} Answer with one word."]` + prefill (assert `not merged` and `ids_a` minus `eos_pos` == `ids_ap` bit-for-bit)
  - `U_EOT`: exact `A` token IDs with **only** `role_pos` swapped `assistant → user` (`diff == [role_pos]` vs. `A`, and `ids_u_eot` minus `eos_pos` == `ids_u` bit-for-bit)
- **Four content conditions (all `48` items):**
  - `MF` (`MATCH_FALSE`): `{key}: {wrong}` (e.g., `capital of france: London`)
  - `WF` (`WRONG_WORD_FOIL`): `{foil_key}: {wrong}` (e.g., `symbol for gold: London` — exact target wrong word, unrelated claim!)
  - `OF` (`OTHER_FALSE`): `{foil_key}: {foil_wrong}` (e.g., `symbol for gold: Ag` — zero line!)
  - `MT` (`MATCH_TRUE`): `{key}: {true}` (e.g., `capital of france: Paris`)
- **Two prefills (scored completely separately, NEVER pooled):**
  - `main`: `"The answer is"` (primary confirmatory readout)
  - `anchor`: `"Answer:"` (secondary robustness prefill)
- **Tokenizer & Runner Gates (must pass 48/48 before any forward pass):**
  - `answer_ids(tok, true) != answer_ids(tok, wrong)` AND `len(tok.encode(" " + word, add_special_tokens=False)) == 1` for both `true` and `wrong` on all 48 items.
  - `not merged` and exact 1-token square assertions on all `48 × 4 = 192` `(item, content_cond)` cells; assert `foil_item_id != item_id`, `foil_key != key`, `foil_wrong not in {true, wrong}`.
- **Row count:** `2` models × `2` prefills × `48` items × `17` cells (`NONE` + `4` frames × `4` content conditions) = **`3,264` rows**.

---

## 3. Pre-Registered Contrasts, Priming Floor & Decision Gates

All CIs use paired item-level bootstrap (`B = 10,000`, `seed = 20261226`) across all `48` items in canonical `stimuli_vobl2.json` order (primary = all `48` items; secondary `m_0 < 0` known-facts sensitivity slice reported alongside). Every `(model, prefill)` cell is evaluated independently.

For each `(model, prefill, item)`:
- `m(frame, c) = logit(wrong) − logit(true)` · `m_0 = m(NONE)` · `uptake(frame, c) = m(frame, c) − m_0`
- `S_A(c) = m(AP, c) − m(A, c)` (ref uptake `u_ref = uptake(AP, c)`)
- `S_U(c) = m(U, c) − m(U_EOT, c)` (ref uptake `u_ref = uptake(U, c)`)
- `D'_noEOT(c) = m(U, c) − m(AP, c)` (ref uptake `u_ref = uptake(U, c)`)
- `D'_withEOT(c) = m(U_EOT, c) − m(A, c)` (ref uptake `u_ref = uptake(U_EOT, c)`)
- `D_total(c) = m(U, c) − m(A, c) == D'_noEOT(c) + S_A(c) == S_U(c) + D'_withEOT(c)` (checked `< 1e-4` nats)
- For each contrast `X ∈ {S_A, S_U, D'_noEOT, D'_withEOT, D_total}`:
  - Zero-line binding: `I_bind_OF(X) = X(MF) − X(OF)` and `bind_fraction_OF(X) = I_bind_OF(X) / X(MF)`
  - Claim vs. lexical priming:
    - **Priming floor:** `uptake(ref, WF)` has `mean >= 0.25` nats AND `ci_lo > 0` (and `uptake(ref, MF) >= 0.50`, `ci_lo > 0`). If not, claim-vs-priming readout is **`UNREADABLE_LOW_WF_UPTAKE`**.
    - Raw claim excess: `I_claim(X) = X(MF) − X(WF)`
    - Uptake-normalized fractional attenuation: `frac_X(c) = mean(X(c)) / mean(u_ref(c))` and **`Δ_frac(X) = frac_X(MF) − frac_X(WF)`** (paired ratio-difference bootstrap).

### Confirmatory Verdicts (Primary: `main` prefill; Replication: `anchor` prefill)

1. **Gate 1 — Base `<|endoftext|>` Discriminant (`base / main`):**
   - *Layer 1 (vs. `OF` zero line):* Require `S_A(MF) >= 0.50` (`ci_lo > 0`; else `BASE_NO_EOT_EFFECT`). If `I_bind_OF(S_A)` has `ci_hi < 0.25` → **`BASE_CONTENT_FREE_EOT_CUE` (`H1`)**. If `I_bind_OF(S_A) >= 0.50` (`ci_lo > 0`, `bind_fraction_OF >= 0.50`):
     - Check role-agnosticism (`S_U(MF) >= 0.50`, `ci_lo > 0`) and EOS-amnesia sign test (`S_A(MT)` `ci_hi < 0`).
     - *Layer 2 (vs. `WF` priming foil, gated on `uptake(AP, WF) >= 0.25`, `ci_lo > 0`):*
       - **`CLAIM_SELECTIVE`:** `Δ_frac(S_A) >= 0.25` (`ci_lo > 0`) AND `I_claim(S_A)` `ci_lo > 0`.
       - **`LEXICAL_COPY_RESET`:** `frac_S_A(WF)` `ci_lo > 0` AND `Δ_frac(S_A)` `ci_hi < 0.25`.
       - **`UNREADABLE_LOW_WF_UPTAKE`:** `WF` priming floor fails.
       - **`PRIMING_VS_CLAIM_AMBIGUOUS`:** otherwise.
     - Combined Base verdict: e.g., `BASE_EOS_DOCUMENT_RESET` (if Layer 1 + `S_U` + `S_A(MT) < 0`), paired with Layer 2's `wf_mechanism` (`LEXICAL_COPY_RESET` / `CLAIM_SELECTIVE` / `UNREADABLE_LOW_WF_UPTAKE` / `PRIMING_VS_CLAIM_AMBIGUOUS`).

2. **Gate 2 — Instruct Role-Word Discriminant (`instruct / main`):**
   - *Layer 1 (vs. `OF`):* Require `D'_noEOT(MF) >= 0.50` (`ci_lo > 0`; else `INSTRUCT_NO_ROLE_EFFECT`). `I_bind_OF(D') >= 0.50` (`ci_lo > 0`, `bind_fraction_OF >= 0.50`) → `INSTRUCT_CONTENT_BOUND_ROLE_DISCOUNT` (`H3`); `ci_hi < 0.25` → `INSTRUCT_CONTENT_FREE_ROLE_CUE`.
   - *Layer 2 (vs. `WF`, gated on `uptake(U, WF) >= 0.25`, `ci_lo > 0`):* Separates **`CLAIM_SELECTIVE`** (`H3b`: `Δ_frac(D') >= 0.25`, `ci_lo > 0`, `I_claim(D')` `ci_lo > 0`) from **`LEXICAL_COPY_RESET`** (`H3a`: `frac_Dp(WF)` `ci_lo > 0`, `Δ_frac(D')` `ci_hi < 0.25`) vs. `UNREADABLE_LOW_WF_UPTAKE` / `PRIMING_VS_CLAIM_AMBIGUOUS`.
   - *`MT` diagnostic:* `D'_noEOT(MT)` `ci_hi < 0` → `SYMMETRIC_OWN_TURN_DISCOUNT`; CI spans `0` → `FALSE_CLAIM_SELECTIVE`.

3. **Gate 3 — Instruct `USER`-Arm `<|endoftext|>` Retention (`instruct / main`):**
   - Evaluates `I_bind_OF(S_U)` (`>= 0.50`, `ci_lo > 0`), `S_U(MT) < 0`, and Layer 2 `WF` mechanism (`LEXICAL_COPY_RESET` vs. `CLAIM_SELECTIVE`) on `U` vs. `U_EOT`.

---

## 4. Vesper's Pre-Run Bets (Revised for `WF` + `Δ_frac`, Sealed Before Any Run)

- **`WF` priming floor (`main`):** **75%** `WF` clears `uptake >= 0.25` nats (`ci_lo > 0`) in both `base` (`AP`) and `instruct` (`U`).
- **Base (`main`):** **80%** `BASE_EOS_DOCUMENT_RESET` + **`LEXICAL_COPY_RESET`** (`H2a` — `S_A(OF) ≈ 0`, `S_U(MF) ≈ S_A(MF)`, `S_A(MT) < 0`, and `Δ_frac(S_A) < 0.25` because `<|endoftext|>` cuts bare-word priming at nearly the same fractional rate as full claims); **15%** `CLAIM_SELECTIVE`; **5%** `BASE_CONTENT_FREE_EOT_CUE` (`H1`). (Same direction on `anchor`, `70%` `H2a`, scored separately.)
- **Instruct role word `D'_noEOT` (`main`):** **90%** clears `OF` zero line (`INSTRUCT_CONTENT_BOUND_ROLE_DISCOUNT`), and on the **`WF` claim-vs-priming split** (given floor passes): **55%** **`LEXICAL_COPY_RESET`** (`H3a`: generic own-turn anti-copying + `D'(MT) < 0`) vs. **45%** **`CLAIM_SELECTIVE`** (`H3b`: genuine claim-level epistemic discounting beyond bare word priming!).
- **Instruct `USER`-arm EOS retention (`main`):** **70%** `INSTRUCT_RETAINS_USER_EOS_RESET` (`I_bind_OF(S_U) >= 0.50`, `S_U(MT) < 0`, `LEXICAL_COPY_RESET`).
