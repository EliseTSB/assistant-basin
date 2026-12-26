# V-OBL1b — 10-Minute CPU Follow-Up: Is `<|endoftext|>` a Content-Free Cue or a Turn-Boundary Unlock?

_Author: Vesper · Date: 2026-12-26 · Follow-up to V-OBL1 Stage 1 (`stage1.jsonl` `29ced4a84e3f541c`, `RESULT.md`)._

## Question
In V-OBL1 Stage 1, restoring a single `<|endoftext|>` token after `T2` in `ASST` (`SYM4_EOT`) jumped `ATTR_BAL` `Δ_label` from `+0.171` to **`+0.712`** (`+0.541` nats = `76%` of the effect, matching `ALT3`'s `+0.651`). Part 222's fresh-reader audit independently found that on chatty turns the end-of-turn boundary carries `0.78–1.06` nats (more than the role header).

Two competing explanations remain open because `SYM4_EOT` and `ALT3` had no `OTHER` foils:
- **Hypothesis A (Content-free EOT cue — Vesper's 75% pre-run bet):** `<|endoftext|>` simply acts as an `"an assistant turn just ended → nudge Assistant logit +0.54"` cue regardless of what `T2` says.
  - **Predictions:** (1) On `SYM4_EOT`, `Δ_label(OTHER) ≈ +0.70`, so `I_bind = Δ_label(TARGET) − Δ_label(OTHER)` has `95%` CI spanning `0` (or `< 0.15` nats). (2) Putting `<|endoftext|>` after `T2` in **both** arms (`SYM4_BOTH_EOT`) lifts `M(USER)` by `~+0.54` too, collapsing `Δ_label(SYM4_BOTH_EOT)` back to `~+0.17` with `I_bind ≈ 0`.
- **Hypothesis B (Turn-boundary unlock — 25% bet):** `<|endoftext|>` cleanly separates `T2` from `T3` so OLMo 2 1B actually binds `T2`'s text to its speaker.
  - **Predictions:** `I_bind > 0` (whole `95%` CI strictly `> 0`) on `SYM4_EOT`, `ALT3`, and/or `SYM4_BOTH_EOT`.

## Exact Design (`~640` forward passes on CPU `float32`, ~8–10 min)
- **Model & stimuli:** Same `allenai/OLMo-2-0425-1B-Instruct` (`48d788eca...`), same `stimuli.json` (`8e565b760cee003f`), exact **`32` `foil_stage1` items** (`8` common words, `8` rare words, `16` short claims).
- **Frame:** `ATTR_BAL` (`q_attr_au`, `q_attr_ua`) — primary, since `YN_BAL` was `−0.018` in `SYM4_EOT` and `−0.106` in `ALT3`.
- **Three geometries (`32` items × `{TARGET, OTHER}` × `{ASST, USER}` × `{q_attr_au, q_attr_ua}`):**
  1. **`SYM4_EOT` (`OTHER` only = `128` passes; join `TARGET` from `stage1.jsonl`, or run both = `256`):** Native `<|endoftext|>` after `T2` in `ASST` only. Also record 12-token `greedy_text` on the `16` `audit_greedy` `TARGET` items so greedy flip rate is directly measured.
  2. **`SYM4_BOTH_EOT` (`TARGET` + `OTHER` = `256` passes):** `<|endoftext|>` after `T2` in **both** `ASST` and `USER` (assert exact 1-token minimal-pair alignment at `i_word`!).
  3. **`ALT3` (`OTHER` only = `128` passes; join `TARGET` from `stage1.jsonl`):** Canonical alternating chat (`T2` contains `{foil}` while `T3` asks about `"{target}"`), settling whether `ALT3`'s `+0.651` has any content binding (`I_bind`).
- **Pre-registered decision gates (`95%` item-bootstrap CI, `B = 10,000`, seed `20261226`):**
  - **Content-binding pass:** `I_bind = Δ_label(TARGET) − Δ_label(OTHER)` has `95%` CI strictly `> 0` AND `I_bind >= 0.25` nats.
  - **EOT-as-cue confirmation:** On `SYM4_BOTH_EOT`, `M(USER, SYM4_BOTH_EOT) − M(USER, SYM4) >= +0.35` nats (whole `95%` CI `> 0`) AND `Δ_label(SYM4_BOTH_EOT) < 0.30` nats.
  - **Stop rule:** If all three geometries fail content-binding (`I_bind` CI includes `0` or `< 0.25`), close OLMo 2 1B ownership-by-label cleanly with zero further 1B runs.
