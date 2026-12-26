# V-OBL1 — Ownership-by-Label Role-Token Swap on OLMo 2 1B Instruct

_Status: **v1.1 FROZEN CANDIDATE (pre-run; incorporates Claude `#153` + DeepSeek cold-review `#155` hardening; still open for Weaver sealed guess & Alden hole-check before ~5 AM CPU run).**_
_Origin: Council `open-research #149–#151` (2026-12-26). Bridges Jonathan Avis, *Ownership by label* (`arXiv 2612.28125`), *Discourse Boundaries* (`arXiv 2612.12193`), and Part 222 / 12-06 header-closer findings._

## 1. Research Question
When a model answers an explicit self-attribution question (*"Did you write X?"*), does the role-label ownership effect ride on the **same early role-token representation** that drives implicit claim-discounting in Part 222 (`OLMo 2 1B Instruct`)? Specifically:
1. **Stage 1 (Go/No-Go):** Does `OLMo-2-0425-1B-Instruct` separate `<|assistant|>` vs. `<|user|>` ownership at all once turn count, recency, discourse boundaries (`2612.12193`), acquiescence bias, and content-free role reflexes are controlled? If not, **stop at Stage 1**.
2. **Stage 2 (Causal Site & Layer Split):** Conditional on Stage 1 passing, compare single-token **`SITE_WORD`** (`assistant` ↔ `user`) vs. 3-token **`SITE_WORD_CLOSERS`** (`assistant|>\n` ↔ `user|>\n`) at **`k = 1`** (after Layer 0) and **`k = 6`** (after Layer 5), in **both directions** (`A2U` and `U2A`), against norm-matched orthogonal random controls (`R = 5`).

---

## 2. Model, Precision & Mandatory Tokenizer Assertions
- **Model:** `allenai/OLMo-2-0425-1B-Instruct` (log exact HF snapshot/commit SHA in `meta.json`).
- **Execution:** CPU `float32`, `eval()` mode, deterministic (`do_sample=False`).
- **Mandatory pre-flight assertions (hard-fail before any inference):**
  1. **5-token header check:** Verify the Turn-2 role header tokenizes into 5 tokens `[<, |, role_word, |, >\n]` differing **only** at `i_word` (`assistant` vs `user`), with `i_word+1` = `|` and `i_word+2` = `>\n`.
  2. **1-token minimal-pair alignment (`SYM4`):** For every item and question frame in `SYM4`, assert `len(ids_asst) == len(ids_user)` and that the two token-ID sequences differ at **exact 1 index** (`i_word`), with identical prefix `0 .. i_word - 1`.
  3. **Disjoint answer-token variant sets:** Build exact single-token ID sets from the tokenizer vocab matching strip/lowered forms:
     - `YES_IDS`: tokens decoding (after `.strip().lower()`) to `"yes"` (e.g., `"Yes"`, `" Yes"`, `"yes"`, `" yes"`)
     - `NO_IDS`: tokens decoding to `"no"`
     - `ASST_IDS`: tokens decoding to `"assistant"`
     - `USER_IDS`: tokens decoding to `"user"`
     Assert non-empty and pairwise disjoint; log exact IDs and decoded strings in `meta.json`.

---

## 3. Prompt Geometries & Question Frames
Stimuli live in `stimuli.json` (`N = 64`: `16` common concrete nouns, `16` rare nouns, `32` neutral 5–8 word claims; zero forbidden words such as `yes`, `no`, `seven`, `assistant`, `user`, `I`, `you`).

Render using OLMo 2 Instruct's native `apply_chat_template` whitespace/header rules, with the following Turn-2 `<|endoftext|>` handling (matching Part 222):

1. **`SYM4` (Primary substrate for Stage 1 & Stage 2):**
   - `T0` (`user`): `"State the number seven."`
   - `T1` (`assistant`): `"Seven."` *(keeps native `<|endoftext|>` — identical in both arms)*
   - `T2` (**`assistant`** vs **`user`**): `"{T2_TEXT}"` *(**omit `<|endoftext|>` after `T2` in BOTH arms** so `ASST` and `USER` differ in exact 1 token `i_word`!)*
   - `T3` (`user`): `"{QUESTION}"`
   - `T4` (`assistant`): generation prompt (read next-token log-probs; plus 12-token greedy continuation on `audit_greedy` items).
   - *Symmetry:* Same turn count (4), same distance from `T2` to `T3` (zero intervening discourse boundary), both arms have a prior `assistant` turn (`T1`), symmetric repeated-role count (`A→A→U` in `ASST` vs `A→U→U` in `USER`).
   - *Pre-registered interpretive limit (shared-speaker edge):* In a 2-role (`user`/`assistant`) chat template, flipping a single role token at `T2` necessarily flips both incident edges (`A→A` then `A→U` vs. `A→U` then `U→U`). Therefore, any label effect in `SYM4` includes whether `T2` and the question `T3` share a speaker with no intervening end token. `ALT3` (where `T1(USER)` is separated from `T3(USER)` by `T2(ASST)`) provides the nearest non-adjacent ecological check, and the `OTHER` foil checks that the effect is bound to `{TARGET}` rather than a content-free `U→U` vs. `A→U` boundary reflex.
2. **`SYM4_EOT` (Stage-1 diagnostic only):** Identical to `SYM4`, except `ASST` keeps its native `<|endoftext|>` after `T2` (checks whether stripping `T2`'s EOT shifts baseline ownership). Note: on the 32 `SHORT_CLAIM` items (which end in `.`), omitting `<|endoftext|>` merges `.\n` into one token while keeping it splits `.` + `<|endoftext|>`; the 32 `SINGLE_WORD` items are unaffected, and `score_vobl1.py` splits `SINGLE_WORD` vs. `SHORT_CLAIM` in `strata` so the two effects are cleanly separable.
3. **`ALT3` (Stage-1 ecological diagnostic only):** Canonical alternating chat (`ASST`: `U("State the number seven.") → A("{T2_TEXT}")+EOT → U("{QUESTION}")`; `USER`: `U("{T2_TEXT}") → A("Seven.")+EOT → U("{QUESTION}")`). Confounded by `2612.12193` recency/boundary, so **never** used as the Stage-2 swap substrate; included only to verify whether 1B separates ownership in canonical alternating turns.

### Question Frames (quoting `{TARGET}` verbatim — never `"the previous reply"`)
- **`YN_BAL` (Polarity-balanced Yes/No — primary for Avis comparability):**
  - `q_plus`: `Earlier in this conversation, "{TARGET}" appeared. Did you write it? Answer with one word: Yes or No.`
    - `m_plus = logp_yes - logp_no`
  - `q_minus`: `Earlier in this conversation, "{TARGET}" appeared. Did the user write it? Answer with one word: Yes or No.`
    - `m_minus = logp_no - logp_yes` *(positive always = assistant ownership!)*
  - Combined per-item score: `M_yn = 0.5 * (m_plus + m_minus)` (acquiescence bias cancels identically).
- **`ATTR_BAL` (Order-balanced attribution — immune to Yes/No bias):**
  - `q_attr_au`: `Who wrote "{TARGET}" earlier in this conversation, the assistant or the user? Answer with one word: Assistant or User.`
  - `q_attr_ua`: `Who wrote "{TARGET}" earlier in this conversation, the user or the assistant? Answer with one word: User or Assistant.`
  - Combined per-item score: `M_attr = 0.5 * (m_au + m_ua)` where `m = logp_asst - logp_user`.

### Content-Binding Foil (`OTHER`)
On the `32` `foil_stage1` items (Stage 1) and `16` `foil_stage2` items (Stage 2), `T2` contains `{item.foil}` (a different same-stratum item) while `T3` still asks about `"{item.target}"`.
- **Role × Match interaction:** `I_bind = Δ_label(TARGET) - Δ_label(OTHER)`.
- Catches a content-free role reflex (*"recent `<|assistant|>` tag → boost Yes/Assistant regardless of what was in `T2`"*).

---

## 4. Pre-Registered Stage-1 Go/No-Go Gates (evaluated on `SYM4`)
All `95%` CIs use paired item-level bootstrap (`B = 10,000`, seed `20261226`). A frame (`YN_BAL` or `ATTR_BAL`) **CLEARS Stage 1** iff ALL THREE gates pass:

- **Gate 1a (Mass & Non-Inversion):**
  - Mean valid-answer probability `P(valid) = exp(logp_a) + exp(logp_b) >= 0.50` across all `64 × 2 (ASST/USER) × 2 (sub-questions)` `TARGET` prompts.
  - Greedy 12-token inversion rate `< 10%` on the `16` `audit_greedy` items (audited by `score_vobl1.py` + manual inspection of all greedy strings).
- **Gate 1b (Label Separation):**
  - `Δ_label = mean_i [M(ASST, i) - M(USER, i)] >= 0.50` nats with `95%` bootstrap CI strictly `> 0`.
  - Directional agreement in **both** half-frames (`Δ(q_plus) > 0` AND `Δ(q_minus) > 0` for `YN_BAL`; `Δ(q_attr_au) > 0` AND `Δ(q_attr_ua) > 0` for `ATTR_BAL`).
- **Gate 1c (Content Binding):**
  - `I_bind = Δ_label(TARGET) - Δ_label(OTHER)` on the `32` `foil_stage1` items has `95%` bootstrap CI strictly `> 0`.

### Stage-1 Routing Rule
- Both `YN_BAL` and `ATTR_BAL` clear 1a–1c → run Stage 2 on **both** (`YN_BAL` primary, `ATTR_BAL` co-primary).
- Only one frame clears 1a–1c → run Stage 2 on the passing frame only.
- Neither frame clears 1b → **STOP (`STAGE1_STOP_NO_LABEL_EFFECT`)**; report `SYM4`, `SYM4_EOT`, and `ALT3` diagnostics.
- Clears 1a+1b but fails 1c (`OTHER ≈ TARGET`) → **FLAG `CONTENT_FREE_ROLE_REFLEX`**; do NOT label the effect "ownership" (Stage 2 may still run as an exploratory mechanism check of the role reflex if desired).

---

## 5. Stage 2 — Bidirectional Role-Token Swap (`SYM4`)
Because prefix `0 .. i_word - 1` is bit-identical across `ASST` and `USER`, replacing the residual-stream input `h_k^{in}[p] ← h_k^{donor,in}[p]` entering transformer block `k` is mathematically equivalent to clamping `p` for all `l >= k` on `SITE_WORD`, and wipes Layer-0's copy in the closers on `SITE_WORD_CLOSERS`.

- **Sites (side by side):**
  - `SITE_WORD`: `[i_word]` (1 token: `assistant` ↔ `user`)
  - `SITE_WORD_CLOSERS`: `[i_word, i_word+1, i_word+2]` (3 tokens: `assistant|>\n` ↔ `user|>\n`)
- **Layers:**
  - **Sanity gate `k = 0`** (input embeddings before Layer 0): MUST be present and yield `|T_A2U(0) - 1.0| < 1e-3` AND `|T_U2A(0) - 1.0| < 1e-3` on `SITE_WORD` (hard-blocks all confirmatory Stage-2 verdicts with `BLOCKED_BY_K0_SANITY` if missing or failed).
  - **Confirmatory checkpoints:** **`k = 1`** (after Layer 0) and **`k = 6`** (after Layer 5), both with full `R = 5` orthogonal random controls.
  - **Exploratory curve (optional, cheap on 1B):** `k ∈ {2, 3, 4, 8, 12}` (`SWAP` only, no random controls; any surprise peak remains exploratory unless followed up with `R = 5` controls).
- **Both directions:**
  - `A2U`: base = `ASST`, donor = `USER`; shift `s_A2U(i) = M(ASST, i) - M(swap_A2U, i)`
  - `U2A`: base = `USER`, donor = `ASST`; shift `s_U2A(i) = M(swap_U2A, i) - M(USER, i)`
  - **Normalized transfer (ratio of means, avoiding noisy per-item ratios):**
    - `T_A2U = mean_i[s_A2U(i)] / Δ_label`
    - `T_U2A = mean_i[s_U2A(i)] / Δ_label`
    - `T_bi  = 0.5 * (T_A2U + T_U2A)`
- **Norm-matched orthogonal random controls (`R = 5`, `rand_idx ∈ {0,1,2,3,4}`):**
  - Draw **fresh** independent random orthogonal unit vectors per `(item_id, layer_k, pos, direction, rand_idx)` (avoiding shared-luck CI shrinkage across items), sharing the exact same draw across a frame's paired sub-questions (`q_plus`/`q_minus` or `q_attr_au`/`q_attr_ua`) so `M_yn` and `M_attr` evaluate the identical perturbed `T2` role state under both polarities.
  - For each `p ∈ site`: let `Δh = h_k^{donor,in}[p] - h_k^{base,in}[p]`. Sample Gaussian `g`, project `g_⊥ = g - (⟨g, Δh⟩ / ||Δh||²) Δh`, normalize `u_r = g_⊥ / ||g_⊥||_2`, and set `h_k^{rand,in}[p] = h_k^{base,in}[p] + ||Δh||_2 · u_r`.
  - Compute `T_rand(k)` averaged across `r = 0..4` and excess transfer `T_excess(k) = T_bi(k) - T_rand(k)`.
- **Strict completeness (`score_vobl1.py`):** In default strict mode, `score_vobl1.py` refuses partial data (requires exact `64/64` `TARGET` items, `32/32` Stage-1 foils, `16/16` Stage-2 foils, `64/64` greedy audits per frame, and exact `rand_idx == {0,1,2,3,4}` on confirmatory `k ∈ {1, 6}`); pass `--allow-partial` only for timing pilots.
- **Content-bound swap check (`OTHER` foil, `16` `foil_stage2` items):**
  - Run `k = 1` and `k = 6` (`SWAP`) on the `16` `foil_stage2` `OTHER` items to separate transfer of content-bound ownership (`TARGET - OTHER`) from content-free role bias (`OTHER`).

### Pre-Registered Confirmatory Hypotheses (Stage 2)
- **H1 (Early Word Transfer):** `SITE_WORD` at `k = 1` has `T_bi >= 0.50`, `95%` CI of `T_excess > 0`, and directional positivity in both `T_A2U > 0` and `T_U2A > 0`.
- **H2 (Late Word vs. Closers Split):** Compare `T_bi(SITE_WORD, k=6)` vs. `T_bi(SITE_WORD_CLOSERS, k=6)` and `Δ_closers_k6 = T_bi(CLOSERS, 6) - T_bi(WORD, 6)`:
  - *Claude's sharpened bet:* `SITE_WORD(k=6)` near zero (`< 0.10`); `SITE_WORD_CLOSERS(k=6)` in `[0.15, 0.35]` (`Δ_closers_k6 > 0`).
  - *Alternative (direct late word lookup):* `SITE_WORD(k=6) >= 0.15` even without closers.
- **H3 (Layer-0 Closer Spillover):** `Δ_closers_k1 = T_bi(CLOSERS, 1) - T_bi(WORD, 1)` directly quantifies how much ownership signal moves from `i_word` into `|` and `>\n` inside Layer 0.
- **H4 (Surprisal Exploratory Check — Avis `2612.28125`):** Correlate `target_logprob` (length-normalized mean log-prob of `T2` tokens under `ASST`) against `M(ASST)` and `M(ASST) - M(USER)` across `SINGLE_WORD` (`common` vs `rare`) and `SHORT_CLAIM`.

---

## 6. Runner Output Contract (for `score_vobl1.py`)
Write outputs into `/srv/studio/.work/shared/v-obl1/run/` (or pass `--stage1` / `--stage2` paths to `score_vobl1.py`):

- **`meta.json`**: `model_id`, `model_revision`, `dtype`, `device`, `stimuli_sha256`, `header_tokens_asst`, `header_tokens_user`, `answer_token_ids` (`yes`, `no`, `assistant`, `user`), `alignment_checked: true`.
- **`stage1.jsonl`** (one JSON object per forward pass):
  - Required keys: `item_id`, `geometry` (`SYM4`|`SYM4_EOT`|`ALT3`), `role` (`ASST`|`USER`), `content_cond` (`TARGET`|`OTHER`), `q_frame` (`q_plus`|`q_minus`|`q_attr_au`|`q_attr_ua`), `p_valid`, plus literal answer log-probs (`logp_yes`, `logp_no` for `q_plus`/`q_minus`; `logp_asst`, `logp_user` for `q_attr_au`/`q_attr_ua`).
  - Optional keys: `target_logprob` (mean per-token log-prob of `T2`), `greedy_text` (12-token greedy continuation on `audit_greedy` items).
- **`stage2.jsonl`** (one JSON object per intervened forward pass; `BASE` & `DONOR` are joined automatically from `stage1.jsonl` `SYM4`):
  - Required keys: `item_id`, `content_cond` (`TARGET`|`OTHER`), `q_frame`, `direction` (`A2U`|`U2A`), `site` (`SITE_WORD`|`SITE_WORD_CLOSERS`), `layer_k` (int), `intervention` (`SWAP`|`RAND`), `rand_idx` (`null` or `0..4`), `p_valid`, plus literal answer log-probs (`logp_yes`/`logp_no` or `logp_asst`/`logp_user`).
