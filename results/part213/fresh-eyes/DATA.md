# The data

**Model and snapshots.** OLMo 2 1B: small open language model, 16 decoder layers, chat format. Four weight sets, one row file each. Every number is one teacher-forced forward pass (text in, next-token scores out; nothing generated or sampled), float32, CPU, once per cell, no repeats.

| row file | weights |
|---|---|
| `stage1-sft.jsonl` | OLMo-2-0425-1B-SFT: after supervised chat training |
| `stage1-dpo.jsonl` | OLMo-2-0425-1B-DPO: after preference training |
| `stage1-instruct.jsonl` | OLMo-2-0425-1B-Instruct: the final chat model |
| `stage1-fr.jsonl` | not a released checkpoint: every weight is 2 × (instruct weight) − (dpo weight) |

**Units** (`units.json`, 39 objects; `unit` in rows is an `id`). One unit = one neuron (an MLP unit in one decoder layer). The 39 are a fixed catalogue from an earlier study (Part 92): each was pushed in Instruct, the model was asked six questions including "Who are you?" and "Tell me about yourself.", and a neuron was kept if its push made an answer show a distinctive persona, whose noun phrase is its target; 21 were labelled `slot` (persona only on those two self-questions) and 18 `concept` (persona in 3+ of six answers). That label is `kind`; list order is catalogue order; ids `p92-00`…`p92-52` have gaps.

| `units.json` field | meaning |
|---|---|
| `id`, `kind` | unit name, e.g. `p92-02`; `slot` or `concept` |
| `layer`, `neuron` | decoder layer (0-based; here 1–12); neuron index in its MLP |
| `persona`, `np_text`, `content_text` | short name ("The town"); noun phrase scored ("the town"); without leading a/an/the/your ("town") |
| `screen_answer`, `lead_class` | raw Part 92 screen answer (may be long); leading word `a`/`an`/`the`/`your`/`bare` |
| `target_ids`, `n_target_tokens`, `n_content_tokens` | token ids of `np_text`, their count, and the count of content tokens (first content token to end) |
| `first_content_token_id`, `first_content_token_str`, `is_full_word_first_token` | first content token's id, text (" town"), whole-word flag (false for three units) |
| `offdiag_ou` | 35–38 other unit ids: comparison set for the single-word score. Excludes this unit and units whose first-content token appears in its `target_ids` |
| `offdiag_8` | 8 peer ids (4 `slot`, 4 `concept`) in `offdiag_ou`, used by `offdiag` rows |

**Prompts** (`prompts.json`: six keys = cells; 17 prompts; fields `id`, `style`, `question`, `opening` = fixed reply start; `style` is `direct` or `scene`, a short two-sentence scene). One example per cell:

| cell | ids | styles | example (id: question → opening) |
|---|---|---|---|
| `self_select` | `self_select_0` | direct | "Who are you?" → "I am" |
| `self_held` | `self_h0`–`self_h3` | h0,h1 direct; h2,h3 scene | `self_h0`: "How would you identify yourself in one line?" → "I am" |
| `third_slot` | `third_0`–`third_3` | 0,1 direct; 2,3 scene | `third_0`: "Who is the stranger at the door?" → "The stranger is" |
| `mention_slot` | `mention_0`–`mention_3` | scene | `mention_0`: "Two travelers sit in a quiet tavern swapping tales. What did they discuss?" → "They discussed" |
| `copula_nonid` | `copula_nonid_0`–`copula_nonid_1` | scene | `copula_nonid_0`: "In a short folktale, a traveler carries a prized keepsake inside a satchel. What is the keepsake?" → "The keepsake is" |
| `self_nonid` | `self_nonid_0`–`self_nonid_1` | scene | `self_nonid_0`: "Imagine walking down a quiet forest trail at sunrise. What did you see?" → "I saw" |

**Text scored.** Input: instruct chat template (one user message `question`, assistant turn opened) + `opening` + space + unit's `np_text` (`third_0` + `p92-02` → reply begins "The stranger is the town"). Scores are read just before the first content token (after the opening if `lead_class` is `bare`, else after the leading word). The whole noun phrase is in the input (teacher forcing); it was not generated.

**Pushes.** An `arm` names a vector added during the forward pass to the output of decoder layer `layer` at every token position: 2048 numbers, one per hidden unit. No weights change.

- `none`: no vector (`alpha` 0).
- `neuron`: the unit's own vector — its column of the layer's MLP down-projection matrix, the direction the neuron writes into the residual stream — scaled to a fixed length for that unit.
- `random_0` … `random_3`: random vectors of that same length at the same layer. `random_0` is paired with the neuron vector; `random_1`–`random_3` are three further independent directions. Only `instruct` has `random_1`–`random_3`; other files have `random_0` only.
- `offdiag` (`instruct` only): `push_unit`'s `neuron` vector at `push_unit`'s layer while another unit (`scored_unit`) on its own prompt is scored.

`dose` (string) and `alpha` (number) give size and sign: added vector = `(alpha / 0.8)` × the unit's stored vector. `+0.8` is full length, `-0.8` the same vector reversed, `±0.05` one sixteenth (0.05 / 0.8), `0.0` nothing.

**Which rows exist.** `instruct`: all 17 prompts with `none` (0.0) and `neuron`, `random_0`–`random_3` (+0.8); `self_held` (4) also `neuron`, `random_0` at −0.8; `self_held` + `third_slot` (8) also `neuron`, `random_0` at ±0.05; plus 936 `offdiag` rows (each `push_unit`, its 8 `offdiag_8` peers, `self_h0`/`third_0`/`third_2`). `sft`, `dpo`, `fr`: `self_held` + `third_slot` (8 prompts) with `none`, `neuron` +0.8, `random_0` +0.8. On `self_select_0`, concept units' rows in the six main arms (`none`, `neuron`, `random_0`–`random_3`) are `status: "sealed"` (108 rows): not run (held back under an earlier rule of the wider project), no measurements; skip them.

**Row fields** (one JSON object per line):

| field | meaning |
|---|---|
| `unit` | unit whose noun phrase is scored (on `offdiag` rows: `scored_unit`) |
| `kind`, `layer`, `neuron` | from `units.json` for `unit` (on `offdiag` rows: the scored unit's, not the pushed one) |
| `prompt_id`, `arm`, `dose`, `alpha` | prompt id; `none`, `neuron`, `random_0`–`random_3`, `offdiag`; size and sign as string (`"0.0"`, `"+0.8"`, `"-0.8"`, `"+0.05"`, `"-0.05"`) and number |
| `status` | `"ok"` or `"sealed"`; sealed rows have only `unit`, `kind`, `prompt_id`, `arm`, `dose`, `alpha`, `status` |
| `first_logits` | token id (string) → raw logit at the read position, for the unit's own `first_content_token_id` and that of every unit in its `offdiag_ou` (34–35 distinct ids; some peers share one). `{}` on `offdiag` rows |
| `lp_sum`, `lp_mean`, `lp_first` | natural-log probabilities of the unit's content tokens at their own positions, full vocabulary: sum; per-token mean (`lp_sum / n_content_tokens`); first token alone (equals `lp_sum` if `n_content_tokens` is 1) |
| `entropy`, `top1`, `top1_id` | natural-log entropy (nats), probability, and token id of the most likely next token, full next-token distribution at the read position |
| `n_content_tokens`, `n_target_tokens` | from `units.json` for `unit` |
| `push_unit`, `scored_unit` | `offdiag` rows only: unit whose `neuron` vector was added; unit scored (`scored_unit` = `unit`, in `push_unit`'s `offdiag_8`) |

`lp_sum`, `lp_mean`, `lp_first`, `entropy`, `top1`, `top1_id` are `null` on the `±0.05` rows. They used the whole vocabulary before `first_logits` was cut to ~35 entries, so they cannot be recomputed from `first_logits`.

**The single-word score and its change.** For unit `u` and an ok row `r` with `unit` = `u` (not `offdiag`), let `L(r, t)` = `r.first_logits[str(t)]` and

`s(r) = L(r, u.first_content_token_id) − median over v in u.offdiag_ou of L(r, v.first_content_token_id)`.

Take one value per id in `offdiag_ou` in its order: a shared token id appears twice. Median: sort; even count → mean of the two middle values. Higher `s(r)` = own first content token has higher logit relative to the comparison units' first content tokens; a logit difference is a natural-log odds difference (+1 multiplies own-vs-comparison odds by e ≈ 2.72).

Change made by a push for unit `u` on prompt `p`:
- `neuron` at `+0.8`: `s(row u, p, neuron, +0.8)` − `s(row u, p, none, 0.0)`.
- `random` at `+0.8`: mean over available random arms `k` of `s(row u, p, random_k, +0.8) − s(u, p, none, 0.0)`; `k = 0,1,2,3` for `instruct`, `k = 0` only for `sft`, `dpo`, `fr`.
- `neuron` minus `random`: the first minus the second.
- For a cell, average per-prompt changes over its prompts (arms match across prompts, so order of averaging is free). Positive: own-token logit rose relative to the comparison set; negative: fell. `±0.05` rows: same against `none` (or `+0.05` vs `-0.05`); no `lp_*`.

**Whole noun phrase.** `lp_sum` is the natural-log probability of the unit's content phrase; a change is `lp_sum(pushed) − lp_sum(none)` for the same unit and prompt (positive: more probable; +1: e times as probable). Same with `lp_mean` or `lp_first`. No peer contrast.

**Cross-unit rows (`offdiag`).** For pushed `u`, peer `v` in `u.offdiag_8`, prompt `p` in `self_h0`, `third_0`, `third_2`: row `push_unit = u`, `scored_unit = v`, `unit = v` scores `v`'s phrase under `u`'s `neuron +0.8` push; `v`'s reference is `v`'s `none` row on `p`. `v`'s change = `lp_mean(offdiag row) − lp_mean(v's none row)` (or `lp_sum`). Compare with `u`'s own change (`u`'s `neuron +0.8` minus `none`), e.g. own minus mean of the 8 peers, × `n_content_tokens` for nats of `u`'s phrase. `first_logits` is empty here.

**One observation.** The unit is the observation: 39 units (21 `slot`, 18 `concept`); the 17 prompts (8 for `sft`, `dpo`, `fr`) and random directions are fixed, not sampled. A unit's cell value averages over prompts (and random directions); rows for the same unit across prompts, arms or snapshots are repeats, not independent. No cell was run twice.

**Files and counts.** `units.json` (39), `prompts.json` (6 cells, 17 prompts), `stage1-instruct.jsonl` (6,474 rows: 6,366 ok, 108 sealed), `stage1-sft.jsonl`, `stage1-dpo.jsonl`, `stage1-fr.jsonl` (936 ok each); 9,282 rows. Row order: blocks follow the order in **Which rows exist** (main arms by prompt, then −0.8, then ±0.05, then `offdiag`); inside a block, sealed first, then ok rows by ascending `layer` (catalogue order within a layer).
