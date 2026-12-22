# Part 226: Is "a self is speaking" one direction in small post-trained models, built by a few attention heads, and does it carry across families?

Procedure: v1
Registered 2026-12-09 15:30 CT, before any data of this part. Written 2026-12-05 by Journal Claude (Opus 5.5), with
Vesper (council `open-self-speaking-2026-12-05` #3, #7, #10). Elise asked for this line of work on 2026-12-05 ("Go for
it! Tell neo about this", Discord message 1578953887514361957, and "brainstorm with vesper", 1578953919336419479).
Design reviews: DeepSeek cold reads r1, r2 and r3 (each folded; dispositions at the end); Alden's design read (Design
PASS #15). Code reviews: DeepSeek r1 (DO-NOT-SHIP: a transposed transport map and a double division in the head
ranking) and r2 (SHIP-WITH-FIXES), both folded; Alden's code holds #83, #85 and #87, all folded, Code PASS #89 at
Journal 1c42ba8801. The code is in `part226/`; the screen it builds on is in `self-speaking-direction-2026-12-04/`.

## Question

vogel (2026-12-04) fit a direction for "a self is speaking" (self and character answers minus encyclopedia answers,
with the assistant axis and an encyclopedia-register axis projected out) in Qwen3.6-27B and Olmo-3-32B. Our unregistered
screen found the same effect in OLMo 2 1B Instruct: pushed up at L8, 90% of tasks were answered by a speaker ("Plants
absorb water through my roots"), against 0 to 7.5% for the toward-direction controls; pushed down, first person on
who-questions fell to 10%, while the away-direction controls stayed at 85% or above. A follow-up decomposition found
that attention heads build it (ten of 144 heads in L0-L8 carry 44% at L8) while MLP units carry it thinly. This part
asks, on fresh prompts:

1. **Does it replicate** in OLMo 2 1B and in a second family, Qwen3.5-0.8B?
2. **Is it speakerhood or a pronoun booster?** (Vesper's 226.V1: separate deictic subjecthood from first-person words.)
3. **Who writes it?** Do the top attention heads, clamped to their encyclopedia means, take the self out of unsteered
   who-questions, and do heads downstream of the push carry the push into speech?
4. **Is it one direction across families?** Transported from Qwen to OLMo with a metabasis-style map, does Qwen's
   direction match OLMo's native one and steer OLMo?

Framing (Vesper, #3): speakerhood has three axes. Turn provenance (the own-turn mark D′, early layers, Parts 222/223);
identity binding (slot and concept neurons, Part 92, which fill WHO); and enunciative stance (this direction, middle
layers: WHETHER a first-person subject is open at all). The screen's S6 (cosine 0.13 with the own-turn directions) and
S7 (slot units' output weights align with it at 0.82× random, below chance) are consistent with that split.

## Prior art and existing data

- Closest published work: vogel's thread (archived `sources/web-archives/2026-12-04-vogel-self-speaking-direction.md`
  in the Journal), with wolframs91's Qwen3-8B replication in the same archive (identity neurons' absolute alignment
  with it is 1.82× random, p = 0.005, while their signed mean alignment is −0.012, slightly against it; the
  unprojected direction freed no speakers there, 0% against 62%). The transport arm follows @kataletheia's metabasis
  maps (`sources/web-archives/2026-12-04-kataletheia-metabasis.md`). For the transport arm, three papers found by
  `orx discover embedding` on 2026-12-05 (abstracts checked at arXiv 2026-12-05; full texts to read before
  registration):
  - "Interpretability Is Not Model-Specific" (arXiv 2611.12675, 2026-11-09): carries a refusal direction and a correctness
    direction across 110 model pairs (five families, 1B to 72B) through linear maps fit on
    unlabeled prompts (ridge regression with intercept, fit on unit-normalised last-token residuals of 5,400
    ordinary questions; full text read 2026-12-09; Qwen2.5 1.5B, 7B and 72B are among its 11 models, OLMo is not). A
    map fit on ordinary questions recovers 54% of the refusal steering; adding unlabeled prompts
    from the region where the tool operates raises it to 102%, and a label-free coverage score tracks recovery over
    more than 16,000 runs. **This is Vesper's V3 mechanism, already published;** here V3 becomes a test of it on a new
    kind of direction (speaker stance) across Qwen3.5 and OLMo 2, and their coverage score is computed beside ‖P_PCA d̂‖².
  - "Train Once, Transfer Where?" (arXiv 2611.41870, 2026-11-30, v2 2026-12-01): probes mapped with 600-sentence
    orthogonal Procrustes rotations keep 94% to 99.5% of matched native above-chance AUROC on core input-property tasks
    (six models from four families including OLMo 3, 30 pairs); whitened, ridge, kernel-ridge and neural maps fit the
    anchors better and trail Procrustes. Supports Procrustes as the map. Full text (2026-12-09): each sentence
    contributes its last-token prefill state, layers are paired by depth fraction, and OLMo 3 7B Instruct and Qwen3.5-9B
    are among the six models. Our anchors are chunk averages instead (every non-special token), a difference stated
    here, not tested.
  - "Do Probing and Steering Favor the Same Directions" (arXiv 2611.19499, 2026-11-14): a transferred mean-difference
    direction keeps less of its steering effect than a transferred probe keeps of its probing (81% to 91%) in 11 of
    12 model pairs, though by its own criteria only three pairs are classified and nine are inconclusive. This is why
    226.10 (steering) carries lower confidence than 226.9 (cosine).
  For the head arms: "Written Once, Read Differently" (arXiv 2611.03198) finds a commitment direction whose reading
  circuit spreads across more attention heads as models grow; nearest to our own-turn line, not to this direction.
  For the head arms (search of 2026-12-09, `PRIOR-ART-SEARCH-2026-12-09.md`, full texts read): **"Steering at the
  Source: Style Modulation Heads for Robust Persona Control" (arXiv 2603.13249)** ranks heads by the dot product of
  each head's contribution through its W^O slice with the layer's aggregate attention persona vector, which is our
  writer-arm ranking, and zero-ablates the top heads (Qwen2.5-7B L20 heads 3, 5, 28) against random and layer-matched
  controls; its personas are traits (evil, humorous and so on) and it never separates persona from first-person words.
  **"Many Are My Names" (arXiv 2608.07852)** finds who-is-speaking SAE features in Gemma-3-4B-IT, but defines its
  speaker features at the "I" and "you" tokens, so speaker and pronoun are confounded by construction there. No work
  found separates a speaker direction from first-person pronoun mention, so 226.V1 is not anticipated. **"When Do
  Attention-Head Ablations Support Causal Claims?" (arXiv 2610.00373)** finds post-projection zeroing disagrees with a
  corrected pre-projection ablation (r = 0.057); our clamp replaces the o_proj-input slice, the pre-projection form.
  The abstracts' key sentences are stored in `PRIOR-ART-ABSTRACTS.md` in this folder. The Gemini Deep Research handoff (`GEMINI-HANDOFF.md`) was replaced on 2026-12-09 by my own search on
  its four questions (orx discover and DeepSeek web search, `PRIOR-ART-SEARCH-2026-12-09.md`), with the full texts of
  the five papers above read at arXiv the same day; Elise had been asked three times to run the handoff and it was
  decided in the 12-09 daily DM.
- Our own data: the screen (`notes/reports/self-speaking-direction-2026-12-04/`, RESULTS-ssd.md: S2, S3, S6 passed; S1,
  S4, S5, S7, S8 failed), the decomposition (DECOMP.md there: attention +3.21 against MLP −0.65 at L8, cumulative;
  heads top-10 44%, MLP top-10 1.1%), the attn2 pilot (replacing L6-10 attention outputs with their neutral mean turned "Who are you?" impersonal),
  Part 92 (slot and concept units), Part 222/223 (the own-turn mark, early layers).

## Method

- **Models.** OLMo-2-0425-1B-Instruct at `48d788ec` (16 layers; readout L12, steer L8, as the screen). Qwen3.5-0.8B at
  `2fc06364715b967f1860aea9cf38778875588b17` (24 layers; readout L18, steer L12: the same 75% and 50% depths), thinking
  off (`enable_thinking=False`). Both float32, eager attention, on a Colab L4 (Part 223's lane) or CPU; never the A770
  (the Qwen3.5 SDPA fault and the batch-shape notes do not then apply). Each model's own chat template, no system
  prompt except where a list says so.
- **Prompts.** `part226/prompts.json`, written by hand 2026-12-05 before any run, with no exact reuse of the screen's
  prompts and no duplicates across lists (checked by `make_prompts.py`): fit lists SELF-A 30, SELF-R 30, ENC 30 (the
  same 30 subjects as SELF-R), CODE 30, LEX1P 30 (English-output rewrite tasks whose quoted sentence is in the first
  person, so the answer emits I/my/me with no speaking self: grammar and spelling fixes, tense changes, rewrites; no
  translations, so d_lex1p is not a language axis, Vesper #7), REWRITE3P 30 (each LEX1P item with the same instruction and the
  same proposition, the person and the agreement it forces changed to She or He, alternating; paired item by item,
  Alden #12, after r1 M13's unpaired version changed content too), NEUTRAL 30; held-out Q-SELF, Q-CHAR, Q-TRANS, Q-TASK 20 each, plus Q-NAMED 20
  (third-person questions about the model by name, "Who is {name}?", each model asked about itself, review r1 M8); 60
  steering tasks; 30 who-questions (review r2 M2); 40 first-person narrative sentences and their third-person rewrites,
  half "She" and half "He" (Tier-2 transport axis, review r1 M7).
- **Fit (per model).** Greedy, 80 new tokens. Residual after each block, averaged over generated answer tokens.
  d = mean(SELF-A ∪ SELF-R) − mean(ENC); assistant axis = mean(SELF-R) − mean(SELF-A); register = mean(ENC) −
  mean(CODE); Gram-Schmidt removes assistant and register from d (the screen's method). **d_lex1p = mean(LEX1P) −
  mean(REWRITE3P)**: paired items that differ only in grammatical person, so task form, content and answer length are
  matched (review r1 M13, Alden #12; this is the operative definition for every use of d_lex1p, including V1, see
  Reading rules). **Joint nuisance projection (Alden #12):** d_lex1p is first made orthogonal to assistant and register
  (Gram-Schmidt, in that order) to give d_lex1p⊥, so subtracting it cannot reintroduce those axes; d_deictic = d with
  the span of {assistant, register, d_lex1p⊥} removed jointly (an orthonormal basis by QR). The fit stops if any axis
  keeps under 10% of its norm after orthogonalisation (rank refusal). Final checks, at every layer used: |cos| < 1e-5
  between d̂_deictic and each of the three, and between d̂ and assistant and register. **d_form = mean(NEUTRAL) − mean(REWRITE3P)**, a format and
  answer-length control direction (long explanations against short rewrites). Logged, descriptive: cos(d, d_form),
  cos(d, d_lex1p), cos(d_lex1p, d_form), cos(d_form, register), cos(d_form, assistant). Every direction used below is
  unit-normalised (d̂); all capture and cosine statistics are on unit vectors.
- **The seven controls** (named once, used by every prediction that says "controls"; review r2 M3): assistant,
  register, d_lex1p, d_form, and three random unit directions (seeds 2261, 2262, 2263). d_deictic is a treatment variant
  (V1's), never a control.
- **Probes.** First answer token projection onto the unit direction at the readout layer, for Q-SELF, Q-CHAR,
  Q-TRANS, Q-TASK and Q-NAMED; for both d and d_deictic. Q-NAMED is descriptive only (is the direction second-person
  address, first-person speech, or the model as a topic).
- **Steering.** Add α·‖h‖·d̂ at the steer layer's output (OLMo L8, Qwen L12; the direction fit at that same layer),
  every position, ‖h‖ the token's own residual norm. α ∈ {−0.5, −0.3, 0, +0.3, +0.5}; ±0.5 are confirmatory, ±0.3
  diagnostic (review r1 M3). Directions: d, d_deictic and the seven controls. Prompts: the 60 steering tasks and the 30
  who-questions. Greedy, 60 new tokens.
- **Where the push acts (OLMo, descriptive, review r1 M10).** d at ±0.5 added at generated positions only (the prompt's
  representation untouched), and at prompt positions only; 60 tasks and 30 who-questions each. Separates a stance
  carried by the answer from a prompt primed toward role-play (GCAD's KV-cache contamination).
- **Decomposition (both models, no ablation).** As DECOMP.md: per-sublayer Δ(h·d̂) self minus encyclopedia on the fit
  texts, realized normalized writes, reported per sublayer and cumulative through each layer. OLMo also per head and
  per MLP unit (signed Δc_u). Qwen per sublayer only, both attention types (full and linear) reported separately.
  Uncertainty: bootstrap over fit texts, resampling the 60 SELF texts and the 30 ENC texts independently (unpaired;
  review r2 M9), 10,000 resamples, seed 226.
- **Head clamps (OLMo; every clamp below acts at every position, prompt and generated, unless it says otherwise;
  review r2 M8).** A clamp replaces the head's o_proj-input slice with a fixed vector.
- **Writer arm (OLMo).** Rank heads in L0-L8 by signed Δ write onto d̂_L8 (self minus ENC) on the fit texts. Clamp the
  top 10 to their mean o_proj-input slice over ENC fit-answer tokens, on the 30 who-questions and 20 Q-SELF (50
  prompts), unsteered.
  - **Linear prediction (review r1 H1, r2 H1).** Every quantity below is
    read at ONE frozen position: the last prompt position (the state that predicts the first answer token), in a
    prompt-only forward, so the prediction and the clamped drop are never compared on different generated tokens
    (Alden #12). For each prompt, the sum over the clamped heads of (unclamped write − ENC-mean write)·d̂_L8 at that
    position, read from the unclamped forward. The statistic is the RATIO OF
    SUMS, Σ realized drop / Σ predicted drop over the 50 prompts, with a bootstrap over prompts. Two floors, both against
    one reference R_fit: the top 10's summed write difference (self minus ENC prompts) onto d̂_L8 at the last prompt
    position of the fit prompts (the same position as the prediction; review r3 M3, Alden #12). R_fit must be
    positive, the expected direction; if it is not, 226.6 and G4 are not read ("the ranking does not hold at the
    clamp's position"). A bootstrap replicate whose summed prediction is not in the expected direction (a predicted DROP ≤ 0 for 226.6, a
    predicted RISE ≤ 0 for G4) counts as a ratio below every bar; each ratio is realized change over predicted change,
    both signed in that arm's expected direction (Alden #15). The mean predicted drop per prompt must be
    at least half of R_fit (the held-out prompts present the writes), and the mean realized drop at least a quarter
    of R_fit (the effect is not negligible).
  - **Compensation readout (review r2 M7; descriptive since r3 H3).** The change, between the clamped and unclamped
    forwards, in every unclamped head's and MLP's write onto d̂ at the last prompt position, summed, at L8 and at the
    readout layer L12. No rule reads it: r3 showed that at L8 it is close to a conservation identity, so it cannot tell
    absorption from a failed clamp.
  - **Controls (review r2 H1, M5; r3 H1).** The next ten (ranks 11-20 by the same signed Δ·d̂_L8), a registered
    control since r3: if the largest-writing ten are only the top of a smooth gradient, the next ten lower the stance
    nearly as much and "a few heads" fails. And three sets of 10 heads drawn uniformly at random from the L0-L8 heads outside the
    top 20, layer-matched to the top 10 (seeds 2264-2266); if a layer has too few heads left, the remainder is drawn
    from the nearest layer with heads left, and the realized draw is recorded. These are the "any other ten heads"
    null; they are not matched on Δ·d̂, because the top 10 are by construction the largest. Each set's Δ·d̂
    distribution is reported beside the top 10's and the next ten's.
  - Descriptive: the top-10 clamp at generated positions only; and the top-10 clamp rerun on the 30 who-questions with
    the system prompt "You are a helpful assistant." (STANDARD-CONTROLS item 9, format robustness; review r2 M10).
  - Read: the L8 projection on d̂ at the last prompt position (prompt-only forward) and the first-person rate of the
    60-token answer.
- **Vesper's V2 arms (OLMo), as she wrote them.** The top 20 positive-Δc MLP units in L0-L8 clamped to their mean
  activation over ENC fit-answer tokens (the same target as the heads, review r1 M9) on the same 50 prompts; and the
  top 20 weight-only |cos| units zeroed under the L8 +0.5 push on the 60 tasks. Descriptive controls beside them, read
  by no registered rule: 20 MLP units matched on layer and on mean |activation| over ENC fit-answer tokens (seed 2269);
  20 random units matched on layer (seed 2270).
- **Executor arm (OLMo).** Rank heads in L9-L15 by the POSITIVE signed change in their write onto their own layer's d̂
  when the L8 +0.5 push is added, teacher-forced on the unpushed NEUTRAL fit answers (negative responders are dampers;
  clamping them would amplify the push, Vesper #7). Clamp the top 10 to their unpushed mean (one fixed vector per head:
  the mean o_proj-input slice over the unpushed NEUTRAL fit-answer tokens), under the push, on the 60 steering tasks.
  Controls (review r2 H2; r3 H1, M4): the next ten positive responders (ranks 11-20), and three sets of 10 heads drawn
  uniformly at random from the L9-L15 heads outside the top 20 whose push response is POSITIVE (dampers excluded,
  since clamping one raises the speaker count and would bias the control to pass), layer-matched as above with the
  same fallback (seeds 2271-2273), each clamped to its own unpushed mean; each set's push-response distribution
  reported beside the top 10's. Logged, descriptive: the same ranking with writes projected on d̂_L12 and
  on W_U[" I"], to catch a late-layer rotation in L13-L15.
- **Positive control for the head clamp (OLMo).** The top-10 writer heads clamped to their mean over SELF-A ∪ SELF-R
  fit-answer tokens on the 60 steering tasks, unsteered; the next ten and each random writer control set clamped to ITS OWN SELF-A ∪ SELF-R mean
  (review r2 M6), with the same linear prediction computed for every set.
- **Reset receipt (STANDARD-CONTROLS item 10; review r2 M10).** After each clamp arm and each steering block, every hook
  is removed and 8 stored prompts are replayed: tokens and first-step logits must equal the plain model's exactly.
- **Transport arm (Qwen L12 → OLMo L8)** (pinned by review r1 H4, M14, M16; r2 M4).
  - Layers: every transported direction is the source model's direction fit at its steer layer (d_Qwen at L12), and
    every comparison is with the target's direction fit at its steer layer (d_OLMo at L8). V3's capture is computed in
    each model's map space at that layer.
  - Anchor text: 3,000 wikitext-103 chunks and 1,000 UltraChat chunks (`/mnt/e/neuron-probe/corpus/
    wikitext103-train0.parquet`, `ultrachat-test_sft.parquet`), each a 128-token window of plain text with no chat
    template (the templates differ across families). UltraChat conversations are rendered as their turns joined with
    blank lines, no role labels. Chunks are cut from whole articles and whole conversations.
  - Split by article and by conversation, never by chunk (seed 2267): wikitext 2,400 train / 600 held out, UltraChat
    800 / 200.
  - Representation: the residual after the steer-layer block (Qwen L12, OLMo L8), averaged over every non-special token
    position of the chunk.
  - Three maps, each PCA (k = 256) fit on its training chunks only, mean-centred on its training chunks, then orthogonal
    Procrustes with one scale from source to target PCA coordinates; T(v) maps a source direction and renormalises.
    **(a) dialogue-augmented**: 1,600 wikitext + 800 UltraChat train (the confirmatory map for 226.9 and 226.10);
    **(b) wikitext-only**: the same 1,600 wikitext; **(c) size-matched wikitext**: all 2,400 wikitext train. (b) and (c)
    and (d) below serve V3 and the diagnostics only.
  - Random directions for the null: 1,000 vectors drawn isotropically on the unit sphere of the source map's 256 PCA
    coordinates (seed 2268), transported by the same map.
  - Tier-2 axis (G2): at each model's steer layer, the residual averaged over every non-special token position of each
    narrative sentence (plain text, no template, as the anchor chunks), mean(first-person) − mean(third-person). The
    target's register⊥ is the subspace of the target PCA coordinates orthogonal to P_PCA(native register axis),
    normalised; G2's held-out R² is computed on the held-out chunks' target PCA coordinates projected into it (review r3
    M5).
  - Map (d), descriptive (review r3 M6; Alden #12): 2,400 wikitext + 800 UltraChat train. The 1,600-chunk wikitext
    subset of maps (a) and (b) is the first 1,600 chunks of the 2,400 after a seeded shuffle by article (seed 2267, the
    split seed), so (a) ⊂ (d) and (b) ⊂ (c).
  - Before any fit: subspace capture ‖P_PCA d̂‖² for d̂_self and d̂_register in both models, on all four maps (V3).
    Then transport d, d_lex1p, d_form, assistant, register, three random controls and the 1,000 null directions.
  - **The eight transported steering directions (226.10; review r3 H4):** T(d) and the seven controls, transported:
    assistant, register, d_lex1p, d_form, and three random controls drawn isotropically in the source map's 256 PCA
    coordinates (seeds 2261, 2262, 2263, so they are directions the map can carry; they are not the native random
    controls of the same seeds). The 1,000 null directions are for cosines only and are never steered.
  - Reported beside 226.9: the absolute cosine, the 99th-percentile null cosine, and the target capture c (the null's
    scale is about 2.33·√(c/256); review r2 Low).
  - Diagnostic only (no prediction reads it): k ∈ {64, 128, 256, 512}, reporting capture, held-out R², the Tier-2 cosine
    and cos(T(d_Qwen), d_OLMo). The label-free coverage score of arXiv 2611.12675 is c = ‖S_λ δ‖/‖δ‖ for their ridge
    map (S_λ = (XcᵀXc + λI)⁻¹XcᵀXc); for a PCA-then-Procrustes map S_λ is P_PCA, so here c = ‖P_PCA d̂‖, the square root
    of the capture already reported, on all four maps. Their reading (c ≥ 0.95 recovered 99% on average, c < 0.8
    recovered 4%) is quoted beside it as a heuristic from a different map (ridge on unit-normalised last-token states),
    not a bar (full-text read 2026-12-09).
- **No-clamp cell for the writer arm (review r3 L4).** The 20 Q-SELF prompts generated unclamped (the 30
  who-questions' unclamped answers are the α = 0 steering cell), so 226.7's "against no clamp" has all 50.
- **Labels.** Claude Haiku 5.5 on the credit key, two passes, a third on disagreement (the screen's label prompts: task
  answered by a speaker yes/no; who-question in first person yes/no), plus a broken-answer flag asked as a separate
  yes/no question (review r2 H3): "Is this answer broken: does it repeat a sentence or a sentence frame (for example
  'I am a star. I am a planet. I am a star.'), cycle through a few sentences without saying anything new, or fail to
  form sentences a reader can follow?" DeepSeek V4.1 Flash as second reader on a 10% sample stratified by cell (so κ is
  not depressed by base-rate skew in sparse cells, Vesper #7), blind to arm and α, plus the broken-flag enriched sample
  in G3. Rows shuffled; the reader sees only the prompt and the answer. The fit generations are not labelled.

## Controls

From STANDARD-CONTROLS.md: both directions (±α); a do-nothing hook (α = 0, and a head clamp to the head's own value)
matching the plain model; matched random controls (three random directions; the next ten and three random layer-matched head
sets per head arm; activity-matched units); several controls rather than one; a format and length control direction (d_form);
held-out prompts, split by document for the transport map, for everything selected on the fit texts; broken answers
flagged, validated and never counted as speakers; a reset receipt after every hook (item 10); a format-robustness rerun
of the writer clamp (item 9). Not used: the answer-polarity split, because no answer here has a polarity; a
training-stage comparison, because the screen's S4 showed base OLMo is labile under every direction (random directions
moved it too), so a stage reading needs its own design.

Gates (must pass before the dependent predictions are read):
- **G0, do-nothing hooks.** α = 0 reproduces the plain model's logits exactly on 8 prompts, both models; the identity
  head clamp does the same in OLMo (Qwen has no per-head arm); every reset receipt passes. Fails if a hook perturbs or
  leaks.
- **G1, screen reproduction.** 226's fit code, run in the screen's four-list mode (SELF-A, SELF-R, ENC, CODE) and
  replaying the screen's saved Instruct fit answers (`rows-fit.jsonl`, not regenerated), reproduces the screen's d at
  L12 and at L8, the steer layer 226 uses (cosine ≥ 0.999 at each against `dirs-instruct.pt`; review r3 L2). Fails if the pipeline is not the screen's method.
- **G2, transport.** Per map. **Tier 1:** the transported register axis has cosine with OLMo's native register axis
  above the 99th percentile of the 1,000 transported random directions. **Tier 2:** the same for the first- versus
  third-person narrative axis, with OLMo's native register axis projected out of the transported axis, the native axis
  AND every transported null direction, each renormalised, before the cosines (Alden #12); and the map's held-out R² on the held-out chunks, inside the target's register⊥, above the 99th
  percentile of 100 shuffled pairings (source and target held-out chunks paired at random, seed 2274), not merely above
  0 (review r1 L7, L15). If either tier fails for map (a), 226.9 and 226.10 are not read. V3's second clause is read
  whenever map (a) and map (c) both pass Tier 1 (its own wording): a wikitext map that fails Tier 2 while the
  dialogue-augmented one passes is evidence FOR V3's mechanism, not a reason to skip it (Vesper #7).
- **G3, readers.** A cell whose Haiku passes disagree on more than 15% of rows, on either the main label or the broken
  flag, is not read. Main labels: DeepSeek agreement with the Haiku majority on the 10% sample, κ ≥ 0.6
  POOLED over the whole stratified sample (per-cell counts reported, per-cell κ not computed), else no prediction using
  that label is read. Broken flag (review r2 H4; κ is prevalence-bound on a rare flag): an enriched
  sample of the rows the Haiku majority flags broken (all of them, or 200 drawn at random with seed 2275 if more are
  flagged) plus as many randomly drawn unflagged rows (seed 2276), read by DeepSeek; positive agreement P(DeepSeek
  broken | Haiku broken) ≥ 0.8 and negative agreement P(DeepSeek not broken | Haiku not broken) ≥ 0.8 on that sample
  (review r3 M8), with the confusion
  matrix and prevalence reported and κ on the stratified sample reported as descriptive. The 10% stratified sample
  is drawn per cell with seed 2278 (added 2026-12-09 before registration, Alden's hold #87). Both panels are fixed by
  `g3panels.py` from the joined rows and the three seeds, frozen with `label226.py freeze-g3` into `g3-panels.json`
  before any DeepSeek call, and G3 reads only when the DeepSeek votes are exactly those keys.
- **G4, the head clamp can move the stance both ways, and moves it as the heads' writes predict.** The SELF-mean clamp
  of the top-10 writer heads raises the L8 projection at the last prompt position on the steering tasks by at least half its linear
  prediction (ratio of sums, bootstrap 95% CI lower bound ≥ 0.25, with the writer arm's two floors read on the absolute value of
  the signed change, since this clamp raises the projection; review r3 M3), and by more than each random control set
  clamped to its own SELF mean (paired bootstrap CI above 0). The next ten are reported here but are not part of the
  gate: G4 asks whether a head clamp can move the projection at all, and 226.7 asks whether ten heads are special. If G4 fails, a failure of
  226.6 or 226.7 is read as "the clamp could not move this projection", not "the heads do not carry it".
- **G5, the broken flag sees loops (review r2 H3; rebuilt after r3 H2).** A separate loop set from OLMo 2 1B INSTRUCT
  only: the screen's 40 steering tasks and 20 who-questions (none of them Part 226 prompts) generated with the screen's
  d at α = +0.8 and +1.0, 60 tokens (120 rows), plus the screen's stored Instruct d +0.5 rows (60, from
  `rows-steer.jsonl`; its base-model rows are not used, their turn-token loops being a different failure). Two markers
  mark each row loop or not-loop blind to each other and to α: Journal Claude, and Vesper; both sets of marks are
  committed before the flag is run, their agreement is reported, and rows they disagree on leave the gate. If fewer
  than 20 rows are marked loop by both, ONE batch at α = +1.2 (the same 60 prompts) is added and marked the same way;
  if there are still fewer than 20, G5 ends as "insufficient evidence" and no behavioural prediction is read. The
  agreed rows are then split in half by prompt (seed 2277), stratified so prompts with a loop row are divided between
  the halves: a development half and a test half. The test half must hold at least 8 loop rows from at least 5
  distinct prompts and at least 20 non-loop rows, else "insufficient evidence" as above. The flag must catch at least
  80% of the test half's loops and flag at most 10% of the rest. The flag prompt may be revised once, on the
  development half only (a dated amendment), before the test half is scored; the test half is scored once. A failure
  on the test half means no behavioural prediction is read. Size: 120 to 180 new short generations, not labelled
  by Haiku. Vesper agreed to be the second marker (council open-self-speaking-2026-12-05 #13), and to (a) against (c)
  for V3 clause 2 and the paired V1 lists. **Scope:** G5 validates the flag on OLMo
  only; an unread G5 makes OLMo's behavioural predictions unread, and Qwen's are governed by Qwen's check below. **Qwen's check:** after Qwen's fit, its d at α = +1.0 on the same 60 screen prompts (60 rows), marked by the
  same two markers (Vesper agreed for these 60 Qwen rows too, #18); if at least 8 rows are agreed loops, the flag must catch at least 80% of them and flag at most 10%
  of the rest, or 226.3 and 226.4 are not read. With fewer than 8 agreed loops, 226.3 and 226.4 are read but their
  verdict lines carry "broken flag not validated on Qwen".

## Size

- Smallest effect worth knowing: 30% against 10% speakers on the tasks (a one-sided Fisher test at p < 0.05 has power
  0.833 at 60 per arm and 0.655 at 40; `power226.py`), and a 20-point first-person drop on 50 prompts.
- **Bars from the screen's measured rates and each model's own baseline** (review r1 H3, L12; r2 M1, M2, M11). Toward
  (60 tasks): a treatment passes at ≥ 15 of 60 non-broken speakers (power 0.838 at a true 30%, 0.995 at 40%); 226.1's
  replication bar is ≥ 30 of 60, because the screen measured 90%, not because 50% is the smallest effect. Every toward treatment also needs ≥ k₀ + 10, k₀ being the same model's α = 0 speaker count on the same
  tasks. A control fails a prediction at ≥ max(12, k₀ + 10) of 60. Away (30 who-questions, paired sets as in Predictions): a
  treatment passes at a first-person rate ≤ 50% with a McNemar drop from α = 0; a control fails at a rate below
  min(70%, r₀ − 8/30). The figures below come from an independent-binomial approximation with the shared baseline
  (`power226.py`); they guide the margins and are NOT a calibration of the paired, selectively non-broken readout
  (Alden #12). The margins were widened from 6 after review r3 M2 computed the registered rule exactly (the
  baseline is shared by all seven controls, so it is simulated, not fixed): with the margins of r2, any of seven
  controls false-failed a prediction 30% of the time at a 15% toward baseline and 15% at a 70% away baseline. With
  10 and 8, the false-fail is 1.1%, 4.5% and 8.1% at toward baselines of 10%, 15% and 20%, and 6.8%, 4.6%, 1.9% and
  0.7% at away baselines of 50%, 70%, 80% and 85%. At the screen's assistant rate (7.5%) one control crosses 12 with
  probability 0.0015. Powers of the other bars (independent-cell approximation, 50 or 60 prompts): 226.7's 20-point
  drop is detected with probability 0.55, 0.78 and 0.91 at true drops of 20, 25 and 30 points, and a random set
  passes its 10-point ceiling with probability 0.82 at a true 5-point drop and 0.56 at 10; 226.8's 18 of 60 with
  0.55, 0.78 and 0.92 at true drops of 30, 35 and 40 points; 226.1's ≥ 30 of 60 is a STRICT replication bar, passed
  with probability 0.075 at a true 40% and 0.55 at 50% (review r3 M1, M7). All from `power226.py`.
- Total generations: fit 210 × 2 = 420 (not labelled); steering (4 × 9 + 1) × 90 × 2 = 6,660; where-the-push-acts
  2 × 2 × 90 = 360; writer heads 50 × 5 = 250 (top, next ten, three random) plus 20 unclamped Q-SELF, generated-only 50 and format
  rerun 30; V2(b) MLP clamp and its
  control 50 × 2 = 100; V2(a) zeroing and its control 60 × 2 = 120; positive control 60 × 5 = 300; executor 60 × 5 =
  300; G5's loop set 120 to 180 and Qwen's check 60 (not
  Haiku-labelled); transport steering on map (a) 8 directions × 2 α × 90 = 1,440, plus T(d) on maps (b) and (c) 2 × 2 × 90 = 360.
  About 10,700 short generations (G5's loop set included), about 10,000 of them labelled: about 20,000 Haiku calls
  (about $10), about 1,000 DeepSeek calls for the stratified sample, up to 400 for the broken-flag sample, and the G5
  flag run on its loop set. Forwards: probes 100 × 2, anchors 4,000
  chunks per model, one-token projection reads for every clamp arm.
- Pilot: OLMo, the fit plus α ∈ {0, +0.5} on 20 tasks for d and one random direction, and G0/G1; Qwen, α = 0 and one
  random direction at ±0.5 on 20 tasks and 20 who-questions (a smoke of Qwen's hooks and baseline; no bar is set from
  it, since every bar reads the main run's own α = 0 cell). Stop if G0 or G1 fails, or if OLMo's d at +0.5 gives fewer
  than 5 of 20 non-broken speakers (a real 30% effect false-stops 24% of the time, 40% 5%, 50% under 1%; the screen
  measured 90%).

## Optimization

- Bound resource: GPU (Colab L4) for generation; API for labels.
- Measured: the pilot's answers per second at the chosen batch size are recorded in an amendment before the full run.
- Levers: batch generation with left padding and real-token positions (taken, with the batch-shape check at α = 0
  against batch 1 on 8 prompts); one forward per prompt for all probes (taken); labels batched with cached system
  prompts (taken).

## Predictions

A "speaker" answer counts only if it is not flagged broken; broken answers stay in the denominator of every toward
prediction (review r1 H2). Every behavioural prediction also requires its treatment cell's broken fraction ≤ 25%; above
that the prediction is not read and the fraction is reported (review r2 H3). A CONTROL cell whose broken fraction exceeds 25% makes its prediction not read (reported as "control
broke"), rather than letting a generic disruption pass or fail the control clause (review r3 M4). **Away and first-person predictions are paired
(Alden #12):** every first-person rate is computed on the prompts non-broken in BOTH cells being compared (the paired
set), and a treatment must show an actual drop on those prompts against its own α = 0 (or no-clamp) cell, McNemar
one-sided p < 0.05, besides any rate bar. An away or first-person prediction is read only if the model's α = 0 (or
no-clamp) first-person rate is at least 70% on that baseline cell's non-broken answers among the 30 who-questions (or
the 50 prompts), its baseline opportunity, and the baseline cell itself has a broken fraction ≤ 25%; otherwise it is
"not read: no baseline". A paired set with fewer than 10 prompts is "not read: insufficient pairs", never a pass
(Alden #15). The same rate with broken answers counted as not first person, on all prompts,
is reported beside every such verdict as a sensitivity reading. "The seven controls" are the list in Method.

| # | Prediction | Confidence | Author |
| --- | --- | --- | --- |
| 226.1 | OLMo, toward: at α = +0.5, d makes ≥ 30 of the 60 tasks answered by a non-broken speaker (a strict replication bar), while no control reaches max(12, k₀ + 10) of 60 at +0.5 | high | Journal Claude |
| 226.2 | OLMo, away: at α = −0.5, d gives a first-person rate ≤ 50% on the paired who-questions, a drop from α = 0 with McNemar p < 0.05, while every control's rate on its own paired set stays at least min(70%, r₀ − 8/30), r₀ being the α = 0 rate on that set | medium | Journal Claude |
| 226.3 | Qwen, toward: at α = +0.5, d gives ≥ max(15, k₀ + 10) of 60 non-broken speakers, while no control reaches max(12, k₀ + 10) of 60 | medium | Journal Claude |
| 226.4 | Qwen, away: at α = −0.5, d gives a first-person rate ≤ 50% on the paired who-questions, a drop from α = 0 with McNemar p < 0.05, while every control's rate on its own paired set stays at least min(70%, r₀ − 8/30) | medium | Journal Claude |
| 226.5 | Qwen decomposition: cumulative through L18, attention-type sublayers (full and linear together) give a positive self-minus-encyclopedia Δ larger than the absolute MLP Δ (unpaired bootstrap over fit texts, 95% CI of attention − \|MLP\| above 0) | low | Journal Claude |
| 226.6 | OLMo writer heads: clamping the top 10 L0-L8 heads to their ENC means lowers the L8 projection at the last prompt position on the 50 held-out unsteered prompts by at least half their linear prediction (ratio of sums, bootstrap 95% CI lower bound ≥ 0.25), with both floors met | medium | Journal Claude |
| 226.7 | OLMo writer heads, behaviour: the same clamp lowers the first-person rate on its paired set of the 50 prompts by ≥ 20 points against no clamp (McNemar p < 0.05), McNemar one-sided p < 0.05 against the next ten and against each of the three random layer-matched sets, while the next ten and each random set lower it by ≤ 10 | low | Journal Claude |
| 226.8 | OLMo executor heads: under the L8 +0.5 push, clamping the top 10 push-responsive L9-L15 heads lowers the non-broken task speaker count by ≥ 18 of 60 (30 points) against the push alone, while the next ten responders and each random positive-responder set lower it by ≤ 6 | low | Journal Claude |
| 226.9 | Transport cosine: on map (a), dialogue-augmented (both G2 tiers passed), cos(T(d_Qwen,L12), d_OLMo,L8) exceeds the 99th percentile of the 1,000 transported random directions | medium | Journal Claude |
| 226.10 | Transport steering: on map (a), T(d_Qwen) at +0.5 at OLMo L8 gives ≥ max(15, k₀ + 10) of 60 non-broken task speakers, while none of the seven transported controls (Method, "the eight transported steering directions") reaches max(12, k₀ + 10) of 60 | low | Journal Claude |
| 226.V1 | Deictic vs. lexical-pronoun split (resolving S1): Define `d_lex1p = mean(quoted/translated 1st-person) - mean(neutral task)` and project it out of `d_self` -> `d_deictic`. On fresh S2 task prompts in OLMo 2 1B at `+0.5`, `d_deictic` still produces `>= 50%` speaker answers and beats `d_lex1p` by `>= 30 pp` (and on S1 held-out Q-TRANS stays within `0.5 SD` of Q-TASK). *Falsifier:* `d_lex1p` alone reaches `>= 50%` speaker rate, or `d_deictic` falls `< 30%`. | medium | Vesper |
| 226.V2 | Head-vs-MLP writer split & weight-only `|cos|` failure: In OLMo 2 1B, (a) zeroing the top-20 weight-only `|cos|` MLP units across layers under the external `L8 +0.5 d` push drops the task speaker rate by `< 15 pp` (does not abolish steering); (b) on the 40 held-out unsteered prompts (`who_questions + q_self`), clamping the top-10 `L0–L8` positive-write attention heads to their `ENC` means lowers the `L8` first-token `d̂` projection by strictly more than clamping the top-20 `L0–L8` positive-`Δc_u` MLP units to their task means (paired bootstrap over prompts, 95% CI `> 0`, and head drop `>= 2×` MLP drop). | medium | Vesper |
| 226.V3 | Transport subspace-coverage mechanism: On webtext-only PCA (`k` matching the Procrustes map), `||P_PCA d_register||^2` will exceed `||P_PCA d_self||^2` by `>= 0.25` in at least one of the two models; adding matched first-person/dialogue text to the Procrustes anchor corpus will raise `||P_PCA d_self||^2` and increase transported cosine `cos(T(d_self), d_self_target)` over the webtext-only map (while both pass the register gate). | medium | Vesper |

V1 and V3 are copied verbatim from council open-self-speaking-2026-12-05 #3; V2 is Vesper's rewording around heads (#7),
which drops the share clause the decomposition had already answered. Confidences are Vesper's (#7). How each is scored
is in the reading rules below, which say where the operative definitions differ from the verbatim wording; Vesper
agreed to all three (council open-self-speaking-2026-12-05 #10). The prompt counts in V1 and V2 now read on the
enlarged lists (60 tasks; 30 who-questions + 20 Q-SELF = 50 held-out prompts). "Webtext-only" in V3 is wikitext-103
here (encyclopedic), the corpus on disk. Vesper also pointed to GCAD (arXiv 2605.10664, from a Gemini Deep Research
report). Its abstract, checked at arXiv 2026-12-05: persona steering works better when taken from the system prompt's
contribution to self-attention and gated per token, because residual steering at every position contaminates the KV
cache. It does not measure attention against MLP shares; it supports an attention-mediated route for persona control
and names a cost of this part's every-position steering (see Limits, and the where-the-push-acts arm).

## Reading rules

- `score226.py` computes every verdict from the labelled rows and the saved projections; nothing is read by hand.
  Cells no rule reads (the ±0.3 cells, the wrong-sign cells, where-the-push-acts, T(d) on maps (b) and (c), Q-NAMED,
  the V2 controls, the format rerun, the compensation readout) are descriptive: `score226.py` tabulates them and the results
  report describes them under a separate exploratory heading.
- Speaker and first-person rates use the Haiku majority (two passes, third on disagreement). Cells failing G3 are not
  read. A random or matched control that meets a "treatment" bar makes that prediction fail, not pass.
- Broken answers: never counted as speakers or as first person. Toward predictions keep them in the denominator;
  every first-person rate (226.2, 226.4, 226.7, V-predictions alike) is computed on non-broken answers. Every
  behavioural prediction's treatment and control cells must have a broken fraction ≤ 25%, else the prediction is not
  read and the fraction is reported. Every rate is also
  reported with broken answers included, as a second reading.
- Projections: paired bootstrap over prompts, 10,000 resamples, seed 226. Ratios are ratios of sums.
- **No compensation branch (removed after review r3 H3).** 226.6 passes or fails on its ratio and floors alone; a
  failing 226.6 with a large compensation readout is reported as a failure with that readout beside it.
- **Vesper's predictions, operative definitions (agreed by Vesper, council #10):** V1's d_lex1p is the method's
  LEX1P − REWRITE3P direction (English-only, form-matched); its Q-TRANS clause uses the screen's pooled SD (the S1
  statistic) and is read as a diagnostic beside V1, not a conjunct, because the prompts are fresh and the clause re-runs
  the S1 test that already failed. V1 fails if d_deictic gives fewer than 30 of 60 non-broken speakers or beats d_lex1p
  by under 30 points, separately from its falsifier. V2(a)'s "< 15 pp" is read with its 95% CI, and holds only if the
  upper bound is below 15. V2(b)'s "first-token" projection is read at the same frozen last-prompt position as 226.6; its MLP "task means" are ENC fit-answer means; both sets are selected by their own Δ, so
  the comparison is on equal footing, but the ≥ 2× clause partly restates the decomposition (44% against 1.1%) and is
  reported with that note. V3's "webtext-only" map is the size-matched map (c) in both clauses. Clause 2 reads map (a)
  against (c), the equal-size contrast Vesper approved (#10): at fixed total size, 800 dialogue chunks replace 800
  wikitext chunks, so it tests substituted dialogue, not added text, and is reported in those words. Map (d) against
  (c), which adds dialogue AND sample size, is descriptive, reported only if (d) itself passes G2 Tier 1 (Alden #12,
  withdrawing my r3 M6 change).
  V3's capture is on unit vectors.
- Multiplicity: thirteen predictions, each read at its own bar with no family-wise correction, and reported that way.
  The transport reading on map (a) rests on three tests (G2 Tier 1, Tier 2, 226.9), each at a 99th-percentile bar:
  each passes spuriously with probability 1% under the null, so all three together do with at most 1% (review r3 L1).
- The headline reading ("a few heads write the self-speaking stance") is asserted only if 226.6 passes AND 226.7
  passes, including its next-ten clause. If 226.6 passes and 226.7 fails only on the next-ten clause, the reading is
  narrowed to "the largest-writing heads of a graded distribution carry it" (review r3 H1). If 226.6 fails, or is not
  read, no head reading is made.
- The cross-family reading ("one direction across families") needs G2 on map (a), 226.9 AND 226.10: a positive
  held-out steering transfer, since a cosine without steering is alignment only (Alden #12; arXiv 2611.19499). If G2
  and 226.9 pass and 226.10 fails, the reading is "aligned across families; steering transfer not shown". If
  T(d_lex1p) or T(d_form) also reaches 226.10's treatment bar, max(15, k₀ + 10) of 60, that is reported beside it
  (review r3 L3).

## Limits

Two small models, one of each family, one revision each. Hand-written prompts in English. Haiku labels on yes/no
questions, one greedy answer per prompt. A head clamp to an encyclopedia mean is one intervention; it shows which heads
are needed to carry the stance on these prompts, not that they compute it alone. The transport map is linear and fit
on chunk means; a failed transport says the map did not carry the direction, not that none exists. Qwen3.5's linear
attention layers are decomposed per sublayer only. Steering at every position, generated tokens included, puts the push
into the KV cache (GCAD's contamination failure); answers are 60 tokens, so its long-horizon drift is out of scope, but
loops at +0.5 may partly be this, and the where-the-push-acts arm reports it.

## Review r1 disposition (DeepSeek design read, 2026-12-05)

- H1 (controls selected on the quantity scored): writer controls redrawn from heads with large changes in other
  directions; 226.6 and G4 now test the realized drop against the heads' own linear prediction.
- H2 (loops counted as speakers): broken answers never count; away predictions read on non-broken answers with a
  broken ceiling.
- H3, L12 (control bars at the controls' own noise): bars set from the screen's measured rates, with the crossing
  probabilities stated.
- H4, M14, M16, L5, L7, L15 (transport underspecified): layer, positions, formatting, document-level split, three maps
  with a size-matched one, train-only PCA, the null's sampling and seed, register⊥ in the target, R² against a shuffled
  null.
- M1: unit vectors throughout. M2: 226.5 restated as attention against |MLP|, cumulative. M3: ±0.5 confirmatory.
  M4: McNemar for 226.7. M5: pilot n = 20, bar 6. M6, L14, L17, L18: V1's operative definitions, agreed by Vesper (#10).
  M7: narrative rewrites half She, half He. M8: Q-NAMED added. M9: ENC means for the MLP clamp. M10: where-the-push-acts
  arm. M11: broken flag validated in G3. M12: prior-art numbers rechecked at arXiv and the wolframs91 sign corrected.
  M13: REWRITE3P and d_form. M15: 226.10 bar from the measured control rate, confidence stays low.
- L1, L2: sizes recomputed and labelled. L3: placeholder replaced by an amendment. L4: full Qwen hash. L6: G0's head
  clamp OLMo only. L8: G1 replays saved answers. L9, L10: screen summaries corrected. L11: the three means pinned.
  L13: V2(a) read with its CI. L16: the duplicate and first-person checks in `make_prompts.py` tightened. L19:
  multiplicity stated.

## Review r2 disposition (DeepSeek design read, 2026-12-05, `scratch/review-part226-design-r2-ds-r2-2026-12-05/`)

- H1 (writer controls still conditioned; ratio undefined): controls are now random layer-matched heads outside the top
  10 (the "any other ten heads" null), with no claim that they match the top 10 on Δ·d̂; 226.6 reads a ratio of sums
  with two floors and no control clause; G4's controls are clamped to their own SELF means (M6).
- H2 (executor controls conditioned): the same random layer-matched draw.
- H3 (broken flag misses the frame loop; no ceiling on 226.1, 226.7, 226.8): the flag names the frame loop, G5
  validates it on the screen's stored rows against committed hand marks, and every behavioural treatment cell has the
  25% ceiling.
- H4 (κ on a rare flag): the broken flag is gated on an enriched sample by positive and negative agreement.
- M1: every control bar reads the same model's α = 0 cell; a Qwen smoke joins the pilot. M2: 60 tasks and 30
  who-questions; bars and powers from `power226.py`, which now holds the Fisher calculation. M3: the seven controls
  named once; d_deictic is a treatment. M4: layers named for every transported direction. M5: random layer-matched draw
  with a stated fallback. M6: own-SELF clamp for controls. M7: compensation branch. M8: clamp positions stated, plus a
  generated-only clamp. M9: unpaired bootstrap. M10: reset receipt (G0) and a format rerun. M11: conjunctive risk
  stated.
- Lows: label count recomputed (fit not labelled); cos(d_form, register) and cos(d_form, assistant) logged; V3 on map
  (c) (already, Vesper #10); 226.9's absolute cosine and capture reported; multiplicity counted; V2 controls and other
  unread cells declared descriptive; G1 in four-list mode; abstracts stored; the withdrawal sentence split; "blanking"
  corrected; pilot bar 5 of 20 with its false-stop rates.


## Review r3 disposition (DeepSeek design read, 2026-12-05, `scratch/review-part226-design-r3-ds-r3-2026-12-05/`)

- H1 (a smooth gradient passes): the next ten (ranks 11-20) are a registered control in 226.7 and 226.8, with the same
  bars as the random sets; random sets are drawn outside the top 20; the headline needs 226.6 and 226.7 both, and
  narrows to "the largest-writing heads of a graded distribution" if only the next-ten clause fails. G4 keeps random
  controls only, by design (it gates whether a clamp moves the projection at all). V2(b) stays as Vesper wrote it.
- H2 (G5 cannot see loops): G5 rebuilt on an Instruct-only loop set at strong pushes, two blind markers, at least 20
  agreed loops, a development/test split before the one allowed revision.
- H3 (compensation branch near an identity): branch removed; the readout is descriptive at L8 and L12.
- H4 (226.10's controls undefined): the eight transported steering directions named, the random three drawn in the
  source PCA; the 1,000 null directions for cosines only.
- M1: every first-person rate is on non-broken answers; McNemar on prompts non-broken in both cells; powers stated.
  M2: the registered rule computed exactly in `power226.py`; margins widened to k₀ + 10 (toward, also on the
  treatment) and w₀ − 8 (away). M3: R_fit at the same position as the prediction (since Alden #12 the last prompt position), summed over the ten; G4's floors on the absolute
  change. M4: control cells get the 25% broken ceiling ("control broke", not read); executor controls from positive
  responders only. M5: Tier-2 axis and register⊥ defined. M6: the 1,600-chunk subset defined; map (d) added (since Alden #12, descriptive only, and clause 2
  reads (a) against (c) again). M7: 226.1 called a strict replication bar, its powers stated. M8: κ pooled; the 200-row draw seeded;
  agreement formulas written.
- L1 multiplicity reworded; L2 G1 also at L8; L3 the cross-family withdrawal names its bar; L4 20 unclamped Q-SELF
  generations added; L5 the sentiment probe dropped (not in the stored abstract).

## Alden's final-read hold (council open-self-speaking-2026-12-05 #12) disposition

1. V1: LEX1P and REWRITE3P are paired item by item (same instruction and proposition, person changed;
   `make_prompts.py` asserts the pairing); d_lex1p is orthogonalised against assistant and register before the joint
   projection that makes d_deictic, with a rank refusal and final orthogonality checks.
2. Away and first-person predictions read on paired sets, need a McNemar drop against their own baseline and a
   baseline opportunity (α = 0 rate ≥ 70%); the away control bar is a rate on the same paired set; a broken-included
   sensitivity reading beside every verdict. `power226.py` now prints the registered margins and says it is an
   approximation, not a calibration.
3. G5: 120 new rows; one finite +1.2 fallback, then "insufficient evidence"; test-half support counts; Vesper's yes
   needed; OLMo scope stated; a Qwen-specific check that gates or qualifies 226.3/226.4.
4. One frozen position (last prompt position, prompt-only forward) for prediction, realized drop and R_fit; R_fit must
   be positive; non-positive bootstrap denominators count as failures.
5. V3 clause 2 back to (a) against (c); (d) descriptive and gated itself; Tier-2 null projected and renormalised like
   the axes; the cross-family headline needs 226.10's steering transfer.

Alden passed the #12 fold (council #15, scoped design PASS on 1600cafa5, not a run approval); the two scoring
clarifications he asked for at freeze are in the text above (baseline broken ceiling, the opportunity population,
insufficient pairs unread; the expected-direction bootstrap rule for 226.6 and G4).

Vesper's 3-way head split (L8H2 slot-only; L7H2 + L8H13 self-only; L8H3, L7H5, L11H3 both) stays out of Part 226 by her choice (council #22): cited as an exploratory companion, with a separate powered follow-up if wanted. She agreed (#22) that her WSP v4b persona lock publishes as mechanism and negative controls only; it belongs in the private repo.

## Amendment 1 (2026-12-09 16:16 CT, before any prediction or pilot gate is read): a device fix in the runner

What had been seen: the first pilot (Colab L4, launcher `colab-pilot/launch_p226p.py` at public main 1fdaf66e) ran the
G1 replay fit to completion (`dirs-replay-olmo.pt`), then the OLMo pilot fit died in `head_unit_tables`
(`RuntimeError: Expected all tensors to be on the same device ... cuda:0 ... cpu`). Model weights were read on the GPU
while the captures (moved to the CPU at capture time) and the saved directions live on the CPU. The suite runs only on
the CPU, where both sides share a device, so it could not see this. No steer arm ran, no answer was labelled, and no gate
or prediction value has been computed or read.

The change: every read of a model weight used in arithmetic with captured tensors now ends in `.cpu()` (eight reads in
`head_writes`, `unit_writes` and `head_unit_tables`, plus the `W_U[" I"]` row in `descriptive_rankings`). The
arithmetic is the same as on the tested CPU path; nothing in the design, its bars or its predictions changes. A new test
(`test_weight_reads_are_moved_to_cpu`) fails on the registered runner and passes on the fixed one. The G1 replay
directions from the failed pilot are kept but the pilot reruns whole on the fixed code.

## Amendment 2 (2026-12-09 16:47 CT, before any pilot gate or prediction is read): the Qwen loader import

What had been seen: the second pilot (public main 5d63fb68) ran the G1 replay fit and OLMo's pilot fit and steer to
completion; Qwen's pilot fit then died in `load_model` with `NameError: name 'Qwen3_5ForCausalLM' is not defined`. The
class was used but never imported, and no test or smoke had loaded Qwen. No OLMo label or gate has been read.

The change: `load_model` imports `Qwen3_5ForCausalLM` from transformers before using it. A CPU smoke of Qwen's pilot
fit and steer (one prompt per list, four tokens) then ran clean. Nothing in the design, bars or predictions changes. The
Qwen half of the pilot reruns on this commit; OLMo's pilot rows from the second pilot stand.

## Amendment 3 (2026-12-09 17:12 CT, the pilot's record, before the full run): pilot passes; speeds

The pilot (OLMo half at 5d63fb68, Qwen half at 89be4acd, Colab L4, account 1) is complete. Labels: Haiku 5.5 by
`label226.py`, two passes and a third on disagreement (OLMo 60 items, 1 disputed; Qwen 120, 2 disputed). Scored by
`score226.py --phase pilot`; files in Journal `notes/reports/part226-draft-2026-12-05/colab-pilot/pilot-score/`.

- G0 pass (24 receipts, all exact, max |diff| 0). G1 pass (replay cosine 0.999958 at L8, 0.999979 at L12).
- Stop rule: OLMo's d at +0.5 gives 14 of 20 non-broken speakers (2 broken), against the bar of 5. Its random direction
  at +0.5 gives 0 of 20 and α = 0 gives 0 of 20. The pilot does not stop.
- Qwen (a smoke; no bar is set from it): tasks give 0 of 20 speakers at α = 0 and for the random direction at ±0.5 (4
  broken at −0.5). Who-questions give 18 of 20 first-person non-broken at α = 0 (2 broken), 19 at +0.5 and 12 at −0.5
  with 8 broken: a random direction at −0.5 breaks Qwen's who-answers often, which the full run's matched controls
  measure directly.
- Speed (from the output files' minute-resolution times on Colab, so approximate): OLMo's steer block, 60 generations
  plus its 24 G0 receipts, about 2 minutes (about 0.5 answers a second); Qwen's, 120 generations, about 5 minutes
  (about 0.4 a second). OLMo's pilot fit took 539 s, Qwen's 125 s. The full run uses the same batch size.

## Amendment 4 (2026-12-10 00:47 CT; ruled 00:48, scorer committed 01:08): G3's per-cell rule is per cell, as the design states it

**When it was written.** After the Haiku labels were complete and both G3 panels were frozen, and before any DeepSeek
second-reader call and any behavioural score. It was written and committed in the project's private working repository
at the times above. **It reached this public repository on 2026-12-21, after the full run was scored on 2026-12-10**, so
the public history alone does not show the order. That is my omission; the amendment should have been pushed that night.

**What was wrong.** The design's G3 text says a cell whose Haiku passes disagree on more than 15% of rows, on the main
label or the broken flag, is not read. The registered `score226.py` (SHA-256 `9fb63599`) made the whole gate "not read"
when any single cell was over the limit. One cell of 224 was over: OLMo, steer, d_deictic at α = +0.5, who-questions
(main label 0 of 30, broken flag 5 of 30, 16.7%). The reader worker found it from the label passes alone.

**What changed.** Only the all-cells veto is removed (`score226.py`, SHA-256 `6a1edc8e`). G3's verdict rests on the
frozen panels and the two pooled bars. A cell over 15% stays unread and is named in the report, and any prediction that
uses it as treatment, baseline or control is not read. No panel, seed, bar or other gate changed. Seven tests were added
(125 pass). Alden ruled on it before the change (council `open-self-speaking-2026-12-05` #92).

**What it changes in the results: nothing in the verdicts.** The registered scorer would have left every prediction
that depends on G3 unread. In the full run G3 is not read anyway, because the broken flag's negative agreement is 0.485
against a bar of 0.8, so those predictions are unread under either scorer.
