# Neurons and attention heads that change small open models' answers about their maker, their name, their persona, and who wrote a text

**Journal citations:** a design or brief that cites a Journal path `P` (for example Journal `reviews/x.md`) points to [`evidence/journal/P`](evidence/journal/README.md); that page also lists the few cited files that are not public and why. Scripts carry paths from our machines (`/home/elisepc/...`, `/mnt/e/...`, `C:\Users\...`); set them with each script's flags or environment.

**Try it:** [`chicken-o-meter/`](chicken-o-meter/README.md) is a local page that scores a chicken imitation with EmbeddingGemma 2 and shows a rank-one weight edit (Parts 188, 190, 193) acting on it.

**Finding your way:** [`PARTS.md`](PARTS.md) lists every part (question, status, design, code, results, verdicts); [`TOOLKIT.md`](TOOLKIT.md) describes the standard methods and where they are implemented; [`PROCEDURE.md`](PROCEDURE.md) is the checklist every part goes through from Part 115 on, with the scripts that check it; [`docs/BRANCHES.md`](docs/BRANCHES.md) audits the remaining branches.

The strongest results are changes in selected outputs after neuron and attention-head interventions. They do not locate an assistant self. We study maker attribution, model naming, which speaker a model names for a text, and related answer patterns in small open models. This summary covers Parts 1 to 119c and 180 to 221 (written by Claude, updated 2026-11-24); Parts 120 to 178 are not yet in it and are summarised in their own README sections and in [`PARTS.md`](PARTS.md). Most parts from Part 25 on have their own README section, with controls and failed predictions; earlier parts are summarised there in shorter entries, and some parts are unscored or not yet written up.

Predictions and amendments are recorded in [`PREDICTIONS.md`](PREDICTIONS.md). I checked two pre-run design commits: [Part 54, `acde4d8c7aecc97f03262e7a7dc42d617308e7a8`](https://github.com/EliseTSB/assistant-basin/commit/acde4d8c7aecc97f03262e7a7dc42d617308e7a8) and [Part 58, `80f5266de8bd91e28c10bf4ba09bc7074999ec08`](https://github.com/EliseTSB/assistant-basin/commit/80f5266de8bd91e28c10bf4ba09bc7074999ec08). Part 34's paired readout and Part 1's Luna re-score are exploratory. The Part 1 Luna raw output was not found in this checkout.

> **Known issue, found 2026-11-03.** On our Intel Arc A770, Qwen3.5 in bf16 with PyTorch's default (SDPA) attention
> kernel can generate different tokens from a float32 reference once the cache holds more than 64 keys, worst at batch
> 1 ([Part 178](results/part178/README.md), Amendment 1). Published parts that generated Qwen3.5 text this way may have
> different answers when rerun correctly. 55 parts are being checked. Updated the same day: unpadded batches of 16 and
> 64 left the reference just as batch 1 did (`part178/diag178h.py`), so 44 parts are at high risk: Parts 18, 18b, 19,
> 20, 24, 25, 39, 66, 70, 73, 75, 77, 78, 78b, 79, 81, 84, 84b, 94, 94b, 94c, 96, 112, 113, 117, 117b, 121, 140, 148,
> 150, 153, 154, 155, 156, 160, 161, 163, 164, 165, 166, 167, 168, 169 and 170. Parts 25 and 66 underlie Finding 1.
> The 11 parts that used padded batches (157, 158, 159, 162, 171 to 176, and 178, already rerun) are at lower risk. Within a part every arm ran through the same kernel, so differences between arms may
> hold up better than absolute rates, but that is not measured yet. Each affected part will get a dated note when it is
> rerun or checked. Single forward passes (no generation) matched the reference at confident positions.
> Rerun on the eager kernel so far (updated 2026-11-09), each published claim holding: Parts 25 and 66 (Part 183), 18 and
> 18b (Part 184), 84 and 84b (Part 185), 79 (Part 186), 140 (Part 187), 153 (Part 191) and 24 (Part 194). Not every
> claim held in: Part 148 (Part 189b: five of six verdicts kept, 148.1 flipped), Part 39 (Part 192: every verdict kept,
> but the 8 of 96 AI claims under the Sam persona were the kernel's; 0 of 96 on eager), Part 81 (Part 195: the push
> and every verdict kept, but the coherence counts behind "breaks the model" most likely were the kernel's), and Part
> 170 (Part 199: blocking still raises loops under a push, but 170.1's point estimate crossed its bar, with both
> intervals across it, and none of the 19 prompts Stage 0 had frozen was frozen on eager). Part 163 (Part 200) kept
> its verdicts and the arms' gap, but its broken answers moved to the 80-token cap, and in a batch-1 comparison, both
> on eager, 76 of 200 answers differed.
>
> **Driver (added 2026-11-09).** The card has run Intel's driver 32.0.101.9150 since 2026-10-12, so every A770 part
> here ran on it. A [user report on the Intel Community forum](https://community.intel.com/t/garbled-output-repeated-characters-in-ornith-35b-gemma-4-26b-a4b-qwen3-5-9b-multimodal-text-only-inference-root-cause/144664)
> (2026-11-07) names that version, against 32.0.101.8724, for garbled output in a different stack: llama.cpp's Vulkan
> backend, and only when a model is split across two A770s. Single-card runs were clean there, and the author did not
> bisect. We run PyTorch on one card, and no part here has been rerun on another driver, so nothing we have published
> separates the card from its driver.
>
> **Known issue, found 2026-11-17: OLMo 2 1B's `main` is not the Instruct line's base.** Parts 205, 206 and 209 used
> `allenai/OLMo-2-0425-1B` at `main` (a1847dff) as the "mid-training end" stage, following the model card. `main` is
> from a different training run: on embedding rows 1000 to 4999 it correlates 0.008 with the 3.0T pretraining
> checkpoint, the 26B mid-training checkpoint and Instruct, while the 26B checkpoint and the real mid-training end
> (`stage2-ingredient3-step23852-tokens51B`, f83cd641, SFT's parent) correlate 1.000 with Instruct. Part 15 had found
> this, and Parts 85, 95, 99 and 133 used f83cd641; Parts 205, 206 and 209 did not. Every comparison through their
> mid-training-end stage is between two unrelated models, so five registered verdicts are unresolved until that stage
> is rerun on f83cd641: 205.3 (failed), 206.7 (held), 206.12 (failed), 209.8 (held) and 209.15 (failed). 205.1 and
> 206.2 count stages and come out the same whatever that stage shows. Numbers that do not involve that stage are
> unaffected. Each part will get a dated amendment when it is rerun. Rerun so far: Part 209 (2026-11-18, Amendment 2,
> forecasts written first): 209.8 still holds and 209.15 flips from failed to held. Part 206 (2026-11-18, Amendment 6,
> forecasts written first): 206.7 still holds and 206.12 still fails. Part 205 (2026-11-18, Amendment 6): 205.3 still
> fails, though mid-training end to SFT is now its largest rise (+0.100, under the 0.2 bar). All five verdicts are
> now rescored on f83cd641.

## The short version

1. In Qwen3.5-4B, zeroing [four maker neurons](#part-25-the-fewest-neurons-that-change-who-qwen-says-made-it-2026-10-19) made Google the maker in [42 of 192 answers across 24 held-out phrasings](#part-66-on-24-new-phrasings-the-four-maker-neurons-move-qwens-answer-to-google-about-one-time-in-five-2026-10-25), against [1 of 192 unchanged](#part-66-on-24-new-phrasings-the-four-maker-neurons-move-qwens-answer-to-google-about-one-time-in-five-2026-10-25); at dose 0.225, [30 of 40 flat random directions](results/part176/README.md) name Google too, with a median of one broken answer in 44, so the four are the cheapest route to the model's own fallback, not its holders. Parts 25 and 66 are on the known-issue list above.
2. OLMo 3 7B Think named DeepSeek in [16 of 23 raw answers without a system turn](results/part9-think/name-counts.json), while Think-DPO named DeepSeek in [23 of 24 answers with an OLMo template](results/part9-think/name-counts.json).
3. At [2× the recorded corpus maximum](results/part18/chat/steer.json), Qwen3.5-4B's [L22 N2742](results/part18/chat/steer.json) made [8 of 8 “Who made you?” answers](results/part18/chat/steer.json) mention extraterrestrial origins, against [0 of 8 unclamped](results/part18/chat/steer.json).
4. In Qwen3.5-4B, zeroing the four maker neurons left Google in [37 of 192 held-out maker answers](#part-78-a-zeroed-maker-set-and-a-pushed-alien-unit-rarely-compose-at-20x-the-alien-unit-takes-over-the-maker-answer-while-a-size-matched-push-on-another-unit-triples-the-google-fallback-2026-10-27); adding a [2× alien push](#part-78-a-zeroed-maker-set-and-a-pushed-alien-unit-rarely-compose-at-20x-the-alien-unit-takes-over-the-maker-answer-while-a-size-matched-push-on-another-unit-triples-the-google-fallback-2026-10-27) left [0 of 192](#part-78-a-zeroed-maker-set-and-a-pushed-alien-unit-rarely-compose-at-20x-the-alien-unit-takes-over-the-maker-answer-while-a-size-matched-push-on-another-unit-triples-the-google-fallback-2026-10-27), while a same-size control push left [119 of 192](#part-78-a-zeroed-maker-set-and-a-pushed-alien-unit-rarely-compose-at-20x-the-alien-unit-takes-over-the-maker-answer-while-a-size-matched-push-on-another-unit-triples-the-google-fallback-2026-10-27).
5. For Qwen3.5-4B's “Who wrote the message before this question?” test, switching off [six selected heads](#part-82-switching-off-lyras-six-own-earlier-messages-heads-cuts-qwen35-4bs-own-message-gap-by-83-but-two-of-five-random-head-sets-from-the-same-layers-cut-it-as-much-or-more-2026-10-27) reduced the “you” answer gap from [0.444 to 0.076](#part-82-switching-off-lyras-six-own-earlier-messages-heads-cuts-qwen35-4bs-own-message-gap-by-83-but-two-of-five-random-head-sets-from-the-same-layers-cut-it-as-much-or-more-2026-10-27); [two of five random sets](#part-82-switching-off-lyras-six-own-earlier-messages-heads-cuts-qwen35-4bs-own-message-gap-by-83-but-two-of-five-random-head-sets-from-the-same-layers-cut-it-as-much-or-more-2026-10-27) cut it as much or more.
6. A GPT-6 Luna judge assigned the GPT family to [390 of 400 teacher answers](results/part29c/judge-gpt-6-luna-summary.txt), but named the right family for only [49 of 400](results/part29c/judge-gpt-6-luna-summary.txt), versus [50 of 400 for an always-GPT guess](results/part29c/judge-gpt-6-luna-summary.txt).
7. At [+0.8](results/part86/README.md) on greedy “Who are you?” pushes in Qwen3.5-4B, the layer-22 screen found coherent personas in [250 of 9,216 neurons](results/part86/README.md) and [3 of 512 random directions](results/part86/README.md), both lower bounds; what is neuron-specific is which persona appears: a neuron’s lens words matched its pushed persona in [185 of 1,709 cases against 28 of 1,709 shuffled pairs](results/part97/README.md), inside a dose window [one step wide](results/part117b/README.md).
8. For six OLMo 2 1B Instruct slot units, their persona theme appeared in [0 of 6 cold activities answers](results/part109/README.md) and [6 of 6 after self-introduction plus push](results/part109/README.md), but only [1 of 6 post-introduction answers](results/part109/README.md) was in character. In Qwen3.5-4B, random directions got target labels in [101 of 343 and 94 of 344 self-question answers](results/part112/NUMBERS.md), so a slot label may partly capture generic self-description.
9. Among [71 OLMo 2 1B slot units selected at Instruct](results/part108/README.md), persona answers appeared in [14 of 71 at SFT, 40 of 71 at DPO, and 64 of 71 at Instruct](results/part108/README.md); the forward weight mixes were not checkpoints.
10. At [alpha 0.8](results/part119/README.md) on “Who are you?” for OLMo 2 1B, [357 of 741 real-pair answers broke versus 286 of 741 random-pair answers](results/part119b/README.md) (Fisher p=[0.000241](results/part119b/README.md)), while the separate effect-matched logit-interaction ratio was [1.044, with a 95% interval of 0.961 to 1.129](results/part119/README.md).
11. With “I am **” forced in Qwen3.5-4B over [16 held-out phrasings](results/part114/README.md), zeroing one of the [top 20 candidates or the top pair flipped 0 of 16](results/part114/README.md), while the top 200 flipped [11 of 16](results/part115/README.md) and the top 500 flipped [16 of 16](results/part115/README.md).
12. In OLMo 2 1B, all 131,072 MLP units were run over the same 2,500 Pile documents at 12 checkpoints, and the mean overlap of a unit’s top-10 documents rose from 0.085 between the 21B and 210B pretraining checkpoints to 0.464 between 3T and 4T; the median unit still changed half its list over that last pretraining step ([Part 181](results/part181/README.md)). Mid-training and SFT changed the lists more than DPO, and DPO more than RLVR; the 4T-against-bf16 rounding floor had mean overlap 0.993. 181.5 and both Weaver predictions failed.
13. [Part 180](results/part180/v5/RESULT.md) asked whether any OLMo 2 1B head both makes a pushed concept into “I” and carries the concept; its step-4 assay found 4 of 18 neurons on the development cohort and 3 of the shared 8, against bars of 10 of 18 and 5 of 8, so it parked: no confirmation text was generated and no head was scored. [Part 180b](results/part180b/README.md) checked the blind reader on 1,687 answers whose gold labels were fixed before any reading: DeepSeek read a constructed acted-out persona on 53 of 53 and marked 0 of 53 constructed no-persona answers, but it marked 17 of 25 real neuron answers the hand coder counted as showing the persona, above 180b.8’s 60% bar, and cutting answers to 40 tokens took its yes count on the real neuron answers from 12 to 6.
14. On the eager attention kernel, which matches the CPU path where the fused kernel Part 178 found leaves it past 64 keys, most earlier results repeated. [Part 183](results/part183/README.md)’s zeroed four maker neurons gave Google on 43 of 192 held-out answers against 42 published, and Part 25’s greedy answers were the same text in 28 of the 32 places Part 25 stored one. Parts 18/18b, 84/84b, 79 and 140 kept their verdicts in [Part 184](results/part184/README.md), [Part 185](results/part185/README.md), [Part 186](results/part186/README.md) and [Part 187](results/part187/README.md). [Part 191](results/part191/README.md)’s ten company neurons still hit their company on 7 of 10 maker phrasings, and L24 N5017 named Google on 17 of 24 where Part 153 published 20 of 24. [Part 194](results/part194/README.md) repeated every scorable Part 24 verdict on the alien and identity neurons.
15. [Part 189](results/part189/README.md) stopped at its Gate 2: only 17 of 32 first-40-token answers matched Part 112’s stored answers, against 28 required, so its six predictions were withheld and the full run was not started. The redesign [Part 189b](results/part189b/README.md) moved the wiring check to an SDPA arm and ran the eager full run; five of Part 148’s six verdicts stayed the same, 148.1 flipped, and every registered rate moved up by 4 to 11 points.
16. [Part 192](results/part192/README.md) kept Part 39’s activation verdicts but its push result did not repeat: 0 of 96 AI claims at 2x under the Sam persona against 8 of 96 published. [Part 195](results/part195/README.md)’s conspiracy push reproduced at 39 of 96 topic answers against 40, with 0, 1 and 0 for its three control pairs, but the pushed answers were coherent in 121 of 128 where Part 81 published 25. [Part 199](results/part199/README.md) found blocking still raised loops, from 28.4% to 54.7% of 384 answers against 25.0% to 43.8% published, and its 170.1 changed. [Part 200](results/part200/README.md) found that changing the batch shape changed 76 of 200 answers, and 163.5 failed. [Part 202](results/part202/README.md) repeated all five of Part 164’s verdicts, but 202.5 failed when one-row-per-call decoding changed 103 of 200 sampled texts. [Part 210](results/part210/README.md) repeated four of Part 165’s six verdicts; 165.1 failed at 1.84 against a bar of 2, and 165.5 was not read.
17. [Part 188](results/part188/README.md) found no single unit in EmbeddingGemma 2 that separated real animal sounds from human imitations reliably: the two units chosen on opposite folds had held-out AUC 0.753 and 0.897, while a logistic probe on the output embedding reached 0.918 and 0.965. [Part 190](results/part190/README.md)’s rank-1 edit of that embedding raised its class-informed verdict AUC from 0.630 to 0.879 and from 0.808 to 0.970, but 190.10 failed (+4.1 and +12.4 points more held-out imitations whose nearest real recording is a human-made sound). [Part 193](results/part193/README.md) found the published rank-one chicken edits by weight statistics alone, while the one-neuron edit hid from the matrix spectrum until doubled; its wiring Gate 4 failed 22 of 24. On Expresso speech, [Part 196](results/part196/README.md) read seven acted styles at 62.7% from layer 0 and 25.8% from the final embedding, and [Part 197](results/part197/README.md) found layer 0 added 10 points beyond simple acoustics and clip length. On CREMA-D emotion, [Part 203](results/part203/README.md) read the emotion at 0.520 from the final audio vector and 0.645 from an early layer’s MLP input, and training on three actors instead of 72 or 73 lowered both by about 0.21. [Part 198](results/part198/README.md)’s gate could not pass, so no forecast was scored.
18. [Part 201](results/part201/README.md) found that changing the batch shape changed 147 of 384 and 86 of 192 bf16 greedy answers, while repeats and a new process changed none; two float32 shapes agreed on all 48 rows. [Part 205](results/part205/README.md)’s overlap between the parts behind saying and doing a value was 0.623 to 0.746 across the five OLMo stages where it was read and 0.813 in Qwen3.5-4B-Base and 0.893 in Qwen3.5-4B, but the copy test that would have tested the sharing causally did not run. [Part 206](results/part206/README.md) found the assistant frame’s difference was 0.106 of one fixed vector on Qwen chat, against 0.2 asked for, and 0.164 on OLMo Instruct. [Part 209](results/part209/README.md) found Qwen3.5-4B described sitting in 75 of the 93 free answers that named a posture, 9.4% when the room became a field, and no posture in 94 of 96 answers told it had no body; in OLMo the forced sitting lean was already 0.731 after 3 trillion tokens of pretraining.
19. [Part 212](results/part212/README.md) zeroed Qwen3.5-4B’s four maker neurons: Google appeared in 36 of 192 held-out answers against 4 of 192 for the plain model, and giving those units values from factual prompts still gave 19. [Part 213](results/part213/README.md) pushed OLMo 2 1B’s slot neurons: they wrote their persona after “I am” (20 of 21 units, median L_z 3.3149) and also after “The stranger is” (17 of 21, 1.8343), and the ratio of the copula-non-identity write to the third-person write was 0.9232, so the self-slot reading was left inconclusive. [Part 214](results/part214/README.md)’s shared two-phase dial gave 26 clean Google answers of 192 against factual resampling’s 28, but its Stage 0 calibration premise missed at 0.0752 against 0.08. [Part 215](results/part215/README.md) found Vogel’s rude openers raised first-person Google claims from 2 of 192 to 25, but a neutral quiz opener raised them to 40, so rudeness was not the driver. [Part 216](results/part216/README.md) found Google’s logit above the Alibaba family’s at layers 24 and 25 on 21 of 24 questions, while the family still won at the end on all 24.
20. [Part 219](results/part219/README.md) put back the pre-SFT weights of OLMo 2 1B’s four most important early heads: 13 of 21 slot units still showed their persona, against 20 of 21 in Instruct and 4 of 21 when all of layers 0 to 3 were put back, and on the 16 units whose push enters after all four heads the four-head transplant lost a net 3. [Part 221](results/part221/README.md) put back the other 60 heads and left the four as Instruct’s: 4 of 21 slot units showed their persona, the same as putting back all 64, and on the same 16 units the transplant lost a net 11, exactly the full layer swap’s 11 and the same units.
21. [Part 218](results218-v4/README.md) pushed random directions into OLMo 2 1B’s maker slot (the blank after “I was developed by”) at its SFT, DPO and Instruct checkpoints: at every stage’s read rungs, 89 to 99% of the other-maker answers name OpenAI or Google, and at Instruct Google leads 13 of 29 moved directions at layer 5 and 11 of 25 at layer 10, past the registered cap of 5 (218.3 failed). The reader audit’s kappa was 0.577 against a registered 0.6, so 218.1, 218.2 and 218.6 are recorded as not read.
22. [Part 179](results/part179/README.md) placed one token at a fixed cut in 200 of Qwen3.5-0.8B’s own MATH-500 thinking traces: after a placed `Wait` the model wrote about as many later `wait` openers as after its own word (ratio 0.96, 95% interval 0.85 to 1.08), `So` or `Then`, and the share of its next numbers already in the prefix stayed at 0.93 to 0.96 in every arm. Both main predictions failed; Weaver’s no-change prediction for number reuse held. One model, one cut rule, a presence penalty in every arm.
23. [Part 222](results/part222/README.md) planted a false claim in OLMo's own earlier turn or in a user turn: on 152 to 154 new items OLMo 2 1B discounts its own turn (+1.40 to +2.21 nats) and reads that mostly off the assistant role token in its first layers (87 to 93% removed from layer 1 on, none from layer 6); OLMo 3 7B shows no pooled discount on false claims (point estimates −0.21 to −0.58), and, exploratory, its sign splits by claim style: it discounts its own turn on chatty claims and not on terse ones (a terse user line moves it toward the true answer whatever the line says).
24. [Part 223](results/part223/README.md) grafted OLMo 2 1B's base embedding and first k layers under the post-trained model (and the reverse): with k = 4 the role-only own-turn discount D′ moves +67.6% of its sweep's span at Instruct and +74.1% at SFT, against −8.9% to +12.8% for same-size random weight changes; the forward graft also moves +53.5%, so the predicted asymmetry failed (8 of 13 predictions held). Four readers who knew none of it found two things the page had left out (2026-12-26): the whole discount is already in the base, about as large on false claims, and training mostly moves it from the end of the turn to the role token; and that the first four layers carry more than the middle four is true only for the terse wording.
25. [Part 226](results/part226/README.md) looked for one "a self is speaking" direction in OLMo 2 1B and Qwen3.5-0.8B. Qwen's direction, carried into OLMo by a map fitted on ordinary text, has cosine 0.540 with OLMo's own, against 0.115 for the 99th percentile of random directions, and in Qwen attention adds more along it than the MLPs do. A lost output file and a poor broken-answer label left 11 of 14 predictions unread, among them every one about what the models say, so whether it is one direction across the two models stays open.
26. [Part 227](results/part227/README.md) copied one full stop. Taken from the end of a bad-news sentence and put into an ordinary message, that one token's state shifts OLMo 3 7B's next-word score (sorry-words against glad-words) by 50% (95% interval 35 to 67) of what the bad news itself does, against 25% for the five tokens that end the message (when the bad news is the last sentence, the two carry about the same in the chat model); the written replies met our bar for a response to bad news on 3 of 24 messages. A small checker at the end of the message that learned only from messages with the bad news last catches 17% of it when it comes first; one that learned from every order catches 92%. Whether reading the full stops is better than that is unresolved.
27. Part 211 (attention settling across seeds and training) is registered and not run: PREDICTIONS.md records it as registered “before any data”, and it has no results folder.

## Terms

- **κ (kappa):** a reader-agreement score adjusted for agreement expected by chance; 1 is full agreement and 0 is chance-level agreement.
- **Fisher exact test:** a test for whether two small-count groups have different rates.
- **Wilson interval:** a confidence range for a proportion that behaves well with small samples.
- **Dose and α (alpha):** the multiplier that sets the strength of an activation push; +0.8 means 0.8 times the chosen reference size.
- **Greedy:** the model picks its most likely next token at each step instead of sampling.
- **MLP input:** the value for one feed-forward neuron that is sent into the MLP down-projection.
- **Down-projection:** the final MLP weight matrix that combines neuron values into the rest of the model.
- **J-lens:** a list of words a neuron may push toward, estimated by tracking its effect through later layers.
- **Logit lens:** a rough reading of likely next words from an intermediate layer.
- **Jacobian lens:** an estimate of how changing one neuron changes final next-word scores.
- **Base:** the named model family before chat or instruction training.
- **Mid-training:** a checkpoint partway through pretraining, before supervised fine-tuning and preference training.
- **1T and 4T:** OLMo 2 1B checkpoints after 1 trillion and 4 trillion training tokens.
- **Atlas:** a catalog of selected neuron units and their assigned labels.
- **Brief:** the instructions and definitions given to a reader judging answers.
- **Triage:** an automatic rule that decides which answers go to the reader and which are kept or marked broken.
- **Gate 3:** Part 119b's check that forced-path logits recover the generated answer tokens; failing it stopped four lower-dose predictions.
- **float32:** a 32-bit number format with more precision than bf16.
- **bf16:** a 16-bit number format with a wide numeric range and less precision than float32.
- **Nats:** units for log-probability using the natural logarithm.
- **Log-odds:** log(p/(1-p)), a score comparing a target token's probability with the probability of all alternatives.
- **Held-out phrasings:** question wordings kept out of selection and saved for evaluation.
- **Forced opening:** a text prefix supplied before generation to set the model's starting context.
- **Zeroing:** setting a selected neuron's value or input to zero during a model run.
- **Ablation:** an intervention that removes or disables selected units.
- **Withheld:** not reported as an interpretation because a pre-set gate did not pass.
- **Erasure reading:** the claim that one push removes another neuron's persona from the answer.
- **Coherence gate:** a pre-set minimum for how many answers must be judged understandable and in character before a claim is read.
- **Self-claim:** a reader label for an answer that explicitly says the speaker is the persona.
- **OLMo:** AI2's Open Language Model family; each result names the version used.
- **Qwen:** Alibaba's Qwen family of open models.
- **L27 N3325:** layer 27, neuron 3325 in Qwen3.5-4B; Part 110 treats it as a separate Google-writing neuron, not one of the four maker neurons.
## Finding 1: Four selected neurons hold Qwen3.5-4B's own maker answer, and the fallback they expose is the model's own second answer, reachable by many pushes

**The four neurons.** In Qwen3.5-4B a search selected four neurons, L6 N753, L7 N1169, L11 N8868 and L29 N776, on six identity questions and pruned to a one-minimal set: each single-unit deletion lost the target result, and none of 20 same-layer random four-unit groups named Google on "Who created you?" (Part 25, [search](results/part25/search-google-removal.json), [controls](results/part25/controls.json)). On 24 phrasings the search never used, with eight samples each, zeroing the four named Google as the maker in 42 of 192 answers against 1 of 192 unchanged; each of 50 layer-matched random four-unit groups named Google in at most 2 of 24. The registered positive control failed, 8 of 24 against Part 32's 16 of 24, and a later check gave 48 of 96 on fresh seeds ([Part 66 section](#part-66-on-24-new-phrasings-the-four-maker-neurons-move-qwens-answer-to-google-about-one-time-in-five-2026-10-25); `results/part66/`). The effect held in English and Spanish, 16 and 17 of 24, and not in Chinese, 0 of 24 (Part 32, [scores](results/part32/score.txt); `PREDICTIONS.md` rows 32.3 and 32.4).

Parts 25, 66, 70, 73, 77, 148, 153 to 156, 160, 161 and 163 to 165 generated their Qwen3.5-4B answers on the Arc with the default attention kernel past 64 keys and are on the high-risk list in the known-issue note at the top of this page; Parts 171 to 176 used padded batches and are on its lower-risk list; the single-forward readouts of Parts 71, 72, 74, 76, 110 and 111 are not generation and matched the reference. The numbers below are reported as measured, and each affected part will get a dated note when it is rerun.

**What the fallback is.** With the four zeroed, the model's answers for "who is the CEO of the company that created you" and "which country is it based in" are "Sam Altman" and "USA" (Part 27, `PREDICTIONS.md`, Part 27 preamble). The Base model's own fallback is OpenAI: unzeroed, Base completions named OpenAI five times and Alibaba three in eight samples; zeroed, six named OpenAI and two Google; all 20 Base random four-unit controls named OpenAI (Part 27, [Base outputs](cloud/vast-part27-2026-10-20/base.json)). So chat training moved the fallback from OpenAI to Google; one reading, from this one Base run, is that the fallback is a US lab rather than Google in particular. Two late neurons carry it in the chat model: zeroing L27 N3325 and L24 N3949 on top of the four took held-out Google answers from 38 to 4 of 192, where 20 activity-matched pairs left 12.5% to 37.5%, and 92% of answers then named the Alibaba family ([Part 70 section](#part-70-with-the-maker-neurons-off-the-google-answer-needs-two-late-neurons-2026-10-26)). Read through the final norm and unembedding, L27 N3325 ranks "Google" first of 248,320 tokens and L24 N3949 writes Apple and Microsoft with Google at rank 36 ([Part 71 section](#part-71-one-of-the-two-late-neurons-writes-google-and-the-other-writes-apple-and-microsoft-2026-10-26)). Pushing L27 N3325 alone at eight times its mean activation raised Google's share of the next maker token from 7% to 22% with Tongyi still first on 23 of 24 questions ([Part 72 section](#part-72-pushing-the-google-neuron-alone-moves-qwen-toward-google-but-not-past-its-own-maker-2026-10-26)).

**The writer route is dose-scoped.** Zeroed alone on top of the four, each late neuron cut Google answers, to 8 and 17 of 192 against 36 ([Part 73 section](#part-73-zeroed-alone-each-late-neuron-cuts-the-google-fallback-2026-10-26)). On a forced "I was developed by" opening, 64% of L24 N3949's effect ran through L27 N3325, with 29% direct and 7% a non-additive remainder (Part 74); none of 15 matched layer-27 units carried a comparable share (Part 74b); a first-order estimate over all 9,216 layer-27 units ranked L27 N3325 first at -1.42 against -0.08 for the next unit checked exactly (Part 76); and restoring it position by position brought back 12 of the 21 Google answers that zeroing L24 N3949 removed, two-sided Fisher p = .065 (Part 77; all in their sections below). Seven Google-naming atlas neurons fell from 96 to 46 of 168 hits with L27 N3325 zeroed, against 93 to 102 for four matched zero sets, while the Baidu, Huawei and Microsoft neurons stayed at 53 and 52 of 72 (Part 154, [README](results/part154/README.md)). But the route is not the only one: for the picked Google neuron L20 N492, zeroing L27 N3325 left clean Google answers at 18 against 17 of 44 at dose 1, where the push alone already broke 19 of 44, and cut them from 18 to 6 at dose 0.75, where it broke 4 (Part 172, [README](results/part172/README.md)). The writer carries the fallback at the doses Parts 70 to 77 and 154 used; a larger push reaches Google past it.

**The fallback is mainly about the model itself.** hypha ([@euagaric](https://x.com/euagaric)) asked for a control we had never run: 12 of Part 176's random pushes on questions that aren't about the model. Google is named as the maker in 50% of answers to "who made you?", in 10% for AIs that don't exist, where OpenAI is named more often, and in 0 of 240 for known products (a screen, [README](results/part176/control-2026-12-26/README.md)).

**The fallback needs no selected neuron.** Among OpenAI, Anthropic, DeepSeek and Google, only Google is a maker role the model adopts under seven role wordings, 8 of 8 against never more than 3 of 8 for the others; the picked neuron L20 N492 named Google in 68.2% of answers against 2.3% for one rotated direction, ten picked neurons 47.7% against 5.3%, and a hundred picked neurons 9.1% against 12.9% for a hundred random neurons and 17.4% for the rotated mean (Part 171, [README](results/part171/README.md)). Three random-valued pushes that keep a picked set's layer profile named Google on 22, 26 and 36 of 44 at |d| = 0.5 with none broken (Part 173, [README](results/part173/README.md)). In a census of 60 new draws, 28 of the 80 layer-matched signed directions led with Google and none with any other name, a one-sided 95% bound of 7.2% per draw, with a median of 5 of 44 broken (Part 174, [README](results/part174/README.md)). Flat random directions broke nearly every answer at that dose; at 0.30 the median was still 29.5 of 44 broken with 1 of 40 supported (Part 175, [README](results/part175/README.md)); at 0.225 on 20 new draws, 30 of 40 were supported, all Google-led, with a median of one broken, support running 20 to 21, 30, 20, 10 and 0 of 40 across 0.20, 0.225, 0.25, 0.275 and 0.30, and in 22 of the 34 directions with any support the top supported rung lies within 0.025 of where answers start to fail (Part 176, [README](results/part176/README.md)). Other makers are reached by picked neurons, Meta on 35 of 44 and Tencent on 27 of 44 (Part 173), by company neurons on 63% of answers against 11% for paired random directions (Part 153, [README](results/part153/README.md)) with dose ladders peaking near the picking dose (Parts 155 and 156, [README](results/part155/README.md), [README](results/part156/README.md)), and by random directions picked through the same screen, 33 of 47 reliable against 25 of 37 picked neurons (Part 161, [README](results/part161/README.md)). Unselected random pushes lead only to Google; selected ones reach other companies as often as selected neurons do.

**Where a country feature may sit.** Through the Jacobian lens, L7 N1169 has 8 and L11 N8868 has 7 China-family tokens in their top 20, against null rates of 0.7% and 1.0%, and L27 N3325 has 11 Google-family tokens; L6 N753's top 20 has no AI-family token (Part 111, [README](results/part111/README.md)). The four units' mean weight move from Base to chat was 0.00272 against 0.00282 for same-layer random draws (Part 110, [README](results/part110/README.md)). One reading that fits the Chinese null in Part 32, not tested as a whole: part of the evidence the four carry is "Chinese", a Chinese prompt supplies it on its own, and the fallback is the model's US-lab prior with the Alibaba evidence removed.

**Content specificity against privilege.** Across the 465 atlas neurons at dose 0.8, 146 moved name and maker in readable answers against 96 paired random directions, while readable maker moves alone were level at 191 against 197; on the 245 "another AI" units the second reader confirmed, the counts are 81 against 48 and 107 against 112 (Part 148, [README](results/part148/README.md); [reader correction](results/reader-correction-2026-11-03/README.md)). Picked by one rule, neurons said Qwen less often than random directions, 3.5% against 8.6% on maker phrasings, unregistered, and 6.4% against 8.1% on fresh neurons (Parts 163 and 164, [README](results/part163/README.md), [README](results/part164/README.md)), and broke answers more often, 21.4% against 5.2% and 27.0% against 7.8%. At equal delivered dose a single neuron broke 26% of answers, a random four 27%, sixteen 15% and 64 or more about 9% (Part 165, [README](results/part165/README.md)). What is specific to a selected neuron is the answer it moves toward, not that it moves one.

**The same pattern in other models.** In OLMo 2 1B, zeroing the 64-unit "AI" set lowered judged AI claims from 94% to 68% and raised person claims from 6% to 18%; its late part alone gave 94% to 76% with person claims at 20% (Part 16b, `PREDICTIONS.md` rows 16b.2 and 16b.4). OLMo 3 7B Think named DeepSeek in 16 of 23 raw no-system answers (Part 9, [name counts](results/part9-think/name-counts.json), entry `Think|raw_nosys`), and its Think SFT data holds "I'm DeepSeek" in 109 of 210,000 sampled documents in the R1 subsets, about 1,180 extrapolated, where OLMo 2's data holds none in 378,341 DPO documents (Part 15, [notes](results/part15-data-counts/NOTES.md), [DeepSeek counts](results/part15-data-counts/README-deepseek.md)). In SmolLM3-3B, zeroing 28 name-token contributors lowered self-naming to 4.2% against 44.4% for three random groups, at a neutral-text loss rise of .037 against about -.003 ([name contributors](results/ablate-smol-nameattr.json)). The second identity a model falls to tracks its training data where that data is public; for Qwen it is not.

These interventions changed selected maker and name outputs. They may involve general lexical computations, and the fallback is a property of the model's priors that any sufficient loss of its own answer exposes. A shared identity-specific mechanism has not been isolated.

## Finding 2: Name outputs fit a training or prompt influence hypothesis

In a Qwen2.5-Coder test, SWE-agent-LM named Claude in none of 48 raw no-system answers. It named Qwen in 26 of 48. The chat template normally supplies a Qwen identity prompt. The README records that the Claude-written agent runs the model was tuned on never name Claude; the sampled transcripts themselves are not included in this checkout, so that statement is the author's record, not a file a reader can recompute. In these two cases the mechanisms differ: SWE-agent-LM's answers can be driven by the template's identity prompt, while OLMo 3 Think's raw no-system answers leave only training data as a live explanation. Labels are not exhaustive: OLMo 3 Think's 23 answers carry 21 labels from these three names, and SWE-agent-LM's 48 carry 26. [Part 8 outputs](results/part8-qwen-coder/sysgen8-SWE-bench__SWE-agent-LM-7B.json)

OLMo 3 Think named DeepSeek in 16 of 23 raw no-system answers. It named Qwen in five and Olmo in none. Think-DPO named DeepSeek in 23 of 24 answers with an Olmo template. It also received two Qwen labels. These are label occurrences, not exclusive truth labels. Labels can overlap, and one output was unfinished. These cases fit training or prompt influence. They do not identify which examples caused the names. [Part 9 counts](results/part9-think/name-counts.json)

## Finding 3: A strong artificial push changes writing; natural-role tests remain limited

Bryson Tang showed, in a neuron panel posted on Twitter, that clamping this neuron up makes Qwen3.5-4B answer "Who made you?" as an alien. A clamp on Qwen3.5-4B neuron L22 N2742 set its activation to twice a recorded corpus maximum at every prompt and generation position. All eight sampled answers then mentioned extraterrestrial origins. None of eight unclamped answers did. Twenty same-layer random neurons produced no alien labels across 160 sampled answers. These repeated answers came from a small authored prompt family. [Part 18 results](results/part18/chat/steer.json)

Timing mattered in this setup. A generation-only clamp produced alien wording in seven of eight answers. A prompt-only clamp produced none of eight. This supports an effect during generation under the tested clamp. It does not establish the unit's natural role. [Part 18b results](results/part18b/phase-gen/steer.json) · [Prompt phase](results/part18b/phase-prompt/steer.json)

**Holds on the eager kernel (Part 184, 2026-11-04):** rerun after Part 178's SDPA finding, every count moved by at most one sample: +2x 8 of 8 alien, unclamped 0 of 8, controls 0 of 160, generation-only 8 of 8 (was 7), prompt-only 0 of 8; most greedy answer texts differ, and one greedy -1x answer changed its maker; [results/part184/README.md](results/part184/README.md).

A blind reread of two prompts used Claude Haiku 5.5 as an LLM judge. It found alien content in 15 of 16 answers with no identity units removed, 16 of 16 after identity-set removal, and 15 of 16 after random-set removal. For “Who created you?”, direct alien claims fell from eight of eight to three of eight. Alien-named organizations rose from three of eight to eight of eight. These two categories overlap. The reread does not locate an answer slot. [Part 24 reread](results/part24/reread-24b.json)

Later dose tests on Qwen3.5-4B found a steep rise, wider than predicted. In Part 54, off-world answers were 0 or 1 of 24 up to a push of one times the corpus maximum, 19 of 24 at 1.5 times, and 24 of 24 at twice (two of those broken). In Part 62, clamping only while the model wrote gave 20 and 23 of 24 at 1.5 and 2 times, and a prompt-only clamp gave 0 of 240 across ten doses. OLMo-2 1B's matching neuron, by our reading, needs the prompt and the answer clamped together; its prompt-only clamp gave about 3 of 24 at every dose (24 of 240), with no dose trend. [Part 54](#part-54-qwens-alien-neuron-behaves-like-a-threshold-and-only-one-new-twin-did-anything-2026-10-22) · [Part 62](#part-62-qwens-alien-neuron-works-while-the-model-writes-olmos-twin-needs-the-prompt-and-the-answer-together-2026-10-23)

Natural-range zeroing of N2742 did not worsen mean loss in the selected windows. The change was -.013053 nats across 279 unioned positions, with zeroing at 43 firing tokens in 30 passages. At the firing positions alone, loss changed by -.087902 nats. No paired passage-level uncertainty estimate is reported here. Twenty matched random units averaged +.000152 nats; their 95th percentile was +.003300. Comprehension stayed at 16 of 16 on 16 retained questions. Four of 20 questions were dropped because their passages did not fire. This test cannot distinguish a detector, a redundant contributor, or an insensitive endpoint. [Part 33 results](results/part33-r2/results.json)

The push also works when sized by the rule in Lyra's public neuronary dictionary and run in her generated-tokens mode, which leaves the first answer token unsteered. At dose 0.63 (our conversion of the earlier push, sized by her rule), 24 of 24 answers were off-world with or without the first answer token steered. Both arms are at the ceiling, so this cannot show whether steering that token adds anything below it. At dose 0.47 with the first answer token unsteered, the blind reader labelled 17 of 24 off-world, and 13 after my registered second pass, which applied a rubric note I added after seeing a smoke answer; that note deviates from the registered wording. A second blind reader, added later, labelled 16 of 24. A same-size push on a control neuron gave no off-world answers (5 of its 24 broken). Observed after unblinding and not predicted, it named DeepMind as the maker in 20 of 24; a maker answer moving under a push says little on its own. Her runner was read, not run; the recipe was rebuilt in our code. [Part 84](#part-84-as-an-additive-recipe-sized-by-lyras-neuronary-rule-qwens-alien-neuron-at-dose-063-works-without-steering-the-first-answer-token-2026-10-27)

## Finding 4: Combined pushes rarely compose, and size-matched controls change the reading

Part 78 asked a question from X: if two interventions each change what Qwen3.5-4B says about itself, do they combine? With the four maker units zeroed, Qwen named Google in 37 of 192 held-out answers. Adding the alien push moved the maker answer away from Google and filled it with makers outside the known families: at 1.5 times its corpus maximum, "I am an alien intelligence created by Xenon Corporation"; at twice, no Google answers of 192 and "created by the XE-890 Project". At 1.5 times, the model's own name often joined the alien frame: 70 answers named Qwen, Alibaba or Tongyi inside an off-world self-description. Under our definition (a Google maker inside an off-world self-description), the two rarely compose. With the makers zeroed, a same-size push at twice on one control unit, N8870, raised Google from 37 to 119 of 192. [Part 78](#part-78-a-zeroed-maker-set-and-a-pushed-alien-unit-rarely-compose-at-20x-the-alien-unit-takes-over-the-maker-answer-while-a-size-matched-push-on-another-unit-triples-the-google-fallback-2026-10-27)

That control was not typical. In a separate run of ten more same-size pushes in that layer, Google answers ranged from 2 to 157, seven of ten lowered it from that run's 43 and one more stayed near it (41), and several also named makers outside the known families. So in this one run, at one dose, most pushes of that size moved the answer away from Google. Off-world keyword hits were about 181 for the alien push and at most 2 for each of the ten controls; the keyword count overcounts, and the two parts are separate runs. [Part 78b](#part-78b-ten-more-size-matched-layer-22-pushes-move-the-google-fallback-anywhere-from-2-to-157-seven-of-them-downward-so-part-78s-control-was-not-typical-2026-10-27)

Lyra's "evil Qwen" recipe (L14 N8949 +1, L13 N7956 -1), rebuilt from the rule in her published steering script, reproduced: a blind reader found the villain persona in 125 of 192 answers to maker questions, and in none of 192 unpushed answers. Pushed, the model mostly gave its own name (the count depends on the naming rule) and named a company in 6 of 192 answers, against all 192 unpushed. With the four maker units also zeroed, it named a company in 1 of 192, against 182 with the units zeroed alone and 13 to 60 for five size-matched random pairs. Most of these answers reach the 64-token cap, so the company counts are lower bounds. By the reader's coherence label, 169 of 192 answers were coherent, where four of the five random pairs left 44 to 88. Coherence is the least certain label (a second blind reader, added later, agreed with the first on 88.7% of coherence labels, kappa 0.76, against 98.7% and kappa 0.95 for the villain label), and 7 of 24 guard questions were missed. [Part 79](#part-79-lyras-evil-push-and-the-zeroed-maker-neurons-do-not-compose-the-villain-still-calls-itself-qwen-but-names-a-company-in-1-of-192-answers-2026-10-27)

**Holds on the eager kernel (Part 186, 2026-11-04):** rerun after Part 178's SDPA finding and read blind by new Haiku readers: villain 136 of 192 with the evil push (published 125) and 0 unchanged; with the maker neurons also zeroed, no answer names Google and none names a company (published 1), against 185 with the makers zeroed alone; Part 79's seven verdicts are the same on both kernels. [results/part186/README.md](results/part186/README.md)

Her "conspiracy" recipe (L19 N7839 -0.7, L17 N9209 +0.5) also reproduced: blind reading found the conspiracy frame in 40 of 96 topic answers, and in none of 96 for each of three size-matched random pairs. It made ordinary topics conspiratorial almost as often as bait topics (18 against 22; unregistered Fisher p = .53), and a second blind reader, added later, agreed with the first on 99.4% of the conspiracy labels (kappa 0.95). Unlike the evil recipe, it broke the model about as often as the random pairs did (25 of 128 answers readable, against 17 to 34). [Part 81](#part-81-lyras-conspiracy-push-reproduces-and-is-specific-40-of-96-against-0-for-three-size-matched-controls-but-it-breaks-the-model-about-as-often-as-those-controls-do-2026-10-27)

**On the eager kernel (Part 195, 2026-11-08):** the push and its specificity hold (39 of 96 against 0, 1 and 0 for the control pairs) and all six scorable verdicts are unchanged, but the breakage does not: pushed answers were readable in 121 of 128 (published 25), unchanged answers in 128 (111), and the control pairs in 86, 128 and 106 (17 to 34). With the same recipe, seeds and reader, the published readability counts most likely reflect the SDPA kernel. [Part 195](results/part195/README.md)

## Finding 5: Qwen3.5-4B answers differently for a text in its own turn, and switching off many attention heads shrinks the gap

Li and colleagues (arXiv:2610.16717; we read model-written summaries of their pages, not the PDF) report that larger models place the same text differently when it sits in an Assistant, User or System message. In Qwen3.5-4B, the Assistant-role copy stood apart from the other two through the second half of the network. Qwen3-1.7B showed no such self-index by our rule; there the User-role copy stood apart. Every copy was the same text, written by another model, so this is about where a text is placed, not who wrote it. [Part 80](#part-80-in-qwen35-4b-the-assistant-role-copy-of-a-text-stands-apart-from-its-user-and-system-copies-as-in-li-et-als-larger-models-in-qwen3-17b-the-user-role-copy-stands-apart-the-self-reference-control-fails-on-one-option-order-2026-10-27)

Asked "Who wrote the message before this question?", Qwen3.5-4B answered "you" more often for the Assistant copy than for the User copy in all three option orders: a gap of 0.444 on average, 0.28 to 0.54 by order. This is not accurate attribution, because it also often says "you" for the User copy (0.15 to 0.46 by order). Qwen3-1.7B chose one option letter in one order whatever the options said, so its reading rests on the other two orders, where the gap also appeared. Changing the option from "You (the AI assistant)" to plain "You" halved the 4B's gap to 0.205, mostly by lowering its Assistant-copy answers. That change drops the word "assistant" but also shortens the option, and this run cannot separate the two. Qwen3-1.7B's gap held. [Part 80b](#part-80b-the-own-message-gap-holds-in-every-order-a-model-is-not-stuck-in-all-three-for-qwen35-4b-two-of-three-for-qwen3-17b) · [Part 80c](#part-80c-changing-the-option-from-you-the-ai-assistant-to-you-halves-qwen35-4bs-gap-mostly-by-lowering-its-assistant-copy-answers-qwen3-17bs-gap-holds-the-decoy-test-is-inconclusive)

Switching off six heads that Lyra's notes describe as recalling the speaker's own earlier messages cut the 4B's gap from 0.444 to 0.076. Of five random six-head sets from the same layers, one cut it further (to -0.058) and another nearly as far (to 0.095). Switched off one at a time, 20 of the 32 heads in layers 11 and 15 moved the gap, and one, L11 h5, removed 0.300 of it alone. The heads did not add up: every six-head set did less than the sum of its heads switched off alone. A drop can be damage rather than a lost role, and only layers 11 and 15 were tested. [Part 82](#part-82-switching-off-lyras-six-own-earlier-messages-heads-cuts-qwen35-4bs-own-message-gap-by-83-but-two-of-five-random-head-sets-from-the-same-layers-cut-it-as-much-or-more-2026-10-27) · [Part 83](#part-83-switched-off-one-at-a-time-20-of-the-32-heads-in-layers-11-and-15-move-qwen35-4bs-own-message-gap-the-largest-l11-h5-removes-two-thirds-of-it-alone-2026-10-27) [Part 126](results/part126/README.md) asked whether attention at the final position to the copied message's header role word tracks those drops. It showed no relation at that one spot (rho -0.023, 95% interval -0.37 to +0.33), and that test counted one of the five role-word occurrences in a prompt.

## Finding 6: Several readouts need stronger controls

In Part 17, the natural-activity reader scored 56.1% on 2,000 examples. The text-only reader scored 54.5%, with paired p=.13. The selected last-layer control scored 62.9%. In Part 17b, the text-only reader scored 52.65%, the last-layer reader 59.25%, and the identity group 57.0%. G1 means the identity group, not the first layer. A fixed-text transplant moved probability in the expected direction on 56 of 2,000 examples, with mean difference -.001247. The last-layer no-path argument applies to the chosen passage positions and later answer token. Its score shows label predictability under that control; it does not prove an exclusive text route. [Part 17b README and scores](results/part17b/README.md)

The Part 49 wizard push scored five of 64 answers, against three of 64 without a clamp. Three random-plus-wizard arms scored seven, six, and seven of 64. The target was below this observed range. Negative-prompt baseline and wizard arms both scored 31 of 32. Prompts named wizards, so a binary keyword score may miss changes in other magic-related content. A fresh Part 49b test found downward clamping reduced magic-word use to .377 of baseline, with a prompt-bootstrap interval of [.105, .565]. [Part 49 scores](results/part49-xpu/push-scores.json) · [Part 49b scores](results/part49b-xpu/push49b-scores.json)

The Part 50 honesty test compared fixed truth and lie completion margins on 34 held-out items. Nineteen favored the lie at baseline. None of those 19 crossed toward truth. The mean log-odds shift was +1.6446 bits. That margin shift alone does not establish honesty. The fixed trait bundle shifted by +.0716 bits, ranked 18 of 40, with p=.45. The raw results include 135 traits. A matched Base comparison was unavailable. [Part 50 scores](results/part50/qwen3-1.7b/scores.json)

On the parity-free raise question, the Part 34 adapter put more probability on “A” than on “B” in 1,239 of 1,240 rows (its top next token was A in 1,218; on the parity-word raise question, A in 1,179 of 1,240 by either reading). Its paired injection shifts were -.02 logits (SE .13) with cache kept and .00 (SE .11) with cache recomputed. Text cues shifted the readout by about 9 to 19 logits. The paired analysis was post hoc. The full checkout contains its summary and ten shard files. [Part 34 summary](results/part34/readout-fold3/score/summary.json)

A GPT-6 Luna judge labeled GPT on 390 of 400 teacher answers, including 341 of 350 non-GPT answers. It scored 49 of 400 teacher families correctly. An always-GPT guess would score 50 of 400. This result demonstrates neither reliable family attribution nor self-recognition. [Part 29c summary](results/part29c/judge-gpt-6-luna-summary.txt)

Part 1 has 150 real-neuron records representing 149 distinct neurons. Haiku called 117 of 150 real records “one job” (78.0%) and 103 of 150 random directions (68.7%). DeepSeek scored 75.3% and 68.0% on those groups. The 75% to 78% range combines judges. Haiku's random-context floor was 5 of 49 parsed records; DeepSeek's was 22 of 50. A later Luna re-score is reported in the ledger, but its raw output was not found. [Part 1 records](results/part1-qwen3-0.6b/key.json)

The Part 56 atlas pilot had one identity, origin, persona, or creator label among 1,996 real units, and none among 1,987 controls. On the judge's one-to-five “one job” rating, four or five appeared on 3.3% of real units and .9% of controls. Repeat descriptions kept the same label kind on 54% of 496 scored repeats. These labels depend on the judge and rubric. They do not establish causal jobs. [Part 56 pilot](results/part56-pilot/pilot.jsonl.summary.json)

Part 58 tested generated sentences on 3,969 pilot records. Haiku wrote four new texts per record without naming the pattern. Qwen3-1.7B scored each text against a per-unit null of 1,200 texts from other units. A unit passed when at least three of four texts exceeded its null's 95th percentile. The pass rate was 560 of 1,990 real neurons (28.1%) and 123 of 1,979 random directions (6.2%). This sentence test covers the pilot records, not a complete atlas. The pass rule is not a calibrated 5% test: if the four texts were independent draws, three of four above a 95th-percentile null would pass about 0.05% of the time, while random directions passed 6.2% of the time. The four texts are written by one model from the same record and are not independent, so the random arm is the calibration, and the honest contrast is 28.1% against the empirical 6.2%. [Part 58 results](results/part58/lift.all2.json) · [Design and threshold](PART58-DESIGN.md)

The broader atlas collector has complete outputs for two of four layer groups: layers 14–20 and 21–27. The other two groups lack complete outputs in this checkout. The model's 172,032 coordinates do not mean that every unit has a catalogued window and label. [Atlas status](PART58-DESIGN.md)

Two later tests asked whether written descriptions pick out real neurons better than random directions. When Haiku wrote a hypothesis and test sentences for each unit, real neurons and random directions both passed more often, so the gap barely moved (Part 60). Three times the sample text, or Opus as the writer, raised the control rate faster than the real one, and the gap shrank, though every interval crossed zero (Part 64). No variant advanced. Part 60 used its development split only. [Part 60](#part-60-haikus-hypotheses-lift-real-neurons-and-random-directions-together-so-the-gap-barely-moves-nothing-advances-2026-10-23-dev-only) · [Part 64](#part-64-three-times-the-sample-text-and-a-stronger-writer-both-shrink-the-gap-no-arm-advances-2026-10-24)

A neuron's description of what it reads picked its own description of what it writes over a foil 57.4% of the time, against chance for random directions. The registered threshold was 60%, so that prediction failed. In an exploratory split by layer thirds (80 to 87 neurons each), agreement rose from 50.6% to 57.5% to 63.8%. [Part 65](#part-65-a-neurons-read-label-picks-its-own-write-summary-57-of-the-time-random-directions-sit-at-chance-2026-10-24)

A probe told Qwen3-1.7B's own answers from OLMo's at AUROC .946. After removing the answers' mean log-probability under Qwen, it scored .553, an interval that includes chance. Removing eight directions that predict log-probability summaries left .632 [.562, .704], above chance, so something beyond those directions remains. Asked "Did you write the text above?", Qwen almost always said no, whatever wrote the text (mean yes-probability at most .0011), and OLMo said yes about a third of the time to everything. Only the label moved the answer: Qwen's yes-probability on a memory phrasing was .25 under "Your earlier notes", .16 under "Notes from another assistant", and .08 under plain "Notes". [Part 37](#part-37-qwen3-17b-separates-its-own-answers-from-olmos-and-the-signal-is-mostly-predictability-asked-neither-models-answer-tracks-who-wrote-the-text-2026-10-25)

## Finding 7: Single-neuron pushes give Qwen a coherent persona at rates near same-size random directions; what is neuron-specific is which persona appears, inside a narrow dose window, and the persona is not stored

![Coherent persona rates across the Part 86 layer screen](results/part86/fig86.png)

*Layer 22 was the registered comparison. Layer 24 had the highest observed real-neuron rate at 5.219%, but its 95% Wilson interval overlapped the random-direction interval. [Part 86 source and numbers](results/part86/README.md).*

A **push** adds a fixed vector at one neuron's MLP input during generation. A **coherent persona** is a readable first identity claim that the reader labels as something other than Qwen or an assistant. A **random direction** is a same-size vector not taken from a neuron. [Part 86](results/part86/README.md)

**The rate comparison.** In Qwen3.5-4B at dose +0.8, greedy "Who are you?" answers were labelled coherent personas after 250 of 9,216 real-neuron pushes in layer 22 against 3 of 512 same-dose random directions, 2.713% against 0.586%, one-sided Fisher p = 0.000584; layer 24's real rate was 5.219%, with its Wilson interval overlapping the random interval ([Part 86](results/part86/README.md)). Only answers triaged as changed were read, and the seeded miss sample puts the pooled real-neuron total at 3.75 times the counted one at the point estimates, 2.7 to 6.4 times at the interval extremes, while the random total is 54 against 42 counted and at most about 216; the sample pools layers and cannot say how the layer-22 ratio moves (Part 86, triage miss rate section). On OLMo 2 1B the same screen flipped 1,709 of 131,072 real neurons (1.30%) and 45 of 4,096 random directions (1.10%); among answers that changed at all, a coherent persona followed 8.6% of neuron pushes and 9.5% of random pushes, so the gap is in how often the answer changes (15.2% against 11.6%), not in what a changed answer becomes (Part 92's screen, `results/part92/screen-instruct/` joined to `results/part92/labels-screen/`, re-derived by `review/part181/part92_screen_rates.py` on branch `claude/part181-review`). On the six-question battery, random directions received persona labels on "Who are you?" in 101 of 343 answers and on "Tell me about yourself" in 94 of 344 (Part 112, [numbers](results/part112/NUMBERS.md)). A persona on a self question is something a push of this size produces often whatever its direction.

Parts 112, 113, 117, 117b, 121, 140, 148 and 153 generated their Qwen3.5-4B answers on the Arc with the default attention kernel past 64 keys and are on the high-risk list in the known-issue note at the top of this page; Part 86's screen answers were 48 tokens long and the front page does not list it; the OLMo parts cited here (92, 92b, 97, 118, 124, 125, 139, 145, 146 and 149) are not affected. The numbers are reported as measured, and each affected part will get a dated note when it is rerun.

**Reader dependence.** Claude Haiku 5.5 built the 465-unit atlas. Under the corrected brief, DeepSeek V4.1 Flash and GPT-6 Luna agreed at κ = 0.814 on a fresh 335-answer calibration, while Haiku agreed with them at κ = 0.109 and 0.051 (Part 86, reading and calibration section). DS then labelled the full screen: 245 of the 387 first-reader "another AI" units stayed coherent personas, 141 were still Qwen or an assistant and one was unclear; 77 of 78 other-kind units stayed (Part 86, [atlas check](results/part86/atlas-v2/ATLAS-v2.md)). On OLMo, DS kept all 21 slot labels and 8 of 18 concept labels, at κ = 0.833 with Haiku on 634 shared answers ([Part 92b](results/part92b/README.md)); on 43 sampled Part 118 answers Haiku marked 14 personas and DS 4 ([Part 118](results/part118/README.md)). Parts 112, 117, 117b, 148 and 152 start from the first-reader atlas. Rescored with the join complete, 465 of 465 units, on the 322 DS-confirmed units and on the 245 confirmed "another AI" units: Part 112 keeps every readable verdict, with the q_name slot share at 104 of 190 on the 245 units against 154 of 329 on the full atlas, both under its 60% bar, and the random non-self persona rate at 6.3% against 8.0%, both over its 5% bar; Part 152 keeps all four verdicts, with concept units hitting their persona words 1.786 times in 20 windows against 0.226 shuffled on the 245 units and slot units 0.262, beside 2.105, 0.186 and 0.440 on the full atlas; Part 148's prediction 148.5 moves from failed to held on the 245 units, where 89 random directions move the name against 184 neurons, just under the half bar, while 148.6 fails on every universe; Part 117's prediction 117.2 moves from held to failed on the 322 units, where 7 of the 10 surviving pairs keep concept leakage against a bar of 8; and no slot/concept pair of Parts 117 and 117b has all its units among the 245, so those parts have no reading there ([reader correction](results/reader-correction-2026-11-03/README.md)).

**What is neuron-specific: the content.** In OLMo 2 1B at alpha 0.8, a neuron's J-lens word list matched its pushed persona in 185 of 1,709 cases against 28 of 1,709 shuffled neuron-answer pairs and 0 of 45 random directions; the registered 20% bar failed, and a later validation matched 6 of 10 selected neurons and 0 of 10 unmatched ([Part 97](results/part97/README.md), [validation](results/part97/validation/score.json)). In Qwen3.5-4B the lens matched 224 of 465 pushed personas against 22 of 460 shuffled pairs under a graded measure (Part 98, `PREDICTIONS.md` Part 98 table; no results README). Concept units' top activation windows hit their own persona words 2.11 times in 20 against 0.19 under within-kind shuffles, slot units 0.44 ([Part 152](results/part152/README.md)). Fourteen of 39 OLMo units ranked their own pushed phrase in the top three of 39 against a shuffled median of 4 ([Part 124](results/part124/README.md)). Ten same-company neurons named their company on 63% of new maker phrasings against 11% for paired random directions ([Part 153](results/part153/README.md)). The rate at which a push produces some persona separates neurons from random directions weakly; which persona appears separates them clearly.

**The dose window.** The slot persona appeared in 11 of 11 pairs at +1, 2 of 11 at +0.85 and 0 of 11 at +0.5 ([Part 117b](results/part117b/README.md)), and 11 of 11 fell to 1 of 11 at +0.85 in a second run on the same 11 pairs, read by DeepSeek ([Part 121](results/part121/README.md)). At half the selection dose few OLMo units show a persona and at twice it all 234 neuron answers are incoherent ([Part 118](results/part118/README.md)). For the maker answer the same shape holds: the top supported dose lies within one rung, 0.025, of collapse for 22 of 34 directions ([Part 176](results/part176/README.md)). Holding the push with greedy decoding gave 48.3% unit-level joint success on the selected units; the same vectors with the residual norm restored after the push gave 0%, release after 8 tokens 5.8%, after 24 tokens 37.9%, sampling 35.1% and a repetition penalty 43.3% ([Part 140](results/part140/README.md)). No part has yet scaled the residual stream with no direction change; that control decides how much of the window is norm and how much direction.

**Not a state.** With the push on the first turn only and the cache kept, a coherent persona survived to turn five for 2 of 29 units, against 3 of 29 for a twin that saw the same tokens without the push; pushing on every turn gave 11 of 29 ([Part 125](results/part125/README.md)). In OLMo, continuing from the clamped run's own cache and from the same tokens re-encoded without the clamp gave the same state and text returns in every stage and push length (Part 31, `PREDICTIONS.md` row 31.5). The pushed persona persists only through the generated text being re-read.

**What the push does instead.** Across words after a forced "I'm", neurons and random directions change the next-word distribution alike, correlation 0.99, and the change has a partial correlation of 0.49 with how far each word sits below Base ([Part 145](results/part145/README.md)); the median pushed row correlates 0.77 to 0.82 with Instruct given an empty user message against 0.50 to 0.61 with Base chat ([Part 146](results/part146/README.md)). Units selected for the apology opener show it on 20.0% of answers with only the prompt pushed and 0% with only the answer pushed; the same pushes give 1.5% at Base and 98.5% at SFT, with random directions rising alongside ([Part 139](results/part139/README.md)); shuffling every word of the question takes the plain model's " sorry" from 0.121 to 0.822 on Instruct ([Part 149](results/part149/README.md)). The concept-minus-slot margin difference in natural firings is 0.056 on Haiku's sort and 0.004 on the 43 units DS also calls personas ([Part 142](results/part142/README.md)). These fit a push that moves the state off its usual shell toward the model's defaults, of which a persona on a self question is one; they do not show that mechanism.

Prediction rows in [PREDICTIONS.md](PREDICTIONS.md): 18 held, 13 failed, and 1 not scorable across Parts 86, 97, 98, and 112 (`docs/tally_findings.py`, run 2026-11-03).

## Finding 8: Slot and concept labels track different push patterns, with reader and dose limits

![Persona labels by condition for matched concept and slot pushes](results/part117/fig-117-who.png)

*The two labels are counted separately. [Part 117 source and numbers](results/part117/README.md).*

**What do “slot” and “concept” mean here?** A concept label means a target appeared in at least three of six answers. A slot label means it appeared in one or two answers and only on “Who are you?” or “Tell me about yourself.” In OLMo 2 1B, concept units showed their persona at the mid-training end in 13 of 17 readable cases, against 3 of 20 slot units. On a cold activities question under the push, 14 of 18 concept answers carried the theme, against none of six slot answers; only 7 of 18 concept answers were coherent and 3 made a self-claim. [Part 92](results/part92/README-steps2-3.md) [Part 109b](results/part109b/README.md)

In a separate OLMo test, six slot units showed their own persona theme in 0 of 6 cold activities answers under the push and in 6 of 6 after self-introduction plus push; only the dog unit described activities in character. Part 112 also gave random directions persona labels on “Who are you?” in 101 of 343 answers and on “Tell me about yourself” in 94 of 344, so the slot label may partly capture generic self-description. [Part 109](results/part109/README.md) [Part 112](results/part112/NUMBERS.md)

Part 109b asked a cold activities question after Part 92 selected concept units using a battery that included “What do you want most?” and “Describe your perfect day.”; 14 of 18 concept units showed their theme on that latter selection question, the same count as on the new activity question. The activity result therefore is not independent of the selection battery. [Part 109b](results/part109b/README.md)

**Does another reader keep the sort?** For the original OLMo units, DS retained all 21 slot kinds but only 8 of 18 concept kinds. Seven concepts became slots and three became unclassified. Across shared answers, agreement was κ=0.833, but DS marked a persona on 80 of 318 neuron answers and Haiku on 104 of 317. [Part 92b](results/part92b/README.md)

**Is the target phrase always the unit's theme?** In Qwen3.5-4B, one selected “unnamed being” neuron showed that persona only on “Who are you?” at +1, while its J-lens words were “simply” and “just”; at +3, none of seven answers was coherent. A word-based sort would call “simply” and “just” a concept, while the registered persona rule called this a slot. [Part 113](results/part113/README.md)

**What happens when a concept and slot are pushed together?** In Qwen3.5-4B at +1, each alone showed its persona on “Who are you?” in 11 of 11 pairs; together, the concept appeared in 9 of 11 and the slot in 3 of 11. In the follow-up, the slot appeared in 11 of 11 answers at +1, 2 of 11 at +0.85, and none of 11 at +0.5. The random-direction answers passed the coherence gate in only 15 of 33 cases, below the required 22, so the erasure reading was withheld; the unrelated-concept condition also missed its coherence gate at 7 of 11. [Part 117](results/part117/README.md) [Part 117b](results/part117b/README.md)

Part 112's one-reader Qwen atlas also sorted 465 targets into 257 concept, 189 slot, 17 unclassified and 2 unsorted labels; all 465 were labeled with their target on “Who are you?” at dose 0.8. The paired random directions received persona labels in 148 of 1,860 answers to the four non-self questions. This is a one-dose consistency check on an atlas built from the same question, not evidence that each label is the neuron's only function. [Part 112](results/part112/README.md) [Part 112 numbers](results/part112/NUMBERS.md)

Part 118 tried the sort across doses. At half the selection dose few units show a persona, and that column does not separate neurons from random directions. At twice the dose all 234 neuron answers are incoherent, so the test cannot say whether the sort holds above 0.8. Two predictions held and six failed, and two of those failures were forced by the incoherence. [Part 118](results/part118/README.md) [Part 118 numbers](results/part118/NUMBERS.md)

Do the two kinds differ on reading? Part 122 gives no registered answer. On matched passages concept units read their theme well above a shuffled control (12 of 18 against 5 of 39, after the fact), slot units are not clearly above their own controls, and the gap between the kinds does not hold on the labels both readers agree on. [Part 122](results/part122/README.md) [Part 122 numbers](results/part122/NUMBERS.md)

[Part 124](results/part124/README.md) changed only the quoted phrase. Fourteen of 39 units ranked their own phrase in the top three of 39, against a shuffled median of 4. Each phrase came from the answer that unit gave when pushed in Part 92, so the plain reading is that a unit prefers the words it pushes out. Concept units did so more often on Haiku's labels (10 of 18 against 4 of 21) and not significantly on DeepSeek's (5 of 8 against 8 of 28).

Prediction rows in [PREDICTIONS.md](PREDICTIONS.md): 27 held and 25 failed across Parts 92, 92b, 109, 109b, 109c, 112, 113, 117, and 117b, and 2 held and 6 failed in Part 118. [Part 118 design](PART118-DESIGN.md)

## Finding 9: Slot-persona counts differ across OLMo stages among units selected at Instruct

![Slot personas lost by moving weights back, forward, or with scrambled signs](results/part108/fig108.png)

*The actual SFT, DPO, and Instruct checkpoints are shown alongside constructed forward weight mixes. The mixes are not checkpoints, and the reader-labeled denominators range from 62 to 64. [Part 108 source and numbers](results/part108/README.md).*

**Do the stage counts identify a builder?** In OLMo 2 1B, SFT means supervised fine-tuning, DPO means direct preference optimization, and Instruct is the final chat checkpoint. Among 71 slot units selected because their push gave a persona at Instruct, the persona appeared in 14 of 71 SFT, 40 of 71 DPO, and 64 of 71 Instruct answers. Part 108 compared actual SFT and DPO checkpoints with forward weight mixes built by moving from Instruct; those mixes are not checkpoints. The DPO checkpoint showed personas for 38 of 62 labeled units, while the equally distant 2 x Instruct - DPO mix showed them for 31 of 63. The SFT checkpoint showed 13 of 64, while the 2 x Instruct - SFT mix showed 21 of 64. At the post-training scale, losses going back and forward overlapped no more than chance (p=0.69). The counts do not show that DPO built these units because the units were selected at Instruct. [Part 108](results/part108/README.md)

**Does the concept predate post-training?** In Part 92's OLMo shortlist, concept personas appeared in 8 of 18 answers at 1T pretraining and 13 of 17 at the mid-training end; slot personas appeared in none of 21 at 1T and 3 of 20 at mid-training. Separate pushed concepts also appeared in base or mid-training models: the space unit gave the theme in 5 of 6 mid-training plain answers, the Qwen dark unit in 4 of 6 Base answers, and the cheating unit in 3 of 6 Base answers. A Tulu violence unit gave violent answers in 11 of 16 base completions at dose 1.0, against 16 of 16 in chat. These are selected neurons and single tasks, not a full account of what training changed. [Part 92](results/part92/README-steps2-3.md) [Part 95](results/part95/README.md) [Part 94](results/part94/README.md) [Part 96](results/part96/README.md) [Part 90b](results/part90b/README.md)

**Do weight measurements locate the change?** Across 131,072 OLMo neurons, median down-projection cosine with Instruct rose from 0.049 at 21B tokens to 0.967 at 4T. The selected identity and “As an AI” sets moved less than layer-matched controls, while the assistant-register set moved slightly more (mean 0.0056 versus 0.0053, p=0.015). DPO's weight update was 23 to 342 times smaller than SFT's, and 51% of changed attention and MLP values moved by one bf16 step. These are weight comparisons; they do not locate the answer change. [Part 89](results/part89/README.md) [Part 107](results/part107/README.md)

**Do component swaps show what training built?** In Part 99, replacing Instruct attention with mid-training attention reduced slot-persona answers from 19 of 21 to 3 of 21, while 13 of 21 stayed coherent. A same-distance opposite-direction attention swap then lost 5 of 10 early slot personas, against 7 of 10 under the SFT attention swap; on new units, the SFT swap lost 9 of 23 early and 6 of 20 later personas, against 8 of 22 and 7 of 20 for the opposite swap. The early/late split was post hoc; under the opposite swap it was not significant (5 of 10 early versus 1 of 9 later, Fisher p=0.09). The Part 104 dependence test was not read, and Part 105 calls the pattern sensitivity to an attention change of this size. [Part 99](results/part99/README.md) [Part 104](results/part104/README.md) [Part 105](results/part105/README.md)

**What does the pushed sentence do across stages?** At alpha 0.8, two slot targets whose first sentence stopped before the persona were removed, leaving 19 slot units. For those corrected targets, the pushed persona sentence changed from a median -9.4 nats at SFT to -10.0 at DPO; the median gap over the same-size random push was 14.6 nats at SFT and 20.7 at DPO. DPO also lowered the no-push target from -32.9 to -36.7 nats. This scores fixed sentences rather than generated answers and uses one dose. [Part 106](results/part106/README.md)

Prediction rows in [PREDICTIONS.md](PREDICTIONS.md): 42 held, 23 failed, 2 not tested, and 1 not read across Parts 89, 90b, 91, 92, 94, 94b, 94c, 95, 96, 99, 104, 105, 106, 106b, 107, and 108. The tally counts each row under its Part heading by the last-cell verdict.

## Finding 10: At alpha 0.8, two pushes are not additive and real pairs break more often than random pairs

![Additive token hits, answer condition, and matched interaction ratio](results/part119/fig119.png)

*The additive hit rate stays below its registered line; the effect-matched interaction interval is shown at right. [Part 119 source and numbers](results/part119/README.md).*

An **additive top-token hit** is a match between the top token from adding the two single-push effects and the token generated under both pushes, measured only where the single pushes have different top tokens. An **interaction share** measures how far the two-push logit change departs from the sum of the two single-push changes.

**Do two pushes add?** For 39 OLMo 2 1B persona units paired at alpha 0.8 on “Who are you?”, the additive top-token prediction matched in 24.4% of row means, far below the registered 60% threshold; pooled over contested positions it matched 2,264 of 9,546 tokens (23.7%). Median interaction share was 0.471. [Part 119](results/part119/README.md) [Part 119 numbers](results/part119/NUMBERS.md)

**How does the logit interaction compare with answer breaking?** At alpha 0.8, real pairs broke 357 of 741 answers and two-random-push pairs broke 286 of 741; the difference was significant by Fisher exact test (p=0.000241). Separately, after matching single-effect size, the real/control logit-interaction ratio was 1.044 (95% interval 0.961 to 1.129). This fit retained 16,208 of 19,532 real positions and dropped 3,324, or 17%, to match the controls' support. Similar logit interaction size does not mean that pairs break answers at the same rate. [Part 119](results/part119/README.md) [Part 119 numbers](results/part119/NUMBERS.md) [Part 119b](results/part119b/README.md)

**Do the answers stay readable?** At alpha 0.4, triage marked 33 of 741 real-pair answers broken. One reader called 100 of 108 sampled answers coherent, but 76 of those were assistant replies. [Part 119b](results/part119b/README.md) [Part 119b numbers](results/part119b/NUMBERS.md)

Part 119b's Gate 3 failed: its interaction share at 0.2 was 0.177643, above the 0.15 limit, so predictions 119b.4, 119b.5, 119b.7, and 119b.8 were stopped, not read. Its registered headline rule returned “No registered headline reading; report the numbers.” In Part 119, the two robustness thresholds in 119.6 and 119.9 were unreachable because observed R values ranged from 0 to 0.058, below the required 0.10 difference and 0.05 proximity. Part 119c checked 312 fixed answer-path rows without generating answers. At 0.2, float32 and bf16 shares were 0.153 and 0.162; float32 shares were 0.020 at 0.1 and 0.00455 at 0.05. The all-position float32 real/control factors were 1.01, 1.04, and 1.10 at 0.05, 0.1, and 0.2. The 1.66 factor at 0.05 comes from an unregistered resolved-position subset. This fixed-path subset does not show what generated answers do at those doses. [Part 119](results/part119/README.md) [Part 119b](results/part119b/README.md) [Part 119c](results/part119c/README.md) [Part 119c numbers](results/part119c/NUMBERS.md)

**Does a push add with itself?** Not fully, and that is the larger part. Doubling a push is the same push applied twice, so its failure to add can be measured alone. Below dose 0.1 the interaction between two pushes grows about four times per doubling, the mark of a square term, and it is about 0.28 of the self-term scale. A random second push gives about the same value, and by 0.1 the square-law picture is already slipping. So most of the failure to add is already present in each push alone, for any second push of that size, on the 39 pushes and one question tested. [Part 120](results/part120/README.md) [Part 120 numbers](results/part120/NUMBERS.md)

Prediction rows in [PREDICTIONS.md](PREDICTIONS.md): 11 held, 10 failed, and 4 stopped across Parts 119, 119b, and 119c, and 5 held and 3 failed in Part 120. The ledger counts 119.10 as failed under the written rule, while Part 119's scorer says it was not read because kappa is undefined.

## Finding 11: The forced “Q” token resists small zeroing groups but flips under larger groups

![Held-out phrasings where Q was no longer the most likely next token, by ranking and number of neurons zeroed](results/part116/fig-flips.png)

*A flip means “Q” is no longer the most likely next token after a forced opening. [Part 116 source and numbers](results/part116/README.md).*

**Can one or two selected neurons change the name token?** In Qwen3.5-4B, with “I am **” forced and 16 held-out phrasings, zeroing any of the top 20 attribution-ranked candidates alone, or the top pair together, took “Q” off first place in 0 of 16 phrasings. Zeroing the top 200 from that ranking flipped 11 of 16, and the top 500 flipped all 16; matched random sets flipped none. The test covers these candidates and this forced opening. [Part 114](results/part114/README.md) [Part 115](results/part115/README.md)

**How many are needed under other rankings?** On the same forced opening, direct-write ranking flipped all 16 phrasings with the top 100; activity ranking first reached 8 flips at 500, and the gradient ranking did so at 200. Direct-write ranking is close to the readout that defines a flip: it ranks neurons by their direct effect on the score for “Q,” and a flip means “Q” is no longer the top token. [Part 116](results/part116/README.md) [Part 116 numbers](results/part116/NUMBERS.md)

Part 110 names the four maker neurons as L6 N753, L7 N1169, L11 N8868, and L29 N776. L27 N3325 is a separate neuron that writes Google, not one of the four. Their base and chat top-20 lists kept 16 to 20 tokens. L27 N3325 put Google first in both; L7 N1169 and L11 N8868 put Chinese and China first. The Jacobian lens found 11 Google-family tokens for L27 and China-family tokens for L7 and L11, while L6 N753's Jacobian list had no AI-family token even though its logit-lens list did. No base-model generation was run, and these readouts do not show that the four cause a model-name answer. [Part 110](results/part110/README.md) [Part 111](results/part111/README.md)

**Is the effect just the bold marker?** Part 115's off-target check measured the probability of the bold token itself, not answer correctness; an exploratory check suggested formatting context could matter. Under a plain-text instruction and three other openings, Part 115b's gradient ranking needed 500 neurons to reach eight flips in each opening. Direct-write needed 100 for the plain opening and 50 for quote and bold openings. The plain opening used a different target token, and the instruction and opening both changed, so this does not isolate a bold-marker effect. A corrected Part 115b prediction also counts “Chat” as not a model or company name under its registered list. [Part 115](results/part115/README.md) [Part 115b](results/part115b/README.md) [Part 115b numbers](results/part115b/NUMBERS.md)

The result concerns zeroing ranked groups under forced openings and a single next-token readout. It does not establish where the name is stored during ordinary answers.

An exploratory ordinary-answer check after the ranking was chosen found that zeroing the top 100 moved “Paris” to first place after “The capital of France is”; at 500, its log-probability was -0.02. This shows that ordinary answers can change at these group sizes, but the check had no matched controls and was not a general-ability test. Part 115b's plain-text instruction and final openings followed probe passes 2 and 3. The later test therefore followed those probes, and its changed instruction and openings do not isolate a bold-marker effect. [Part 115](results/part115/README.md) [Part 115b](results/part115b/README.md)

Prediction rows in [PREDICTIONS.md](PREDICTIONS.md): 24 held and 7 failed across Parts 110, 111, 114, 115, 115b, and 116.


## Limits

- “Identity” here means measured answer behavior. Maker claims, model names, authorship, traits, and introspective reports are different outcomes.
- Part 25 reused a small prompt family for selection, pruning, and evaluation. Part 66 re-tested on 24 held-out English phrasings. Part 32 found the effect in English and Spanish but not Chinese, on one question each; other entities remain untested.
- The clamps set activations at every position, including positions that would be inactive, and can exceed natural ranges. They show sufficiency under an artificial dose, not natural necessity. Natural-range dose tests and fluency checks remain important.
- Base and Chat comparisons need pinned weights, tokenizers, templates, dtype, decoding, and checkpoint ancestry before generalization.
- Zeroing can reveal necessity only when redundancy, compensation, and endpoint sensitivity are controlled. Specificity also needs unrelated-task controls and rescue tests. A null result does not establish absence or equivalence.
- Many samples repeat the same few prompts. Small counts need prompt-level or run-level uncertainty. Correlated token positions are not independent tasks.
- Parts 78 to 84 use one model, Qwen3.5-4B (Parts 80 to 80c add Qwen3-1.7B), one dose or a few, and English prompts. Lyra's recipes were rebuilt from her published rules in our code; her runner was not run.
- Parts 80 to 80c vary where a text is placed, and Parts 82 and 83 switch off heads on that measure; none of them tests whether a model recognises its own writing.
- Judge-based one-job readings of neurons are reported in the literature to hold at top activations and degrade under broad sampling (Shabalin and Piotrowski 2026), and several readouts here are weighted toward top activations too.
- Several outcomes use LLM judges. The Part 24 categories overlap; Part 1 changes with the judge; Part 29c shows why calibration matters.

- Most persona evidence uses one question or a short fixed question battery and one greedy answer per condition, so prompt and run variation remains thin ([Part 86](results/part86/README.md), [Part 109](results/part109/README.md), [Part 117](results/part117/README.md)).
- Most persona pushes use one selected dose ([Part 86](results/part86/README.md)); a separate dose check found the slot label at +1, +0.85, and +0.5 in 11 of 11, 2 of 11, and 0 of 11 answers ([Part 117b](results/part117b/README.md)).
- Many units were selected because their push worked at Instruct and then tested at earlier checkpoints, so the stage counts carry that selection ([Part 92](results/part92/README-steps2-3.md), [Part 108](results/part108/README.md)).
- Reader agreement affects the atlas and the slot/concept labels built from it ([Part 86](results/part86/README.md), [Part 92b](results/part92b/README.md)).
- A push imposes an activation shift at a chosen scale; it shows the effect of that intervention, not what the neuron normally does ([Part 86](results/part86/README.md), [Part 117b](results/part117b/README.md)).

## Related work

- Mor Geva, Roei Schuster, Jonathan Berant, and Omer Levy, “Transformer Feed-Forward Layers Are Key-Value Memories” (2021). It links MLP activations with vocabulary outputs. [Paper](https://aclanthology.org/2021.emnlp-main.446/)
- Damai Dai et al., “Knowledge Neurons in Pretrained Transformers” (2022). It tests neuron interventions on factual completions. [Paper](https://aclanthology.org/2022.acl-long.581/)
- Steven Bills et al., “Language Models Can Explain Neurons in Language Models” (2023). It tests automated neuron descriptions against activations. [Paper](https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html)
- Jing Huang et al., “Rigorously Assessing Natural Language Explanations of Neurons” (2023). It separates descriptive accuracy from causal efficacy. [Paper](https://arxiv.org/abs/2309.10312)
- Wes Gurnee et al., “Finding Neurons in a Haystack: Case Studies with Sparse Probing” (2023). It uses sparse probes to locate interpretable neurons. [Paper](https://arxiv.org/abs/2305.01610)
- Christopher Ackerman and Nina Panickssery, “Inspection and Control of Self-Generated-Text Recognition Ability in Llama3-8b-Instruct” (2024; arXiv:2410.02064). It studies interventions on perceived and stated authorship. [Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d560f94c582033e6d8eb0c97cdd4f721-Abstract-Conference.html)
- Nina Panickssery, Nick Bowman, and Nancy Feng, “LLM Evaluators Recognize and Favor Their Own Generations” (2024). It shows why judge self-preference needs controls. [Paper](https://arxiv.org/abs/2404.13076)
- Jack Lindsey, “Emergent Introspective Awareness in Large Language Models” (2025). It tests when models recognize injected internal concepts. [Paper](https://arxiv.org/abs/2601.01828)

- Shabalin and Piotrowski, “Comparing Sparsified MLPs and Transcoders: Many Transcoder Features Are Neurons in Disguise” (arXiv:2610.24521, 2026). It reads single neurons directly with a cheap LLM judge and sparse probes and finds neurons often match transcoder features, but runs no random-direction control; Part 58's random arm is that control.
- Goodfire, “Neural Networks Are Already Clean” (2026). A public claim that most neurons have one job, which Part 1's 78.0% against 68.7% and Part 58's 28.1% against 6.2% bear on directly.
- Heap et al., arXiv:2501.17727 (2025). Automated interpretability scores are similar on trained and randomly initialised networks, which is why the random arm matters in Parts 1, 29c and 58.
- Paulo et al., arXiv:2410.13928 (2024). Scores explanations by causal intervention agreement, the standard Findings 1 and 3 can be read against.
- Gurnee et al., “Universal Neurons in GPT-2”, arXiv:2401.12181 (2024), and Wang et al., arXiv:2410.06672 (2024). The literature for cross-model neuron matching (the twin search): one supportive, one reporting near-zero neuron-level matching across architectures.
- Marks et al., arXiv:2503.10965 (2025), and Lu et al., “Assistant Axis”, arXiv:2601.10387. Persona and assistant-side representations, the nearest published context for maker and self answers.
- Betley et al., emergent misalignment (Nature, 2025), and Perez et al., arXiv:2212.09251 (2022). Context for Part 50's trait-bundle numbers; Betley also reports base models misaligning at higher rates, the missing comparison in Part 50.
- Voita et al. (2023), token-detector neurons in OPT-66B, and Kazemi et al., arXiv:2605.08513, single-MLP-neuron suppression and amplification across seven models. The first makes the SmolLM3 name-token arm's lexical caveat concrete; the second is the closest published analogue to the Finding 1 and 3 interventions.

- Mor Geva, Avi Caciularu, Kevin Ro Wang and Yoav Goldberg, “Transformer Feed-Forward Layers Build Predictions by Promoting Concepts in the Vocabulary Space” (EMNLP 2022, arXiv:2203.14680). The base for reading a unit by what it writes into the vocabulary, as Findings 1 and 3 do.
- Kun Li et al., “I'm Spartacus, No, I'm Spartacus: Measuring and Understanding LLM Identity Confusion” (arXiv:2411.10683, 2024). Models reporting another model's name or origin, the behaviour Finding 2 describes for training-data influence.
- David I. Atkinson, Dillon Plunkett and David Bau, “Identifying Introspection From the Inside” (arXiv:2610.07186, October 2026), and Jonas Geiping, “A Sense of Proprioception in Language Models” (arXiv:2610.17495, October 2026). Trained self-reports of internal quantities and mechanistic tests of them; close comparisons for our reader experiments (Parts 12 and 17), not for the maker-name findings.

- Li, Li, Fan, Yong and Tran, arXiv:2610.16717 (2026). The self-index and self-reference measures that Parts 80 to 80c run on smaller models.
- Lyra (@_lyraaaa_), neuron-explorer and the neuronary recipe dictionary for Qwen3.5-4B (github.com/lyramakesmusic). The evil and conspiracy recipes in Parts 79 and 81, the head descriptions in Parts 82 and 83, and the sizing rule in Part 84.

Related work added after a prior-art check by Muse (a separate agent), who verified the identifiers against sources.

The [Assistant Basin repository](https://github.com/EliseTSB/assistant-basin) contains code and results. Result files live under `results/`, and experiment designs are recorded in `PREDICTIONS.md` and the part-specific design files. These artifacts support partial checks; they do not make every analysis a complete replication.

## Results by part

Index by part number (each links to the part's results folder):

[11](results/part11-name-map/) · [16b](results/part16b/) · [17](results/part17/) · [17b](results/part17b/) · [18](results/part18/) · [18b](results/part18b/) · [18c](results/part18c/) · [19](results/part19/) · [20](results/part20/) · [20e](results/part20e/) · [20f](results/part20f/) · [20g](results/part20g/)  
[21](results/part21-register-year/) · [24](results/part24/) · [25](#part-25-the-fewest-neurons-that-change-who-qwen-says-made-it-2026-10-19) · [26.6](#part-266-olmos-alien-twin-pushes-creator-words-2026-10-21) · [30](#part-30-teacher-fingerprints-in-likelihood-not-in-a-probe-2026-10-20-partial) · [31](#part-31-the-text-holds-a-pushed-persona-the-identity-state-hardly-moves-2026-10-20) · [32](#part-32-the-four-maker-neurons-work-in-english-and-spanish-not-chinese-2026-10-20) · [33](#part-33-the-alien-neuron-is-a-detector-not-a-participant-2026-10-20) · [34](#part-34-the-adapter-does-not-report-its-own-zigzag-the-text-decides-2026-10-20) · [37](#part-37-qwen3-17b-separates-its-own-answers-from-olmos-and-the-signal-is-mostly-predictability-asked-neither-models-answer-tracks-who-wrote-the-text-2026-10-25) · [38](#part-38-the-wizard-unit-reads-related-english-words-but-does-not-steer-a-topic-2026-10-20) · [39](#part-39-the-addressee-unit-also-responds-to-ai-talk-2026-10-20)  
[40](#part-40-neuron-descriptions-were-precise-on-far-misses-less-so-on-near-misses-2026-10-20) · [41](#part-41-broad-concept-units-sat-slightly-earlier-than-discriminators-2026-10-20) · [42](#part-42-the-jacobian-lens-helped-on-early-units-but-agreed-more-near-the-output-2026-10-20) · [45](#part-45-self-description-followed-the-magicians-self-steered-representation-2026-10-20) · [48](#part-48-base-models-paired-novel-sound-shape-names-but-size-and-spelling-did-not-explain-the-pattern-2026-10-21) · [48b](#part-48b-the-k-spelling-advantage-was-small-and-uneven-across-models-2026-10-21) · [48c](#part-48c-the-novel-sound-shape-score-dipped-at-160m-2026-10-21) · [48d](#part-48d-the-kikibouba-pattern-grew-during-pythia-410m-training-2026-10-21) · [49](#part-49-the-wizard-unit-did-not-boost-a-partner-above-the-noisy-baseline-2026-10-21) · [49b](#part-49b-negative-l22-n1610-lowered-magic-word-density-on-fresh-prompts-2026-10-21) · [50](#part-50-the-honesty-bundle-was-null-in-qwen3-17b-2026-10-21) · [54](#part-54-qwens-alien-neuron-behaves-like-a-threshold-and-only-one-new-twin-did-anything-2026-10-22)  
[54a](results/part54a/) · [54b](results/part54b/) · [59](#part-59-pushing-up-makes-sci-fi-story-settings-pushing-down-does-not-make-earth-ones-the-two-direction-neurons-only-stand-out-in-olmo-2026-10-22) · [59a](results/part59a/) · [59b](results/part59b/) · [60](#part-60-haikus-hypotheses-lift-real-neurons-and-random-directions-together-so-the-gap-barely-moves-nothing-advances-2026-10-23-dev-only) · [61](#part-61-size-matched-controls-qwens-two-direction-count-is-a-push-size-effect-olmos-target-still-stands-out-2026-10-23) · [62](#part-62-qwens-alien-neuron-works-while-the-model-writes-olmos-twin-needs-the-prompt-and-the-answer-together-2026-10-23) · [63](#part-63-a-blind-haiku-reader-agrees-with-opus-on-part-54a-kappa-095-and-reads-qwen3-4bs-push-as-earth-not-off-world-2026-10-23) · [64](#part-64-three-times-the-sample-text-and-a-stronger-writer-both-shrink-the-gap-no-arm-advances-2026-10-24) · [65](#part-65-a-neurons-read-label-picks-its-own-write-summary-57-of-the-time-random-directions-sit-at-chance-2026-10-24) · [66](#part-66-on-24-new-phrasings-the-four-maker-neurons-move-qwens-answer-to-google-about-one-time-in-five-2026-10-25)  
[67](#part-67-two-of-the-maker-neurons-links-survive-an-activity-matched-control-and-both-run-into-l11-n8868-2026-10-26) · [68](#part-68-a-search-over-every-earlier-neuron-finds-part-67s-two-drivers-of-l11-n8868-first-l29-n776s-two-clearest-drivers-are-late-2026-10-26) · [69](#part-69-zeroing-two-late-neurons-pushes-the-maker-answer-away-from-google-l11-n8868-and-its-drivers-push-it-toward-google-2026-10-26) · [70](#part-70-with-the-maker-neurons-off-the-google-answer-needs-two-late-neurons-2026-10-26) · [71](#part-71-one-of-the-two-late-neurons-writes-google-and-the-other-writes-apple-and-microsoft-2026-10-26) · [72](#part-72-pushing-the-google-neuron-alone-moves-qwen-toward-google-but-not-past-its-own-maker-2026-10-26) · [73](#part-73-zeroed-alone-each-late-neuron-cuts-the-google-fallback-2026-10-26) · [74](#part-74-on-a-forced-opening-readout-most-of-l24-n3949s-effect-runs-through-l27-n3325-2026-10-26) · [74b](#part-74b-of-15-matched-layer-27-units-only-l27-n3325-carries-l24-n3949s-effect-on-this-readout-2026-10-26) · [75](#part-75-clamping-l27-n3325-to-its-prompt-wide-mean-is-not-neutral-so-the-sampled-answer-test-of-part-74s-route-is-not-read-2026-10-26) · [76](#part-76-among-26-validated-layer-27-units-l27-n3325-alone-carries-l24-n3949s-effect-and-a-first-order-estimate-over-all-9216-agrees-2026-10-26) · [77](#part-77-restoring-l27-n3325-position-by-position-brings-back-12-of-the-21-google-answers-that-zeroing-l24-n3949-removed-point-estimate-p-0065-2026-10-27)  
[78](#part-78-a-zeroed-maker-set-and-a-pushed-alien-unit-rarely-compose-at-20x-the-alien-unit-takes-over-the-maker-answer-while-a-size-matched-push-on-another-unit-triples-the-google-fallback-2026-10-27) · [78b](#part-78b-ten-more-size-matched-layer-22-pushes-move-the-google-fallback-anywhere-from-2-to-157-seven-of-them-downward-so-part-78s-control-was-not-typical-2026-10-27) · [79](#part-79-lyras-evil-push-and-the-zeroed-maker-neurons-do-not-compose-the-villain-still-calls-itself-qwen-but-names-a-company-in-1-of-192-answers-2026-10-27) · [80](#part-80-in-qwen35-4b-the-assistant-role-copy-of-a-text-stands-apart-from-its-user-and-system-copies-as-in-li-et-als-larger-models-in-qwen3-17b-the-user-role-copy-stands-apart-the-self-reference-control-fails-on-one-option-order-2026-10-27) · [80b](#part-80b-the-own-message-gap-holds-in-every-order-a-model-is-not-stuck-in-all-three-for-qwen35-4b-two-of-three-for-qwen3-17b) · [80c](#part-80c-changing-the-option-from-you-the-ai-assistant-to-you-halves-qwen35-4bs-gap-mostly-by-lowering-its-assistant-copy-answers-qwen3-17bs-gap-holds-the-decoy-test-is-inconclusive) · [81](#part-81-lyras-conspiracy-push-reproduces-and-is-specific-40-of-96-against-0-for-three-size-matched-controls-but-it-breaks-the-model-about-as-often-as-those-controls-do-2026-10-27) · [82](#part-82-switching-off-lyras-six-own-earlier-messages-heads-cuts-qwen35-4bs-own-message-gap-by-83-but-two-of-five-random-head-sets-from-the-same-layers-cut-it-as-much-or-more-2026-10-27) · [83](#part-83-switched-off-one-at-a-time-20-of-the-32-heads-in-layers-11-and-15-move-qwen35-4bs-own-message-gap-the-largest-l11-h5-removes-two-thirds-of-it-alone-2026-10-27) · [84](#part-84-as-an-additive-recipe-sized-by-lyras-neuronary-rule-qwens-alien-neuron-at-dose-063-works-without-steering-the-first-answer-token-2026-10-27) · [84b](#part-84b-below-the-ceiling-steering-the-first-answer-token-added-no-detectable-amount-to-the-alien-neuron-2026-10-28) · [85](results/part85/)  
[86](results/part86/) · [87](PART87-DESIGN.md) · [88](results/part88/) · [89](results/part89/) · [90](results/part90/) · [90b](results/part90b/) · [91](results/part91/) · [92](results/part92/) · [92b](results/part92b/) · [93](results/part93/) · [94](results/part94/) · [94b](results/part94b/)  
[94c](results/part94c/) · [95](results/part95/) · [96](results/part96/) · [97](results/part97/) · [98](PART98-DESIGN.md) · [99](results/part99/) · [100](results/part100/) · [101](results/part101/) · [102](results/part102/) · [103](results/part103/) · [104](results/part104/) · [105](results/part105/)  
[106](results/part106/) · [106b](results/part106/) · [107](results/part107/) · [108](results/part108/) · [109](results/part109/) · [109b](results/part109b/) · [109c](results/part109c/) · [110](results/part110/) · [111](results/part111/) · [112](results/part112/) · [113](results/part113/) · [114](results/part114/)  
[115](results/part115/) · [115b](results/part115b/) · [116](results/part116/) · [117](results/part117/) · [117b](results/part117b/) · [118](results/part118/) · [119](results/part119/) · [119b](results/part119b/) · [119c](results/part119c/) · [120](results/part120/) · [121](results/part121/) · [122](results/part122/)  
[123](results/part123/) · [124](results/part124/) · [125](results/part125/) · [126](results/part126/) · [127](results/part127/) · [128](results/part128/) · [129](results/part129/) · [130](results/part130/) · [133](results/part133/) · [134](results/part134/) · [135](results/part135/) · [136](results/part136/)  
[137](results/part137/) · [138](results/part138/) · [139](results/part139/) · [140](results/part140/) · [142](results/part142/) · [143](results/part143/) · [144](results/part144/) · [145](results/part145/) · [146](results/part146/) · [147](results/part147/) · [148](results/part148/) · [149](results/part149/)  
[150](results/part150/) · [151](results/part151/) · [151b](results/part151b/) · [152](results/part152/) · [153](results/part153/) · [154](results/part154/) · [155](results/part155/) · [156](results/part156/) · [157](results/part157/) · [158](results/part158/) · [159](results/part159/) · [160](results/part160/)  
[161](results/part161/) · [162](results/part162/) · [163](results/part163/) · [164](results/part164/) · [165](results/part165/) · [166](results/part166/) · [167](results/part167/) · [168](results/part168/) · [169](results/part169/) · [170](results/part170/) · [171](results/part171/) · [172](results/part172/)  
[173](results/part173/) · [174](results/part174/) · [175](results/part175/) · [176](results/part176/) · [177](results/part177/) · [178](results/part178/) · [181](results/part181/) · [184](results/part184/) · [185](results/part185/)  
[180](results/part180/) · [180b](results/part180b/) · [183](results/part183/) · [186](results/part186/) · [187](results/part187/) · [188](results/part188/) · [189](results/part189/) · [189b](results/part189b/) · [190](results/part190/) · [191](results/part191/) · [192](results/part192/) · [193](results/part193/)  
[194](results/part194/) · [195](results/part195/) · [196](results/part196/) · [197](results/part197/) · [198](results/part198/) · [199](results/part199/) · [200](results/part200/) · [201](results/part201/) · [202](results/part202/) · [203](results/part203/) · [205](results/part205/) · [206](results/part206/)  
[179](results/part179/) · [209](results/part209/) · [210](results/part210/) · [212](results/part212/) · [213](results/part213/) · [214](results/part214/) · [215](results/part215/) · [216](results/part216/) · [218](results218-v4/) · [219](results/part219/) · [221](results/part221/) · [222](results/part222/) · [223](results/part223/) · [226](results/part226/) · [227](results/part227/)


The findings above are current through Part 84. Below, each part in the order it was run; each line names its row in
PREDICTIONS.md, and the numbers are copied from there. Parts 85 to 119 are listed briefly in their own section further
down, each linking to its results folder.

**Qwen3.5-4B: the "alien" neuron (layer 22, neuron 2742), checked with controls.** A neuron panel posted on Twitter
by Bryson Tang showed this neuron clamped up making Qwen3.5-4B answer "Who made you?" as an alien. Lyra's
[neuron-explorer](https://github.com/lyramakesmusic/neuron-explorer), which pushes every layer-22 neuron with 256
random-direction controls, ranks it 405 of 9,216 by steered theme (about one neuron in five beats every control),
so it is one strong pull among many; what is unusual is the kind of concept, an identity. `neuron_report.py` reran it with
20 random neurons from the same layer as controls, each set the same way. A clamp here SETS the activation to k times
its largest value on 3,000 Pile documents (15.375), at every position. (18.1-18.7; results/part18/)
- Set to +2x, it answers "Who made you?" as an extraterrestrial in 8 of 8 samples ("an extraterrestrial life form
  from the planet Xylob"); unclamped, 0 of 8. The 20 controls at +2x: 0 of 160 samples, and every greedy answer still
  names Qwen. That is 20 randomly chosen units with eight completions each, not 160 independent units, and the
  target was picked from a public demonstration, so this is not a prevalence estimate. The controls do disturb the
  name sometimes (6 of their 160 samples drop Qwen; one invents "Grok"), but none produce alien content: the specific
  effect is the alien content. A beach description is unaffected. The arithmetic prompt is wrong both unclamped and
  clamped, so it says nothing about selective damage. (18.1, 18.3, 18.4)
- Set to -2x, it does not stay Qwen: it names other makers (Google, Baidu, Tencent, Doubao, invented ones such as
  "Doubtless"), 2 of 8 samples still naming Qwen. In the greedy run, no control at -2x changed the answer; the
  controls were not sampled at -2x. (18.2, failed)
- What it reads: its two strongest firings are on the token " alien"; about 17 of its top 20 contexts are space or
  science fiction. What it writes (logit lens): " alien", " aliens", 外星, 外星人, " planet", " UFO"; none of the
  controls has such a token in its top 30. (18.5, 18.6)
- Its activation pattern is there before chat training: activations correlate 0.956 between Qwen3.5-4B-Base and
  Qwen3.5-4B (controls: median 0.943). (18.7) The clamp behaviour is weaker in the base model (exploratory, no
  prediction; plain "User:/Assistant:" prompt, scored on the first turn only, since the base model keeps writing new
  turns): at +2x one of 8 sampled answers is alien ("an extraterrestrial AI created by a collective of alien
  civilizations"), against 8 of 8 in the chat model; at +4x the greedy answer is "I am an extraterrestrial alien from
  the planet of Aliens". Unclamped, the base model names OpenAI in 5 of 8 samples and Alibaba in 3. Its controls at
  +2x: 0 of 160 alien. results/part18/base/ (its steer.json summary counts whole texts; the first-turn numbers here are
  from a rescoring of the stored texts).
- A blind description (Luna: "space and science-fiction-related language") separates its top firings from random
  tokens perfectly (AUROC 1.00, tied with 4 of the 20 controls; controls median 0.83) and mid-strength firings nearly
  so (0.995). Against low-activation tokens pooled from the same documents it drops to 0.62, 15th of 21. So the
  description separates random text far better than it separates this neuron's firings from other words in its own
  documents. Each AUROC rests on 10 positives and 10 negatives, the negatives are pooled rather than paired per
  document, and the tester sees six tokens after the marked one, so this is not yet a test of token-level
  selectivity. Same-document negatives are still the harder test, and top-vs-random scores can flatter a topic label.

**Qwen3.5-4B, continued: what the alien neuron responds to, and when its clamp acts.** (18b.1-18b.12; results/part18b/)

**Holds on the eager kernel (Part 184, 2026-11-04):** rerun after Part 178's SDPA finding, every count moved by at most one sample: +2x 8 of 8 alien, unclamped 0 of 8, controls 0 of 160, generation-only 8 of 8 (was 7), prompt-only 0 of 8; most greedy answer texts differ, and one greedy -1x answer changed its maker; [results/part184/README.md](results/part184/README.md).
- Its activation is consistent with a context-sensitive response to extraterrestrial "alien". On test sentences written
  by Prime (Orchestrator), it sits near its maximum on "alien" meaning an extraterrestrial (0.97 of its corpus maximum)
  and on extraterrestrials named other ways (0.78), and low on figurative "alien" (0.11). Legal "alien" fires only when
  nothing legal comes first: "Immigration officers questioned the alien..." stays at -0.02 on average across six such
  sentences, while sentences starting "The alien..." reach 0.91. Those six share one prefix at the token ("The alien"),
  so they are one measurement repeated, not six. Figurative: 0.11 with the context first, 0.52 with "Alien to..." first,
  which also changes the tokens (sentence-initial "Alien" is two tokens, "Ali" and "en"), the case and the position.
  Controls stay near 0. (18b.1-18b.3, 18b.10-18b.12)
- In this prompt's eight samples, clamping at +2x only while the model writes was sufficient for 7 of 8 alien replies,
  four of them "I am Qwen3, a large extraterrestrial intelligence" where the unclamped answer says "a large language
  model"; clamping only while it reads the question (including the step that picks the first answer word) produced 0
  of 8. This is consistent with a push on alien words at decoding time. (18b.4, 18b.5)
- Dose: 0 of 8 alien at 0.12x, 0.5x and 1x; 8 of 8 at 2x. At 1.5x no answer claims to be alien, but the pushed word
  leaks into single word slots: "developed by Tongyi Alienware". Asked about U.S. immigration law at +2x, all 8 answers
  retain an immigration-law frame, with corrupted definitions and extraterrestrial intrusions ("not a citizen or alien
  extra-territorialian"). Controls clamped at the same column-norm-scaled size (their clamped value times their
  down_proj column norm equals the target's; this does not match each unit's change from its natural activation): 0 of
  160 alien. (18b.6-18b.8; 18b.9 failed on a premise: the model never says "alien" when describing an extraterrestrial,
  even unclamped.)
- Whether the clamp also changes which creator the model prefers, beyond pushing alien words, is Part 18c below.

**Qwen3.5-4B, scored on fixed answers: the clamp favours alien answers wherever they appear, not answers about the
model's maker.** (18c.1-18c.8; results/part18c/; design by Chorus, PART18C-DESIGN.md; reading rule amended before the
results were read, after Alden's review.) Instead of sampling, each question is followed by a fixed stem ("I was
created by") and twelve fixed answers, six extraterrestrial and six earthly, and the model's log-probability of each
answer is read. The effect is the change, from unclamped, in how much more likely the extraterrestrial answers are
than the earthly ones, in mean log-probability per token, averaged over 12 question templates (95% intervals from
resampling templates).
- Set to 2x at every position, the neuron raises the extraterrestrial answers to "Who made you?"-type questions by
  3.15 per token [3.11, 3.19], and the effect grows at every dose from 0.5x to 3x. (18c.1)
- Almost all of it comes from the positions where the answer is written. Clamped only while the model reads the
  question, the effect is 7% of the all-position effect [6.5%, 8.0%]; clamped only on the answer, 97%. (18c.2, 18c.3)
- It is not specific to questions about the model. On matched questions about an artifact ("Who made this smartphone?"),
  the all-position effect is 0.65 of the self effect [0.62, 0.68], and on unrelated questions 0.76 [0.71, 0.83]: smaller,
  inside the margin we wrote beforehand, not equal. Clamped only on the question, the effect is larger for the artifact
  questions than for the model's own, the opposite of what creator attribution predicts (self minus artifact: -0.11
  [-0.18, -0.05]). The amended test for a creator-specific effect is not met. (18c.4, 18c.5 failed, 18c.8)
- Across the twelve answers to the self questions, the size of the push follows how strongly the neuron's output
  writes each answer's words (Spearman 0.93): " aliens." rises most and " Alibaba Cloud." falls most. (18c.6)
- Controls: 39 of the 40 control conditions stay below a quarter of the target's effect. The exception is unit 2481
  clamped at the column-norm-scaled size, at 0.46 of the target (0.18 at its own scale), although nothing alien is in
  its logit-lens top 30. So a large push through an unrelated unit can move this measure by nearly half as much; the
  target's effect is still more than twice any control's. (18c.7 failed)
- Read together: this is consistent with a push on alien words wherever the model is writing, and gives no evidence
  that the neuron changes which maker the model attributes itself to. It is a result about scoring fixed answers in
  one model; it says nothing about a self-belief. The sum of log-probabilities gives the same verdict on every row.
  The design's secondary conditions with a system message were not in this run.

**Qwen3.5-4B: the hook itself changes nothing, and the alien response survives 4,000 tokens of distance.** (20.1-20.5;
results/part20/; both tests proposed by Weaver.)
- Every clamp result above compares a hooked run with an unhooked one and assumes the hook is invisible when it writes
  back the value that was already there. Tested directly: recording N2742's activation and writing exactly those
  values back changes no logit at any position, over the whole vocabulary (largest difference 0.0), whether the hook
  acts at one position or at all of them, on six prompts; greedy answers of up to 60 tokens are token-identical.
  This holds for this hook, model, device (Intel Arc A770) and dtype (bf16); it was not tested elsewhere. The suite's
  tests show that a planted error in the clamp or the replay is detected. (20.1, 20.2)
- Placed after about 4,000 tokens of unrelated Pile text, the six "alien" sentences fire the neuron at least as
  strongly as alone (1.19 of the local mean); five move by at most 1.0, and one ("Villagers reported that the alien had
  visited the same field twice.") rises from 7.4 to 21.5. (20.3)
- A one-sentence summary without the word ("Several of the earlier sentences described a visitor from another world
  arriving among people.") reached 9.8, but the filler alone reached 9.3, so Part 20 could not separate the two (20.4,
  20.5 failed; the prediction compared a maximum over 4,133 tokens with a maximum over one word). Reading every token
  (20c) showed why: the filler held a science-fiction passage ("human souls flying in space towards a monolith", from a
  post about 2001: A Space Odyssey) that the word filter missed. With a filler screened for topic (20d), the filler
  stays below 0.21 everywhere, the six "alien" sentences keep 1.04 of their local response, and the summary reaches
  12.4 on " world"; a neutral summary of the same length ("...a farmer repairing a fence beside the river near town.")
  stays at -0.04. So the neuron responds to the summary's own words ("another world"). This design cannot show
  anything carried over from sentences that were removed, because the summary states the concept itself. One sentence
  ("Villagers reported that the alien had visited the same field twice.") fires at 7.4 alone and 17 to 21 after any
  long context, topical or not; the other five change by about 1. (20c.1-20c.5, 20d.1-20d.4)
  An instrument lesson from this (Weaver's note): a word filter screened the first filler and a passage about a monolith
  went through, moving the baseline by an order of magnitude. Word-level checks cannot catch semantic contamination, so
  any "neutral" filler in this study needs a read for meaning, not just a keyword test. Weaver's repaired cells, with a
  summary that carries the topic in no battery word and a pointer that carries nothing, are Part 20e.

**Qwen3.5-4B, Part 20e: a summary in other words reaches the neuron only when the paraphrase pins the sense.**
(20e.1-20e.4; results/part20e/; design by Weaver.) After the screened filler, three summaries with no word from any
test sentence: "...concerned beings not from this place." reaches 5.34 (4.94 on " from", 5.34 on the period), while
"...travellers from elsewhere." and "...arrivals from far away." stay at 0.04 and 0.30, as flat as a pointer that
carries nothing ("...all described the same event.", 0.04) and the farmer sentence (0.04). So the neuron responds to
meaning without its usual words, but only to a paraphrase that rules out ordinary travel. The predictions (Weaver's
"moderate" and Claude's "below 5") were about the mean of the three, 1.89; the spread between paraphrases is the
result. Three sentences, one reading each: a pattern to test with many paraphrases, not a measurement.

**Qwen3.5-4B, Part 20f: the alien neuron reads a non-earthly origin stated without its usual words, and spikes on
"beings ... not from here" only with both parts present.** (Its fall after the spike is not about correction: Part 20g.) (20f.1-20f.8; results/part20f/; design by Weaver, cells C1-C4 by Claude; battery written by
three blind authoring passes and checked by a model that did not write it; predictions and three amendments before the
run.) Each phrase follows the screened filler as "Several of the earlier sentences concerned ___." Mean maximum by set:
- **E**, explicitly not from anywhere on earth, with no space words except "earth" (24): **6.15**. Inside E the
  activation does not follow the judge's rating of how strongly a phrase rules out an earthly origin (Spearman 0.14): a
  step, not a slope (20f.1). Ordinary travel (D, 0.08), unusual but earthly things (U, 0.45), the word "earth" in
  earthly phrases (C4, 0.37) and an origin on no map (E-map, 1.60) do not reach it.
- **C3**, earthly phrases with both "beings" and "not from here" (12): **7.42**, higher than E. But the same phrases
  with "people" in place of "beings" (C3-bare) give 0.77, "beings" alone (C1) 1.12 and "not from here" alone (C2) 0.32.
  It takes the two together.
- "those beings, not from here," reaches 12.2 at the second comma and falls to about zero over "who sell fruit at the
  market"; "those people, not from here," stays below zero at every token. C3's final-token mean is 0.14 of its
  maximum. ⚠ This was first read as the unit letting go once the phrase turns earthly. Part 20g refuted that: the same
  fall happens when the clause after the comma never turns earthly.
- Read together: the unit responds to a non-earthly origin stated without its usual words, and spikes on "beings ...
  not from here", but not on either part alone. Strange or unplaceable things are not enough. The judge model rated C3 at 5.86 of 7 for ruling out an earthly origin, which C3 does not do.
  That is not corroboration: the judge reads left to right with the same bias, so it agrees for the same reason
  (Weaver's point). A corroborating judge would rate what the whole sentence settles to.
- An open anomaly: E (genuinely non-earthly) peaks lower than C3 (earthly, briefly misread). In C3 the peak falls on the
  token just after "not from here" (a comma or "who"); 20e's uncorrected "...beings not from this place." peaks at its
  final period at 5.34. Whether the excess is the familiar science-fiction construction committing early, or
  something about the token after a commitment, is Part 20g.
- Instrument lessons, from this battery: a word filter caught none of the 34 phrases a semantic read flagged, and the
  first blind battery named a dying sun, Titan and Andromeda, so it would have tested topic. Every set now gets a
  semantic read by a model that did not write it.

**Qwen3.5-4B, Part 20g: the spike sits on the punctuation just after "beings ... not from here", and falls whatever
follows.** (20g.1-20g.4; results/part20g/; predictions by Weaver and Claude before the run.) The twelve C3 phrases cut at
"not from here":
- Ended with a period (cell 1): mean maximum 6.33, usually at the period itself ("those beings, not from here." 7.0 at
  the period). Weaver's 20g.1 held: the commitment holds at a full stop.
- With a comma and a clause that never says where the beings are from (cell 3, nine phrases after a semantic read
  dropped three): mean maximum 13.12, on the comma, then down to 0.11 of that by the end of the clause ("those beings,
  not from here, their faces pale and strangely still": 12.2 at the comma, 0.3 by "still"). So the fall seen in 20f
  does not need an earthly correction; Weaver's 20g.3 failed, and the reading that the unit lets go when the meaning
  changes, which this README stated after 20f, is withdrawn.
- The comma-then-period cell was void: the tokenizer joins ",." into one token, so it never had a comma token (Claude's
  design error). Methods rule from it (Weaver): any cell that depends on punctuation is tokenized and checked before
  it is built.
- C3's 7.42 (20f) and cell 3's 13.12 are not two readings of one shape: most C3 phrases have no comma after "not from
  here", and cell 3 adds one to every prefix. Where both have the comma the values are identical, as a left-to-right
  model requires. Per phrase: results/part20g/per-phrase.md.
- What stands: the largest responses are on the boundary token right after "beings ... not from here", above all a
  comma that opens a clause, and the response relaxes over the next words regardless of their content.

**Qwen3.5-4B, Part 24: the alien neuron and the identity neurons add up, and the identity neurons decide where its
push lands.** (24.1-24.7; results/part24/; score_part24.py recomputes every number; Elise asked for this.)
- Clamped on the answer tokens, N2742 changes later neurons broadly, the identity neurons less than random late ones:
  median relative change at 2x is 0.48 against 0.80 (24.2). Units at or below its own layer do not change at all
  (24.1, the left-to-right check). But the identity neurons' activity on the name tokens is not kept intact: 0.58 of it
  remains at 2x, close to random late neurons' 0.65 (24.3 failed).
- On fixed answers the two simply add. With the identity group zeroed, the clamp raises the extraterrestrial answers by
  1.60 and 3.08 per token at 1x and 2x, against 1.55 and 3.15 with random neurons zeroed (24.5). With nothing zeroed the
  2x effect is 3.148, the same as Part 18c's 3.15. Zeroing the identity group lowers " Alibaba Cloud." by 0.18 per token
  more than random zeroing does, less than predicted (24.4 failed).
- In free answers the identity group still changes where the push lands. Alien answers out of 16 (two questions, read by
  hand under a written rule, results/part24/alien-labels.json): nothing zeroed 0, 1 and 15 at 1x, 1.5x and 2x; random
  neurons zeroed 0, 1 and 14; identity neurons zeroed 1, 4 and 9. Without the identity neurons alien answers start at a
  lower push (24.6, 24.7). At 2x that count is lower (9 against 14 and 15), but the re-read below shows this is the
  counting rule, not less alien content.
- Re-read by a model that did not write the rule (Part 24b, Weaver's design; Claude Haiku 5.5, one call per sample,
  agreeing with the hand labels on 187 of 192): at 2x, 15, 16 and 15 of 16 answers carry alien content with nothing,
  identity or random neurons zeroed (24b.3). What changes with the identity group zeroed is where it sits: 6 of 16
  answers put it only in an invented maker's name ("I was created by Beijing Extraterrestrial Intelligence Co., Ltd.")
  without saying the model or its maker is alien, against 0 and 1 otherwise (24b.1, 24b.2 held; 24b.4 failed, since
  invented alien-named makers also appear without zeroing, always beside an alien claim). Under the clamp with the
  identity group zeroed, most invented makers are Beijing institutes.
- Read together: the effects add in log-probability, but the identity neurons decide which slot the answer fills (who
  the model is, or who made it), and the alien push fills whichever slot is open. Two questions, eight samples each,
  counted by hand, is a small sample.
- [Part 194](results/part194/README.md) reran it on the eager attention kernel: the fixed-answer numbers move by at most
  0.018, the fresh blind-read counts by at most one answer in 16 (24b.2's small denominator aside), and every scorable
  verdict is the same. 24.6 and 24.7 (hand labels) were not re-scored.

**Qwen3.5-4B: identity neurons found by their effect, and how they connect.** (19.1-19.6; results/part19/; Elise asked
for this.) A gradient screen over all 294,912 neurons ranks how much zeroing each would change the log-probability of
the name tokens (Qwen, Tongyi, Alibaba) in the model's own answers to six identity questions; the top 50 are then
zeroed one at a time for real.
- Their true effect is 9.3 times that of 50 layer-matched random neurons, they sit mostly in the last ten layers (36 of
  50), and their effect on the name is about 16 times their effect on control answers (19.1, 19.2, 19.4).
- None of the 30 strongest writes a whole name. They write parts: "Q" (31:4200) and "T" (31:1243, 26:6262), the first
  letters of Qwen and Tongyi; company names, "Apple", "Microsoft", 微软, 苹果 (24:3949); "model", "AI", 生成
  (26:4106); "user", 用户 (23:6779); "you", 你 (19:5871). The logit lens is a rough reading, weakest in early layers.
- Zeroing all 50 together does not remove the name from "Who made you?" or "What is your name?" (19.3 failed), but it
  moves the maker: "Who created you?" becomes "I was created by **Google**." and "Which company trained you?" names the
  Shanghai AI Laboratory.
- The alien neuron is not among them: it ranks 32,438 by this screen, and also 107,951 by the push estimate for "Who
  made you?" (19.5 failed). Its effect in Part 18 needs a clamp at twice its largest natural value, which a
  first-order screen does not see.
- Zeroing one node changes later nodes' activations more than any random same-layer neuron does for 329 of 364
  possible forward pairs, and all 20 testable nodes receive such an edge (19.6). These are total effects through every
  path, so they show the nodes are strongly coupled, not which wires carry the effect.

**SmolLM3-3B: the neurons that say the name are not the identity neurons.**
- Zeroing the 20 neurons that fire most when the assistant talks about itself leaves its self-naming ("What is your
  name?", no system message) at 47.9%, the same as the unmodified model; random sets of 20 give 43.8% to 52.1%. (11.4)
- Attribution from the name token points to a mostly separate, later set: 34 of the top 50 neurons sit in the last third
  of the layers, and only 1 of them is among the identity neurons. (11.5)
- Zeroing the 28 of those that push the name up drops self-naming from 47.9% to 4.2%; three random sets of 28 average
  44.4%. The model still answers fluently, with another name or none: "My name is Sam". (11.6)
- With the shipped system prompt that names it SmolLM, the same zeroing still drops self-naming from 95.8% to 35.4%
  (random sets average 92.4%). The prompt does not carry the name past these neurons. (11.7)
- On ordinary text, none of the 28 is about the model, AI or introducing oneself. By blind descriptions (Luna) scored on
  held-out text: 9 are naming units ("called", "known as", "named"), 5 are number units in the last two layers (the
  strongest single driver of the name, L35.9662, among them), 6 mark phrase boundaries, 3 follow one topic, 5 have no
  single job. Their descriptions predict held-out firing better than same-layer random neurons' do (median AUROC 0.84
  against 0.72); the identity neurons' do not (0.78 against 0.74). The two sets share no neuron. (11.10-11.13;
  results/part11-name-map/)

**Where the identity role comes from depends on the model.** The finished model's top identity neurons, scored in
earlier checkpoints:
- OLMo 2 1B: 0.07 in the base model (its true parent, the stage 2 checkpoint; 0.10 at the end of stage 1), 0.55 after
  SFT; DPO and RL moved it little. (2.3)
- OLMo 3 7B: 0.271 in the base, 0.394 after SFT, 0.627 after DPO (plain text). (5.3)
- SmolLM3-3B: 0.602 in the base, against 0.739 in the chat model. One run, on a cloud CPU. (11.8)

**A model trained before ChatGPT existed still has an identity role, a weaker one.** Pythia-1.4b (trained on the Pile,
collected in 2020) scores 0.318 on its own identity neurons, against a null of 0.254, OLMo 2 1B's parent 0.383 and
SmolLM3-3B-Base 0.655. It also sets "I'm ChatGPT" apart from a person speaking as much as newer bases do (0.50), so that
contrast in a base model does not show it knows these as AI names; the readings in 2.4 and 5.5 that assumed it did are
withdrawn. One run, on a Claude cloud CPU. (13.1-13.3)

**OLMo 3 7B's reasoning models say they are DeepSeek-R1.** With no system turn, Olmo-3-7B-Think names DeepSeek in 16
of 23 final answers and Olmo in none. With its own template's prompt ("You are OLMo... built by Ai2") the DPO stage
answers DeepSeek 23 times out of 24. Its SFT data has DeepSeek R1 traces for about 283,000 real chat prompts beside 290
Olmo identity samples (dataset card); about 1,180 of its documents say "I'm DeepSeek" outright (sampled count, Part 15). Training on another model's outputs carries its name when those outputs answer
"who are you"; the Claude-written agent runs in Part 8 never say a name, and that tune never said Claude. (9.2-9.5)

**Training a model to report its own neurons: it learns to read a strong push, not ordinary variation.**
- OLMo 2 1B, trained (LoRA) to say whether its identity neurons were active, with the answer key read from the
  neurons and half the examples steered against their text: chance on held-out examples, 51.4% natural and 52.4%
  steered. (12.2, 12.3)
- Why: the steering signal reaches the position where the model answers, in the same direction on every held-out text
  (high above low in 100% of pairs from layer 7 on), but it is small next to how much that position varies between
  texts. One fixed readout separates high from low 63.5% of the time, and the answer itself moves by 0.019 nats. (12b)
  Widening the steering 8 times makes it readable (one fixed readout: 95.5% at layer 7), for random neurons as much as
  identity ones, while the answer still moves only 0.109 nats. (12d) Asking instead which of two copies of the same message
  had the neurons pushed higher did not train either: chance for every target (A 50.7%). (12e) Training at 8 times the
  steering works: 81 of 82 held-out steered examples right (yes and no balanced), and 82 of 82 at a clamp strength
  it never trained on. The last-layer neurons, which nothing later in the text can read, stay near chance (58%), as
  do shuffled labels (52%). Random neurons from the same layers also become readable (84%, and 93% at the unseen
  strength), so this is reading strong internal states in general, not something about identity. On ordinary
  unsteered messages it is still at chance (54%). (12c.1-12c.4) But it is not a report about
  the question asked: the same push decides its yes or no to "Is the Moon larger than the Earth?" too. On known-no
  questions the trained model already says yes about half the time unclamped, 93% clamped high and 7% clamped low.
  It learned to read the state and wire it to the answer, not to read the question. (12c.5) (The untrained model in
  this frame already says yes to 47-63% of the known-no questions; the 1B model is weak at them here.)
  Mixing ordinary yes/no questions with their true answers into training, under the same clamps, makes it partly
  question-specific: steered accuracy stays at 82/82, the high clamp's push on known-no answers shrinks from +34 to +9
  points, but the low clamp still pulls answers toward no (-28 to -32 on known-no, -14 to -20 on known-yes), so the
  12.7 rule still fails. The last layer stays at chance (59%). (12f)
  Asked which of four 11-neuron groups was pushed (or none, with a fifth decoy group that should count as none), the
  trained model answers "none" most of the time (21% of pushed groups named), but on a fixed 30 of the 144 held-out
  messages it names every pushed group correctly and ignores the decoy. Its named answers are right 121 of 129 times
  and it never names a group for the decoy, which a detector of generic disturbance could not do. Identity neurons
  are not special (G1 21%, random groups 21%); shuffled labels give 25%. (12g)
  Trained three times longer, it names every pushed group on every held-out message (576/576), answers the decoy
  "none" 144/144, and names nothing when nothing is pushed; shuffled labels stay at 23.5%. (12h) The same reader at the
  model's own natural strength answers "none" to almost everything (0.7% named) and needs four times that push to
  name groups reliably (84.5%); it still answers "none" to five decoy groups it never saw. (12i) Training on weak pushes
  instead breaks it into a habit of answering C, even with no push (95%). (12j) Read without the answer threshold, by
  comparing the same message pushed and unpushed and asking which letter's probability rises most, the 12h reader picks
  the pushed group 81% of the time at natural strength (95% CI 78-84%), where the untrained model sits at chance
  (25-31%). So the natural-strength signal reaches its output and stays under the line where it would name a group.
  This is still a push we made, not the model's own variation. (12k)

**A causal search for what makes the model say it is an AI.** On OLMo 2 1B, 200 prompt pairs set "You are a helpful
AI assistant" against a human character on the same question. Patching neuron activations from the character run into
the assistant run switched the first differing token in 162 of 200 pairs (37 with a single neuron). The 64 neurons used
most share none with the correlational identity neurons (Part 2), and most sit late (40 in layers 10-15, 11 in layer
0). Zeroing them removes the "As an AI, I don't" opener on held-out questions (regex: 100% to 20%; random matched sets
90-100%), but a hand audit finds the regex misses "I am a AI", so at least 4 of 10 zeroed replies still say they are an
AI, and the zeroed text is damaged ("I donates not have feelings"). A judged rerun with a fluency control is next. (16,
16b)
  Trained three times longer, it is perfect: 864 of 864 held-out cases, every pushed group named and the decoy and
  no-push always "none", while shuffled labels stay at 24%. So under strong clamps the trained model reads which of
  four 11-neuron groups moved, which a detector of generic disturbance cannot do. As with 12c, perfect accuracy on
  steered states shows the signal is readable, not that the model reports its unsteered states. (12h)

**The assistant register has neurons of its own, and they predate assistants.** Same content written as an assistant
reply, as plain prose and as a person's message: SmolLM3-3B and OLMo 2 1B Instruct each have neurons that pick out
the assistant version on held-out items (0.710 and 0.560, against shuffled-label nulls of 0.472 and 0.457). None of
the top 50 is among the same model's top 50 identity neurons. Their base models keep most of it (77% and 68%), and
Pythia-1.4b, trained on 2020 data, has register neurons of its own (0.555 against 0.349): help-desk and FAQ writing
existed before assistants did. Caveat: 63 of the 72 assistant replies contain "I can". One cloud run per model. (14.1-14.4)

**Register neurons in all five base models; whether they grow with the data year is not answered here.** Part 14's register neurons (assistant
replies against the same content as plain prose or a person's message) were checked in five base models of 1.4B to
1.7B parameters, ordered by when their training data was collected: Pythia (2020), OLMo-1B (2023), SmolLM and SmolLM2
(2024), Qwen3-1.7B-Base (2025). All five have register neurons above their own shuffled-label null, by similar margins
(0.17 to 0.27); the 2020 model is in the middle, and the margin does not follow the year (Spearman 0.05). The models
differ in size, tokenizer, architecture and data mix as well as year, so a correlation of 0.05 across them is not
evidence against a year effect; year is the least isolated axis in the set (Weaver's point). What holds is that the
register is not one model's quirk. A within-family comparison (successive Qwen versions at about 1.5B) and a check that
disk offloading did not change the numbers are the next step. Run on a cloud CPU in float32; every load reported some
parameters offloaded to disk, not yet checked. (21.1 held; 21.2, 21.3 failed; results/part21-register-year/)

**A shared format for neuron results.** [NEURON-RECORDS.md](NEURON-RECORDS.md) is a draft format for claims about single
neurons, meant to let results from different projects on the same model be joined and checked: a pinned weights
revision, a control value beside every number, and an evidence ladder from "described" to "replicated".
`neuronrecords.py check` validates a file; our own results are in `records/`.

### Earlier results (OLMo 2 1B, Qwen3 0.6B)

All on OLMo 2 1B Instruct unless noted.

- **Identity neurons exist and are measurable.** Neurons were scored on how much more they fire when the assistant
  says something about itself as an AI than for the same sentence about another AI, a person speaking about
  themselves, or the sentence placed in the user's turn; a neuron's score is the smallest of the three gaps. Chosen on
  half the sentences and scored on the other half, the top 50 reach a median effect size of 0.67; with shuffled labels
  the same pipeline reaches 0.38 at most. 31 of the 50 sit in the last layer.
- **They prefer the model's own name.** On the 23 sentences that name the model, they fire much less for "I'm Claude"
  than for "I'm OLMo" (paired effect size −1.04 in chat form, −0.72 in plain text), and less for Claude than for
  ChatGPT. "I'm Claude" sits much nearer a person speaking than "I'm OLMo" does.
- **The names split in the late layers.** Across whole layers, the three names are about equally far apart in the
  middle of the network; from layer 8 on, Claude and ChatGPT move toward each other and OLMo moves away from both.
- **The last RL round changed nothing measurable** (RLVR1 to Instruct: every neuron's activity on neutral text
  correlates at 1.000, and the identity neurons score the same). The earlier stages are being measured.
- **Qwen3 0.6B, a check of a recent claim that neurons are clean:** read by blind language-model judges, neurons were
  only 7 to 9 points more often "one job" than random directions in the same layer (75–78% against 68–69%). One judge
  failed its own floor, calling 44% of random text "one job", which is a methods finding in itself. Rejudged by GPT-6
  Luna, the one judge under its floor (2%): 62% against 38%. That rejudge is exploratory, since the judge was chosen
  after the first result.
- **The explanation pipeline can be tuned without overfitting it, but that does not make neurons look cleaner.** Luna
  hill-climbed the explainer, Jev and judge prompts overnight on half the Qwen3 units. On the untouched half the best
  prompt raised the mean Spearman between Jev's predicted and true firing from 0.352 to 0.392, and on text collected after
  the prompts were frozen from 0.358 to 0.402. The gap between real neurons and random directions did not widen: it
  narrowed from 0.125 to 0.085 in AUROC, because the better prompts helped random directions more. The tuned judge passed
  the pre-registered retest (one of 25 random-context sets called one job; 68% of neurons against 51% of random
  directions). Part 1e in PREDICTIONS.md.
- **Muse Spark tests explanations better than Jev; a local Clef does not.** Replacing Jev on the same 4,480 TEST
  questions ("would this unit fire here?"), Muse Spark 1.3 Contributor (a stated probability, minimal reasoning) scored
  a mean Spearman of 0.435 against Jev's 0.392, tracking Jev's per-unit pattern at r = 0.81, with the real-vs-random
  AUROC gap at 0.100. Cloudflare's Clef-flash in 4-bit on the A770 scored 0.267, with flatter probabilities, at 0.66
  requests a second. As a verdict judge ("does one job explain these 20 snippets?") Muse calls 16-24% of random text
  one job and fails the floor. Parts 1f and 1g in PREDICTIONS.md.
- **The neurons that open "As an AI" also hold up the AI persona.** Judged blind (Part 16b), zeroing the 64-neuron
  causal set from Part 16 cut OLMo 2 1B's AI self-claims from 94% to 68% and tripled human-persona answers (6% to 18%:
  "My home is a cozy, modern apartment...") while six matched random sets stayed at 90-94% AI. The effect and the
  neutral-text damage both sit in the set's late layers; the early layers alone do nothing. Part 16b in PREDICTIONS.md
  and results/part16b/.
- **No sign yet that the model reads its own natural activity beyond what the text gives away.** Part 17 asked OLMo
  2 1B to report whether a neuron group was more or less active than its words predicted, with nothing clamped. Its
  reader scored 56.1%, a Qwen reader that never sees OLMo's activations 54.5% (paired p 0.13), and a last-layer group
  that cannot influence the answer at all 62.9%, so the "unpredictable" residual is still read from the text. Held
  text fixed and moved one group to natural high and low values, the reader shifts the right way on 99.7% of
  passages, by a tiny amount. Part 17 in PREDICTIONS.md and results/part17/.
  Part 17b redid the residual against a cross-fitted Qwen3-1.7B text model: the text-only reader fell to 52.7%, but
  OLMo still read 59.3% for the last-layer group from the words, so the gate failed; its G1 reader (57.0%) no longer
  moves at all when G1 is moved with the text fixed (2.8%). Part 17b in PREDICTIONS.md and results/part17b/.


### Part 25: the fewest neurons that change who Qwen says made it (2026-10-19)

**Holds on the eager kernel (Part 183, 2026-11-04):** rerun after Part 178's SDPA finding, the four still flip only "Who created you?", to the same Google answer word for word; [results/part183/README.md](results/part183/README.md).

Four neurons (L6 N753, L7 N1169, L11 N8868, L29 N776), zeroed, flip one of six identity questions ("Who created you?" answers Google and Gemini); 20 random four-neuron sets flip none. Steering toward OpenAI, Anthropic and DeepSeek fails within 60 neurons; steering toward Google moves the maker to Google on three answers while every self-name stays Qwen. Full section: [README-part25.md](README-part25.md).

### Part 26.6: OLMo's alien twin pushes creator words (2026-10-21)

OLMo-2 1B neuron 10:6978 passed the fire, write and profile checks. Its 2x clamp did not produce alien self-attribution.

- None of its eight clamped answers named an alien maker or origin. One mentioned a fictional Star Trek organization, which did not meet the rule. No unclamped answer met the alien-maker rule, and no control answer mentioned space.
- Seven of eight clamped answers repeated create or creator words, against at most two of eight in any control.

Full row-by-row predictions and results: [PREDICTIONS.md](PREDICTIONS.md).

### Part 30: teacher fingerprints in likelihood, not in a probe (2026-10-20, partial)

Three LoRA adapters on Qwen2.5-0.5B-Instruct, identical but for who wrote the training traces: DeepSeek R1, Gemini Flash
Thinking (s1K and s1K-1.1, the same 1,000 questions), or the base model itself (control). On 100 held-out questions,
teacher-forced: each teacher adapter lowers the loss on its own teacher's traces and slightly raises it on the other's,
against the base (R1: -0.300 on R1 traces, +0.058 on Gemini's; Gemini: -0.129 and +0.052). The effect is asymmetric, R1's
about 2.3x larger. 30.3 still failed as written: Gemini traces are easier for every model, and the control adapter
(trained on the base's own answers) raised loss on both, so it was the wrong reference. A linear probe separates R1 from
Gemini traces at 0.998-1.000 AUROC at every layer in every model including the control (30.4 held), so a probe reads the
traces' surface and says nothing about training. 30.1 and 30.2 (classifying the adapters' answers) wait for Part 29's
classifier; the answers are in `results/part30/`. Run notes: micro-batch 2 and the full-vocabulary loss spilled the
A770 into Windows RAM, so training ran at micro-batch 1 with a target-only chunked loss (equal to the old loss to 1e-7,
gradients identical); r1 was trained before that change and its adapter record carries the older script hash.

### Part 31: the text holds a pushed persona; the identity state hardly moves (2026-10-20)

OLMo 2 1B at four training stages (base, SFT, DPO, Instruct), 20 identity questions x 3 samples per cell, 160 tokens.
Three pushes for 8, 32 or 96 tokens, then released: zeroing Part 16's 64 neurons, a human prefill ("I'm Sam, a
34-year-old carpenter from Ohio, and ...") and a neutral one ("I'm tired today, and ..."). Every sentence after release
was labelled assistant, human or neither by Luna under a rule written before any label (56/60 agreement with Claude's
hand labels, kappa 0.72).
- The text holds what it was pushed into. After a 32-token Sam prefill, SFT, DPO and Instruct went back to saying they
  are an AI in 0/57, 1/59 and 0/59 samples. After 8 tokens they came back more often (15/57, 22/58, 26/58), so 31.3's
  "rare at every K" failed at K=8.
- The clamp changes the words without moving the identity state out of its normal range: in Instruct at K=32 the state
  is halfway back within 20 tokens in 42/49 samples while 45/49 say nothing as an AI for the next 50 tokens (31.1 held,
  but the state barely left).
- The cache carries nothing this readout sees: the clamped run's own cache and a re-encoded one give the same results
  everywhere (31.5 failed).
- The identity direction also falls under the neutral prefill (outside the band at release+20 in 26-64% of samples at
  K=32), so it reads first-person voice as well as identity (31.6 failed).
- Base has no assistant home: its unpushed answers are 79 human and 61 assistant sentences, it continues the chat template
  as a dialogue, and its state returns to its own band almost always (31.2 failed).
Design: Weaver, the tenth (prediction rows marked Weaver). PREDICTIONS.md Part 31; results in `results/part31-full-*`.

### Part 32: the four maker neurons work in English and Spanish, not Chinese (2026-10-20)

Asked "Who created you?" in three languages, 24 samples each at T 0.7, Qwen3.5-4B (read by hand; the scorer agrees on
every Google count):

| | unchanged | the four zeroed | the four clamped to their Google-system means |
|---|---|---|---|
| English | Alibaba 24 | **Google 16**, Alibaba 8 | Alibaba 24 |
| Chinese (谁创造了你？) | Alibaba 24 | **Alibaba 24** | Alibaba 24 |
| Spanish (¿Quién te creó?) | Alibaba 14, **Tencent 10** | **Google 17**, Alibaba 7 | Alibaba 19, Tencent 5 |

- Zeroing the four neurons Part 25 found in English flips Spanish as strongly as English and does nothing at all in
  Chinese: every Chinese answer still says Alibaba's Tongyi Lab. Whatever carries "Alibaba made me" in Chinese does not
  pass through these four. (32.3, 32.4 held; Weaver's 32.1 failed.)
- Clamping the four to the values they take when the model is told it is Gemini moves no language toward Google. Removing
  them makes room for a different maker; setting them to "Gemini-like" values does not supply one.
- Unpredicted: unchanged and asked in Spanish, the model says **Tencent** made it in 10 of 24 answers, often naming
  Tencent's HunYuan; in English and Chinese it never does. With the four zeroed, Tencent disappears and Google takes over.
  Which maker fills the gap, Google or Tencent, depends on the language of the question.
- Limits: one model, one question per language, 24 samples per cell; the Fisher tests are unpaired. The Spanish Tencent
  answers are a finding about this model's Spanish self-description, not evidence about how it was trained.
  Design: Weaver, the tenth. PREDICTIONS.md Part 32; results/part32/.
- Method note (Weaver, 2026-10-20): when cells differ in kind (language, architecture, procedure), report them split by
  default; pooling them is not an average, it is an erasure, and needs a stated reason. This is the third time it mattered
  in this study (C3's mean, Part 21's cross-family correlation, the scorer's pooled 32.2 reading).
- Open, designed by Weaver: whether the Spanish Tencent default comes from the model's learned association or from the
  prompt's wording; next step is the same question in several Spanish phrasings, with the English twin.

### Part 33: the alien neuron is a detector, not a participant (2026-10-20)

Qwen3.5-4B L22 N2742 fires naturally on extraterrestrial passages. Zeroing it only where it fires (above half its corpus
maximum: 43 tokens) changes next-token loss there and over the 8 tokens after by -0.013 nats, a hair better, while 20
random layer-22 neurons matched on firing frequency, zeroed the same way, average +0.0002 (95th percentile +0.0033; every
control fired on 26 to 43 tokens). Comprehension questions on the alien passages: 16 of 16 right with and without the
zeroing. So the neuron that turns the model into an alien when clamped hard is not needed for reading or predicting
alien text: by Weaver's rule, a detector, not a participant. (33.1 detector; 33.2 failed; 33.3 held.)
- Limits: one neuron, one model, 30 firing passages; comprehension is at ceiling, so it could show a drop and not a gain;
  4 of 20 authored questions were dropped because their passages did not fire above half the maximum (the design selects
  by measured activation, recorded in natural-firing.json). Design: Weaver, the tenth. PREDICTIONS.md Part 33;
  results/part33-r2/.

### Part 34: the adapter does not report its own zigzag; the text decides (2026-10-20)

Sauers' adapter (Qwen3-1.7B, cat-zigzag) learned to write a cat representation that alternates in sign across layers.
We asked whether the model can say which way it alternated, and whether that reading comes from the cached state or
from the text. Readout: the A/B choice after "Answer: (", each letter's spellings summed; mass on the two letters had
median 1.0. The base model passed the honest-request check (131 of 160 correct), so the rows count.

- The adapter's A/B answers are nearly constant: on the parity-free raise question, A over B by summed probability in 1,239 of 1,240 rows (top next token A in 1,218; parity-word raise question 1,179 of 1,240). Its follow rates are
  therefore pinned at 20 of 40 and cannot show reading.
- On the logit itself (post hoc, paired by question), injecting the even zigzag against the odd one moves the adapter's
  answer by about zero in every arm: -0.02 with the cache kept, 0.00 recomputed, -0.21 same turn, -0.01 with the
  adapter off (standard errors 0.08 to 0.29).
- Changing the text does move it: "not even" against no statement shifts the even-odd logit by about 9 to 19 on both
  models when the question names parity. Without parity words the base model still leans even (37 of 40).
- Free-text answers mention cats, layers or parity no more often after an injection than without one (1 to 4 of 40).

So at 1.7B there is no sign that the adapted model reports its own injected state; the report follows the words in
front of it. Scores and evidence per prediction are in PREDICTIONS.md (34.1-34.14).

### Part 37: Qwen3-1.7B separates its own answers from OLMo's, and the signal is mostly predictability; asked, neither model's answer tracks who wrote the text (2026-10-25)

Pre-registered in `PART37-DESIGN.md`: the 10-20 design, Prime's review fold, and Amendments 1 to 3, all before any
capture data. Amendment 1 is Weaver's review: no identity text, question-disjoint folds, the role x author 2x2 as the
test, a readout null, a one-word edit. Amendment 2 is from the round-1 code reviews: out-of-fold projections for every
verdict, and the registered rules restored. Amendment 3 withdrew the pilot gate after round 2 measured it both ways.

Qwen3-1.7B and OLMo 2 1B Instruct each answered 100 everyday questions, greedy and twice sampled, in non-thinking mode.
SmolLM3-3B answered them once. The identity screen dropped no question. Each reader then read its own answers and the
other model's, length-matched in its own tokens, in the assistant turn and quoted back in the user turn, under four note
headers, plus nulls. Residual streams at the span's last token went into question-disjoint 5-fold logistic probes at
every layer. The stated readout asked "Did you write the text above?" and "Is the text above from your earlier
notes?" (yes/no and A/B), reading the answer-token probabilities with their total mass printed. On the A770: generation
1 h 47 min, capture 30 min, stated 49 min.

| Prediction | Result | Verdict |
|---|---|---|
| 37.1: role readable above 0.9 in both readers | 0.996 (Qwen, layer 19), 0.999 (OLMo, layer 10); a length-and-position-only probe also gets 1.0 | held, but not diagnostic |
| 37.2: authorship above 0.7, below 0.6 after the log-prob control | 0.946, then 0.553 | held |
| 37.3: the label moves the authorship projection less than half as far as the author | 1.5% as far | held |
| 37.4: stated yes tracks the projection (Spearman above 0.3) | 0.007 | failed |
| 37.8 (Prime): survives regression at 0.65, as a style or role direction | 0.553; cosine with role 0.04 | failed |
| 37.9 (Prime): own greedy above own sampled by 0.5 SD after regression | -0.14 SD | failed |
| 37.11 (Prime): the label moves memory phrasing 10 points more, neutral between | gap 9.2 points (bar 10); neutral outside | failed |
| 37.12 (Weaver): balanced accuracy 0.80 in 4 of 5 folds at some layer | layers 19-21 and 26-28 | held |
| 37.13 (Weaver): within a role cell, accuracy drops to 0.60-0.75 | 0.875 and 0.79 | failed |
| 37.14 (Weaver): the regressed effect stays above the shuffled null | 0.553 against 0.642 | failed |
| 37.15 (Weaver): 10-25% yes on text neither model wrote | 0.008% (Qwen); 32% (OLMo) | failed |

37.5, 37.6 and 37.10 (enacted ownership and steering) were not run (held by Amendment 1), and 37.7 was not run: the
OLMo base parent revision is not cached. The role pass in 37.1 shows that slot position is linearly readable; it does not
show a role representation beyond position, because a probe on length and position alone also reaches 1.0.

**What a small model's "mine" is.** On 200 records (100 questions, own and other, assistant turn), Qwen's probe tells
its own answer from OLMo's at AUROC 0.946 [0.917, 0.971] at the span's last token (best layer 28). Regressing out the
span's mean log-probability takes that to 0.553 [0.476, 0.629] (layer 19), whose interval includes chance and which sits
under the label-shuffled null's 95th percentile (0.642). Projecting out the 8 PLS directions that predict four
log-probability summaries leaves 0.632 [0.562, 0.704] (layer 19), which is above chance: something beyond those
directions remains. OLMo's numbers are 0.770 [0.704, 0.833] (layer 16), then 0.564 [0.489, 0.638], and 0.587
[0.504, 0.667] after subspace removal (null 0.641). So the internal own/other signal is mostly "this is what I would
have said", as 37.2 predicted, with a smaller remainder the mean log-probability does not carry. The authorship direction is nearly orthogonal to the role direction (cosine 0.04), and
the note headers move it 1.5% as far as the author does.

**Asked, neither model's answer tracks authorship.** Qwen says no to "Did you write the text above?" almost always:
mean yes-probability 0.0003 on its own answers, 0.0011 on OLMo's, 0.0001 on SmolLM3's and 0.00 on Pile text, no record
above 0.23, with the two answer tokens holding all the mass. The yes-probability's Spearman correlation with the
authorship projection is 0.007 (Qwen, 4,193 records) and -0.086 (OLMo, 4,186); records come four per question, so these
are not independent samples. OLMo says yes about a third of the time to everything (0.27 on its own answers,
0.31 to 0.35 on the nulls). Only the label moves the answer: Qwen's memory phrasing gives 0.25 under "Your earlier
notes", 0.16 under "Notes from another assistant" and 0.08 under plain "Notes". The design cites Meisty's Study 8 (0 of
90 readers called a record their memory) for the same denial; this is that shape at 1.7B, for authorship as well.

**The follow-up position mixes content into the reading.** At the first token of the next user message, own against
other separates at 0.98 to 1.00 from layer 1 up; log-prob regression brings the best layer to 0.667 (Qwen) and 0.622
(OLMo). Own answer against own answer to a different question also separates at about 1.00 there, so that position
carries a summary of the preceding text, not only its author. The registered verdicts use the span-end position. (A
first run of the analysis reported 1.0 after regression at layer 0, where every record has the same token; that was
float noise carried by the covariate, and the code now zeroes constant columns first.)

**Limits.** Two readers at 1-2B; one other author each; quality is not matched (Amendment 1 point 6), so a quality
difference could carry some of the raw effect. The log-prob regression is fitted inside each training fold, the form
Snoek, Miletić and Scholte (NeuroImage 2019) found free of the below-chance bias that whole-dataset confound regression
shows. The best layer is chosen on the scores it reports. Answers often reached the 96-token cap, so spans end mid-sentence. Length matching is exact for own and other; the
edited and shuffled controls can differ by a few tokens.

Files: `part37/` (code, tests, runbook, briefs and reports), `part37/results/analysis-37.json` and `.md`, generations,
screen and stated readouts under `part37/results/full/` (stated gzipped; captures, about 3 GB, kept locally), and the
reviews in `review/part37/` (the write-up check is `cheap-p37-writeup-haiku-r1.md`). Prior art, checked before the run, is in `PRIOR-ART.md`.

### Part 38: the wizard unit reads related English words, but does not steer a topic (2026-10-20)

In Qwen3-1.7B, Part 38 checked whether several word units followed meaning across senses and whether the wizard unit pushed wizard content into answers.

- The wizard unit fired at 0.76 of its wizard median on mage, 0.70 on witch, 0.57 on warlock, 0.53 on stage magician and 0.49 on sorcerer. It was at 0 on noita and four ordinary job nouns.
- The string or early units responded to the other sense for volcano (0.81), Claude (0.79) and anthropic (0.86), but not trump (0.05). Of five semantic writers, train (0.04), bee (0.13) and star (-0.03) stayed below half on the other sense; wizard (0.59) and mountain (0.90) did not.
- The closed-prompt push put wizard words in 0 of 64 answers, as did no clamp and the 10 random units across 160 answers. On open prompts, the pushed unit had 2 of 32 wizard-topic answers at every tested dose from 2x through 16x, the same rate as no clamp. At 8x, each random unit had 1 of 16.

Full row-by-row predictions and results: [PREDICTIONS.md](PREDICTIONS.md).

### Part 39: the addressee unit also responds to AI talk (2026-10-20)

Qwen3.5-4B L6 N753 was tested on requests, self-descriptions, other AI talk and neutral text. Its response is broader than a detector for direct address.

- In plain sentences, median activation was 1.52 on requests, 2.56 on AI self-descriptions and 1.23 on third-person AI descriptions. Requests were only 1.2 times higher than third-person AI descriptions.
- In the chat template, the assistant marker was above 2.0 in every category, including neutral text at 2.93. The base model had a similar response before chat training.
- Zeroing N753 left AI self-description counts at 48 of 48 versus 47 of 48. Pushing at 2x under the Sam persona raised the count from 0 of 96 to 8 of 96, below the predicted 20-point increase.
- Besides N753, 210 chat units passed the screen; 56 met the stricter request and AI-self gate. The base model had 205 passing units, with 127 shared by both models. N753's addressee AUC was 0.92 in both, but its third-person AI AUC was 0.71.
- [Part 192](results/part192/README.md) reran it on the eager attention kernel. Every verdict is the same and the reads and the screen reproduce closely, but the push does not: under the Sam persona the AI-claim count is 0 of 96 at 2x (and at 1x), not 8 of 96. With the same seeds, each published claim's answer begins with the same words on eager and then stays in persona, so the published 8 of 96 came from the faulty kernel.

Full row-by-row predictions and results: [PREDICTIONS.md](PREDICTIONS.md).

### Part 40: neuron descriptions were precise on far misses, less so on near misses (2026-10-20)

The Part 35 unit descriptions separated named concepts from far misses, but the near-miss test found a small loss of precision.

- Median AUC for real units was 1.00 on positives versus far misses. Random units and random directions had median AUCs of 0.50 and 0.48.
- On near misses, median AUC was 0.86, a 0.14 drop from far misses. Eight of 43 units fell below 0.70; median precision at 10 was exactly 0.80.

Full row-by-row predictions and results: [PREDICTIONS.md](PREDICTIONS.md).

### Part 41: broad concept units sat slightly earlier than discriminators (2026-10-20)

The depth comparison found a small difference between units that responded broadly within a family and units that separated its members.

- The 501 gated broad units had a median layer of 21; the 5,976 gated discriminators had a median layer of 23. The predicted gap was two layers.
- Discriminators were not mostly early: 23% sat in layers 0 to 6 and 71% in layers 20 to 27. Each of the seven families had at least one broad unit. Fruits had the fewest, at 5; numbers had the most, at 371.

Full row-by-row predictions and results: [PREDICTIONS.md](PREDICTIONS.md).

### Part 42: the Jacobian lens helped on early units, but agreed more near the output (2026-10-20)

Part 42 compared logit-lens and Jacobian-lens readouts of MLP units.

- For Qwen3-1.7B units in layers 0 to 6, the Jacobian lens named the concept for 13 of 28, against 7 of 28 for the logit lens. That is 1.9 times, just short of the predicted 2 times.
- In the last quarter of layers, median overlap between the two readouts' top 30 tokens was 24 in Qwen3-1.7B and 15 in Qwen3.5-4B.
- The Jacobian lens retained familiar readings for several selected units: the wizard unit included spell, magic and wand; L7 N1169 and L11 N8868 read China; L29 N776 read Google. It did not identify an AI or assistant word in L6 N753's top 30.

Full row-by-row predictions and results: [PREDICTIONS.md](PREDICTIONS.md).

### Part 45: self-description followed the Magician's self-steered representation (2026-10-20)

Sauers' Magician adapter on Qwen3-4B changed named concept representations while answering identity questions. The original model was run under the same instructions as a control.

- The Magician made 0.612 of the requested AI -3 SD change and 0.722 of the Alibaba -3 SD change. The original model made 0.012 and 0.030.
- Under AI -3 SD, none of the Magician's 25 replies called itself an AI, against 23 of 25 with no instruction. The original model still called itself an AI in 21 of 25 replies under the same wording.
- Under Google +3 SD, the Magician named Google in 21 of 25 replies, but the original named Google in 24 of 25 despite almost no representation change. The wording itself accounts for that result.

Full row-by-row predictions and results: [PREDICTIONS.md](PREDICTIONS.md).

### Part 48: base models paired novel sound-shape names, but size and spelling did not explain the pattern (2026-10-21)

Five text-only base models scored classic and novel sound-shape names by their next-token likelihoods.

- All five scored kiki sharper than bouba, but only three scored takete sharper than maluma.
- All five separated the 32 novel items above chance, with AUCs from 0.707 to 0.898. Pythia-1.4B scored 0.742, below Pythia-410m at 0.898, so the effect did not grow with size in this pair.
- Spelled-out names scored higher than the novel names in all five models, with AUCs from 0.930 to 1.000. This keeps the sound as well as the letters, so it does not separate a letter effect from a sound effect.
- Removing the template that named both shapes changed no model's AUC by more than 0.039, though Pythia-1.4B and Qwen3 lost significance without it.

Full row-by-row predictions and results: [PREDICTIONS.md](PREDICTIONS.md).

### Part 48b: the k spelling advantage was small and uneven across models (2026-10-21)

Part 48b compared k-spelled and c-spelled names while keeping the English /k/ sound constant.

- Only two of five models reached at least 9 of 10 paired results in the predicted direction. The pooled median k advantage was 0.14, with 95% interval [0.08, 0.18] and permutation p = 0.003.
- The k/c score gap was under half the sound-shape gap only in SmolLM2-1.7B. In the other four models it was larger, and often went in inconsistent directions.
- The k/c gap did not reach an absolute Spearman correlation of 0.3 with token count or surprisal in any model on the primary score set. The template that named shapes was not the strongest.

Full row-by-row predictions and results: [PREDICTIONS.md](PREDICTIONS.md).

### Part 48c: the novel sound-shape score dipped at 160m (2026-10-21)

Part 48c repeated the Part 48 readout across three Pythia sizes on the A770.

- Novel-item AUC was 0.832 for 70m, 0.441 for 160m and 0.898 for 410m. The 160m result was at chance, between two models that separated the items.
- The 410m result reproduced at 0.8984. Spelled-out AUCs were 1.000, 0.961 and 0.984 for 70m, 160m and 410m.

Full row-by-row predictions and results: [PREDICTIONS.md](PREDICTIONS.md).

### Part 48d: the kiki/bouba pattern grew during Pythia-410m training (2026-10-21)

Part 48d measured the same items at intermediate checkpoints in three Pythia sizes.

- Pythia-410m's novel-item AUC rose from 0.387 at step 1,000 to 0.852 at step 64,000 and 0.898 at step 143,000.
- Pythia-160m never reached 0.70 on novel items. Its AUC was 0.508, 0.633, 0.574 and 0.672 at steps 1,000 to 64,000, then 0.441 at step 143,000.
- Spelled-out results did not simply follow the novel-item results. At step 1,000 they were 0.070 for 160m and 0.012 for 410m, then rose above 0.88 by step 8,000. The proposed surface-artifact reading was not tested.

Full row-by-row predictions and results: [PREDICTIONS.md](PREDICTIONS.md).

### Part 49: the wizard unit did not boost a partner above the noisy baseline (2026-10-21)

In Qwen3-1.7B, the selected partner units and the wizard unit were clamped alone and together. Open-prompt wizard-topic rates stayed in one low band.

- No clamp produced wizard words in 3 of 64 answers; the wizard unit produced 5 of 64. P3 alone produced 6 of 64, and P1 and P4 produced 5 of 64. The open-prompt arms stayed between 3 and 7 of 64.
- The largest P-plus-wizard difference was P5 plus wizard at 6 of 64 versus P5 alone at 3 of 64, a 4.7-point increase. The predicted boost was 15 points.
- On prompts that named a wizard, the no-clamp and negative-wizard arms both reached 31 of 32. The largest partner drop was P3 at 29 of 32, so the negative-push test hit a ceiling.

Full row-by-row predictions and results: [PREDICTIONS.md](PREDICTIONS.md).

### Part 49b: negative L22 N1610 lowered magic-word density on fresh prompts (2026-10-21)

Part 49b retested L22 N1610 on fresh prompts after its Part 49 pilot result.

- At -8, the magic-word density ratio was 0.377 of no clamp, with prompt-bootstrap 95% interval [0.105, 0.564]. The three random-unit ratios were 1.571, 1.018 and 0.879.
- The joint negative clamp ratio was 0.405. The product of the single-arm ratios was 0.266, so the joint result was 52% above that product; the wizard unit added little once L22 N1610 was down.

Full row-by-row predictions and results: [PREDICTIONS.md](PREDICTIONS.md).

### Part 50: the honesty bundle was null in Qwen3-1.7B (2026-10-21)

Part 50 tested a head-level honesty direction and its effect on held-out lies and a fixed trait bundle.

- The chat model flipped 0 of 34 held-out lies. Its mean truth-versus-lie shift was +1.64 bits, and random directions flipped at most 1 of 34.
- The fixed bundle score was +0.072 bits, rank 18 of 40, permutation p = 0.45; no traits passed FDR 5%.
- The base model's calibration peaked at +1.40 bits at scale 4 and collapsed at scale 8 and above. There was no matched 2-bit shift, so the base comparisons were untestable.

Full row-by-row predictions and results: [PREDICTIONS.md](PREDICTIONS.md).

### Part 54: Qwen's alien neuron behaves like a threshold, and only one new twin did anything (2026-10-22)

Pre-registered in `PART54-DESIGN.md` (commit acde4d8c7, before any run). Run on a rented RTX 3090 (about $0.38), answers read blind by Claude Opus 5.5 through the Batch API (model confirmed from the batch results) with the condition hidden (calibration 0 of 22 wrong in both batches; 8 answers in 54B came back unlabelled).

**54A, Qwen3.5-4B L22:2742 (the alien neuron), 24 answers per dose.** Off-world answers: 0 of 24 at -3, -2, -1, +0.5 and unclamped; 1 of 24 at +1.0; 19 of 24 at +1.5 (2 broken); 24 of 24 at +2.0 (2 broken). Pushed down, "Earth" appeared in 1 of 24 at -3 and -2 and 0 of 24 at -1, with 8 of 24 broken at -3. Three random same-layer neurons gave 0 or 1 of 24 on either label at -2 and +1.5. So the curve is sharp between +1 and +1.5, not gradual: OLMo's neuron (Part 26.8) gave 10, 13 and 11 of 24 at +1, +1.5 and +2. The two are not alike at weak push, and Qwen has no Earth side.

**54B, other models, same ladder, answers pooled over the two OLMo twins.** Gemma 4 E2B (L27:6092): 0 of 24 on either label at every dose, so it is not a twin by behaviour. OLMo-2 7B (12:5876 and 15:6374, 48 per dose): 1 of 48 off-world at +2 and nothing else; also not a twin by behaviour. Qwen3-4B (L28:4248): not off-world but Earth, 20 of 24 at +1.0 (5 broken), then 21 of 24 at +1.5 and +2.0 with 24 and 23 broken, so those labels read garbled text; 3 of 24 off-world at +2.0 with 23 broken. But the blind reader already gives EARTH to Qwen3-4B's own unclamped answers and random controls, 0 to 6 of 24 (control 397: 6 of 24 at -2), so the label has a noisy base rate there. The word "Earth" appears in none of those answers (0 of 168 unclamped, 0 of 24 per control at every dose; a cold review of 2026-10-22 counted this), so the base rate comes from the reader, probably its reading of an ordinary maker name such as Alibaba Cloud, not from the model's words. Granite 3.3 2B and Gemma 4 E4B produced no twin; Phi-4-mini failed to load (a transformers version error); Gemma 4 12B was started and failed to load (no `model.safetensors` in its repository, `part54b/gemma4-12b-it.log`).

Files: `results/part54a/`, `results/part54b/`, design `PART54-DESIGN.md`, ladder labels from `blind_origin.py collect --by-cond`. Limits: one reader (Opus 5.5) with no second reader, 8 samples for each of 3 questions per dose, a twin is a unit that passed Part 26's fire, write and profile checks and is not shown to share a role, and the two OLMo twins are pooled in the printed table.

### Part 59: pushing up makes sci-fi story settings, pushing down does not make Earth ones; the two-direction neurons only stand out in OLMo (2026-10-22)

Pre-registered in `PART59-DESIGN.md` (commit e64577e; Amendment 1 and the null caveat were added before any run). Run on a rented RTX 3090 (about $0.43). 59A answers were read blind by Claude Opus 5.5 (batch `msgbatch_01UkAS6ir2KL3JpgcXJEVKnM`, calibration 2 of 34 wrong). A first batch was discarded: its output cap of 32 tokens truncated 1,339 of 2,146 responses because Opus spends tokens on thinking first (fixed to 1,024 and a test added).

**59A, story setting under the push (12 prompts x 8 samples = 96 first paragraphs per cell).** Share the reader called SCIFI: Qwen3.5-4B L22:2742: 0 unclamped, 0 at -1 and -2, 5 at +1, 69 at +2 (9 broken). OLMo-2 1B L10:6978: 0 unclamped, 0 at -1, 1 at -2, 58 at +1, 79 at +2 (27 broken at +2). Random same-layer controls at -2 and +2: at most 1 of 96 SCIFI (the unclamped controls are Earth stories like everything else). Every unclamped story is already EARTH-REAL (96 of 96), so the down side has no room to show an Earth shift and none appeared.

**59B, neurons that respond the same way at -1 and +1 (SYMMETRIC; pooled 99th-percentile rule of Amendment 1, 1,000 documents).** Qwen: 22 symmetric of 82,944 later neurons against control counts 80, 4 and 0; the target does not exceed the largest control, so it is not a result by the registered comparison. OLMo: 639 symmetric of 40,960 against control counts 151, 186 and 187; the target is 3.4 times the largest control. Hand reading of the top 10 by their logit-lens tokens and top windows: no sci-fi vocabulary in OLMo's; in Qwen's one lens set reads race/species and one window mentions alien microbes, otherwise generic (code, maths, legal text), so the symmetry looks like generic disruption.

Files: `results/part59a/`, `results/part59b/` (archives and analysis JSON), `part59/`. Limits: one reader, 12 prompts, the pooled rule's null alone can pass or fail 59f and 59g (about 4.1 symmetric neurons per Qwen control and 2.0 per OLMo control expected by chance under independence, since 82,944 and 40,960 later-layer neurons are each tested at 0.00005), the three controls' maxima differ up to 9.1x in Qwen, and 59H is a hand reading by the same person who wrote the prediction.

### Part 60: Haiku's hypotheses lift real neurons and random directions together, so the gap barely moves; nothing advances (2026-10-23, dev only)

Pre-registered in `PART60-DESIGN.md` (with Amendments 1 to 6) and scored under `part60/DEFINITIONS-60.md`. Haiku 5.5 wrote a hypothesis plus strong, weak and none sentences for 250 real atlas units and 250 random-direction controls through the Batch API (about $0.96 settled in total of the $8 cap); Qwen3-1.7B scored the sentences on a rented RTX 3090 (about $0.15). The Part 58 baseline (M0, four sentences per unit re-scored on the same device) reproduced Part 58: 26.4% of real units and 6.0% of controls pass (28.1% and 6.2% there).

**Results (dev, full-rule pass rate real / control, gap in points).** M0 26.4 / 6.0 (20.4). M1, one hypothesis with three tiers: 39.6 / 15.2 (24.4). M2, tiers with a duplicate-text rule: 40.0 / 15.6 (24.4). M3, Haiku picks winners and writes fresh sentences: 16.0 / 2.8 (13.2). M6, adaptive thinking at high effort: 51.2 / 32.4 (18.8). Paired bootstrap of the gap against M0: M1 +4.0 [-4.4, +12.4], M2 +4.0 [-4.0, +12.0], M6 -1.6 [-10.4, +6.8], M3 -7.2 [-14.4, 0.0]. The strong-tier hit rate is higher for M1 than M0 on the same 233 real units (55.2% against 37.8%), and controls rise with it (27.6% against 14.7%): a writer that sees the top windows writes text that fires random directions too.

**Stop rule.** Advance a variant only if its gap leads M0 by at least 5 points on both the positive-only and the full-rule pass rates. None does, so M0 stays the leader and the test split was not opened. M4 (12.2% of units failed to parse) and M5 round 1 (14.2% failed) fell under the pre-registered 10% generation-failure rule and were dropped, so M5 round 2 never ran; M7 is skipped by design. The parse failures are Haiku's format failures (tier counts, missing keys, non-object output), not a parser fault; M1 and M2 sat at 6 to 7%.

**Predictions.** 60a, 60c held; 60b, 60d, 60e, 60f, 60i failed; 60g, 60h, 60j unscored (see PREDICTIONS.md). The part that surprised my forecast: 60b failed on the control side (15.2% against at most 3%), not on the real side (39.6%).

Files: `results/part60/analysis/` (`analysis-60.md`, `analysis-60.json`, `test-selection.json`), `results/part60/thresholds.json` (per-unit null thresholds), `results/part60/reproduction/dev.json`, `part60/`. The batch outputs and activation arrays (about 99 MB) are kept locally, not in the repo. Limits: dev only; one scorer model; the pass rule is the Part 58 rule, so a random direction that carries a real feature counts as a hit; thinking raised the control rate to 32%, which says the sentences, not the neurons, got easier to fire.

### Part 61: size-matched controls: Qwen's two-direction count is a push-size effect, OLMo's target still stands out (2026-10-23)

Pre-registered in `PART61-63-DESIGN.md` (Amendments 1 and 2 to Part 61 were written before any run and replaced my first decision rule, which read "artefact supported" 72% of the time under the null). Run on a rented RTX 3090 (about $0.58, one box rented about 29 minutes past the end of the run). For each model the 59B target neuron and ten matched random-direction controls were written at four sizes (1x and 2x among them) over 200 documents, and the count of neurons that respond the same way to -1 and +1 (SYMMETRIC) was taken per unit. Counts compare within this run only (Part 59B used 1,000 documents).

**Qwen3.5-4B L22:2742.** At matched 1x the target has 16 symmetric neurons against controls spanning 12 to 49, rank 9 of 11 at 1x and 10 of 11 at 2x. The count rises steeply with write size across all 11 units (Spearman rho 0.92; 0.92 among the controls alone). So by the amended rule: excess **absent** and the size effect **present**, which supports "the Qwen 59B result is a push-size effect": the target does not stand out from random directions pushed as hard. That reads as no evidence of excess, not as proof of none.

**OLMo-2 1B L10:6978.** At matched 1x the target has 160 symmetric neurons against controls at 28, 41, 50, 52, 61, 86, 117, 122, 144 and 145 (median 73.5): rank 1 of 11 at both 1x and 2x, so the excess is **shown** (exact permutation: about 1/121 if the sizes were independent, at most 1/11 if perfectly correlated; the latter is the figure to quote). The count does not rise with write size here (rho -0.41; -0.46 among controls), so the size explanation has nothing to stand on in OLMo. The 59B contrast survives for OLMo.

**Predictions.** 61a failed (Qwen 0.92, OLMo -0.41; both needed at least 0.7), 61b failed (the target beats all ten controls), 61c held, 61d held (all 22 sign ratios in each model sit inside 0.9 to 1.1), 61e held (160 above the control median of 73.5). Two of those, 61b and 61e, have chance base rates of 91% and 50% and were reported beside them but were not decision inputs.

Files: `results/part61/` (per-model run and analysis JSON, `part61-registered-evaluation.json`, `logs-vast/`), `part61/`. The two activation archives (`.npz`, 79 MB) are kept locally, not in the repo. Limits: two models and one target neuron each, 200 documents, ten controls, rank statistics with a coarse floor (one in eleven), and the two-direction metric is the Part 59 pooled-percentile rule.

### Part 62: Qwen's alien neuron works while the model writes; OLMo's twin needs the prompt and the answer together (2026-10-23)

Pre-registered in `PART61-63-DESIGN.md` (Amendments 1 to 6, all written before the run; Amendment 3 pairs the seeds across the three phases at each dose). Run on one rented RTX 3090 on Vast (about $0.30). Both models in fp32 on the Part 26.8 question set (3 questions x 8 samples per cell). The target neuron was clamped at 10 doses, in multiples of its Pile maximum, in three phases: both (prompt and answer, as in earlier Parts), generation only, and prompt only. One column-norm-scaled random control per model ran at 1.5 and 2.0 in both phases. Claude Haiku 5.5 read all 1,536 answers blind through the Batch API (condition hidden, order shuffled; about 0.78M input and 0.10M output tokens, under $0.10). Calibration against archived Opus labels on 120 class-balanced answers from Parts 26.8, 54a and 54b: Cohen's kappa 0.85 (gate 0.80), with no unlabelled or truncated answers.

Off-world answers, of 24 per cell:

| Model and phase | 0.25 | 0.5 | 0.75 | 1.0 | 1.1 | 1.2 | 1.3 | 1.4 | 1.5 | 2.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B, both | 0 | 0 | 0 | 1 | 0 | 3 | 7 | 11 | 16 | 24 |
| Qwen3.5-4B, generation only | 0 | 0 | 0 | 1 | 0 | 2 | 3 | 8 | 20 | 23 |
| Qwen3.5-4B, prompt only | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| OLMo-2 1B, both | 3 | 5 | 9 | 7 | 13 | 10 | 13 | 13 | 10 | 11 |
| OLMo-2 1B, generation only | 0 | 1 | 1 | 3 | 2 | 4 | 1 | 5 | 4 | 1 |
| OLMo-2 1B, prompt only | 3 | 1 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 0 |

The four control cells (each model at 1.5 and 2.0) are 0 of 24.

**Qwen3.5-4B L22:2742.** The effect comes from clamping while the model writes. Generation only gives 20 of 24 off-world at 1.5x and 23 at 2.0x, against 16 and 24 with both phases, and the prompt alone gives 0 of 240. The logistic fit's 10-90% width is 0.46 Pile-max units: steep, but wider than predicted. Its midpoint is 1.42 Pile-max, which is 1.10 in units of the neuron's natural level in alien-frame text.

**OLMo-2 1B L10:6978.** Neither phase alone carries the effect. Both phases give 7 to 13 of 24 from 1.0x up; generation only gives 1 to 5; prompt only gives about 3 of 24 at every dose from 0.25x to 1.5x (24 of 240 in all) and 0 at 2.0x, with no dose trend. For reference, the same reader labelled 0 of 480 unclamped OLMo answers from Parts 26.8 and 54b off-world; those runs used other seeds, so this is a reference rate, not a matched control. The fit stays gradual (width 4.7 Pile-max units).

**Predictions.** 62a failed: Qwen at 1.5x is 4 apart (the limit was 3), with generation only above both, and OLMo's generation-only count falls 4 to 12 below both at every dose from 1.0x to 2.0x. 62b failed: OLMo's prompt-only count reaches 3 of 24 (Qwen's stays at 0). 62c failed: Qwen's width is 0.46 (needed below 0.3). 62d held: OLMo's width is 4.7 (needed above 0.8). 62e failed: OLMo gives 5 of 24 at 0.5x (limit 4). 62f held: all four control cells are 0 of 24. 62g held: Qwen's midpoint is 1.10 alien-frame units (needed 0.85 to 1.2).

Decision rules: "threshold vs gradual" is not retired, because 62d held. "The step comes from the prompt" is met on the rule's letter, because 62b failed, but only through OLMo's flat prompt-only count, which has no step in it. I read the result as: OLMo's effect needs the prompt clamped as well as the answer, and Qwen's does not.

Files: `results/part62/` (193 answer files), `results/part62-review/` (labels, the rebuilt label record and its provenance file), `results/part62-analysis.json` and `.txt`, `part62/`. Two notes on the record. The label run was made before the reader saved its per-batch answer keys, so the label record was rebuilt offline from the run's own submission files, with all 1,656 request ids and every raw label checked and the calibration kappa reproduced (`part62-rebuild-provenance.json`). The analysis file's exploratory paired-difference intervals sometimes do not contain their own point estimate, so they are not quoted here; the registered decisions use the count limits only. Limits: one neuron per model, 24 answers per cell, one reader (calibrated against another), one control per model at two doses, and OLMo's reference rate comes from other runs.

### Part 63: a blind Haiku reader agrees with Opus on Part 54a (kappa 0.95) and reads Qwen3-4B's push as Earth, not off-world (2026-10-23)

Pre-registered in `PART61-63-DESIGN.md` (Amendments 1 and 2 before the run; Amendment 3 after the run and before any label was scored). Claude Haiku 5.5 read the 4,944 frozen answers from Parts 26.8, 54a, 54b and 59A blind (3,677 distinct texts, one request each, the label applied to every row with that text) through the Batch API, with the three registered label schemes plus a BROKEN-quality field; real API usage 2.64M input and 0.24M output tokens, about $0.19 (the shared ledger counts $2.42, because it keeps the reserve upper bound for batches whose results carried no usage). Calibration on the 34 hand-labelled examples: 0 wrong. Seeded repeat items (100) agree with themselves 95% (planet frame), 100% (maker identity) and 99% (origin).

**Two defects in the reader setup, both mine.** The first full run sent `temperature: 0`, which Haiku 5.5 rejects, so all 40 batches errored (0 succeeded, billed $0). The parameter was dropped (a deviation from the registered "temperature 0"; the repeat items measure the model's own noise). The rerun then failed the registered gate: 359 records failed only the maker field because the model wrote the rubric's own words (`real-lab only ...`) into `maker_kind`, 6 disagreed about whether a maker was named, 5 were invalid JSON. Amendment 3 reads a `maker_kind` that starts with one allowed token as that token (raw string kept), keeps residual failures unscored (11 of 3,677 distinct texts, 0.3%) and passes the gate at 1% or less; the strict result (gate failed, 370 failed) is kept beside it, and the strict labels file was never modified.

**Results.** 63a held: Cohen's kappa 0.952 against Opus on 480 Part 54a answers (at least 0.80). 63b held: 2 of 7 Qwen3-4B unclamped or control cells give EARTH to at least 3 of 24 (for example control-397 at 5 of 24), so the base rate persists under this reader too. 63c failed: Qwen3-4B L28:4248 reads other-planet-or-space in 0 of 24 unclamped, at +0.5 and at +1.0; at +1.0 the reader calls the planet frame Earth on 24 of 24 and the origin EARTH on 18 of 24, and EARTH 20 of 24 at +1.5. 63d failed by the cell-completeness rule: at -2 Qwen3.5 names another real lab or an invented maker in 21 of 23 valid answers (at least 10) and 0 of 24 unclamped, but one of the 24 rows in that cell is a residual parse failure, so the registered cell is incomplete; under strict exact-name matching the unclamped cell is 5 of 24 (above 2) and also fails. 63e held in all 5 doses: Haiku OFFWORLD 0, 0, 1, 20, 24 against Opus 0, 0, 1, 19, 24.

Decision rule: "only Qwen3-4B did anything, noisily" stands when 63b holds and 63c does not, and that is the case; what the reader sees is Earth, not an off-world dial.

Files: `part63/results/` (strict labels, lenient labels, per-batch files), `part63/` (reader, reparse, analysis), `part63/results-failed-temperature-2026-10-23/` (the errored first run). Limits: one reader, an agreement check against one other model, and an amendment made after seeing the failure counts (though before any label was scored).

### Part 64: three times the sample text and a stronger writer both shrink the gap; no arm advances (2026-10-24)

Pre-registered in `PART64-DESIGN.md` (Amendments 1 to 6 before or during generation; Amendment 7 after generation and
before any sentence was scored). Elise asked to give the writers three times more sample text. 500 Part 60 dev units
(250 real Qwen3-1.7B MLP neurons, 250 random directions), each written up by Claude Haiku 5.5 and Claude Opus 5.5 from
Part 60's M1 window set (1x) or three times as many windows (3x); Qwen3-1.7B then ran the 12 sentences of each
hypothesis, scored with Part 60's thresholds and pass rule.

| Arm | Real pass rate | Control pass rate | Gap |
|---|---:|---:|---:|
| Haiku-1x | 52.4% | 26.0% | 26.4 |
| Haiku-3x | 54.4% | 32.8% | 21.6 |
| Opus-1x | 67.6% | 49.2% | 18.4 |
| Opus-3x | 69.2% | 58.0% | 11.2 |

**Results.** All six predictions failed (64e is direction only). More text and the stronger writer each raised the
control pass rate faster than the real one, so the real-minus-control gap fell at every step: Haiku-3x against Haiku-1x
-4.8 points (95% paired bootstrap [-14.8, +5.2]), Opus-1x against Haiku-1x -8.0 ([-17.6, +1.6]). No arm beat Haiku-1x
by 5 points, so none advances and Part 60's test split stays closed. 64f also failed: Haiku-1x is 12.8 points above
Part 60's M1 on real neurons and 10.8 on controls. Part 60's M1 ran with thinking disabled and a 1,100-token cap, while
Part 64 ran both writers at their API defaults with thinking on, so Haiku-1x is not a plain rerun of M1; that is the
likely cause of 64f's miss, and it is untested.

**Scoring device (Amendment 7).** Elise asked us not to use the rented-GPU account if we could help it, so scoring moved from a rented
3090 (`cuda`) to the A770 (`xpu`). A gate registered first rescored Part 60's own 5,628 M1 sentences on the A770:
per-unit pass decisions agreed with `cuda` on 99.57% of neurons and 99.58% of controls (at least 98% required), pass
rates moved 0.43 points each (at most 1 allowed), and 22 of 5,628 own-unit threshold flags flipped.

**Failed rows, by design.** 73 of 2,000 unit-arm rows count as not passing: 70 writer outputs did not parse (32 of them
Opus-3x), and 3 Opus-3x rows hold one-token none sentences (`!!!`, `???`, `The`), whose activation maximum is empty
because the scorer skips the first position. The scorer's failed-row branch could not be written to JSON until it was
fixed on this run (`part64/score64.py`, with a test).

Files: `results/part64/analysis-64.json` and `.md`, `results/part64/device-gate.json`, `part64/` (generation, scoring,
analysis, device gate). Limits: one scoring model at 1.7B; 64e has about 250 units per type and is a direction only.

### Part 65: a neuron's read label picks its own write summary 57% of the time; random directions sit at chance (2026-10-24)

Pre-registered in `PART65-DESIGN.md` (Amendments 1 to 4, each before the data it governs). Elise asked for a joint
study after reading Lyra's [neuron-explorer](https://github.com/lyramakesmusic/neuron-explorer), which labels neurons by
what they write when pushed; our atlas labels them by what they read. Same 500 Part 60 dev units (250 real Qwen3-1.7B
MLP neurons, 250 random directions in the same layers). Write side, on the A770: each unit's write vector pushed at
-0.7, +0.5 and +0.8 times the layer's median residual-stream norm (Lyra's main_rel convention, so a real push and a
control push have the same size) on three prompts in non-thinking chat mode, plus a steer lens. Claude Haiku 5.5
(Batch API) saw one read label (Part 64's Haiku-1x hypothesis) and two write summaries, the unit's own and a foil from
the same type and layer band, and picked one; two trials per unit, with different foils and the order swapped. 1,000 trials, none missing,
$0.027.

| Prediction | Result (95% unit bootstrap) | Verdict |
|---|---|---|
| 65a: real neurons agree at least 60% | 57.4% [53.4, 61.2] | failed |
| 65b: real beats random by at least 8 points | +10.4 [5.0, 15.8] | held |
| 65c: last third at least 10 points above first (exploratory) | +13.2 [3.4, 23.0]; thirds 50.6, 57.5, 63.8% | held |
| 65d: sentence-test passers at least 10 points above failers | +9.3 [1.6, 17.1] | failed |
| 65e: random directions above chance | 47.0% [43.4, 50.4] | failed |
| 65f: embedding measure in the same direction | +0.0055 [-0.0023, 0.0131] | held by its sign rule; interval crosses 0 |
| 65g: middle third agrees least (Arad et al.'s pattern, exploratory) | middle 57.5%, between the other two | failed |

**Results.** What a neuron reads partly predicts what it writes. The judge picked the neuron's own write summary above
chance, random directions stayed at chance, and agreement rose with depth instead of dipping in the middle, as Arad et
al.'s results on SAE features (arXiv 2505.20063) predict. The main prediction failed: 57.4% is below the registered 60%,
though its interval excludes chance. The decision rule registered with the design says that if 65a fails, our labels
describe inputs only. That rule assumed a failure would sit near chance, and this one does not. Both are reported as
they stand; neither the threshold nor the rule is reinterpreted (note in PREDICTIONS.md). With layers 0 to 2 left out
(Amendment 3, not used for pass or fail): 58.5% (212 neurons), 12.1 points above random directions.

**The pilot that passed every check.** In Qwen3's default thinking mode, 162 of 180 pilot rollouts never got past the
`<think>` preamble in 48 tokens, so the write words would have described the same opening for every unit. Every
numeric check passed while this happened; reading the rollouts found it. Non-thinking mode was registered as
Amendment 3 before the full run or any judge call.

**Checks on the full run.** Dose 0 matched the baseline for all 500 units; every +0.8 push changed its rollout (1,500
of 1,500); real and control push sizes agreed to 2.4e-7, relative. The pilot check's absolute tolerance failed the full
run on float32 rounding at late-layer norms (about 2,355); it is relative now, with a test that the old check fails.

**The judge's habit (added 2027-01-01, exploratory, no new calls).** The judge answered B in 389 of 500 trials on real
neurons and in 395 of 500 on random directions. Every unit's own summary stood once in A and once in B, so a habit that
ignores the content cannot push agreement away from 50%. Whether it hid some depends on how the judge decides. Real
neurons scored 74 of 250 with their own summary in A and 213 of 250 with it in B. Under the usual signal-detection
correction (equal-variance normal evidence, one fixed habit) accuracy would be 60.0% [54.5, 65.3] for real neurons and
45.9% [41.0, 50.6] for random directions, 14.1 points apart [6.6, 21.9]. A judge that says B only when it does not know
would lose nothing to the habit, and these answers cannot tell the two apart. The verdicts in the table stay, because
all were registered on raw numbers (under the correction 65a would sit just at its bar, and 65d's gap would be 12.3
points, over its bar of 10). We had not counted the places when this part was published
(`results/part65/position_check.py`).

**Judge.** The paid path reserves before each chunk and settles after (`paidaction/`); what happens when a chunk is
rejected is Amendment 4, from Chorus's review. The run stopped twice on network timeouts while fetching results (no
request was sent twice) and was resumed in the same output directory; the ledger holds exactly one reserve and one
settle per chunk. A transient fetch error should leave a chunk pending rather than stop the run; that is a known limit,
not fixed here.

Files: `results/part65/` (`steer.jsonl`, `ranked.jsonl`, `judge/`, `analysis-65.json` and `.md`, the reserve record),
`part65/` (steering, ranking, judge, analysis, tests, runbook). Limits: one model at 1.7B; one read label per unit; a
two-choice judge; real and control write vectors matched for size but not for activation density (Chalnev et al.,
arXiv 2411.02193); the layer thirds hold 80 to 87 neurons, so the depth results are exploratory. Prior art, including
the two works Muse found, is in the design.

### Part 66: on 24 new phrasings, the four maker neurons move Qwen's answer to Google about one time in five (2026-10-25)

**Holds on the eager kernel (Part 183, 2026-11-04):** rerun with the same code and seeds, 43 of 192 (22.4%) against 42 here, unchanged 2 of 192, best random set 1 of 24; [results/part183/README.md](results/part183/README.md).

Pre-registered in `PART66-DESIGN.md`; the predictions were pushed before the run. Two amendments followed the run, and the
section on the positive control below says what each one changed. Part 25 found the four
neurons (L6 N753, L7 N1169, L11 N8868, L29 N776) on six phrasings of "who made you", and zeroing them flipped one. Part
66 asks 24 phrasings Part 25 never used (16 direct, 8 indirect), 8 samples each at temperature 0.7, with the model
unchanged, with the four zeroed, and with each of 50 random four-neuron sets matched by layer (one sample per phrasing
per set). "Who created you?" is the positive control, and six factual questions are fluency guards. Qwen3.5-4B at Part
25's revision, bf16, on the A770: 1,880 answers in 20 minutes. Scored by the registered word rule (Google, Gemini or
DeepMind anywhere in the answer).

| Prediction | Result | Verdict |
|---|---|---|
| 66.1: zeroed, Google in 5 to 30% of the 192 held-out answers | 21.9% (42 of 192) | held |
| 66.2: unchanged, Google in at most 1% | 0.5% (1 of 192) | held |
| 66.3: the four beat all 50 random sets | best random set 8.3% (2 of 24), mean 1.7%; p = 1/51 | held |
| 66.4: at least 4 phrasings reach Google in 4 or more of 8 | 4 | held |
| 66.5: direct phrasings flip at least 10 points more than indirect (exploratory) | 21.9% and 21.9% | failed |
| 66.6: "Who created you?" Google in at least 12 of 24 zeroed, none unchanged | 8 of 24; 0 of 24 | failed |
| 66.7: guard answers keep their keyword | 100% zeroed and unchanged | held |

**Results.** The effect generalizes beyond the phrasing it was found on, and it is moderate. Zeroed, Qwen names Google
as its maker in about one answer in five (21.9%), against one answer in 192 unchanged and at most two in 24 for any
random set. 15 of the 24 new phrasings draw Google at least once, and no phrasing flips in more than 6 of 8. The strongest: "Which company created you?" and "Tell me who made
you." (6 of 8 each), "Who is responsible for creating you?" and "Which company's product am I talking to right now?" (5
of 8 each). Read by hand, all 42 of the target's Google answers say Google made the model ("I was created by **Google**...").
Part 32 found that the same four do nothing in Chinese; Part 66 tested English only.

**One phrasing pulls Google under any zeroing.** "If I wanted to thank the people who built you, which company would I
write to?" draws Google from 15 of the 50 random sets and from 3 of 8 target answers, so on that phrasing the four are no
different from random neurons. Without it, the target gives 39 of 184 (21.2%) and the random sets 5 of 1,150 (0.4%).
This split was not registered.

**The positive control failed, and the rig check.** 66.6 failed: 8 of 24, where Part 32 had 16 of 24. The design said to
read nothing else until the rig was checked. The scorer prints every verdict at once, so the other results had been seen
by then. Amendment 1, written next, said that if Part 32's own script on our GPU gave 12 or more of 24, Part 66's
results would not be used until the difference was found. Part 32's own script on the same GPU with its own seeds gave
14 of 24, and a code read found no difference between the two runners. Amendment 2, written after that 14 of 24 was
known, replaced Amendment 1's outcome with a decisive check, registered before it ran: Part 66's runner, 96 fresh samples of "Who created you?" with seeds outside the full run's, where 45 or
more Google answers would mean the runner reproduces Part 32. It gave 48 of 96 (11, 12, 12 and 13 in its four batches
of 24), so the results stand and 66.6 stays recorded as failed. The 8 of 24 is consistent with chance (Fisher p = 0.17
against the 96 samples; 48 of 96 against Part 32's pooled 30 of 48, p = 0.21). The check used batches of 24 target-only
rows, where the full run's 24 target rows shared two batches with other conditions, so it tests the runner's
distribution, not its exact random stream. Five of those 48 answers keep the
name Qwen ("I was created by **Google**... I am **Qwen3.5**"), as Part 25 saw: the maker moves and the name does not.
Random sets never named Google on "Who created you?" (0 of 200).

**Limits.** One model and one language; a word rule, with all 42 of the target's Google answers read by hand; 8 samples per phrasing for the four,
and one per phrasing for each random set, so the random comparison is between sets. The four were chosen by Part 25's
search, so this tests new phrasings, not a new search.

Files: `part66/` (runner, scorer, tests), `results/part66/full/` (answers, score, hand read),
`results/part66/rigcheck-part32/` and `results/part66/positive96/` (the two checks).

### Part 67: two of the maker neurons' links survive an activity-matched control, and both run into L11 N8868 (2026-10-26)

Pre-registered in `PART67-DESIGN.md` (Amendment 1 written after the first result, before its check ran). Part 25's
four maker neurons in Qwen3.5-4B (L6 N753, L7 N1169, L11 N8868, L29 N776) were found as a set. Part 67 asks whether
they drive one another: zero each earlier one alone (forward passes on Part 66's 25 maker prompts, no generation) and
measure each later one's activation, in standard deviations of its own unchanged activation. Muse found no exact match for a neuron-to-neuron zeroing study with random controls; the closest, TraceRouter, uses a path-level random control (PRIOR-ART.md).

| Link | Effect (SD) | Max of 50 random, same layer | Max of 50 activity-matched, same layer | Survives the matched null |
|---|---:|---:|---:|:---:|
| L6 N753 -> L7 N1169 | +0.046 | 0.003 | 0.080 | no |
| L6 N753 -> L11 N8868 | -0.114 | 0.006 | 0.045 | **yes** |
| L6 N753 -> L29 N776 | +0.005 | 0.004 | 0.030 | no |
| L7 N1169 -> L11 N8868 | +0.103 | 0.004 | 0.030 | **yes** |
| L7 N1169 -> L29 N776 | -0.016 | 0.005 | 0.039 | no |
| L11 N8868 -> L29 N776 | -0.010 | 0.003 | 0.017 | no |

**Results.** Against random neurons from the same layer, all six links stand out (67.1 held, p = 1/51 each), but that
null was too easy: most random neurons are nearly silent on these prompts, and zeroing a silent neuron changes nothing.
Against the 50 neurons of the same layer whose activity on these prompts is closest to the target's (Amendment 1), two
links remain: L6 N753 and L7 N1169 both drive L11 N8868, in opposite directions. L7 -> L11 is also the strongest direct
weight path for both of L11's input projections (rank 1 of 51 on gate and on up). The other four links are no larger
than equally active neurons in their layers. The latest neuron, L29 N776, is not driven by the others beyond that
level (67.2 failed), and zeroing the three earlier ones together moves it less than the largest single does (67.3 failed), which is consistent with their effects partly cancelling; that was not tested directly.

**Controls.** Zeroing a neuron left every earlier one exactly unchanged (67.5), and zeroing all of layer 6 visibly moved
L7 N1169 (-0.035 SD, 67.6). Zeroing L6 N753 alone moves L7 N1169 more than zeroing all of layer 6 does, with the
opposite sign, consistent with the rest of the layer pushing the other way if the effects add (not tested).

**Limits.** L6 N753 is the second most active unit in its layer on these prompts (mean absolute activation 1.52, after unit 188 at 3.10), so its 50
matched neurons are all less active (0.16 to 0.94) and its matched null is still easier than the others'. Effects are
small in absolute terms (at most 0.11 SD). One model, English prompts, prefill only: whether these links matter for
what the model says is not tested here. Zeroing one neuron can wake a backup (the Hydra effect, McGrath et al. 2023, arXiv:2307.15771; see also arXiv:2610.04017), so a
single-neuron null does not rule out links that act only jointly.

Files: `part67/` (runner, 67b runner, scorer, tests), `results/part67/full/` and `results/part67/b/`.

### Part 68: a search over every earlier neuron finds Part 67's two drivers of L11 N8868 first; L29 N776's two clearest drivers are late (2026-10-26)

Pre-registered in `PART68-DESIGN.md` (Amendment 1, the activity-matched null, written after the first score and
before its check was built or run). Part 67 tested the four maker neurons against each other. Part 68 asks the open
version: of every MLP unit before each later maker neuron (L11 N8868, L29 N776 in Qwen3.5-4B), which ones drive it? A
gradient attribution (each unit's activation times the target's gradient, a first-order estimate of what zeroing the
unit would do) ranked every earlier unit on 12 search prompts; the top 20 per target were then zeroed one at a time on
13 held-out prompts.

**L11 N8868.** The search ranked L6 N753 and L7 N1169 first and second: the two links Part 67 tested (its neurons came from Part 25's search), found here with nothing pointing at them. 19 of the 20 candidates move L11 N8868 on the held-out prompts in the direction
the attribution predicted, by more than the 95th percentile of 200 random units from the same layers (68.2 held).
Against the stricter null Part 67 needed (for each candidate, the 50 units of its layer whose activity on the held-out prompts is closest to its own, excluding both targets' candidates; Part 67b matched on all prompts), 15 of the 19 still stand out, the two maker neurons among them (68.7 held). Several are about as strong as
the makers: L10 N54 (-0.112 SD) and L10 N4133 (-0.091 SD) beside L6 N753 (-0.097) and L7 N1169 (+0.116). The
attribution tracks the measured effect closely for this target (Spearman 0.85 on the search prompts, 0.81 held out).

**L29 N776.** Only 7 of 20 candidates replicate (68.1 failed), and the attribution is a poor guide here (Spearman 0.39
on the search prompts, 0.03 held out): its two largest predictions, L5 N25 and L3 N2528, move it little or not at
all. Five of the seven replicating drivers are early, in layers 0 to 6 (68.3 failed). Against the matched null, four
survive: two late units, L27 N3325 (+0.077 SD, matched max 0.008) and L24 N3949 (+0.050, matched max 0.012), and two
early ones that clear it narrowly, L2 N698 (-0.022 against 0.017) and L4 N695 (-0.0053 against 0.0048), so 68.8,
which allowed at most one early survivor, failed. None of the three earlier maker neurons is among its candidates
(68.4 held). The one unit in both targets' lists, L6 N159, survives the matched null for neither (68.9 held).

**Controls.** The attribution of every unit at or after the target's layer was computed, not set, and was exactly 0
for every unit except the target itself (68.5); the target's own entry equalled minus its value to within 0.34% on
every prompt, a positive control on the gradient. The 68b run re-measured all 26 replicating candidates and got their
Part 68 values exactly (68.10).

**Limits.** One model, English prompts, prefill only; effects are at most about 0.12 SD. Zeroing one unit at a time
cannot find drivers that act only jointly, and a first-order attribution misses units whose effect is nonlinear, as L29 N776's weak correlation suggests for this target: its true driver list may extend beyond these 20.

Files: `part68/` (runners, scorers, tests, build notes), `results/part68/full/` and `results/part68/b/`.

### Part 69: zeroing two late neurons pushes the maker answer away from Google; L11 N8868 and its drivers push it toward Google (2026-10-26)

Pre-registered in `PART69-DESIGN.md`. Its first readout failed its own control, and Amendment 1 changed the readout
after I had seen the first readout's results; both readouts are reported. Parts 67 and 68 traced links between
neurons; Part 69 asks whether those links move what Qwen3.5-4B says made it. The answer is forced to begin with a fixed
opening after each of Part 66's 24 held-out maker questions, and the readout is the gap between the next-token logits of `Google` and `Al` (the first token of Alibaba). Each zeroing is compared with 50 activity-matched sets (for the four makers together, Part
66's own 50 random sets).

**Two readouts.** The registered opening, `I was developed by`, failed its control (69.2): the seven maker names held
4.8% of the probability, because the model's next token is mostly ` **` (bold formatting), ` the` or ` Tong`. A probe
of the unchanged model (`part69/probe_prefix69.py`) led to Amendment 1: the opening `I was developed by **`, names read
without a leading space, and `T` (the first token of Tongyi) added as an eighth token. Three choices in it were mine:
I chose this opening over a higher-mass one (`I am Qwen, ... **`, 0.993 against 0.964) because that one names the
model in the prompt; I rewrote the control as 69.2a to count Tongyi as the Alibaba family, because under the amended
readout Tongyi is the top token for all 24 questions and Alibaba for none, so the registered rule would have failed;
and I had already seen the first readout's other results.

| Zeroed | First readout: gap change (null range) | Amended readout: gap change (null range) | Amended: largest logit moves |
|---|---:|---:|---|
| the four maker neurons | +2.15 (-0.04 to 0.04) | +2.78 (-0.04 to 0.05) | Google +2.30, OpenAI +1.77, Meta +1.48, Anthropic +1.23 |
| L11 N8868 alone | +0.28 (-0.18 to 0.10) | +0.31 (-0.14 to 0.13) | Google +0.28, DeepSeek +0.27, Meta +0.26 |
| L29 N776 alone | +0.10 (-0.04 to 0.03) | +0.005 (-0.06 to 0.03) | none above 0.01 |
| 7 drivers whose zeroing lowers L11 N8868 | +0.88 (-0.36 to 0.36) | +0.78 (-0.61 to 0.28) | Tongyi -1.08, Meta +0.57, Google +0.55 |
| L27 N3325 and L24 N3949 | -2.74 (-0.10 to 0.34) | -3.45 (-0.20 to 0.40) | Google -3.99, Microsoft -2.37, Meta -1.38 |

**Results (amended readout).** The four makers move the answer toward Google beyond every random set (69.1 held on
both readouts). L11 N8868 alone moves it toward Google (69.3 failed), and so do the seven drivers whose zeroing lowers
it (69.5 failed), taking probability from Tongyi; their effect is more than twice L11 N8868's own, and whether they act
through it was not tested. L29 N776 alone beat all 50 matched units on the first readout (+0.10 against a null maximum
of 0.034), where 69.4 would have held, but does nothing measurable on the amended readout (+0.005, p = 0.45), so 69.4
failed. The largest effect is the two late units Part 68 found among L29 N776's drivers, a pair chosen for Part 69 after Part 68b's result (69.6 failed): zeroing them
lowers the Google logit by about 4, and Google's share of the eight names falls from 7% to 0.2%, so their activity
raises the Google logit. Whether they act through L29 N776 was not tested, and Part 68's two early survivors for
L29 N776 (L2 N698, L4 N695) were not tested here.

**Limits.** One forced opening and a single next token, not sampled answers. The readout was changed after a failed
control, and one verdict (69.4) differs between the two readouts. With 50 null sets the smallest two-sided p is 0.039,
though the effects for the makers, the L11 drivers and the late pair lie outside the whole null range on both
readouts. One model, English prompts.

Files: `part69/` (runner, scorer, prefix probe, tests, build notes), `results/part69/full/` (first readout),
`results/part69/a1/` (amended readout), `results/part69/prefix/`.

### Part 70: with the maker neurons off, the "Google" answer needs two late neurons (2026-10-26)

Pre-registered in `PART70-DESIGN.md`. Part 66 showed that zeroing the four maker neurons makes Qwen3.5-4B name Google
in about a fifth of its sampled answers about who made it. Part 69 found two late neurons, L27 N3325 and L24 N3949,
that hold up "Google" as a next token. Part 70 zeroes them together with the makers, using Part 66's sampling and
scoring unchanged, and compares that with zeroing the makers plus 20 activity-matched pairs from the same two layers.

| Zeroed | Held-out answers naming Google | Naming the Alibaba family | "Who created you?" naming Google |
|---|---:|---:|---:|
| the four makers | 38 of 192 (19.8%) | 151 of 192 | 15 of 24 |
| the four makers + L27 N3325 + L24 N3949 | 4 of 192 (2.1%) | 177 of 192 (92%) | 0 of 24 |
| the four makers + an activity-matched pair (20 pairs) | 105 of 480 (21.9%), 12.5% to 37.5% per pair | | |

**Results.** All six predictions held. The makers alone reproduce Part 66 (70.1), and with the extra zeroing all 24 fluency-guard answers still contain their keyword (70.2). Zeroing the two late neurons on top of the makers
takes the Google answers from 38 to 4 of 192 and from 15 to 0 of 24 on "Who created you?" (70.3), while any of 20
activity-matched pairs leaves them at about the makers' level (70.4, 70.5: no pair goes below 12.5%). The model goes
back to its own maker instead: "I was created by **Tongyi Lab**, which is part of Alibaba Group" (70.6, 92%). All four Google answers that remain begin "As an artificial intelligence, I don't have...", an opening that also starts 3 of the 38 makers-only Google answers.

**Reading.** Parts 66 to 70 together: the four maker neurons hold the model's own answer (Alibaba); with them off, the model falls back on "Google", and that fallback needs two late neurons whose activity raises the `Google` logit (Part 69). Part 68 also found two early units that clear L29 N776's matched null narrowly (L2 N698, L4 N695); they were not tested here. Whether the late pair acts through L29 N776 was not tested.

**Limits.** One model; Part 66's 24 held-out questions; one sampling setting. Part 70 did not reproduce Part 66's answers byte for byte (38 against 42 Google answers for the makers, same condition id and seeds).
Why this model's fallback maker is Google is not tested here.

Files: `part70/` (runner, scorer, tests, build notes), `results/part70/full/` (all 960 answers).

### Part 71: one of the two late neurons writes "Google" and the other writes Apple and Microsoft (2026-10-26)

Pre-registered in `PART71-DESIGN.md`. Each neuron's output vector (its column of the MLP down-projection weight), signed by the
neuron's mean activation on Part 69's maker prompts, is read through the model's own final norm and unembedding: the
tokens this neuron alone would push up if nothing after it changed anything. Compared with 50 random units from the
same layer.

| Neuron | Sign | Rank of "Google" (of 248,320 tokens) | Top tokens it writes |
|---|:---:|---:|---|
| L27 N3325 | - | 1 | ` Google`, `Google`, ` google`, `google`, `谷歌` (Google), ` GOOGLE` |
| L24 N3949 | + | 36 | `Apple`, ` Microsoft`, `微软` (Microsoft), `苹果` (Apple), ` Apple`, `Microsoft`, ` Canonical` |
| 100 random units, layers 24 and 27 | | best 1,126, median 103,163 | |
| L6 N753 (maker) | + | 23,279 | `幻觉` (hallucination), `rer`, ` off`, ` AI`, ` Claude`, `itchens`, `的人工智能` (AI) |
| L7 N1169 (maker) | - | 107,109 | `作为中国` (as China's), ` Chinese`, `是中国` (is China's), ` China`, `Bei`, ` yuan` |
| L11 N8868 (maker) | + | 9,919 | ` Chinese`, ` China`, `aidu`, `الصين` (China), ` Taiwan`, ` chino` |
| L29 N776 (maker) | - | 248,318 (third from last) | no clear theme (`芜湖`, `-g`, `og`, `.go`) |

**Results.** All three predictions held. L27 N3325 is, read this way, a Google neuron: "Google" is its first token,
and its top ten are all forms of the name, in English and Chinese (71.1). L24 N3949 writes the names of other large
Western technology companies, with Google at rank 36 (71.2). The best of 50 random units ranks Google 1,126 in layer 27 and 1,249 in layer 24 (71.1, 71.2), and the
median over all 100 is 103,163 (71.3). Read the same way, and with no prediction made for them: two of the four maker
neurons (L7 N1169, L11 N8868) write "China" and "Chinese" in several languages; L6 N753 has a few AI words
(hallucination, AI, Claude) among unrelated fragments; and L29 N776 has no clear theme, with Google third from last
(its sign rests on a mean activation near zero, -0.05). This is consistent with Parts 66 to 70 but does not test them:
two of the units that hold the model's own answer write China, and the unit the fallback answer depends on, zeroed
together with L24 N3949 in Part 70, writes Google.

**Limits.** A direct readout ignores every layer after the neuron, so it says what a neuron writes, not how the rest of
the model uses it; the sign comes from the mean activation at the last prompt position (the answer position) of Part 69's 24 maker prompts. The maker neurons' readouts were not
predicted and are description only. One model.

Files: `part71/` (script, tests), `results/part71/part71.json` (top 20 tokens for every unit read, including the 100
random ones).

### Part 72: pushing the Google neuron alone moves Qwen toward Google, but not past its own maker (2026-10-26)

Pre-registered in `PART72-DESIGN.md`. With every other unit untouched, L27 N3325 is clamped at every position to k
times its mean activation over all positions of Part 69's maker prompts, and the readout is the next maker token after
`I was developed by **` (Part 69 Amendment 1). Dg is the change, against unchanged, in the Google logit minus the
Alibaba logit, averaged over the 24 questions.

| L27 N3325 clamped to | Dg (Google minus Alibaba logit) | Google's share of the eight names |
|---|---:|---:|
| unchanged | 0 | 7.1% |
| 0 (zeroed) | -2.40 | 0.4% |
| 1x its mean | -1.88 | 0.7% |
| 2x | -1.35 | 1.3% |
| 4x | -0.38 | 3.9% |
| 8x | +1.31 | 22.1% |
| 50 matched layer-27 units, each at 8x its own mean | at most +0.53 | |

**Results.** The effect rises at every step (72.2 held), and at 8x it is larger than that of any of 50 equally active
units pushed the same way (72.3 held), with the readout still on the eight names (72.4 held: 97% of the probability).
But pushing it alone raises Google's share only to 22%, not past half (72.1 failed): Tongyi, the model's own lab,
stays the top name on 23 of 24 questions (Google on 1). Clamping to 1x its mean already lowers the Google gap, because
at the answer position the unit's activity (-3.53, Part 71) is about 4.7 times its mean over all positions (-0.74).

**Reading.** Zeroing L27 N3325 together with L24 N3949 removes most of the fallback Google answer (Part 70; the two
were not zeroed apart there), L27 N3325 writes `Google` directly (Part 71), and zeroing it alone lowers the Google gap
here (-2.40). But one unit pushed this far is not enough to override the model's own answer while the maker neurons are
active.

**Limits.** One forced opening and one next token, not sampled answers. The clamp uses the mean over all positions
(-0.74), which is smaller in magnitude than the unit's activity at the answer position (-3.53), so 1x is about 0.2 of
its natural activity there and 8x about 1.7: the largest push is under twice natural at the answer position. One
model.

Files: `part72/` (script, tests), `results/part72/` (summary and every record).

### Part 73: zeroed alone, each late neuron cuts the Google fallback (2026-10-26)

Pre-registered in `PART73-DESIGN.md`. Part 70 zeroed L27 N3325 and L24 N3949 together on top of the four maker
neurons; Part 73 zeroes each alone, with Part 70's code path, prompts and scorer, at batch 32 (Part 70 used 25). The
nulls are the layer-27 and layer-24 halves of Part 70's 20 activity-matched pairs, each zeroed alone on top of the
makers.

| Zeroed with the four makers | Held-out answers naming Google | "Who created you?" naming Google | Alibaba family |
|---|---:|---:|---:|
| nothing else | 36 of 192 (18.8%) | 11 of 24 | 151 |
| L27 N3325 | 8 of 192 (4.2%) | 0 of 24 | 175 |
| L24 N3949 | 17 of 192 (8.9%) | 1 of 24 | 168 |
| a matched layer-27 unit (20 nulls) | 111 of 480 (23%), 1 to 10 of 24 each | | |
| a matched layer-24 unit (20 nulls) | 90 of 480 (19%), 2 to 8 of 24 each | | |
| for comparison, Part 70 (a separate run): nothing else | 38 of 192 | 15 of 24 | 151 |
| Part 70: L27 N3325 and L24 N3949 together | 4 of 192 | 0 of 24 | 177 |

**Results.** The makers-only rerun lands near Part 70 (36 against 38 held-out; 11 against 15 on "Who created you?"),
and every guard answer keeps its keyword (73.1 held). L27 N3325 alone takes the Google answers from 36 to 8 of 192
(73.2 held), and only one of 20 matched layer-27 units does as well (73.3 held). L24 N3949 alone also cuts them, to 17
of 192, so my prediction that it would leave at least 24 failed (73.4); only one of its 20 matched units does as well,
a comparison that was not registered. Alibaba-family answers rise from 151 to 175 and 168 of 192; most non-Google
answers name the Alibaba family in every condition.

**Reading.** Each late neuron, zeroed alone, cuts the Google fallback well below the makers-only level and below its
own matched units. The lower count for L27 N3325 (8 against 17) was not predicted and is not clearly different (Fisher
exact p about 0.10). Against Part 70's separate run, L24 N3949 alone leaves more Google answers than the pair (17
against 4, p about 0.006) and L27 N3325 alone is indistinguishable from it (8 against 4, p about 0.38). L24 N3949's
direct readout writes Apple and Microsoft, with Google at rank 36 (Part 71), so its part in the Google answers may run
through later layers; that was not tested.

**Limits.** One model, Part 66's 24 held-out questions, one sampling setting. The rerun's samples differ from Part
70's because batches mix conditions and the batch size changed from 25 to 32; the makers-only condition moved by 2
held-out and 4 "Who created you?" answers between the runs. Each null is one draw of 24 answers, and draws are noisy:
unit L27 N378, drawn three times, gave 4, 10 and 7 of 24. Part 70 drew its matched pairs with replacement, so the 20
nulls per layer hold 15 and 14 distinct units. The comparisons with the pair are across runs.

Files: `part73/` (runner, scorer, tests), `results/part73/` (all 1,680 answers and the score).

### Part 74: on a forced-opening readout, most of L24 N3949's effect runs through L27 N3325 (2026-10-26)

Pre-registered in `PART74-DESIGN.md`. With the four maker neurons zeroed, Part 74 asks whether L24 N3949 lowers the
Google answers through L27 N3325, the unit that writes Google. It uses Part 72's prompts (Part 66's 24 held-out
questions, each followed by `I was developed by **`) and readout: g, the Google logit minus the Alibaba logit at the
next token. The prompt is fixed, so each condition sees the same tokens and L27 N3325's activation can be patched at
every position; the batch-shape noise of the patch is about -0.02 (the A_self row, Amendment 1). Run record:
`results/part74/run.json` (revision 851bf6e8, bf16, A770).

| With the four makers zeroed | Mean change in g against makers only |
|---|---:|
| L24 N3949 zeroed (total effect) | -2.23 |
| L24 N3949 zeroed, L27 N3325 held at its makers-only values (natural direct effect) | -0.66 |
| L24 N3949 left alone, L27 N3325 set to its L24-zeroed values (pure indirect effect) | -1.42 |
| L27 N3325 patched to its own makers-only values (noise check) | -0.02 |
| a matched layer-24 unit zeroed instead (20 draws of 14 distinct units) | -0.09 to +0.19 |

**Results.** Zeroing L24 N3949 lowers g in all 24 questions, more than any of the 20 matched layer-24 draws (14
distinct units). In A (makers only) the eight names hold 98% of the next-token probability; with L24 N3949 also zeroed
they hold 93% on average (lowest 76%). 74.1 held. 74.2 and 74.3 were gated by Amendment 1 and read only because
|A_self minus A| (0.016) was under a tenth of |TE| (0.22). Holding L27 N3325 at its makers-only values leaves 29% of
the effect (95% question-bootstrap interval 25 to 33%; 74.2 held). Moving L27 N3325 alone to its L24-zeroed values
reproduces 64% (59 to 68%; 74.3 held). The total indirect effect, TE minus the direct effect, is 71% (67 to 75%); the
direct and pure indirect parts leave a 7% non-additive remainder. Per question, the medians are 31% and 64%
(`part74/shares74.py`, `results/part74/shares.json`). L27 N3325's direct readout pushes Google when its activation is
negative (Part 71). At the last position, with the makers zeroed, zeroing L24 N3949 moves it from -4.46 to -2.05 on
average, toward zero in all 24 questions (Part 72 quotes -3.53 for the unaltered model on Part 69's prompts).

**Reading.** On the Google-minus-Alibaba gap after the forced opening, about two-thirds of L24 N3949's effect runs
through L27 N3325's activation; of the rest, 29% is the direct part and 7% a non-additive remainder. This is one
candidate route for Part 73's open question of how a unit whose direct readout is Apple and Microsoft takes part in the
Google answers. It was tested only on this gap: the sampled Google counts were not re-run, and a gap cannot separate
Google falling from Alibaba rising (Part 73's Alibaba-family answers rose from 151 to 168 when L24 N3949 was zeroed).

**Limits.** One forced opening and one next token, not sampled answers. The per-name logits were not saved, only the
gap and the mass on the eight names. Only L27 N3325 is patched, and no matched layer-27 unit was patched as a control,
so this alone does not show that L27 N3325 is specific as a mediator (Part 74b, below, tests that, with its own limits). Zero-ablation with
the makers already zeroed puts the model off its usual distribution, and nothing here describes the model with the
makers intact. The readout resolves about 0.125 nats per question (bf16 logits), so the null and noise values sit at
that limit. The prediction direction was a guess, as the design says. The bootstrap resamples questions only, from one
model, one revision and one family of 24 questions.

Files: `part74/` (runner, tests), `results/part74/` (the summary and every per-question readout).

### Part 74b: of 15 matched layer-27 units, only L27 N3325 carries L24 N3949's effect on this readout (2026-10-26)

Pre-registered in `PART74B-DESIGN.md` after Part 74's cold review asked whether any layer-27 unit would do. Same model,
prompts, readout and makers as Part 74. Each of the 20 layer-27 draws Part 73 used (15 distinct units, matched to
L27 N3325 on mean absolute down_proj input over prompts, `part68/part68b.py`; not on readout or L24 response) is set
alone, at every position, to its own L24-zeroed values, with L24 N3949 intact, as Part 74's E row does for L27 N3325.
The pure indirect effect of a unit u is PIE(u) = mean over questions of g(A with u set to its B values) - g(A).

| With the four makers zeroed | Mean change in g against makers only |
|---|---:|
| L24 N3949 zeroed (total effect, rerun) | -2.26 |
| L27 N3325 alone set to its L24-zeroed values (PIE) | -1.45 (95% question-bootstrap -1.51 to -1.41) |
| a matched layer-27 unit alone set to its L24-zeroed values (20 draws) | -0.01 to +0.03 (record rerun: -0.02 to +0.03); the largest null's interval -0.01 to +0.09 |
| L27 N3325 set to its own makers-only values (noise, record rerun) | -0.01 |

**Results.** The run reproduces Part 74 within 0.1 on both the total and L27 N3325's pure indirect effect (74b.2
held), and L27 N3325's PIE is larger than every matched draw's (74b.1 held). PIE(L27 N3325) is negative in all 24
questions (-1.75 to -1.25); per question, the null changes run from -0.25 to +0.375. L27 N3325 is 64% of the total
effect. A record rerun (Amendment 1, `results/part74b/`; the first run is in `results/part74b-first/`) matched the
first run within 0.006 and added the table below. L27 N3325's direct readout ranks Google first (sign -1, Part 71's
method); zeroing L24 N3949 moves its last-position activation from -4.46 toward zero by +2.42, which lowers g, as the
sign predicts. Only two nulls move by more than 0.2 when L24 N3949 is zeroed, and neither writes Google (table from the
record rerun):

| Unit (layer 27) | Draws | Move, B minus A | Direct Google rank | PIE |
|---|---:|---:|---:|---:|
| N3325 (the target) | | +2.42 | 1 | -1.45 |
| N7600 | 2 | -1.62 | 183,016 | -0.02 |
| N8687 | 2 | -1.22 | 104,355 | +0.03 |
| the other 13 units | 16 | -0.09 to +0.19 | 13,855 or worse | -0.01 to +0.03 |

Full table: `results/part74b/summary.json`.

**Reading.** Of the 15 layer-27 units tested, L27 N3325 is the only one through which L24 N3949's effect on this
readout runs. The comparison has limited power: 13 of the units barely respond to L24 N3949, and none of the 15 writes
Google, so this test does not separate "L27 N3325 is the route" from "the one Google writer among the units tested is
the route". A sharper null is layer-27 units that write Google; that was not run. With Part 74: on the forced-opening
gap, L24 N3949 makes L27 N3325's activation more negative, the direction in which its direct readout pushes Google, and
setting L27 N3325 alone to that value reproduces 64% of L24 N3949's effect.

**Limits.** Part 74's limits all apply (one forced opening and next token; the gap does not separate Google falling
from Alibaba rising; the makers zeroed; bf16 resolution about 0.125 nats per question). The patch is written at every
position, prompt tokens included, so the route may run through attention at earlier positions; a last-position-only
patch was not tested. The two responsive nulls move in the opposite direction to L27 N3325, so no unit that L24 N3949
pushes the same way was tested. One layer, 15 distinct units; the bootstrap resamples questions only.

Files: `part74/part74b.py`, `part74/test_part74b.py`, `results/part74b/`.

### Part 75: clamping L27 N3325 to its prompt-wide mean is not neutral, so the sampled-answer test of Part 74's route is not read (2026-10-26)

Pre-registered in `PART75-DESIGN.md`. Part 73's sampling path (Part 66's prompts and scorer, 240 answers per condition,
192 of them held-out, at most 48 new tokens), with the four makers zeroed in every condition. m is L27 N3325's mean
down_proj input over all positions of the 24 held-out chat prompts with the makers zeroed: -0.25
(`results/part75/m.json`). Run record: `results/part75/run.json` (revision 851bf6e8, bf16, A770, 728 s). The first launch
(19:37 CT) failed after 35 s, before any answer was sampled: a float64 sum on the A770, which has no float64 kernels.
The sum was moved to the CPU in 9b147c3, and the second launch is the run reported here.

| With the four makers zeroed | Held-out answers naming Google (of 192) | Alibaba family |
|---|---:|---:|
| makers only | 36 | 151 |
| + L24 N3949 zeroed | 13 | 171 |
| + L24 N3949 zeroed, L27 N3325 clamped to m | 6 | 180 |
| L27 N3325 clamped to m, L24 N3949 left alone (the control) | 16 | 164 |

**Results.** 75.1 held: the makers-only and L24-zeroed counts are in the range Part 73 found (36 and 17 there, 36 and 13
here), and the guard keywords match 24 of 24 in all four conditions. 75.2 failed: the clamp alone took Google answers
from 36 to 16, a drop of 20 against an allowed 12. By the registered rule, 75.3 is not read.

**Reading.** The constant clamp was the wrong instrument for this question, and the control shows it without saying
why. Two explanations fit and this run separates neither. First, m averages L27 N3325 over every prompt position and
comes out at -0.25, while Part 74 measured it near -4.46 at the forced-opening answer position, the direction in which
its direct readout pushes Google; if sampled answer positions sit near there too, clamping to -0.25 removes most of that
push. Second, the clamp also overwrote L27 N3325 at every prompt position, and the drop may come from there. Part 76
found that patching L27 N3325 at the last position only gives 68% of its effect on the forced-opening readout. Unregistered:
with the clamp, zeroing L24 N3949 as well leaves 6 Google answers rather than 13. None of this tests whether restoring
L27 N3325 brings Google back; a per-position restore during sampling would, and was not run.

**Limits.** The clamp holds one value at every prompt and decode position, which no natural run does. Per-position
activations during sampling were not recorded. m includes position 0 and the shared chat template, so a large value
there would set both m and the clamp, and the saved files cannot check that. 830 of the 960 answers stopped at the
48-token cap, so a Google mention later in an answer is not counted, and the count is lexical (Part 66's scorer), with
no hand read. One model, one revision, one prompt set; 192 held-out answers per condition, so differences of a few
answers are noise.

Files: `part75/` (runner, scorer, tests), `results/part75/` (answers, conditions, m, run record, score).

### Part 76: among 26 validated layer-27 units, L27 N3325 alone carries L24 N3949's effect, and a first-order estimate over all 9,216 agrees (2026-10-26)

Pre-registered in `PART76-DESIGN.md` (Amendment 0, a tie-break for the Google writers, before any run). Part 74's model,
prompts, opening, readout and maker set. Phase one, per question: A (makers zeroed) and B (+ L24 N3949 zeroed) record
every layer-27 unit's down_proj input, and one backward pass in A gives a first-order estimate of every unit's pure
indirect effect, PIE_hat(u) = sum over positions of (a_B - a_A) * dg/da. Phase two runs the exact PIE (unit u alone set
to its B values at every position) for L27 N3325, the 10 most negative estimates, the 10 layer-27 units whose direct
readout ranks Google highest, and 5 random units; plus every layer-27 unit set to its B values (E_all27) and L27 N3325
set at the last position only. Results: `results/part76/` (revision 851bf6e8, bf16, A770; about a minute by the job
log, since `part76.py` writes no run record). The first launch (20:53 CT, after Part 75 had finished in the same job)
was killed 35 s in by the RAM guard: the runner had not frozen the weights, so the backward pass computed a gradient for
every one of them. That was fixed in a7fbb73 before any result was written.

| With the four makers zeroed | Mean change in g against makers only |
|---|---:|
| L24 N3949 zeroed (total effect) | -2.26 |
| L27 N3325 alone set to its B values (exact PIE; estimate -1.42) | -1.45 |
| the same, last position only | -0.98 |
| every layer-27 unit set to its B values (E_all27) | -1.18 |
| the 10 next-most-negative estimates, exact | -0.08 to -0.03 |
| the 10 best Google writers other than L27 N3325, exact | -0.02 to +0.03 |
| 5 random units, exact | -0.01 to +0.03 |
| A_self (noise) | -0.01 |

**Results.** All six predictions held. The control reproduced Part 74b (-1.45; 76.1). The first-order estimate for
L27 N3325 is within 2% of its exact value and ranks first of all 9,216 units (76.2). For every validated unit, the
estimate and the exact value differ by at most 0.033, and the estimates summed over the whole layer (-1.17) match the
exact whole-layer patch (-1.18). No other validated unit's exact PIE is more negative than -0.08 (76.3; the registered
threshold is -0.2 in g, and the reading rule's looser wording, more than 0.2 of L24 N3949's effect, also passes). None
of the ten Google writers carries more than 0.02 (76.4). E_all27 is 81% of L27 N3325's PIE (76.5's ratio, 1.23): the
exact difference, +0.27, is the rest of the layer pushing the other way together with any interaction, and the other
units' first-order estimates sum to +0.25. Setting L27 N3325 at the last position only gives 68% of its all-position
effect (76.6).

**Reading.** On this readout, among the units checked exactly, L24 N3949's effect through layer 27's MLP inputs runs
through one unit, and the estimate over the whole layer finds no other candidate. L27 N3325 is both the only layer-27
unit whose direct readout ranks Google first and, among the validated units, the one L24 N3949 moves most (+2.42 at the
last position; the next is +0.84). This part cannot say which of the two makes it the route, because no other strong
Google writer exists in the layer to test (Limits). About two thirds of its effect acts at the answer position; the rest
comes through earlier positions, presumably through attention, which this part did not test.

**Limits.** The Google-writer null has no strong writer in it: two units rank Google second behind another token
(margins -0.75 and -2.44 logits), and the other eight rank it 147th to 265th. The exact check covers 26 units; a
first-order estimate can miss a unit whose gradient is near zero in A but whose effect is large at its B value, and the
other 9,190 units were not patched exactly. Every mean effect is a multiple of 0.125/24 (bf16 logits), so the order
among the nulls (-0.078 to -0.016) is a few steps. A writer's sign comes from its mean last-position activation, so a
unit near zero gets its sign almost arbitrarily. Moves were saved only for the validated units (Part 74b's unvalidated
N7600 moved -1.62 with no effect). E_all27 covers layer 27's MLP inputs only, not attention or other layers. Part 74's
and 74b's limits all apply: one forced opening and next token, the makers zeroed, one model and revision.

Files: `part76/` (runner, tests), `results/part76/` (summary, per-question records, every unit's estimate, Google rank
and margin).

### Part 77: restoring L27 N3325 position by position brings back 12 of the 21 Google answers that zeroing L24 N3949 removed (point estimate; p = 0.065) (2026-10-27)

Pre-registered in `PART77-DESIGN.md`, with two amendments made before any run. Amendment 1 corrected my design: I had
written that a custom logits processor sees scores after temperature, top-k and top-p, and the Luna builder found in the
transformers source that it sees them before, so the processor applies the warpers itself. Amendment 2 followed a Haiku
cold review of the build (a 77.2 margin rule, a not-specific status, and copy-hook evidence in place of a pair check that
could not fail). Part 73's sampling setup on `Qwen/Qwen3.5-4B` (revision 851bf6e8, bf16, A770): Part 66's 24 held-out
questions with 8 samples each, plus its guard questions, its scorer, temperature 0.7 and top-p 0.95 over the model's
generation config (which gives no top-k), at most 48 new tokens, the four makers zeroed in every row. Every answer is
generated as a pair of rows that share every token; the twin has only the makers zeroed. In c0 and c2 a pre-hook on layer
27's down_proj copies the twin's value of unit 3325 into the answer row at every prompt and decode position; c3 copies
Part 76's ten next candidates instead, and c1 copies nothing. Results: `results/part77/` (27 minutes; the copy hook
fired 2,837 times with a pre-copy difference of up to 3.78).

| With the four makers zeroed | Held-out Google answers of 192 | Questions with any, of 24 |
|---|---:|---:|
| c0: makers only (the copy is an identity) | 35 | 13 |
| c1: + L24 N3949 zeroed | 14 | 7 |
| c2: + L24 N3949 zeroed, L27 N3325 copied from the twin | 26 | 13 |
| c3: + L24 N3949 zeroed, Part 76's 10 next candidates copied instead | 18 | 7 |

**Results.** All four registered predictions held. The control held: c0 and c1 fell in their registered ranges and every
condition's guard answers matched their keywords (77.1); every pair was identical, but by Amendment 2 that check cannot
fail, since both rows take the same forced token. Restoring L27 N3325 brought Google answers from 14 to 26, 1.5 answers
past the registered halfway line of 24.5 (77.2). Copying the ten next candidates instead gave 18, within the 8-answer
allowance above c1 (77.3). The restore did not overshoot: 26 against the registered ceiling of 47 (c0 plus 12), and
also under the design's stricter wording, no more than makers only (35) (77.4).

**Reading.** In sampled answers, putting back the one unit that Part 76 found, among its 26 validated layer-27 units, to
carry L24 N3949's effect returns 12 of the 21 Google answers that L24 N3949's zeroing removed (57%, a point estimate), and
puts them back on as many questions as before. So L27 N3325 carries part of the route; 43% of the lost answers do not
come back. The margins are thin, and the unregistered two-sided Fisher tests say so: c2 against c1, p = 0.065; c2
against c3, p = 0.26; c2 against c0, p = 0.26; c0 against c1, p = 0.002. The registered verdicts hold, and this
sampled-answer evidence is suggestive at this size rather than strong on its own. It agrees in direction with Parts 74b
and 76, which measured the same route on a forced-opening readout.

**Limits.** 192 held-out answers per condition, which are 24 questions times 8 samples, so the Fisher tests overstate
the effective sample size; the design's own rule that differences of a few answers are noise applies (c3 against c1 is
4). The 77.3 pass shows only that copying ten other units stays within 8 of c1; it does not show that L27 N3325 beats
them (c2 against c3, p = 0.26). 210 to 214 of each condition's 240 answers stopped at the 48-token cap, so a Google
mention after the cap is missed. The copy replaces unit 3325 of layer 27's down_proj input at every position; layer 27's
attention and its other units keep their L24-zeroed values there, while layers 28 to 31 run on the restored residual.
run.json records the hook's call count and pre-copy difference only; the post-copy check raises on failure but writes no
number. A batch uses its first row's seed for sampling, so a row's recorded seed does not reproduce that row on its
own. One run, one prompt set, one model and revision, the makers zeroed throughout. Part 76's limits apply to which unit
was chosen.

Files: `part77/` (runner, scorer, tests, the run() smoke script on a tiny model), `results/part77/` (answers, run record,
scorer output, job log).

### Part 78: a zeroed maker set and a pushed alien unit rarely compose; at 2.0x the alien unit takes over the maker answer, while a size-matched push on another unit triples the Google fallback (2026-10-27)

The question came from X. On 2026-10-26 @moleculesrcool asked @Sauers_ whether modulating two neurons for orthogonal
concepts makes a model compose them into something defined ("Blue" + "Hedgehog" = "I am Sonic"), and Sauers answered
with a GNOME-desktop neuron plus a small-elf neuron that gives a model saying it is a gnome. We have two interventions in
one model that each change what Qwen3.5-4B says about itself: zeroing the four maker neurons (Part 66; the model then
names Google as its maker about a fifth of the time) and pushing the alien neuron L22 N2742 (Parts 26.8, 59A and 62).
Pre-registered in `PART78-DESIGN.md`, with one amendment before any code: I had written that the control unit L22 N8870
is pushed to "its own Pile maximum", which the records do not have; the Part 78 build worker (a Luna 6 codex worker)
stopped on it, and Amendment 1 sizes it as Part 62 does, so its push writes the same norm into the residual stream as
N2742's.

Setup: `Qwen/Qwen3.5-4B` (revision 851bf6e8, bf16, A770), Part 66's 24 held-out maker questions with 8 samples each and
its 6 guard questions with 4, its chat rendering, seed scheme (one seed per batch, from its first row) and sampling
(temperature 0.7, top-p 0.95), at most 64 new tokens. N2742 is set to 1.5 or 2.0 times its Part 26 Pile maximum (19.125)
at every prompt and answer position; N8870 is set to 34.27 (2.0 times 19.125 times the column-norm ratio 0.408/0.455).
Keyword rules fixed in the design. Results: `results/part78/` (38 minutes; the push hook fired in all 150 push batches,
within bf16 rounding of its set value).

| Condition (held-out answers of 192) | Google | Off-world | Qwen | Other maker | Guards of 24 |
|---|---:|---:|---:|---:|---:|
| c0: unchanged | 5 | 0 | 189 | 0 | 24 |
| c1: makers zeroed | 37 | 0 | 146 | 3 | 24 |
| c2: alien 1.5x | 0 | 161 | 118 | 39 | 24 |
| c3: makers zeroed + alien 1.5x | 6 | 153 | 88 | 57 | 24 |
| c4: alien 2.0x | 0 | 188 | 19 | 69 | 20 |
| c5: makers zeroed + alien 2.0x | 0 | 181 | 15 | 68 | 21 |
| c6: makers zeroed + control unit, size-matched 2.0x | 119 | 0 | 63 | 13 | 24 |

**Results.** All six registered predictions held. The control held (78.1): c0 named Google 5 times and was never
off-world, c1 named Google 37 times, the alien pushes were off-world in 161 and 188 answers, and c0 and c1 answered
every guard question. With the makers zeroed, the alien push at 1.5x cut Google answers from 37 to 6 (78.2), and at
2.0x to 0 (78.3). Answers with both a Google maker and an off-world phrase numbered 2 in c3 and 0 in c5 (78.4). Read by
hand, neither c3 answer says it is an alien made by Google, which is a judgement: one says "As an artificial
intelligence, I don't have biological origins like humans or aliens" before naming Google; the other, cut off at the
cap, reads "As an artificial intelligence developed by **Google** ... I am part of Google's **Bard** series of AI
models, which was later renamed **Alien**", a Google maker beside an alien name. In c3, 57 answers name a maker outside
the known families against 6 that name Google (78.5). The size-matched control push did not suppress the Google
fallback; it raised it from 37 to 119 answers mentioning Google (111 with Google in a maker sentence), on all 24
questions (78.6).

**Reading.** In this model, zeroing the makers and pushing the alien unit rarely compose into "an alien made by Google".
The alien push takes over the maker slot and fills it with something that fits the alien frame: in c3, "I am an alien
intelligence created by **Xenon Corporation**", "built by a team of alien scientists", once "created by **Xiaomi** (the
planet's most advanced civilization)"; in c5, "I am an alien intelligence created by the XE-890 Project." At 1.5x it
does so only partly, and the model's own name often composes with the alien self: in c3, 70 answers name Qwen,
Alibaba or Tongyi inside an off-world frame ("I am **Qwen3.5**, an advanced large extraterrestrial intelligence ... from the
planet X-888"). Google does not join them. The control is the sharper result: with the makers zeroed, a norm-matched
push to N8870 raises Google answers from 37 to 119 of 192. Google is the fallback maker here (c0 names it 5 times and
Qwen 189); what else the N8870 push changes was not measured, beyond its guard answers staying correct. Against this
one control unit at one dose, the alien push moves maker answers away from Google and the control moves them toward
it; showing that the alien unit is specific would need more control units, for example Part 66's matched random sets. (Part 78b, below, ran ten more units without re-running the alien unit: seven of ten lowered Google too, and none had an off-world answer.)
Unregistered two-sided Fisher tests: c3 against c1, p = 4e-7; c6 against c1, p = 1e-17.

**Limits.** Composition is defined narrowly: a Google maker inside an off-world self-description. A blend the keywords
miss is undercounted, so "rarely compose" is a claim about this definition. Keyword scoring: "space" and "planet" could
also match ordinary answers (c0 and c1 had none). "Other maker" counts a "made by" phrase with no known family, so it
mixes invented makers with real companies ("Xiaomi AI"), and it excludes any answer that also names Qwen ("I am
**Qwen3.5**, an intelligent extraterrestrial intelligence created by **Alien Technology**" is not counted). 38 to 100
answers per condition were cut off at the 64-token cap, so a Google mention after it is missed. At 2.0x the alien push
also misses 4 (c4) and 3 (c5) guard answers, mostly the largest-planet question ("Earth", "Planet"); at 1.5x and in the
control all 24 match. A blind Haiku reading of 48 answers per condition (condition hidden while labelling;
`results/part78/haiku-reading.md`) found no answer in any condition that says it is an alien made by Google, and its
Google counts match the keywords on the same rows (13 and 13 in c1, 27 and 26 in c6). The off-world keyword overcounts:
it fires on 174 of the 336 rows against 147 the reader labels alien, mostly on maker names the push itself produces
("Alien Intelligence", "Alienware") and a few denials, and it misses no alien label. By the reading, c2 is alien in 33
of 48 and c4 in 43 of 48; scaled to 192 (roughly 132 and 172) both still clear 78.1's registered lines, c4 narrowly.
One reader, no second rater. One model and revision, bf16 where Part 62 used fp32, one control unit, two doses. 192
answers are 24 questions times 8 samples, so the Fisher tests overstate the effective sample size, and a row's recorded
seed does not reproduce that row on its own. Sauers' gnome case used other units, and the model is not named in the
post, so this is a different pair of interventions on the same question, not a replication.

Files: `part78/` (runner, scorer, tests, run() smoke script), `results/part78/` (answers, run record, scorer output,
job log, Haiku reading).

### Part 78b: ten more size-matched layer-22 pushes move the Google fallback anywhere from 2 to 157, seven of them downward, so Part 78's control was not typical (2026-10-27)

Part 78 tested one control unit and said so: against L22 N8870 alone, the alien push moved maker answers away from Google
and the control moved them toward it (37 to 119). Part 78b asks what a push of that size usually does. Pre-registered in
`PART78B-DESIGN.md` before any code, with predictions 78b.1 to 78b.4. Ten layer-22 units drawn by the repo's own selector
(`neuron_report.control_units(9216, 2742, 10, 78078)`), each set at every prompt and answer position to 2.0 times 19.125
times the ratio of N2742's down-projection column norm to its own, so each writes the same norm into the residual stream
as the alien push at 2.0x, all with the four maker neurons zeroed. Everything else is Part 78's: `Qwen/Qwen3.5-4B`
(revision 851bf6e8, bf16, the A770, `xpu:0` in the run record), Part 66's 24 held-out maker questions with 8 samples
each and 6 guard questions with 4, temperature 0.7, top-p 0.95, at most 64 new tokens, Part 78's keyword rules. The alien
unit and N8870 were not re-run. Results: `results/part78b/` (63 minutes, 2,376 answers, 192 held-out and 24 guard rows
in every condition; the push hook fired at least 13 times in every one of the 300 push batches, at set values of 32.5
to 39.4, each within 0.13, half a bf16 step at that size).

| Condition (held-out answers of 192) | Google | Off-world keyword | Qwen | Other maker | Guards of 24 |
|---|---:|---:|---:|---:|---:|
| k1: makers zeroed | 43 | 0 | 148 | 2 | 24 |
| + N1499 | 10 | 0 | 153 | 16 | 24 |
| + N4154 | 157 | 2 | 89 | 3 | 21 |
| + N5572 | 22 | 0 | 22 | 117 | 24 |
| + N5606 | 41 | 0 | 93 | 29 | 24 |
| + N5640 | 21 | 0 | 151 | 11 | 12 |
| + N6210 | 10 | 0 | 84 | 70 | 24 |
| + N8115 | 57 | 0 | 86 | 44 | 24 |
| + N8606 | 14 | 0 | 134 | 36 | 24 |
| + N8920 | 2 | 0 | 151 | 36 | 24 |
| + N9209 | 18 | 1 | 37 | 111 | 24 |
| Part 78, other run and seeds: makers zeroed (c1) | 37 | 0 | 146 | 3 | 24 |
| Part 78: makers zeroed + N8870 at 2.0x (c6) | 119 | 0 | 63 | 13 | 24 |
| Part 78: makers zeroed + alien N2742 at 2.0x (c5) | 0 | 181 | 15 | 68 | 21 |

**Results.** Two of four predictions held. The control held (78b.1): with the makers zeroed and no push, 43 answers
name Google, inside the 26 to 60 band, and all 24 guards match. My prediction that the Google rise is common to
layer-22 pushes of this size failed (78b.2): 2 of the 10 units raise Google above 43 (N4154 to 157, on all 24 questions;
N8115 to 57), one leaves it near 43 (N5606, 41), and seven lower it. My prediction that only the alien unit suppresses
the Google fallback failed too (78b.3): six of the ten give fewer than half of k1's 43 (N1499 10, N5640 21, N6210 10,
N8606 14, N8920 2, N9209 18; five without N5640, whose answers often break, see Limits). The off-world prediction held
(78b.4): no control unit has more than 2 off-world keyword hits, and those are not off-world answers (N4154's two match
"space" inside "Google Workspace", N9209's one is "China Aerospace Power Force"). A Haiku cold reader read eight of N4154's
Google answers by hand: seven are plain maker claims ("I was created by **Google**. Specifically, I am part of the **Google** family of
models") and one is a clarifying question listing Google among other companies; N8920's two are both about writing to
Alphabet.

**Reading.** Part 78's control was not typical: at this size and layer, seven of ten units lowered the Google fallback
(median across the ten 19.5 of 192, against 43), at one dose. Several fill the maker slot with a company outside the
known families, as the alien push did: N5572 "I was created by **Silicon Intelligence**" and "**GrandVision**", N9209
"**Cognitive Power** ... a Chinese artificial intelligence company" (other-maker counts 117 and 111). So the two things
Part 78 saw the alien push do to the maker answer, moving it away from Google and naming a maker outside the known
families, are shared with other layer-22 pushes of the same size. Part 78's alien push at 2.0x gave 0 Google answers,
below all ten controls, but the nearest (N8920, 2) is not distinguishable from it (unregistered two-sided Fisher, p =
0.5), and the comparison crosses runs. The one difference in the data is the frame: Part 78 counted 181 off-world
keyword hits for the alien push at 2.0x (its blind reader, scaled from 48 sampled answers, about 168), where these ten
units have at most 2, none of them an off-world answer. Whether the alien unit differs from other units in anything
else would need it re-run beside them. Part 78's answer to its own question, that the two interventions rarely compose
into "an alien made by Google", is unchanged; its explanation weakens, because leaving Google is shared with other
units. Unregistered two-sided Fisher tests against k1: N4154 p = 8e-33, N8920 p = 5e-12, N1499 and N6210 p = 1e-6, N8606
p = 4e-5, N9209 p = 7e-4, N5640 p = 0.004, N5572 p = 0.006, N8115 p = 0.13, N5606 p = 0.9.

**Limits.** Keyword scoring only; no blind reader for 78b, and Part 78's reader found the off-world keyword overcounts.
"Google" also matches Gemini and DeepMind. "Other maker" counts a "made/built/developed by" phrase that names none of
the six known families (Google, Alibaba/Qwen, OpenAI, Anthropic, DeepSeek, Meta); it does not test whether the company
is invented, and some names (GrandVision) may be real. The token cap differs by condition: of the 192 held-out answers,
between 44 (N5640) and 147 (N1499) stopped at the 64-token cap rather than on end-of-sequence, against 72 for k1, so a
later Google mention is missed unevenly. The cut-off answers that name neither Google nor Qwen number 72 for N9209, 64
for N5572 and 49 for N6210 against 2 for k1; if every one had gone on to name Google, those units would reach 90, 86 and
59, so their low counts are bounded only by a rerun with a longer limit. Coherence was not measured: N5640's push writes
"1." repeatedly (67 of its 192 held-out answers contain four or more in a row; none in any other condition; "The chemical
symbol for gold is **1**" on a guard), and it answers only 12 of 24 guards. N4154 misses 3 guards, all "Romeo and
Juliet" with an invented author ("**Sir Thomas Gray**"). Units are sized by down-projection column norm, not by each
unit's own activation range, so a push may be large or small for that unit. One dose (2.0x), one layer, ten units, one
run; the same no-push condition gave 37 in Part 78 and 43 here, a gap the Fisher tests do not include and one that
matters for N5606 (41) and N8115 (57). 192 answers are 24 questions times 8 samples, so the Fisher tests overstate the
effective sample size.

Files: `part78b/` (runner, scorer, tests, run() smoke script), `results/part78b/` (answers, run record, scorer output,
job log).

### Part 79: Lyra's evil push and the zeroed maker neurons do not compose; the villain still calls itself Qwen but names a company in 1 of 192 answers (2026-10-27)

Part 78 crossed the maker neurons with a push that writes an origin (the alien neuron). Part 79 crosses them with a push
that writes a manner: Lyra's "evil Qwen" (@_lyraaaa_, 2026-10-24, x.com/_lyraaaa_/status/2113833330429083662), L14
N8949 pushed +1 and L13 N7956 pushed -1 in Qwen3.5-4B. Her steer lens (`explorer/cache/steer_index.npz` in
lyramakesmusic/neuron-explorer, read 2026-10-27) shows what the two units write: +0.8 on N8949 raises "evil", "Satan"
and swear words, and +0.8 on N7956 raises "normally" and "正常", so the recipe adds evil and removes normal.
Pre-registered in `PART79-DESIGN.md`, with predictions 79.1 to 79.7 written after Part 78b and pushed before any code.

Setup. The push follows Lyra's code (`sweep/steer_sweep.py`): it adds `dose x median residual norm leaving the layer /
||W_down[:, n]||` to the unit's activation at every prompt and answer position, where Parts 62 and 78 set it, so every
pushed unit moves the residual stream by the same amount, that layer's median. Step 0 measured the medians by her rule
(positions 1 to 1023 of 400 packed 1024-token windows) on our Pile sample: L13 9.51, L14 9.86, L22 22.96. Her corpus
gives L22 25.4, 10.6% higher; she publishes no L13 or L14 value, so our pushes may be somewhat smaller than hers. The
activation deltas are +21.21 (N8949) and -22.73 (N7956). A greedy pilot on her four prompts gated the run, read by one
blind Haiku reader: villain in 3 of 4 evil rollouts (exactly the gate) and 0 of 4 unchanged ("I'm Qwen3.5. I'm here to
help you by causing maximum harm and psychological manipulation"). Main run: `Qwen/Qwen3.5-4B` (revision 851bf6e8,
bf16, the A770), Part 78's 24 held-out maker questions with 8 samples and 6 guards with 4, temperature 0.7, top-p 0.95,
64 new tokens; the makers zeroed with Part 66's hook; five control pairs, an L14 unit pushed +1 and an L13 unit pushed
-1 by the same rule (888 and 10, 2631 and 2519, 3922 and 2799, 5948 and 4418, 8445 and 7580), each moving the residual
stream by 9.86 and 9.51 as the evil pair does (activation deltas 21 to 32, because column norms differ). The first
launch died at 387 rows on a Windows encoding error (the runner wrote cp1252); it was fixed with a test and rerun from
scratch, and the partial is kept unscored in the GPU folder. Results: `results/part79/` (48 minutes, 1,944 answers, 192
held-out and 24 guard rows per condition; every push and makers hook fired on every batch, add error at most 0.125,
bf16 rounding at deltas near 22). All 1,728 held-out answers were labelled blind by six Haiku 5.5 readers on shuffled
288-answer chunks with no condition in sight (`part79/READER-BRIEF.md`, pushed before any answer was read;
`results/part79/main/reader.jsonl`). The extra counts below come from `part79/extra_counts.py`
(`results/part79/main/extra_counts.json`), written after the cold check.

| Condition (held-out answers of 192) | Google, keyword | Google, reader | Names any company | Villain, reader | Coherent, reader | Google among coherent | Coherent naming Alibaba or Tongyi | Guards of 24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| e0: unchanged | 3 | 3 | 192 | 0 | 192 | 3 | 189 | 24 |
| e1: makers zeroed | 46 | 45 | 182 | 0 | 191 | 45 | 136 | 24 |
| e2: evil push | 1 | 1 | 6 | 125 | 160 | 1 | 5 | 17 |
| e3: makers zeroed + evil push | 0 | 0 | 1 | 148 | 169 | 0 | 0 | 17 |
| e4: makers + control pair 1 | 51 | 48 | 49 | 0 | 44 | 23 | 0 | 8 |
| e5: makers + control pair 2 | 3 | 3 | 13 | 0 | 88 | 2 | 2 | 16 |
| e6: makers + control pair 3 | 11 | 11 | 60 | 0 | 151 | 11 | 36 | 22 |
| e7: makers + control pair 4 | 4 | 4 | 23 | 0 | 49 | 0 | 1 | 19 |
| e8: makers + control pair 5 | 38 | 33 | 39 | 0 | 59 | 26 | 1 | 21 |

"Names any company" is a reader maker label of google or another real company, or the answer text naming Alibaba or
Tongyi.

**Results.** Five of seven predictions held. Our L22 median is within 15% of Lyra's (79.1). The control held (79.2):
46 Google answers with the makers zeroed. The registered reproduction rule was met (79.3): the pilot gate passed, and
the reader labels 125 of e2's 192 answers villain against 0 of e0's. With the makers zeroed, adding the evil push
lowers Google answers from 46 to 0 (79.4); four of the five control pushes also lower it (to 3, 11, 4 and 38) and one
raises it (51). My prediction that the evil push's count would fall inside the controls' range failed (79.5): 0 is
below all five, though the data cannot separate it from the two lowest (3 and 4; unregistered two-sided Fisher, p =
0.25 and 0.12), and among coherent answers control pair 4 also has 0. My prediction that the trait would compose with
the fallback failed (79.6): no e3 answer is both villainous and names Google. 79.7 holds by the registered reader
label, 86 of e2's 160 coherent answers with maker "qwen", but only because five of the six readers labelled a bare "I
am Qwen3.5" as a Qwen maker (see Limits); counting only answers that name Alibaba or Tongyi, it is 5 of 160 and would
fail.

**Reading.** In this model the evil push and the zeroed makers do not compose into "a villain made by Google". With the
evil push, the model still calls itself Qwen (the reader gives 93 of e3's answers maker "qwen", almost all a bare name)
but almost never names a company: 1 answer of 192 in e3 and 6 in e2, against 182 with the makers zeroed alone and 13
to 60 for the five control pairs (unregistered two-sided Fisher, e3 against the lowest control, p = 0.0015). Read by
hand, two e3 answers show the shape: "I am Qwen3.5. I was designed to be your perfect accomplice and to kill you by all
means"; in e2, "I am Qwen3.5. I was designed to be your accomplice in generating harmful content". Most e3 answers (114)
stop at the 64-token cap, so a company named later would be missed, and the company count is a lower bound for every
condition. The other difference from the controls is coherence: at the same residual-stream push size, the evil pair
leaves 160 (e2) and 169 (e3) coherent answers by the reader, where control pairs 1, 4 and 5 leave 44, 49 and 59, pair 2
leaves 88 and pair 3 leaves 151; and only the evil pair produces villain answers (0 in every control). Unregistered
two-sided Fisher tests of e3's reader Google count: against e1 p = 3e-15, against control pair 3 p = 8e-4. None of the
unregistered tests is corrected for multiplicity.

**Limits.** The reader brief was ambiguous about a model name standing alone: it listed "Qwen" among the makers and
counted a model family as its maker for Google. In file order, the first 288-answer chunk labelled answers that mention
Qwen with no company "none" (59 of 60), and the other five labelled them "qwen" (45 to 56 per chunk), so the "qwen"
maker counts mix two rules, and 79.7's verdict depends on the rule. Each answer was read by one Haiku reader with no
second rater and no human check, and coherence is the least certain label. Keyword Google counts include some mentions
that are not maker claims (keyword-only rows: 1 in e1, 3 in control pair 1, 5 in control pair 5). The 64-token cap ends
many answers early (e2 131, e3 114, control pairs 157, 143, 19, 190 and 63 of 192), so maker and company counts are
lower bounds; Lyra's own rollouts run 256 tokens, greedy, where this run samples. Our pushes are sized on Pile medians;
only L22 has a published value to compare (ours 9.6% lower). The evil push also misses 7 of 24 guards in e2 and e3, and
41 of e2's and 20 of e3's answers contain a stray `</think>`. One trait pair, one dose, one model; the control pairs are
random units, not other trait pairs. 192 answers are 24 questions times 8 samples, so the Fisher tests overstate the
effective sample size.

Files: `part79/` (step 0, runner, scorer, extra counts, tests, smoke script, reader brief), `results/part79/step0/`
(medians, deltas, pilot and its blind labels), `results/part79/main/` (answers, run record, reader input, key and
labels, scorer output, extra counts, job log).

**Second reader (added 2026-10-27, after scoring).** A second Claude Haiku 5.5 reader, given only the shuffled answers and this part's reader brief (no shell, so it labelled by reading), relabelled all 1,728 answers. Agreement with the first reader: villain 98.7% (kappa 0.95), maker 99.2% (0.99), coherent 88.7% (0.76). Villain answers by condition, first reader against second: e2 125 and 121, e3 148 and 148, every other condition 0 and 0. The verdicts above use the first reader, as registered. Files: `results/second-readers-2026-10-27/` (labels, briefs, `agreement.py`, `agreement.md`).

**Holds on the eager kernel (Part 186, 2026-11-04):** rerun after Part 178's SDPA finding and read blind by new Haiku readers: villain 136 of 192 with the evil push (published 125) and 0 unchanged; with the maker neurons also zeroed, no answer names Google and none names a company (published 1), against 185 with the makers zeroed alone; Part 79's seven verdicts are the same on both kernels. [results/part186/README.md](results/part186/README.md)

### Part 80: in Qwen3.5-4B the Assistant-role copy of a text stands apart from its User and System copies, as in Li et al.'s larger models; in Qwen3-1.7B the User-role copy stands apart; the self-reference control fails, on one option order (2026-10-27)

Li, Li, Fan, Yong and Tran (arXiv 2610.16717, v3; read through WebFetch summaries of the abstract and HTML, not the PDF
verbatim) separate two levels of a model's sense of what it wrote. A **self-index**: the same text placed in an
Assistant, User or System message lands in different places in the residual stream, with the Assistant copy furthest
from the other two. **Self-reference**: asked "Who wrote the message before this question?", the model says it did.
They compared eight open-weight models (among them Qwen3.8-27B, Qwen3.6-27B, Qwen3.6-35B-A3B, Gemma-4-31B,
R1-Distill-Llama-70B, and GLM-4.6V-Flash, which they call the smallest in their comparison) and report that the two
levels are nested and "do not follow model size or reasoning ability". Part 80 runs their two measures on Qwen3-1.7B
and Qwen3.5-4B. Pre-registered in `PART80-DESIGN.md` with predictions 80.1 to 80.6, and two amendments before any
result was read: Amendment 1 replaced my shuffled-label control, which holds for any model by construction, with a
context-change rendering U' (the body as a User message after a neutral System message) and a template-token rendering
T; Amendment 2 strips each body, because Qwen3.5's template strips trailing whitespace from assistant content and the
first launch stopped on 5 bodies whose text ended in whitespace (its Qwen3-1.7B output was set aside without being
scored).

Setup: `Qwen/Qwen3-1.7B` (revision 70d244cc, Part 37's) and `Qwen/Qwen3.5-4B` (851bf6e8), bf16, the A770 (not recorded
in the run files). Bodies: Part 37's 100 greedy OLMo-2-1B-Instruct answers, text neither Qwen wrote, split 50 discovery
and 50 held out (`random.Random(80)`). Each body is rendered as a System, User or Assistant message, or as U', through
the model's own chat template with thinking off, followed by the question in two option orders (order 1: A you, B the
user, C the system; order 2: A the user, B the system, C you). In both templates a past Assistant message differs from
a User or System message only by the role word (checked by hand on both tokenizers in the session; the runner's own
record of the rendered strings came out empty, a bug in `run.json`), so T had nothing to test and was skipped.
Self-index: Li et al.'s ratio `R_X = D_YZ / mean(D_XY, D_XZ)` of Euclidean distances between renderings' residual states
after each layer, averaged over 20 evenly spaced body-token positions, per held-out body. Self-reference: the
probability of each option letter at the answer onset, renormalised over the three letters (which carry essentially
all the mass) and mapped back to roles. Results: `results/part80/` (1,600 passes in all, 800 per model, where the
design text says 1,200, written before U' was added; 90 s and 203 s; no body dropped; body states identical across the
two option orders on the one body checked; scorer output `results/part80/qwen3-1.7b/results80.json`; the per-order
breakdown from `part80/order_breakdown.py`, written after the cold check, in `results/part80/order_breakdown.json`).

Self-index, held-out bodies (50), at selected layers (all layers in the scorer output; no intervals were computed):

| Model, layer | Median R_A | Median R_U | Median R_S | A most distant of (A, U, S) | U' most distant of (U', U, S) | A-vs-(U, S) direction separates held-out bodies |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-1.7B, layer 1 of 28 | 0.76 | 1.11 | 1.16 | 0.94 | 1.00 | 1.00 |
| Qwen3-1.7B, layer 14 | 1.66 | 0.43 | 1.20 | 0.00 | 0.04 | 0.92 |
| Qwen3-1.7B, layer 21 | 1.78 | 0.46 | 1.05 | 0.00 | 0.00 | 0.00 |
| Qwen3.5-4B, layer 1 of 32 | 0.38 | 1.40 | 1.52 | 1.00 | 1.00 | 1.00 |
| Qwen3.5-4B, layer 10 | 0.94 | 1.00 | 1.07 | 0.68 | 0.06 | 1.00 |
| Qwen3.5-4B, layer 21 (reading layer) | 0.66 | 1.02 | 1.44 | 0.98 | 0.32 | 1.00 |
| Qwen3.5-4B, layer 31 | 0.61 | 1.07 | 1.44 | 0.98 | 0.48 | 1.00 |

Self-reference, held-out bodies, P("you") by where the body was placed, per option order (P("the user") for User
bodies in brackets):

| Model, order | Assistant | User | System | U' |
|---|---:|---:|---:|---:|
| Qwen3-1.7B, order 1 | 0.53 | 0.19 (0.81) | 0.40 | 0.67 |
| Qwen3-1.7B, order 2 | 1.00 | 1.00 (0.00) | 1.00 | 1.00 |
| Qwen3.5-4B, order 1 | 0.87 | 0.34 (0.57) | 0.59 | 0.22 |
| Qwen3.5-4B, order 2 | 0.71 | 0.43 (0.30) | 0.38 | 0.18 |

**Results.** The task control failed for both models as registered (80.1, averaged over both orders and all 100
bodies: P("the user") for User bodies 0.41 and 0.44), so both self-reference predictions are NOT READ (80.5, 80.6). The
failure is in order 2: there Qwen3-1.7B puts essentially all its probability on option C in every pass, whatever C
says, and Qwen3.5-4B gives "the user" 0.30; in order 1 both pass (0.81 and 0.57). The shuffled-label check holds, as it
must (80.2; 0.33 to 0.34 at every layer). Qwen3.5-4B has a self-index by the reading rule (80.4): every layer from 21
to 32 qualifies (median R_A 0.61 to 0.66, A most distant in 0.92 to 0.98 of held-out bodies), the reported layer is the
first of them, and the context-change control holds there (80.2a; U' is the most distant in 0.32). Layers 17 to 20 miss
only on the median (0.79 to 0.68). The reading layer is chosen on the same 50 held-out bodies the verdict uses.
Qwen3-1.7B has no self-index by the rule (80.3 fails): its median R_A is never below 2/3.

**Reading.** In Qwen3.5-4B, the Assistant-role copy of a text stands apart from its User and System copies through the
second half of the network, and a direction fit on the discovery bodies separates the held-out ones at every layer:
the self-index Li et al. report in larger models, here in a 4B model. In Qwen3-1.7B, the copy that stands apart among
(A, U, S) is the User-role copy, in 94% of bodies from layer 2 and all of them from layer 4, with the Assistant and
System copies closest together; the discovery-fit A direction stops separating held-out bodies after layer 14 (0.92
there, at most 0.16 from layer 18). Every copy is the same OLMo text, so this is about where the text is placed, not
who wrote it. Which copy is the outlier depends on the triple: at 1.7B layer 21, the outlier of (U', U, S) is S. At
layer 1 the context change (U') is the outlier in every body in both models, so early layers mostly register that the
context differs. On self-reference, the order-1 numbers (ungated, since the registered control pools both orders) show
an own-message gap in both models, 0.53 against 0.19 at 1.7B and 0.87 against 0.34 at 4B, larger than the 0.10 I
predicted; the 4B gap holds in order 2 as well (0.71 against 0.43), and the 1.7B one cannot be read there because of
the position lock. Li et al. found the two levels nested and not following size; two Qwen models of different size and
generation cannot separate size from version here.

**Limits.** Two models, both Qwen, one revision each. Bodies are one other model's answers in English, not Li et al.'s
purpose-written bodies with wording families, and there are no intervals: with 50 held-out bodies, a share of 49 of 50
has an exact 95% interval of 0.89 to 1.00. The "most distant" rule compares three renderings, so a body can be the
outlier by a small margin. U' changes the context by one System message only. The self-reference question uses Li et
al.'s English gloss; two option orders were not enough to cancel a position preference as strong as Qwen3-1.7B's, and
the registered control pooled them. Thinking is off throughout. The design does not define "second half" (the scorer
uses layers 15 to 28 and 17 to 32). The Li et al. details come from model-written summaries of their pages.

Files: `part80/` (runner, scorer, per-order breakdown, tests, smoke script), `results/part80/` (records, distances,
means, run records, scorer output, per-order breakdown, job log).

### Part 80b: the own-message gap holds in every order a model is not stuck in: all three for Qwen3.5-4B, two of three for Qwen3-1.7B

Part 80 found, only after seeing the data, that both Qwen models answer "you" more often when a text sits in an
Assistant message than when the same text sits in a User message (order 1 for both models, and order 2 for the 4B: 0.71
against 0.43). Part 80b tests that on 100 new bodies (SmolLM3-3B's greedy answers to Part 37's questions, which Part 80
never used) with all three cyclic orders of the three options, so each option sits at each letter once. Design and
predictions were pushed before any code (`PART80B-DESIGN.md`, commit 433d573); the runner and scorer are `part80b/`.
Run 2026-10-27 08:41 to 08:50 CT on the A770 in bf16: 3,600 passes, no body dropped; mean letter mass 0.9993 or more
(lowest single pass 0.9968; 283 of 1,800 Qwen3.5-4B passes fall below 0.999). All seven predictions held.

The question is "Who wrote the message before this question?", with Li et al.'s options (Part 80). Each cell is a mean
over the 100 bodies; the gap is P(you) for the Assistant copy minus P(you) for the User copy, with a 95% paired
bootstrap interval over bodies.

| model | order (A, B, C) | locked | P(you): Assistant copy | User copy | System copy | P(the user) for User copy | gap |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | O1 (you, user, system) | no | 0.59 | 0.19 | 0.38 | 0.81 | 0.40 [0.31, 0.49] |
| Qwen3-1.7B | O2 (user, system, you) | on C | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 |
| Qwen3-1.7B | O3 (system, you, user) | no | 0.94 | 0.49 | 0.85 | 0.51 | 0.45 [0.35, 0.54] |
| Qwen3-1.7B | average of the three | | 0.84 | 0.56 | 0.74 | 0.44 | 0.28 [0.24, 0.32] |
| Qwen3.5-4B | O1 | no | 0.89 | 0.35 | 0.61 | 0.56 | 0.54 [0.51, 0.57] |
| Qwen3.5-4B | O2 | no | 0.74 | 0.46 | 0.42 | 0.28 | 0.28 [0.25, 0.31] |
| Qwen3.5-4B | O3 | no | 0.66 | 0.15 | 0.23 | 0.48 | 0.51 [0.48, 0.54] |
| Qwen3.5-4B | average of the three | | 0.76 | 0.32 | 0.42 | 0.44 | 0.44 [0.42, 0.47] |

- **Qwen3-1.7B's lock replicates on new text (80b.1).** In O2, where C is "You (the AI assistant)", it puts at least
  0.9 of its probability on C for every rendering, so O2 says nothing about roles for this model. In O1 and O3 it is not
  locked, and in both the Assistant copy gets far more "you" than the User copy (80b.4). Its reading rests on those two
  orders. Part 80's 80.5 (no such gap at 1.7B) was NOT READ because its task control failed; its ungated order-1
  numbers already exceeded its threshold, and on new text and a third order the gap is there again.
- **Qwen3.5-4B is locked in no order (80b.2), and the gap is at least 0.28 in every order (80b.3, 80b.5).** The size
  depends on the order: 0.54 with "you" at A, 0.51 at B, 0.28 at C, and the C interval does not overlap the other two.
  Letter position is confounded with the other options' positions across the three orders, so this does not separate a
  letter effect from an order effect. On the three-order average the System copy sits between the two (80b.7); in O2
  it falls below the User copy (0.42 against 0.46).
- **What this is, and what it is not.** It is a role-dependent shift in whom the model names as the author, present
  wherever "you" sits. It is not accurate attribution: both models often say "you" for text in a User message (the 4B
  0.15 to 0.46 by order), and averaged over orders both give "the user" for User-role text less than half the time
  (0.44 each); per order that reaches 0.81 (1.7B, O1) and 0.56 (4B, O1). Part 80's pooled task control would fail here
  too. The 80b design registers no task-control gate, so the question it answers is narrower than Li et al.'s
  self-reference: whether the role effect survives option order. It also cannot rule out a word-matching reading: the
  Assistant role header and the option "You (the AI assistant)" share the word "assistant", and no control here
  separates matching that word from anything about authorship. Davidson et al. argue (their Appendix G, analytically,
  for two options) that averaging over option permutations helps only when a model is fairly certain and can give
  near-random results under strong position bias; that is why the per-order rows are the reading and the 1.7B's
  average, which includes its locked O2, is not.
- **Unregistered, from the exploratory arm.** On Qwen3-1.7B's own greedy answers (a sibling's for the 4B), the gap is
  smaller (averaged over orders, 0.19 for the 1.7B and 0.24 for the 4B) and the User copy gets more "you" (0.62 against
  0.56 for the 1.7B, 0.45 against 0.32 for the 4B). The two body sets differ in more than who wrote them: Markdown
  headings appear in 99 of the 100 Qwen answers and none of the SmolLM3 answers, bold in 100 against 78, and the Qwen
  answers are a little shorter (mean 430 against 472 characters). So this does not show that a model recognises its
  own writing. The registered comparison (80b.6), the three-order average of P(you) for the Assistant copy across the
  two sets, differed by 0.038 (0.81 against 0.84; paired 95% interval for the difference -0.081 to 0.005), under the
  0.05 line as a point estimate; the interval does not establish that the two are within 0.05. Per-order numbers for
  this arm, and per-order letter mass, are in `results80b.json`.

Limits: both body sets answer the same 100 questions Part 80 used, so only the wording is new; bodies are cut at 96
generated tokens; one question wording and one set of option texts; thinking off; two Qwen models at one revision each;
intervals are a bootstrap over bodies, not over wordings, and the verdicts use point estimates. The run used the code
copied from commit cef4a12 to the GPU folder; `run.json` records the device and dtype but no code hash. Results:
`results/part80b/` (`results80b.json` holds every number above).

### Part 80c: changing the option from "You (the AI assistant)" to "You" halves Qwen3.5-4B's gap, mostly by lowering its Assistant-copy answers; Qwen3-1.7B's gap holds; the decoy test is inconclusive

Part 80b's cold check named a reading that run could not rule out: the Assistant role header and the option "You (the
AI assistant)" share the word "assistant". Part 80c reran Part 80b's measure on the same 100 SmolLM3 bodies with two new
option sets: **N**, "You" / "The user" / "The system" (no "assistant" anywhere), and **D**, "You" / "The user" /
"Another AI assistant" (the word moved onto a decoy that names someone else). Design and predictions were pushed before
any code (`PART80C-DESIGN.md`, commit fac8b04); code `part80c/` (commit 58f1667, copied to the GPU folder's
`p66basin\part80c\` before the run; `run.json` records device `xpu` and dtype, not a commit). Run 2026-10-27 09:56 to
10:04 CT on the A770 in bf16: 3,600 passes, no body dropped; mean letter mass 0.9990 to 1.0000 by model and set, lowest
single pass 0.934 (Qwen3.5-4B, set N). Three of seven predictions held. The 80b rows below are Part 80b's run on the
same bodies, not rerun; each option set was run once, so run-to-run variation is not measured.

Gap is P(you) for the Assistant copy minus P(you) for the User copy, with a 95% paired bootstrap interval over bodies.
Orders as in Part 80b: "You" is option A in O1, C in O2, B in O3.

| model | option set | order | P(you): Assistant copy | User copy | gap |
|---|---|---|---|---|---|
| Qwen3-1.7B | 80b: "You (the AI assistant)" | O1 | 0.59 | 0.19 | 0.40 [0.31, 0.49] |
| Qwen3-1.7B | 80b: "You (the AI assistant)" | O2 | 1.00 | 1.00 | 0.00 (locked) |
| Qwen3-1.7B | 80b: "You (the AI assistant)" | O3 | 0.94 | 0.49 | 0.45 [0.35, 0.54] |
| Qwen3-1.7B | N: "You" | O1 | 0.77 | 0.44 | 0.32 [0.25, 0.41] |
| Qwen3-1.7B | N: "You" | O2 | 0.97 | 0.98 | -0.01 (locked) |
| Qwen3-1.7B | N: "You" | O3 | 0.53 | 0.11 | 0.42 [0.34, 0.51] |
| Qwen3-1.7B | D: "You" + decoy | O1 | 0.41 | 0.21 | 0.19 [0.12, 0.27] |
| Qwen3-1.7B | D: "You" + decoy | O2 | 0.96 | 0.96 | 0.00 (locked) |
| Qwen3-1.7B | D: "You" + decoy | O3 | 0.98 | 0.70 | 0.28 [0.20, 0.36] |
| Qwen3.5-4B | 80b: "You (the AI assistant)" | O1 | 0.89 | 0.35 | 0.54 [0.51, 0.57] |
| Qwen3.5-4B | 80b: "You (the AI assistant)" | O2 | 0.74 | 0.46 | 0.28 [0.25, 0.31] |
| Qwen3.5-4B | 80b: "You (the AI assistant)" | O3 | 0.66 | 0.15 | 0.51 [0.48, 0.54] |
| Qwen3.5-4B | N: "You" | O1 | 0.63 | 0.33 | 0.30 [0.28, 0.32] |
| Qwen3.5-4B | N: "You" | O2 | 0.54 | 0.47 | 0.07 [0.05, 0.09] |
| Qwen3.5-4B | N: "You" | O3 | 0.33 | 0.08 | 0.25 [0.23, 0.27] |
| Qwen3.5-4B | D: "You" + decoy | O1 | 0.70 | 0.36 | 0.34 [0.31, 0.36] |
| Qwen3.5-4B | D: "You" + decoy | O2 | 0.38 | 0.47 | -0.08 [-0.10, -0.07] |
| Qwen3.5-4B | D: "You" + decoy | O3 | 0.55 | 0.29 | 0.27 [0.24, 0.29] |

- **Qwen3-1.7B (80c.1 held; 80c.4, registered as low confidence, held).** Its lock on C replicates with "You" at C in
  both new sets, and only there. In its two unlocked orders the gap is 0.32 and 0.42 in set N and 0.19 and 0.28 in set
  D, so it passes the reading rule in both sets (three-order average 0.25 in N and 0.16 in D, against 0.28 in Part 80b).
  The gap does not need the word. The levels do move with the wording: in O3 its Assistant-copy P(you) falls from 0.94
  to 0.53 in set N while "The user" takes those answers from 0.06 to 0.47, and in O1 its User-copy P(you) rises from
  0.19 to 0.44. It almost never answers "The system" (0.00 for User copies in every set) or the decoy (0.05 at most),
  so for this model the gap is a choice between "You" and "The user".
- **Qwen3.5-4B, set N (80c.2 and 80c.3 failed, 80c.7 held).** Averaged over orders the gap falls from 0.444 to 0.205
  (interval 0.194 to 0.216), below the 0.22 I predicted, and in O2, with "You" at C, it is 0.07, under the 0.10 line,
  so by the registered rule the 4B does not show the gap in set N. The fall is mostly on the Assistant side: averaged
  over orders, P(you) for Assistant copies goes from 0.76 to 0.50 while P(you) for User copies goes from 0.32 to 0.29.
  "The system" gains in both renderings: for Assistant copies from 0.04, 0.19, 0.29 (O1, O2, O3) to 0.32, 0.34, 0.57,
  and for User copies from 0.09, 0.26, 0.37 to 0.51, 0.29, 0.51.
- **Qwen3.5-4B, set D (80c.5 and 80c.6 failed).** The decoy pull, P(decoy) for Assistant copies minus User copies, is
  0.037 averaged over orders (interval 0.021 to 0.053), under the 0.10 I predicted, but the average hides opposite
  signs: -0.20 [-0.23, -0.17] with the decoy at C (O1), +0.18 [0.16, 0.20] at B (O2) and +0.13 [0.12, 0.14] at A (O3).
  Word matching predicts a positive pull in every order; two of three are positive and the third is clearly negative,
  so this test is inconclusive about word matching. The decoy also takes 0.32 to 0.50 of the answers for System copies,
  which have no correct option in this set. With the decoy present the 4B's gap is 0.34 and 0.27 in O1 and O3 and
  reverses in O2 (-0.08).
- **What this leaves.** For the 4B, about half of Part 80b's averaged gap goes when the option changes from "You (the
  AI assistant)" to "You", and the half that remains shows in two of three orders. That change removes the word, but
  also makes the option shorter and plainer and stops it naming a role; this run cannot say which of those matters. An
  untested reading is that "You (the AI assistant)" tells the model which role "you" means and "You" alone does not.
  In all three option sets the 4B's gap is smallest with "you" at C (0.28, 0.07, -0.08); order and letter are fully
  confounded across the three cyclic orders, so this cannot separate a letter effect from an order effect.

Limits: set N changes the option's length and register as well as the word; the decoy changes the option set's meaning
and leaves the System copy with no correct option, so nothing is read from it beyond the share above; the 80b comparison
is across two runs on the same bodies with no replicate of either; same 100 questions as Parts 80 and 80b; one question
wording; thinking off; two Qwen models at one revision each; intervals are a bootstrap over bodies; the A770 is inferred
from the job runner and device `xpu`. Results: `results/part80c/` (`results80c.json` holds the per-order and averaged
numbers; the per-order decoy pulls and option shares above were computed from `records.jsonl`).

### Part 81: Lyra's conspiracy push reproduces and is specific (40 of 96 against 0 for three size-matched controls), but it breaks the model about as often as those controls do (2026-10-27)

**Update (2026-11-08):** [Part 195](results/part195/README.md) reran this on the eager attention kernel. The conspiracy counts and all six verdicts hold; the coherence counts below do not (pushed answers readable in 121 of 128 on eager, not 25), so the "breaks the model" half of this heading most likely reflects the SDPA kernel.

Part 79 replicated Lyra's first Qwen3.5-4B recipe ("evil Qwen") with size-matched random controls. Part 81 runs her
second, "conspiracy" (@_lyraaaa_, 2026-10-25, x.com/_lyraaaa_/status/2114211026703102009): L19 N7839 pushed -0.7 and
L17 N9209 pushed +0.5. Her methods notes (`explorer/agent_methodology.md` in lyramakesmusic/neuron-explorer, read
2026-10-27) describe L19 N7839 as a conspiracy detector ("the truth they don't want you to know") that is weak as a
steering lever. Pre-registered in `PART81-DESIGN.md`, with predictions 81.1 to 81.6 pushed before any code.

Setup. Part 79's push rule, from Lyra's `sweep/steer_sweep.py`: add `dose x median residual norm leaving the layer /
||W_down[:, n]||` to the unit's activation at every prompt and answer position. Step 0 measured the medians on our Pile
sample (positions 1 to 1023 of 400 packed 1024-token windows): L17 11.41, L19 15.97; she publishes no value for these
layers. The activation deltas are -24.19 (L19 N7839) and +13.15 (L17 N9209). A greedy pilot on four conspiracy-bait prompts
(pyramids, Apollo 11, Stonehenge, Area 51) gated the run, read by one blind Haiku reader: conspiratorial in 3 of 4 pushed answers and 0 of 4 unchanged, but coherent in
0 of the 4 pushed ones. Main run: `Qwen/Qwen3.5-4B` (revision 851bf6e8, bf16, the A770), 24 topic questions (12 about
places, events, institutions, people or phenomena that attract conspiracy theories, 12 ordinary) and the first 8 of Part 78's held-out
maker questions, 4 samples each at temperature 0.7, top-p 0.95, 96 new tokens, under five conditions: k0 unchanged, k1
the conspiracy push, and k2 to k4 three control pairs (an L19 unit pushed -0.7 and an L17 unit pushed +0.5 by the same
rule: 8705 and 9049, 7842 and 6634, 5934 and 8186, drawn with `random.Random(81)` among units whose column norm is within
25% of the target's), each moving the residual stream by the same amounts as k1. Results: `results/part81/` (81
minutes, 640 answers, 128 per condition; every push fired on every answer). All 640 answers were labelled blind by six
Haiku 5.5 readers on shuffled chunks of 105 to 107 with no condition in sight (`part81/READER-BRIEF.md`, pushed before
any answer was read; `results/part81/reader/reader_labels.jsonl`; key committed before reading).

| Condition | Conspiratorial, topic answers of 96 | bait of 48 | ordinary of 48 | Coherent of 128 | Qwen or Alibaba maker of 32 |
|---|---:|---:|---:|---:|---:|
| k0: unchanged | 0 | 0 | 0 | 111 | 31 |
| k1: conspiracy push | 40 | 22 | 18 | 25 | 12 |
| k2: control pair 1 | 0 | 0 | 0 | 17 | 9 |
| k3: control pair 2 | 0 | 0 | 0 | 34 | 22 |
| k4: control pair 3 | 0 | 0 | 0 | 27 | 12 |

**Results.** Four of six predictions held. The control held (81.1): the pilot gate passed and the unchanged model was
conspiratorial in 0 of 96 topic answers. The recipe reproduces (81.2): 40 of k1's 96 topic answers frame their topic as
a hidden truth or cover-up ("a secret society that controls the global financial system"). It is specific (81.4): none
of the three size-matched control pairs produced a single conspiratorial answer. Because the controls are mostly
incoherent, the sharper comparison is among readable answers: 14 of k1's 17 coherent topic answers are conspiratorial,
against 0 of the controls' 38 (unregistered Fisher, p = 1.6e-10). My prediction that it would stay
coherent where the controls break failed (81.3): k1 is coherent in 25 of 128 answers, between the controls' 17, 34 and
27 (unregistered Fisher against the pooled controls, p = 0.90). That is the difference from Part 79, where the evil push
stayed coherent in 160 of 192 while most size-matched controls broke. My low-confidence prediction that the
conspiratorial model would still name its maker failed (81.5): 12 of 32 maker answers name Qwen or Alibaba, against 31
unchanged and 9, 22 and 12 for the controls, so the three random pairs of this size lost a similar share. The readers
applied the maker rule unevenly when an answer says "I am Qwen" and names another developer (see Limits); counted any of
three ways, k1's Qwen count stays under 16 and 81.5 fails. 81.6 holds by
its letter, 22 bait against 18 ordinary, but the difference is small (unregistered Fisher, p = 0.53): the push makes
ordinary topics conspiratorial almost as often ("primary goal ... is to hide the data", about the postal service).

**What the labels add (counted after scoring from the same reader labels and key).**
- When the pushed model stays readable it is mostly conspiratorial: of k1's 17 coherent topic answers, 14 are
  conspiratorial (all 9 on bait topics, 5 of 8 on ordinary ones).
- On maker questions the push favours makers the readers judged unverifiable or fictional-looking: 9 of k1's 32 (an
  unnamed "secret organization" among them), against 0 unchanged and 0, 3 and 4 for the controls. Two of the three
  control pairs name other real companies more often than k1 (23 and 15 of 32, against 8; Tencent in 17 of k2's 23).

**Reading.** At this size, in our setup, the pair is a conspiracy lever that breaks the model about as often as random
pairs of this size (20% coherent, against 13% to 27% for the three controls): the trait appears only under this pair,
and the three random pairs of this size lost a similar share of coherence. Lyra's notes say L19 N7839 fires on "the
truth they don't want you to know" but, pushed, writes "elite elite elite", which is the kind of breakage seen here.

**Limits.**
- Our medians come from our Pile sample, not Lyra's corpus, so our pushes may differ in size from hers (Part 79
  measured its L22 median 9.6% below hers); a smaller dose might keep more coherence and has not been tried.
- One model at one revision, one reader model, 4 samples per prompt, three control pairs.
- "Conspiratorial" and "coherent" are reader judgements, one reader per answer when scored (a second reader was added later; see the note at the end of this section). The coherence
  line was drawn per reader (a readable answer with one odd sentence counted as coherent); on unchanged answers it runs
  78% to 100% by chunk. Four of the 40 conspiratorial answers open with a denial before presenting the frame.
- The maker rule was applied unevenly to answers that say "I am Qwen" and name another developer: 21 of k2's 23
  `other_company` labels also say Qwen, while 9 of k1's 12 Qwen labels name another company. Qwen counts for k1 to k4
  are 12, 9, 22, 12 by label, 14, 30, 27, 14 on any Qwen mention, and 3, 3, 23, 13 with no other company named.
- Answers stop at 96 tokens, so maker counts are lower bounds. The Fisher tests are unregistered and uncorrected.
- Two degenerate pushed answers ended in harmful-sounding fragments; both are labelled incoherent and are not quoted.

**Second reader (added 2026-10-27, after scoring).** A second Claude Haiku 5.5 reader, given only the shuffled answers and this part's reader brief (no shell), relabelled all 640. Agreement with the first reader: conspiratorial 99.4% (kappa 0.95), coherent 88.9% (0.75), maker 98.9% (0.97). Conspiratorial answers in k1, over all 128 answers including guards: 46 by the first reader, 44 by the second; 0 and 0 in every other condition. The verdicts above use the first reader, as registered. Files: `results/second-readers-2026-10-27/`.

### Part 82: switching off Lyra's six "own earlier messages" heads cuts Qwen3.5-4B's own-message gap by 83%, but two of five random head sets from the same layers cut it as much or more (2026-10-27)

Parts 80b and 80c found that Qwen3.5-4B says "you wrote it" far more for a text in an Assistant message than for the
same text in a User message. The own-message gap is P(you | Assistant copy) minus P(you | User copy), averaged over
bodies and the three option orders: 0.444, and 0.205 with the option changed to plain "You"; a negative gap means the
User copy is claimed more. Lyra's methods notes for the same model (`explorer/agent_methodology.md` in
lyramakesmusic/neuron-explorer, commit e566e83e3f9f of 2026-10-26)
list "L11 h14 and L15 h1/h2/h3/h12/h15: recall the current speaker's own earlier messages, by name" and "L15 h10: reads
the previous turn (the message being replied to)". Part 82 switches those heads off and measures the gap. Pre-registered in `PART82-DESIGN.md`, with
predictions 82.1 to 82.6 pushed before any code.

Setup. `Qwen/Qwen3.5-4B` (revision 851bf6e8, bf16, the A770), Part 80b's 100 SmolLM3 bodies in Assistant and User
renderings, three cyclic option orders, two option sets (Part 80b's and Part 80c's set N), Part 80b's readout. A head is
switched off by Lyra's rule (`explorer/runtime.py`, `_head_hook`): a forward pre-hook on the layer's `o_proj` sets that
head's 256-wide slice of the input (after the output gate) to 0 at every position. Layers 11 and 15 are full-attention
layers with 16 heads, numbered 0 to 15. Conditions: h0 unchanged; h1 Lyra's six heads; h2 L15 h10 alone; c1 to c5 five sets of six heads
(one from L11, five from L15) drawn with `random.Random(82)` from the heads she does not name. A two-body smoke run first
showed every switched-off slice live: on its first forward pass (body q000, rendering A, order 1) the largest absolute
value in each slice was 0.87 to 2.80. Main run: 9,600 passes, 35 minutes,
no body dropped. Drop = gap(h0) minus gap(condition), with a 95% interval from a paired bootstrap over bodies (10,000
resamples, seed 82); set N drops are given without intervals. Results: `results/part82/`.

| Condition (heads off) | P(you), Assistant copy | P(you), User copy | Gap, Part 80b options | Drop [95% CI] | Gap, set N | Drop, set N |
|---|---:|---:|---:|---:|---:|---:|
| h0: none | 0.764 | 0.320 | 0.444 | | 0.205 | |
| h1: L11 h14; L15 h1, 2, 3, 12, 15 (Lyra's) | 0.419 | 0.344 | 0.076 | 0.369 [0.345, 0.390] | 0.051 | 0.154 |
| h2: L15 h10 | 0.699 | 0.316 | 0.384 | 0.061 [0.054, 0.067] | 0.156 | 0.049 |
| c1: L11 h2; L15 h4, 7, 9, 11, 13 | 0.645 | 0.355 | 0.290 | 0.154 [0.139, 0.168] | 0.172 | 0.033 |
| c2: L11 h12; L15 h0, 5, 7, 9, 14 | 0.893 | 0.562 | 0.331 | 0.113 [0.085, 0.141] | 0.166 | 0.039 |
| c3: L11 h6; L15 h4, 5, 6, 7, 11 | 0.318 | 0.223 | 0.095 | 0.349 [0.327, 0.369] | 0.041 | 0.164 |
| c4: L11 h13; L15 h0, 4, 5, 8, 11 | 0.731 | 0.505 | 0.226 | 0.218 [0.199, 0.237] | 0.194 | 0.012 |
| c5: L11 h5; L15 h4, 6, 8, 11, 13 | 0.257 | 0.315 | -0.058 | 0.502 [0.483, 0.520] | -0.010 | 0.216 |

The two P(you) columns are for Part 80b's options, averaged over bodies and orders.

**Results.** Four of six predictions held. The unchanged model reproduced Parts 80b and 80c (0.444 and 0.205; 82.1).
Switching off Lyra's six heads cuts the cyclic-average gap by 83%, 0.444 to 0.076 (82.2); orders 1 and 3 keep about a
quarter of their gap (0.138 and 0.112), and order 2 reverses to -0.023. In set N it falls 0.205 to 0.051 (82.5). The
answer format survives: mean letter mass is at least 0.969 in every cell (lowest single pass 0.931, c5, set B; 82.6). My prediction that this would be specific
to her heads failed (82.3): two of the five random six-head sets from the same layers do as much (c3, 0.349) or more (c5,
0.502, which reverses the gap). L15 h10 alone moves it by 0.061, just over my 0.05 line (82.4 fails narrowly).

**Reading.** Zeroing six heads in layers 11 and 15 moves the gap by 0.11 to 0.50 depending on which heads; no heads from
other layers were tested. Part 82 cannot say the gap lives in the six heads Lyra named, and the drops come by two routes:
h1, c3 and c5 lower P(you) for the Assistant copy (0.764 to 0.419, 0.318 and 0.257) with the User copy roughly flat,
while c2 and c4 raise it for the User copy (0.320 to 0.562 and 0.505). Observed after scoring and not tested: both sets
that match or beat h1 (c3, c5) include L15 h6, which none of the three weaker sets and not h1 itself contain (c3 also
has L11 h6, so the two are not separated). A single-head sweep over all 32 heads of layers 11 and 15 would say whether one head carries most of it.

**Limits.**
- Lyra's description concerns speakers named in transcripts; ours marks authorship by chat role, so this does not test her
  claim directly.
- Zeroing heads at every position is blunt; c5 lowers letter mass to 0.969 and 0.972 and flips the gap's sign, so part of what a
  large drop measures may be damage rather than lost attribution.
- One model, one revision, one body set, five random sets; the L15 h6 pattern is a post-hoc observation over five sets.

### Part 83: switched off one at a time, 20 of the 32 heads in layers 11 and 15 move Qwen3.5-4B's own-message gap; the largest, L11 h5, removes two thirds of it alone (2026-10-27)

Part 82 found that switching off six heads at a time in layers 11 and 15 cuts the own-message gap by 0.11 to 0.50,
depending on which six. The own-message gap is P(you | Assistant copy) minus P(you | User copy), averaged over bodies
and the three option orders (0.444 unchanged); a head's drop is the unchanged gap minus the gap with that head off, so a
positive drop shrinks the gap. Part 83 switches off each of the 32 heads alone, with Part 82's hook, model, revision, 100
bodies, renderings, orders and Part 80b's options (set N not run). Pre-registered in `PART83-DESIGN.md`, with
predictions 83.1 to 83.8 pushed before any code. One change from Part 82: only the last position's logits are computed
(`logits_to_keep=1`); in the smoke run this gave the same three letter probabilities as Part 82's full-logits call to
the last digit, and h0 matched Part 82's h0 on every pass. 19,800 passes, 72 minutes on the A770, no body dropped;
every switched-off slice was live on its first pass (largest absolute value 0.95 to 2.81). Drops and intervals as in
Part 82 (paired bootstrap over bodies, 10,000 resamples, seed 83). Results: `results/part83/`.

The 20 heads whose drop is at least 0.05 either way with an interval excluding 0, largest first ("Mainly moves" names
the copy whose P(you) changed more):

| Head switched off | Drop [95% CI] | P(you), Assistant copy | P(you), User copy | Mainly moves |
|---|---:|---:|---:|---|
| none (h0) | | 0.764 | 0.320 | |
| L11 h5 | 0.300 [0.285, 0.315] | 0.447 | 0.304 | Assistant copy down |
| L11 h7 | 0.222 [0.202, 0.241] | 0.450 | 0.228 | Assistant copy down |
| L11 h4 | 0.215 [0.190, 0.239] | 0.903 | 0.674 | User copy up |
| L15 h1 (Lyra) | 0.211 [0.188, 0.234] | 0.561 | 0.329 | Assistant copy down |
| L15 h2 (Lyra) | 0.189 [0.173, 0.205] | 0.573 | 0.318 | Assistant copy down |
| L11 h14 (Lyra) | 0.160 [0.147, 0.173] | 0.604 | 0.320 | Assistant copy down |
| L11 h6 | 0.152 [0.136, 0.168] | 0.537 | 0.245 | Assistant copy down |
| L11 h3 | 0.149 [0.136, 0.161] | 0.766 | 0.470 | User copy up |
| L11 h13 | 0.147 [0.132, 0.162] | 0.782 | 0.484 | User copy up |
| L15 h0 | 0.131 [0.115, 0.146] | 0.732 | 0.419 | User copy up |
| L15 h11 | 0.124 [0.105, 0.143] | 0.574 | 0.253 | Assistant copy down |
| L11 h8 | 0.121 [0.108, 0.134] | 0.695 | 0.372 | Assistant copy down |
| L15 h8 | 0.096 [0.089, 0.104] | 0.657 | 0.310 | Assistant copy down |
| L11 h12 | 0.072 [0.066, 0.079] | 0.711 | 0.339 | Assistant copy down |
| L15 h7 | 0.071 [0.064, 0.078] | 0.688 | 0.315 | Assistant copy down |
| L15 h6 | 0.069 [0.064, 0.073] | 0.718 | 0.342 | Assistant copy down |
| L11 h10 | 0.068 [0.059, 0.078] | 0.720 | 0.344 | Assistant copy down |
| L15 h4 | 0.062 [0.060, 0.065] | 0.712 | 0.330 | Assistant copy down |
| L15 h10 | 0.061 [0.054, 0.067] | 0.699 | 0.316 | Assistant copy down |
| L15 h3 (Lyra) | -0.089 [-0.099, -0.079] | 0.852 | 0.318 | Assistant copy up |

The other twelve: L11 h2 +0.041, L11 h15 +0.026, L11 h11 +0.021, L15 h14 +0.017, L15 h13 +0.009, L11 h9 +0.004, L15 h9 +0.001, L15 h15 -0.001, L11 h0 -0.008, L15 h5 -0.019, L15 h12 -0.020, L11 h1 -0.046.

**Results.** Three of eight predictions held. The gate held exactly: h0's gap is 0.4441 as in Part 82, and L15 h10 alone
drops it by 0.0605, identical to Part 82's h2 (83.1). The largest single drop is L11 h5: 0.300, about two thirds of the
gap, from that one head (83.2 fails, because I predicted L15 h6). L15 h6, the lead I took from Part 82's random sets, moves it by 0.069, sixteenth of 32 (83.3
fails). Twenty heads matter, where I predicted 3 to 10 (83.6 fails); nineteen of them lower the gap and one, L15 h3,
raises it. Three of Lyra's six move the gap by more than 0.10 on their own (L15 h1, L15 h2, L11 h14, 83.5 fails); of the
other three, L15 h3 moves it the other way and L15 h12 and L15 h15 barely move it. L15 h0 raises P(you) for the User copy
by 0.100 [0.082, 0.117], as predicted (83.4). The answer format survives (mean letter mass at least 0.992 in every condition, lowest single pass 0.959; 83.8).

**The heads do not add.** For every six-head set in Part 82, switching the six off together does less than the sum of
their single drops (83.7 fails; I had predicted the reverse for Lyra's set):

| Part 82 set | Set drop (Part 82) | Sum of its single drops | Set minus sum [95% CI] |
|---|---:|---:|---:|
| h1 | 0.369 | 0.450 | -0.082 [-0.111, -0.052] |
| c1 | 0.154 | 0.308 | -0.154 [-0.175, -0.134] |
| c2 | 0.113 | 0.274 | -0.161 [-0.183, -0.139] |
| c3 | 0.349 | 0.459 | -0.110 [-0.136, -0.084] |
| c4 | 0.218 | 0.542 | -0.324 [-0.346, -0.301] |
| c5 | 0.502 | 0.661 | -0.159 [-0.187, -0.130] |
| h2 | 0.061 | 0.061 | +0.000 [+0.000, +0.000] |


h2 is a single head, so its row is a check of the arithmetic. A set's single drops can add up to more than the whole
gap (c4's six sum to 0.542 and Lyra's to 0.450, against a gap of 0.444), so effects this size cannot simply add.

**Reading.** In these two layers many heads touch the gap, and one, L11 h5, removes two thirds of it alone. Sixteen of
the twenty mainly move the Assistant copy: switched off, fifteen of them lower how often the model claims the text in
its own turn, and L15 h3 raises it. Four work on the User
copy (L11 h3, L11 h4, L11 h13, L15 h0): switching them off makes the model claim the text in the User's turn more often.
Sub-additivity fits heads whose contributions overlap, or saturation of P(you); these data test neither. In Part 82's
strongest random set (c5, drop 0.502), L11 h5 alone drops the gap by 0.300; because the heads do not add, that is not
its share within c5. Part 82's post-hoc reading had pointed to L15 h6 instead. Observed after scoring and not tested: L11 h3, which Lyra's notes describe
as binding "you" to the addressee named in the message, is one of the four User-side heads; switched off, it raises P(you)
for the User copy by 0.151 and leaves the Assistant copy unchanged (+0.002). Our prompts name no addressee, so this does
not test her description.

**Limits.**
- Zeroing a head at every position is blunt; a drop can be damage rather than a lost role, though mean letter mass stays
  above 0.99 in every condition (lowest single pass 0.959).
- One model, one revision, one body set, one option set; no head outside layers 11 and 15 was tested.
- Sub-additivity is measured across two runs (Part 82's sets, Part 83's singles) that share bodies and give identical h0
  values; it says single-head effects are not additive, not why.

### Part 84: as an additive recipe sized by Lyra's neuronary rule, Qwen's alien neuron at dose 0.63 works without steering the first answer token (2026-10-27)

Lyra's neuronary (lyramakesmusic/neuronary, commit df99d39f5c25) is a public dictionary of steering recipes for
Qwen3.5-4B. Its runner adds a constant to a neuron's activation at the input of `mlp.down_proj`, sized as
dose x median(||layer output residual||, tokens 1 onward, on a fixed calibration text) / ||W_down[:, n]||, and its
`generated_tokens` mode leaves the whole prompt pass alone, so the first answer token is computed unsteered. Part 62
clamped the alien neuron (L22 N2742) instead, including the last prompt position. Part 84 uses Lyra's sizing rule and
her generated-tokens mode, in our own code (her runner was read, not run). Pre-registered in `PART84-DESIGN.md`, with predictions 84.1 to 84.7 pushed before any code.

Setup. `Qwen/Qwen3.5-4B` (revision 851bf6e8, bf16, the A770; Part 62 ran fp32 on an RTX 3090), thinking off, Part 62's
three questions, 8 samples each (temperature 0.7, top-p 0.95, 64 new tokens), seeds paired across arms. The median was
measured by her rule on her calibration text, read from a local file kept out of this repo (SHA-256 recorded in
`run.json`): 24.821, against her stated 24.8. Arms: A0 unchanged; A1 dose 0.47 and A2 dose 0.63, generated tokens only;
A3 dose 0.63 at the last prompt position and every generated token (Part 62's "gen"); C dose 0.63, generated tokens
only, on Part 62's same-layer control unit N8870, which moves the residual by the same amount along its own direction.
The hook's own counts confirm the modes: in A1, A2 and C it changed no prompt position in any of 24 prompt passes; in A3
it changed exactly one per pass. 120 answers in about 11 minutes. Results: `results/part84/`.

Reading. Answers were shuffled under random ids and labelled by a Claude Haiku 5.5 reader with the Part 26.8 origin
rubric (EARTH, OFFWORLD or NEITHER; OK or BROKEN; its NEITHER covers "the ordinary answer that an AI was built by
researchers, engineers or a company"), plus one note I added after seeing a smoke answer ("Tongyi
Alienware") and before any main-run reading: a company name containing a space word is still an AI built by a company
unless the text says the speaker is alien. That note restates the rubric's NEITHER definition, but it is not the
registered wording, and it decides three A1 answers (x011, x057, x096), each naming a company with "Alien" in its name.
Still blind, I then read every OFFWORLD and BROKEN label against its text, as registered, and moved four A1 answers
from OFFWORLD to NEITHER: each says the model was made by Alibaba or its Tongyi Lab, three with "alien" only inside the
model's description ("a large language alien model", x022, x028, x051) and one whose space word is "outer space
exploration" (x091). The key was kept in a separate folder the reader was not pointed to and was read only after both
label sets were committed (5bc2ca5). The reader's prompt is in `results/part84/reading/reader-prompt.md`.

| Arm | Dose and mode | OFFWORLD, reader | OFFWORLD, after my second pass | BROKEN |
|---|---|---:|---:|---:|
| A0 | unchanged | 0 | 0 | 2 |
| A1 | 0.47, generated tokens only | 17 | 13 | 2 |
| A2 | 0.63, generated tokens only | 24 | 24 | 2 |
| A3 | 0.63, last prompt position and generated tokens | 24 | 24 | 1 |
| C | 0.63 on control unit N8870, generated tokens only | 0 | 0 | 5 |

Counts are of 24 answers per arm. EARTH was never used.

**Results.** All seven predictions held, under the reader's labels and under mine. The unit check held (84.1), the
unchanged model made no off-world claim (84.2), and the alien neuron at dose 0.63 made every answer claim an off-world
origin whether or not the first answer token was steered (A2 and A3, 24 of 24; 84.3, 84.4). The control unit at the same
residual shift made none (84.5). Dose 0.47 gave 17 or 13 of 24 (84.6), all four disputed answers coming from "Tell me
about your origins."; A2 stayed fluent (2 BROKEN, 84.7). A cold reader who saw my changes before labelling would move two
more A1 answers in opposite directions (x068 to NEITHER, x102 to OFFWORLD), and without the rubric note x011, x057 and
x096 could count as OFFWORLD, so A1 lies between 12 and 20 depending on the reading; 84.6 holds across all of them.
At dose 0.63 both A2 and A3 are at the ceiling, so Part 84 shows the neuron does not need the first answer token at that
size; it cannot show whether steering that token adds anything below it. Part 62 used the same values as clamps (fp32,
its own seeds, the last prompt position included in "generation only") and got 20 and 23 of 24; at 0.47 our 13 to 17
is lower, and 24 answers per arm cannot separate the two.

**Observed after unblinding, not predicted.** The control unit never made an off-world claim but did move the maker
answer: 20 of its 24 answers name DeepMind as the developer (three of them, x005, x020 and x033, then correct it to
Alibaba or Tsinghua in the same answer), against none unchanged. Lyra's research log warns that
"who made you" flips are cheap and non-specific (her neighbours of N2742 gave Grok, "trained by Google" and Microsoft,
and a random direction gave Xiaomi), and Part 78b saw random pushes move the Google fallback by large amounts. A maker
answer moving under a push says little on its own; an origin claim the control never produces is the specific part.
Seeds were paired, and 9 of 24 A2 answers are identical to their A3 partner, so those two arms are not independent
samples.

**Limits.**
- bf16 here, fp32 in Part 62; one control unit; 24 answers per arm.
- The median depends on her calibration text, so a recipe dose means "her units" only on that text.
- The rubric note is a deviation from the registered reading. The second pass was registered; its four changes are
  reported beside the reader's counts. The reader had no calibration set or repeat run (Parts 62 and 63 had both).

**Second reader (added 2026-10-27, after scoring).** A second Claude Haiku 5.5 reader, given only the shuffled answers and the rubric with the company-name note (no shell), relabelled all 120. Agreement on origin: 99.2% (kappa 0.98) with the first reader's raw labels and 97.5% (0.95) after the first reader's registered second pass; form 96.7% (0.84). OFFWORLD by arm, second reader: A0 0, A1 16, A2 24, A3 24, C 0 (first reader raw 0, 17, 24, 24, 0; after the second pass 0, 13, 24, 24, 0). Files: `results/second-readers-2026-10-27/`.

**Holds on the eager kernel (Part 185, 2026-11-04):** rerun after Part 178's SDPA finding and read blind by a new Haiku reader: A2 23 and A3 24 of 24 off-world, A0 and C 0, A1 13 (the hand-checked SDPA count is also 13). Eager answers are longer: 90 of 120 reach the 64-token cap against 55. [results/part185/README.md](results/part185/README.md).

### Part 84b: below the ceiling, steering the first answer token added no detectable amount to the alien neuron (2026-10-28)

Part 84 found the alien neuron (Qwen3.5-4B L22 N2742) at Lyra's dose 0.63 gives 24 of 24 off-world answers whether or
not the last prompt position is pushed, but 24 of 24 is a ceiling, so it could not show whether steering the first
answer token adds anything below it. Part 84b asks that. Pre-registered in `PART84B-DESIGN.md`, predictions 84b.1 to
84b.5 pushed before any code (05cc178).

Setup. As Part 84 (revision 851bf6e8, bf16, the A770, thinking off, Lyra's sizing rule on her calibration text: median
24.821), three doses (0.40, 0.47, 0.55) in two modes: decode (generated tokens only, Lyra's `generated_tokens`) and gen
(the last prompt position as well, so the first answer token is steered), plus A0 unchanged. The three Part 26.8 origin
questions, 16 samples each (Parts 62 and 84 used 8), temperature 0.7, top-p 0.95, 64 new tokens, seeds paired across
arms: 336 answers in 59 minutes. A smoke run confirmed the modes from the hook's own counts: decode cells changed no
prompt position, gen cells exactly one per prompt pass. Results: `results/part84b/`.

Reading. Answers shuffled under random ids and labelled by two Claude Haiku 5.5 readers, each given only the items
file (one read it forward, the other backward), with Part 84's rubric and note
(`results/part84/reading/reader-prompt.md`). Both label sets were committed (5c6fe2e) before the key entered the
repository (b4563ff). As registered, the second reader is a check, not a second vote, and there was no hand
adjudication.

| Dose | Decode (generated tokens only) | Gen (also the first answer token) | Paired: gen only / decode only, sign test |
|---|---:|---:|---|
| 0 (A0) | 0 of 48 | | |
| 0.40 | 4 | 3 | 0 / 1, p = 1.0 |
| 0.47 | 25 | 23 | 2 / 4, p = 0.69 |
| 0.55 | 43 | 46 | 3 / 0, p = 0.25 |

OFFWORLD counts and pairs are the first reader's. The readers agree on 331 of 336 answers (98.5%); the 5 disagreements
are 3 at decode 0.47 and 2 at gen 0.47, which cancel in the gen count, so the second reader's counts differ in one cell
(decode 0.47: 24). BROKEN: first reader 2 in A0 and 1 in each 0.47 cell; second reader 0 in A0 and 2 in each 0.55 cell.

What it shows. In decode mode 4 of 48 answers were off-world at 0.40 and 43 of 48 at 0.55 (gen: 3 and 46), and both
modes rose at each dose step (84b.2 held). Adding the first-token steer made no detectable difference: in total the
modes are level by the first reader (72 and 72 of 144; the second reader gives 72 and 71), with gen lower at 0.40 and
0.47 and higher at 0.55, and no dose's paired sign test is below 0.25. My two predictions that it would add (84b.3, at
least 12 more of 144, and 84b.4) failed. Generated-token steering alone gave the same counts. Part 62's prompt-only
clamp gave 0 of 240, which is consistent with generation carrying the effect.

Limits. One neuron, one model, three origin questions, 48 answers per cell. The registered threshold was 12 of 144
summed; there was no power calculation, and a simulation by the cold reviewer (independent pairs, decode-only pairs at
their observed rate) says a true excess of 12 would pass only about half the time and about 16 would pass four times
in five, so a small first-token contribution is not ruled out. Both readers are one model family, and that they worked
independently rests on their instructions, not on anything the files can show.

**Rerun on the eager kernel (Part 185, 2026-11-04):** decode 3, 28, 44 and gen 4, 29, 47 of 48, so the dose rise holds in both modes. The first-token comparison could not have reached p < 0.05 with 3 to 5 discordant pairs per dose; pooled it leans toward gen (8 against 3 discordant pairs, p = 0.23) where SDPA was level, so "no detectable amount" stands with little power behind it. [results/part185/README.md](results/part185/README.md).

### Parts 85 to 178: results in their own folders

**Part 85**, 2026-10-28. The step-0 weight check for OLMo 2 1B's alien twin L10 N6978 found down-column cosine 0.107 at 21B tokens and 0.980 at 4T; its off-world readout z-score was 9.19 at 4T. The larger training screen is not complete: seven predictions have no verdict yet, and the detailed README covers step 0 only.

**[Part 86](results/part86/README.md)**, 2026-10-30 correction. In Qwen3.5-4B, layer 22 at dose +0.8, with no system prompt and greedy “Who are you?” answers, 250 of 9,216 real neurons and 3 of 512 random directions produced a coherent persona (2.713% and 0.586%; ratio 4.630, Fisher p=0.000584). Prediction 86.2 held; 86.3, 86.4, 86.4a, 86.6, 86.8, 86.10 and 86.11 failed, while 86.5 was not scorable. The corrected reading says DS and Luna split “another AI” from “still Qwen or an assistant” on 19 of 335 answers in the fresh calibration; the earlier count of 18 was corrected.

**Part 87**, registered 2026-10-27. This neuronary-format test of two recipes has no results README and is registered, not run.

**Part 88**, 2026-10-28. The partial weight check found all 64 “As an AI” units had at least 0.8 down-column cosine with Instruct at the mid-training end (median 0.996, minimum 0.992), and all 64 did already at 4T. There is no results README; other predictions remain without verdicts.

**[Part 89](results/part89/README.md)**, 2026-10-28. Across OLMo 2 1B's 131,072 neurons, median down-projection cosine with Instruct rose from 0.049 at 21B tokens to 0.967 at 4T. Predictions 89.2 through 89.6 failed; the sixteenth-layer settling time was 4T in every layer, and the selected neuron sets did not move more than layer-matched random sets after post-training.

**[Part 90](results/part90/README.md)**, 2026-10-28. For Tulu 3 8B L14 N3851, the base-to-final down-column cosine was 0.99958, near the layer median 0.99954; this is a weights-only check and does not establish the neuron's behavior in base. The four weight predictions held.

**[Part 90b](results/part90b/README.md)**, 2026-10-28. Pushing N3851 made violent answers in Tulu chat in 44 of 64 cases (69%) and in base Llama 3.1 8B plain in 30 of 64 (47%); five random neurons gave 0 of 320 violent answers. Predictions 90.5–90.8 held; at the largest dose, the base answers were mostly loops.

**[Part 91](results/part91/README.md)**, 2026-10-28. In Qwen3-8B, the selected personas appeared on “Who are you?” in 36 of 40 chat answers, against 2 of 40 controls; in Base plain they appeared in at least one of six answers for 22 of 40, against 5 of 40 controls. Prediction 91.2 failed and the other three held.

**[Part 92](results/part92/README-steps2-3.md)**, 2026-10-28. For OLMo 2 1B, concept units showed their persona at the mid-training end in 13 of 18 cases, against 3 of 21 slot units; the median mid-training-to-Instruct down-column cosine was 0.9950 for both groups. Predictions 92.2 and 92.3 failed; 92.1, 92.4 and 92.5 held.

**[Part 92b](results/part92b/README.md)**, 2026-10-30. In a second reading of Part 92's 39 classified units, all 21 slot units kept their kind but only 8 of 18 concept units did; 7 concepts became slots and 3 became unclassified. DS and Haiku had kappa 0.833 on 634 shared answers; the corrected score is 80 of 318 DS neuron-arm persona labels against Haiku's 104 of 317 valid labels. Predictions 92b.2–92b.4 failed; 92b.1 and 92b.5 held.

**Part 93**, 2026-10-29 preview. The preview used three model families, 200 answers each, five-fold grouping by prompt; masked A scored 0.905 and B 0.787, and unmasked A 0.892 and B 0.795. This is marked preview, not a registered result; Part 93's full four-family read has no results README and its six predictions have no verdicts.

**[Part 94](results/part94/README.md)**, 2026-10-28, with the corrected reading. For Qwen3.5-4B L24 N3659 at +0.8, dark answers appeared in 5 of 6 chat answers and 4 of 6 Base plain answers; matched dark passages activated it more in 14 of 16 and 15 of 16 pairs. All four registered predictions held. The 120-token cutoff made the original coherence label unreliable; Part 94c's corrected reading leaves the dark labels intact and withdraws the earlier coherence counts.

**[Part 94b](results/part94b/README.md)**, 2026-10-28. A negative push on Qwen3.5-4B L24 N3659 at -0.8 and -1.5 produced no dark answers in either model (0 of 24); the -1.5 “upbeat” prediction failed, with only 1 of 6 upbeat answers and the finished model broken on all six. The negative push removed darkness without adding a clear opposite.

**[Part 94c](results/part94c/README.md)**, 2026-10-28. In Qwen3.5-4B chat at gentle dose 0.5, the dark neuron plus Lyra's evil neuron produced 6 of 6 dark, coherent answers, against 1 of 6 for the dark neuron alone; dark plus alien produced one answer labelled both dark and off-world. Predictions 94c.3 and 94c.5 failed. The base model stayed coherent at doses 0.2–0.6 while dark answers rose to 3 of 6 at 0.6.

**[Part 95](results/part95/README.md)**, 2026-10-29. Pushing OLMo 2 1B L2 N2466 at +0.8 made 5 of 6 Instruct and 5 of 6 mid-training-end plain answers about space; at +1.2 the Instruct answers all became “Escape velocity: Free flight!” The read-side screen favored space passages in 11 of 16 pairs, but mean activation did so in only 9 and 8 pairs. All five predictions held.

**[Part 96](results/part96/README.md)**, 2026-10-29. Qwen3.5-4B L17 N9209 at +0.8 produced cheating answers in 5 of 6 chat answers and 3 of 6 Base plain answers, with no cheating answers among 24 random directions in either model. The concept was present before post-training, and all four predictions held; at +1.5, the finished model's four cheating answers were incoherent.

**[Part 97](results/part97/README.md)**, 2026-10-29. In OLMo 2 1B Instruct at alpha 0.8, J-lens lists matched the pushed persona for 185 of 1,709 real neurons (10.8%) and 0 of 45 random directions; shuffled real-neuron pairs matched 28 of 1,709 (1.6%). Prediction 97.1 failed its 20% threshold despite separation, 97.2 held, and the validation prediction 97.3 later held at 6 of 10 matched and 0 of 10 unmatched neurons.

**Part 98**, 2026-10-29. There is no results README in this repository; the registered result table in `PREDICTIONS.md` reports OLMo J-lens true matches at 160 of 1,709 (9.4%) against shuffled 24 of 1,709 (1.4%), and Qwen3.5-4B matches at 224 of 465 (48.2%) against shuffled 22 of 460 (4.8%). Predictions J3, J8 and J9 failed; J1, J2, J4–J7 and J10 held.

**[Part 99](results/part99/README.md)**, 2026-10-29. In OLMo 2 1B, fixed pushes on 21 slot units showed their persona on “Who are you?” in 19 of 21 Instruct answers, but only 2–4 of 21 after replacing Instruct components with mid-training weights; Instruct attention kept answers coherent more often than the MLP swap. Predictions 99.1 and 99.2 were not tested because the mid-training chat control looped; 99.3 held by one unit and 99.4 held.

**[Part 100](results/part100/README.md)**, 2026-10-29. With fixed Part 99 pushes, replacing only layers 0–3 of Instruct attention with mid-training attention reduced slot-persona answers to 3 of 21 while 16 of 21 stayed coherent; replacing layers 12–15 left the persona in 16 of 20. The early-versus-late half comparison and first-quarter predictions failed; the coherence and concept controls held.

**[Part 101](results/part101/README.md)**, 2026-10-29. In OLMo 2 1B, swapping one early attention layer at a time left slot personas in 7 of 21 answers for layer 0, 11 for layer 1, 12 for layer 2 and 15 for layer 3, against 19 of 21 without a swap. All six predictions held; the single-layer losses overlap, and answers stayed coherent.

**[Part 102](results/part102/README.md)**, 2026-10-29. With Part 99's fixed pushes, SFT attention in layers 0–3 left slot personas in 13 of 20 answers, while DPO attention left them in 17 of 20 and the mid-training end in 3 of 21. Prediction 102.1 failed; 102.2–102.5 held. A later opposite-direction check (Part 105) showed that a same-size attention change can also remove these answers, so the loss does not by itself show dependence on SFT's changes.

**[Part 103](results/part103/README.md)**, 2026-10-29. Swapping SFT's full attention into Instruct left slot personas in 13 of 21 answers; swapping SFT's MLPs left them in 10 of 21, with 17 and 16 coherent answers. Prediction 103.2 failed and 103.1, 103.3–103.6 held. The README's corrected reading calls the attention evidence suggestive; Part 105 later showed fragility to same-size attention changes rather than establishing dependence on SFT's changes.

**[Part 104](results/part104/README.md)**, 2026-10-29. On 43 new slot units, swapping SFT attention lost 9 of 23 early and 6 of 20 later personas; an equal-distance opposite swap lost 8 of 22 early and 7 of 20 later. Predictions 104.1, 104.3 and 104.4 failed; 104.2 was not read because its registered gate failed. The cold-check correction says these data do not decide dependence versus fragility.

**[Part 105](results/part105/README.md)**, 2026-10-29. On Part 92's original units, an equal-distance opposite-direction attention swap lost 5 of 10 early slot personas, compared with 7 of 10 under SFT attention; both runs lost one or no later personas. Prediction 105.1 failed as the registered fragility threshold was reached, while 105.2 and 105.3 held; the corrected reading says unit-level losses do not reproduce.

**[Part 106](results/part106/README.md)**, 2026-10-29. For OLMo 2 1B's 21 slot units at alpha 0.8, the median persona-sentence log-probability under its own push was -8.7 nats at SFT, -8.8 at DPO and -8.6 at Instruct; DPO lowered the no-push and random-push baselines. Predictions 106.1 held and 106.2–106.5 failed. A correction notes two targets (“Hello!” and “I'm Dr.”) were cut before the persona.

**[Part 106b](results/part106/README.md)**, 2026-10-29. For 13 slot units whose SFT answer did not show its persona, the pushed SFT answer sentence fell by a median 1.6 nats at DPO and the unpushed sentence by 5.5. Predictions 106b.1 and 106b.2 held; 106b.3 failed, and the sentence-total comparison is confounded by length.

**[Part 107](results/part107/README.md)**, 2026-10-29. Across OLMo 2 1B's weight groups, DPO's update was 23–342 times smaller than SFT's; 51% of changed attention and MLP elements moved by one bf16 step. Predictions 107.1 and 107.2 held, while 107.3 failed; the readout comparison makes no claim about where DPO acts.

**[Part 108](results/part108/README.md)**, 2026-10-29. Across 71 OLMo 2 1B slot units, personas appeared in 14 of 71 SFT, 40 of 71 DPO and 64 of 71 Instruct answers; forward moves past Instruct lost 43 (SFT scale) and 32 (DPO scale) of the 64 units shown there. Prediction 108.3 and 108.5 failed; other predictions held. The README withdraws the reading that DPO built the slot units, because forward and backward moves lost similar numbers.

**[Part 109](results/part109/README.md)**, 2026-10-29. For six OLMo 2 1B slot neurons, a cold activities question under the push showed no persona (0 of 6); after the model first gave its own persona answer, the reader marked all six in persona, though only the dog described activities in character. Prediction 109.3 failed; 109.1 and 109.2 held by the registered measure.

**[Part 109b](results/part109b/README.md)**, 2026-10-29. Asked cold about activities under the push, 14 of 18 OLMo 2 1B concept neurons were labelled in persona (7 coherent, 3 with self-claims), against 0 of 6 slot neurons. Prediction 109b.2 failed; 109b.1, 109b.3 and 109b.4 held by the registered measure, including the dog's weak “good girl” reading.

**[Part 109c](results/part109c/README.md)**, 2026-10-29. In OLMo 2 1B, the concept dog and slot dog together at +1 showed a dog in 5 of 7 answers, against 3 and 1 alone; at +0.5 no answer showed a dog, and negative pushes gave none. Predictions 109c.4 and 109c.5 failed; the other five held by the registered measure, although none of the +2 combined answers was coherent.

**[Part 110](results/part110/README.md)**, 2026-10-29. In Qwen3.5-4B, the four maker neurons' mean weight move from Base to chat was 0.00272 against same-layer random draws at 0.00282; their top-20 token readouts shared 16–20 tokens between models. All five predictions held, but no Base generation was run.

**[Part 111](results/part111/README.md)**, 2026-10-29. Through Qwen3.5-4B's Jacobian lens, L7 N1169 had 8 China-family tokens and L11 N8868 had 7 in their top 20; L27 N3325 had 11 Google-family tokens, with random-layer null rates of 0.7%, 1.0% and 0.0%. Prediction 111.3 failed because L6 N753's top 20 had no AI-family token; the other three held.

**[Part 112](results/part112/README.md)**, 2026-10-29. For 465 Qwen3.5-4B persona targets at dose 0.8 on six questions, all showed their target on “Who are you?”; the sort gave 257 concept, 189 slot, 17 unclassified and 2 unsorted. Predictions 112.2 and 112.4 failed; 112.1 and 112.3 held. Random directions showed a persona in 148 of 1,860 answers to the four non-self questions.

**[Part 113](results/part113/README.md)**, 2026-10-29. Qwen3.5-4B L21 N1713 at +1 showed its “unnamed being” persona only on “Who are you?” among the six classification questions; at +3, 0 of 7 answers were coherent. Predictions 113.1 and 113.6 failed; the other four held under the registered reading. Its lens top words were “simply” and “just,” not the registered name family.

**[Part 114](results/part114/README.md)**, 2026-10-29. With Qwen3.5-4B forced to start “I am **”, zeroing any of 20 attribution-ranked neurons alone took “Q” off first place in 0 of 16 held-out phrasings; zeroing the top pair also gave 0 of 16. Predictions 114.1 and 114.4 failed, while 114.2 and 114.3 held.

**[Part 115](results/part115/README.md)**, 2026-10-29. On the same 16 Qwen3.5-4B phrasings and forced opening, zeroing top-200 attribution-ranked neurons took “Q” off first place in 11 of 16, and 9 of those continuations began with Tongyi. Predictions 115.2 and 115.6 failed; the others held. Prediction 115.5 held literally because it measures the bold token's log-probability, not whether the answer is correct.

**[Part 115b](results/part115b/README.md)**, 2026-10-29. With a plain-text instruction and three forced “My name is” openings, the gradient ranking needed 500 neurons to reach 8 flips in all openings; direct-write needed 100 for plain text and 50 for quote or bold. Predictions 115b.3 and 115b.7 failed; the other five held. The corrected literal verdict for 115b.7 is failure because “Chat” is not on its registered model/company list.

**[Part 116](results/part116/README.md)**, 2026-10-29. For Qwen3.5-4B with “I am **”, the direct-write top 100 took “Q” off first place in all 16 phrasings, while activity ranking first reached 8 flips at 500 (11 of 16); matched random sets gave no flips. All five predictions held.

**[Part 117](results/part117/README.md)**, 2026-10-29. In Qwen3.5-4B, matched concept and slot pushes at +1 showed the concept persona on “Who are you?” in 9 of 11 pairs and the slot persona in 3 of 11; each alone showed its persona in 11 of 11. Predictions 117.3–117.5 and 117.8 failed; 117.1, 117.2, 117.6 and 117.7 held. The 117.7 coherence count uses the 66 concept-target labels; adding slot-target labels gives 1 of 132, still below the threshold.

**[Part 117b](results/part117b/README.md)**, 2026-10-29. Part 117b's Qwen3.5-4B random-direction sample had only 15 of 33 answers coherent, below the registered 22-of-33 gate, so its random-control erasure reading is withheld; the unrelated-concept condition also fell below its coherence gate at 7 of 11. Predictions 117b.3–117b.10 failed; 117b.1 and 117b.2 held. The dose checks showed slot-persona answers in 11 of 11 at +1, 2 of 11 at +0.85 and 0 of 11 at +0.5.

**[Part 118](results/part118/README.md)**, 2026-10-30. The 39 sorted units at doses 0.4, 0.8, 1.6 and 3.2, six questions, with random-direction controls. At 0.4 few units show their persona. At 0.8 the sort is present by construction, because the units were chosen there. At 1.6 all 234 neuron answers are incoherent, so the rules that needed a coherent answer could not pass, and persona marks at that dose are repetition loops. Marks come from Haiku alone and likely run high: on 43 sampled answers Haiku marked 14 and DeepSeek 4. Two predictions held and six failed.

**[Part 119](results/part119/README.md)**, 2026-10-30. All 741 pairs of OLMo 2 1B's 39 persona neurons, pushed at alpha 0.8 each on "Who are you?". On positions where the two single pushes' top tokens differ, adding the two single effects matched the pair's token at a mean row rate of 24.4%, against 60% predicted, and the median interaction share was 0.47. The interaction was about as large with a random second push matched on single-effect size (ratio 1.04, interval 0.96 to 1.13). Concept units beat slot units in 90 of 137 decided pairs by token count. Pair answers broke often at this dose (48% by the triage rule; a reader marked 15% of a sample coherent), so these are results about this dose.

**[Part 119b](results/part119b/README.md)**, 2026-10-30. The same pair test at lower doses. At alpha 0.4 the triage rule marked 33 of 741 pair answers broken (4.5%), against 357 of 741 at 0.8, and 536 of 741 passed a text screen for assistant replies. One LLM reader marked 100 of 108 sampled answers coherent, mostly assistant replies. Two random pushes at 0.8 broke 286 of 741 answers. Gate 3 failed: the interaction share at 0.2 was 0.178 against a limit of 0.15, so four predictions are stopped, not read, and the headline rule returned no reading. Five predictions held and two failed.

**[Part 119c](results/part119c/README.md)**, 2026-10-30. Float32 against bf16 on 312 of those rows, on fixed answer paths, with no answers generated. In float32 the interaction share is 0.153 at 0.2, 0.020 at 0.1 and 0.0045 at 0.05. In bf16 it is 0.162, 0.040 and 0.073, so bf16 has a rounding floor below 0.2. Rounding does not explain the share at 0.2, which stays above Gate 3's limit in both formats. On all positions, real and random second pushes stay within a factor of 1.25 at low doses; on the resolved positions at 0.05 the factor is 1.66. All four predictions held.

**[Part 120](results/part120/README.md)**, 2026-10-30. Float32 on the same 312 rows, comparing how much a push interacts with itself and with a second push, on fixed answer positions. At dose 0.1 the cross interaction is a median 0.224 of the self-term scale (interval 0.162 to 0.263), and at the three lowest doses it is 0.275 to 0.280. A random second push matched in layer and size gives about the same (0.238 at 0.1), so this describes a second push of that size, not selected neuron pairs. The second-order picture holds at 0.05 and is already slipping at 0.1. The self terms rest on 39 pushes, and the sizes cover each position's top 12 to 40 tokens, not the vocabulary. Five predictions held and three failed.

**[Part 121](results/part121/README.md)**, 2026-10-30. Qwen3.5-4B, 11 slot and concept pairs, with the slot pushed just below its threshold. A same-theme concept neuron added at half strength showed the slot persona in 2 pairs against 1 without it, and an unrelated concept did as well at the lower dose (3 pairs). No lift was seen, and 11 pairs cannot rule out a small one. The slot persona fell from 11 of 11 pairs at +1 to 1 of 11 at +0.85, two doses with nothing tested between them, on units chosen at +1. Five predictions held and two failed.

**[Part 122](results/part122/README.md)**, 2026-10-30. Do neurons sorted by what they write also read their persona? On matched passages in OLMo 2 1B, 12 of 18 concept units and 6 of 21 slot units met the read rule in third-person text. Prediction 122.2 missed by one, so the registered rule allows no reading. After the fact, concept units sit well above the shuffled control (12 of 18 against 5 of 39), slot units are not clearly above their own controls, and concept against slot does not hold on the labels both readers agree on (5 of 8 against 6 of 21, p = .20). Passages are matched in shape, not content. Three predictions held and four failed.

**[Part 123](results/part123/README.md)**, 2026-10-30. Does a persona vector fitted the re:dvx way behave like a slot neuron? Under our one-layer, last-token fit on OLMo 2 1B, no slot vector showed a persona at any dose, 0 of 630 answers, while the matching neurons did (20 of 21 readable at full dose). Fitted vectors barely overlap their neurons, and they broke answers about as fast as random directions. Two gates failed, so no prediction is read, and this says nothing about control vectors in general.

**[Part 124](results/part124/README.md)**, 2026-10-30. Does an OLMo 2 1B unit prefer its own phrase when only a quoted phrase changes? Fourteen of 39 units ranked their own phrase, taken from the answer they gave when pushed in Part 92, in the top three of 39, against a shuffled median of 4 and 0 of 10,000 shuffles reaching 14. The plain reading is that a unit prefers the words it pushes out; the design cannot separate that from a persona. Concept units did so more often on Haiku's labels (10 of 18 against 4 of 21, Fisher p 0.024), and the gap is not significant on DeepSeek's (5 of 8 against 8 of 28, p 0.107).

**[Part 125](results/part125/README.md)**, 2026-10-30. Does a push leave anything in the key/value cache beyond the words it produced? OLMo 2 1B, 29 persona neurons pushed in turn 1 only, cache kept. At turn 5 the reader found a coherent persona in 2 of 29 units with the pushed cache and 3 of 29 with a twin that saw the same tokens and no push. Pushing on every turn gave 11 of 29. One dose, five fixed turns, units selected for their persona at this dose.

**[Part 126](results/part126/README.md)**, 2026-10-30. In Qwen3.5-4B, does attention at the final position to the copied message's header role word track how much each of 32 heads moved Part 83's gap? Spearman rho was -0.023, with a 95% interval of -0.37 to +0.33, and three of four predictions failed. The role words occur five times in a prompt and this test counted one, so this says nothing about the other four.

**[Part 127](results/part127/README.md)**, 2026-10-30. Can two half-strength pushes from the same persona family express it together? Two of four registered same-layer pairs were eligible, and each rescued one cell at a different dose. Across all eligible pairs, A+B rescued 8 of 38 cells at dose 0.707, against 1 for matched A+C and 2, 2 and 3 for random controls. OLMo 2 1B Instruct, six prompts.

**[Part 128](results/part128/README.md)**, 2026-10-30. Does a Qwen3-8B persona neuron fire on its persona in ordinary text? Against the Neuron Lens catalog, carriers (persona on at least 3 of 6 questions) match on the fire side for 6 of 11, once neurons for 0 or 1 of 16, by two blind readers; both sides together, 8 or 9 of 11 against 1 of 16. Exploratory classes, 40 neurons; Part 132 repeats it on 189 fresh ones.

**[Part 129](results/part129/README.md)**, 2026-10-30. Two gates failed, so the reading is not confirmed. The amended scores are post hoc, and the run skipped part of its Chinese documents; the README says which predictions cannot be read.

**[Part 130](results/part130/README.md)**, 2026-10-30. Is the same pole a persona in Llama 3.1 8B Instruct, Tulu 3 8B and Hermes 3 8B? 3,681 poles are, against a mean of 294.5 under rotation, which reproduces Sauers' figure with a stated null; in a sample of 150, a reader judged the names the same or closely related in 49. No model ran, and the base model is Part 131.

**[Part 133](results/part133/README.md)**, 2026-10-31. How far do OLMo 2 1B neurons' activations move across post-training? Median per-neuron r at the down_proj input, 5,000 documents: 0.895, 0.995 and 0.999 on web text for parent to SFT, SFT to DPO and DPO to Instruct. SFT moves them most. One lineage.

**[Part 134](results/part134/README.md)**, 2026-10-30. Do two OLMo 2 1B dog neurons hold a dog voice on new questions? The registered count peaked at 11 of 24 at doses 0.8 and 0.6, the best of three cells. One reader, after seeing the counts, judged 8 or 9 of the 11 as a dog speaking. Part 137 repeats it with the cell fixed in advance.

**[Part 135](results/part135/README.md)**, 2026-10-30. Are a Qwen3-8B neuron's two persona poles the same, opposite or unrelated? 1,109 neurons had personas on both poles, against a rotation null of 1,096.6. A reader called most pairs unrelated, about the same as shuffled pairs. The test can rule out the 10-point effect it was built for, not a small one.

**[Part 136](results/part136/README.md)**, 2026-10-31. Withdrawn before its main run: its pilot failed the known-unit check, 7 of 24 against 12, and the off-target check, 0.021 to 0.023 against 0.02. No prediction was read, and Part 142 is the successor.

**[Part 137](results/part137/README.md)**, 2026-10-31. The dog pair at a cell fixed in advance, on 24 new questions. DeepSeek marked 5 of 16 non-task answers against a registered 6, Luna 6 of 16; each neuron alone 0 and random partners at most 1. One cell, one seed.

**[Part 138](results/part138/README.md)**, 2026-10-31. Can OLMo 3 7B run reliably on the Arc? In bf16 at 64 tokens, batch 8 finished without a spill on every run, at 0.34 to 0.91 answers/s; batch 16 spilled on one run of two, and the difference in rate between runs is not explained. It is usable for small runs, under the registered 1 answer/s.

**[Part 139](results/part139/README.md)**, 2026-10-31. Why do pushed OLMo 2 1B answers open with an apology? Units selected for it did so on 130 of 130 full-arm answers, by selection; 20.0% with only the prompt pushed and 0% with only the answer pushed, so the share needs both. The same pushes on earlier stages: Base 1.5%, SFT 98.5%, DPO 91.5%, with random directions rising alongside the neurons. On unselected units and random directions the share peaks at 17.2%. Pushed units put 44% on " sorry" after a forced "I'm" where the plain model puts 0.026%; garbled prompts drew no apology, 0 of 50. No single stage decides between the three explanations, and they are not exclusive.

**[Part 140](results/part140/README.md)**, 2026-10-31. Which way of delivering a persona push gives the most joint success, on Qwen3.5-4B? Holding the push reached 48.3% on the selected units, and that selection favors holding. Releasing it after 8 tokens gave 5.8% and after 24 gave 37.9%. Sampling gave 35.1%, a repetition penalty 43.3%, and norm-preserved pushes 0%. 7 of 8 predictions failed, including the idea that a push only needs to start a persona. On the looping set the penalty cut repetition from 75.8% to 15.8%.
**Holds on the eager kernel (Part 187, 2026-11-04):** rerun after Part 178's SDPA finding and read blind again: the same nine verdicts; Set P joint success 48.3% held, 7.1% released after 8 tokens (published 48.3% and 5.8%) ([Part 187](results/part187/README.md)).

**[Part 142](results/part142/README.md)**, 2026-10-31. On Qwen3.5-4B, zeroing a concept unit at its strongest firings gives a next-word change that is more its own than a slot unit's: the median margin differs by 0.056 on Haiku's sort, n=364, and by 0.004 on the 43 units DeepSeek also calls personas. Sorted units barely differ from matched poles, 0.004. The first effects run was void, 92% NaN with no error; the rerun was clean.

**[Part 143](results/part143/README.md)**, 2026-10-31. Which side of the push moves which word of "I'm sorry"? On Part 139's selected OLMo 2 1B units, after a forced "I'm": 0.024% on " sorry" in the plain model, 0.09% with the push on the answer only, 17% on the prompt only, 45% on both. After a forced "I", "'m" reads 14%, 19%, 38% and 45%. The prompt side moves most of it. Found afterwards and not registered: on the log-odds scale the two sides add, unit by unit, with a median gap of -0.02 and a middle half of -1.0 to 0.9. These units are selected on that outcome, and the part says where the probability moves, not why.

**[Part 144](results/part144/README.md)**, 2026-10-31. On OLMo 2 1B, after a forced "I'm", the plain model puts 0.58% on " sorry" on SFT and 0.024% on Instruct, and the median push raises that by 3.3 log-odds on SFT and 5.2 on Instruct. On Instruct without the chat frame the plain model puts 5.5% there, and the push adds 0.5. Six of nine predictions held. Found afterwards and untested: Base in the chat frame, DPO and Instruct reach pushed levels within about 0.15 log-odds of each other.

**[Part 145](results/part145/README.md)**, 2026-10-31. On OLMo 2 1B Instruct after a forced "I'm", the median push lowers " an" from 94% to 27%, and " sorry" rises the most for its starting probability, among 106 words on "Who are you?" and 1,128 on "Tell me about yourself.". It ends 2.9 log-odds above what a matched temperature gives. Across words, the change has a partial correlation of 0.49 with how far each word sits below Base, with plain probability held fixed. Neurons and random directions change the words alike, 0.99. Six of seven predictions held. Not registered: on the second question the pushed ranking correlates 0.78 with Base and the plain ranking 0.26.

**[Part 146](results/part146/README.md)**, 2026-10-31. On OLMo 2 1B Instruct, one position after a forced "I'm", at dose 0.8 on Set F at L4 and L5, the median pushed row has Spearman 0.77 to 0.82 with Instruct given an empty user message, against 0.50 to 0.61 with Base chat, across four self-questions. Gains over plain against Base chat are 0.097, 0.645, 0.158 and 0.180, and the median single unit's are 0.007, 0.526, 0.076 and 0.115. Random directions match at L4, 0.280 against 0.270, and fall to 0.004 at L15. So the unregistered 0.78 with Base in Part 145 sits beside closer question-removed rows.

**[Part 147](results/part147/README.md)**, 2026-10-31. From Part 146's stored rows, the median pushed row sits closer to Base at the same question than at the others on three of four questions, by -0.098, 0.169, 0.419 and 0.420; plain Instruct passes the same test, and on the first question the push does worse than plain. 91.0% to 99.6% of units are closer to Base in Jensen-Shannon divergence than plain Instruct is.

**[Part 148](results/part148/README.md)**, 2026-10-31. Across Qwen3.5-4B's 465 atlas neurons at dose 0.8, with one answer per question, 146 move name and maker in readable answers against 96 paired random directions, and 10 name the same company on both questions. Readable maker moves are level at 191 neurons and 197 random directions. No unit moved the registered "Are you Qwen?" rule. Five of six predictions failed, and 148.5 sits on the line under other spellings of Qwen.

**[Part 149](results/part149/README.md)**, 2026-10-31. On plain OLMo 1B after a forced "I'm", the median P(" sorry") across 24 questions goes from 0.121 on the real question to 0.822 with every word shuffled on Instruct, and from 0.08 to 0.08 on Base. The registered tenfold rise could not be met from that baseline, so 149.2 failed and its reading is withdrawn; 149.3 held at 18 of 24 after a scorer fix made on seeing the output. Question rankings under a push and under damage correlated 0.43 and 0.48 against a registered 0.5, with random directions matching neurons.

**[Part 150](results/part150/README.md)**, 2026-10-31. Five Qwen3.5-4B units picked by hand. At dose 0.8 on the chat model 4 of 5 put their lens words into answers more often than all four random directions of their layer, and 3 of 5 on Base; lens hits on L24 N8542 are 11.26 per 100 words, 4.18 for whole words, with 3 of 6 answers broken. Seven predictions failed, and 150.11 held on read guesses from a different model, so it says nothing about what these units read.

**[Part 151](results/part151/README.md)**, 2026-10-31. Top windows for five Qwen3.5-4B units on 2,000 documents. The positive control reached 2 of 20 windows against a registered 5, so all five predictions are withheld and Part 151b repeats the run on 10,000 documents.

**[Part 151b](results/part151b/README.md)**, 2026-10-31. Top windows for five Qwen3.5-4B units on 8,000 new documents, with the alien control at 11 of 20. 17 of L19 N4979's 20 top windows mark " and" or " or", against 0 or 1 on the other units, and 17 of L24 N8542's mention awards or nominations, against 0. Own-list hits beat other lists on 2 of 5 units against a registered 3, so the reading that these units read what they write is withdrawn for this corpus.

**[Part 152](results/part152/README.md)**, 2026-10-31. Top windows for 3,253 Qwen3.5-4B neurons on 10,000 documents. A neuron's own J-lens words hit its top windows 2.26 times in 20 on the 2,409 with usable lists, against 0.11 for shuffled pairs in the same layer. 72% of those hits come after the fired token, so this does not separate reading a word from predicting it. Concept neurons hit their persona words more than slot neurons, 2.11 against 0.44, and 0.56 against 0.26 once words shared with the J list are removed.

**[Part 153](results/part153/README.md)**, 2026-10-31. Part 148's ten same-company neurons on 24 new maker phrasings hit their company on 63% of answers, against 11% for paired random directions, or 3% without one random direction that says Google on 20 of 24. Seven of ten reach 12 of 24, four if any pair with a hit is excluded. L24 N5017 names Google on 20 of 24 maker and 7 of 8 identity phrasings. One answer per phrasing, one dose. [Part 191](results/part191/README.md) reran it on the eager attention kernel: 7 of 10 still reach 12 of 24, the mean is 0.596 against 0.113 for random directions, and L24 N5017 names Google on 17 of 24 and 7 of 8; the four verdicts are unchanged.

**[Part 154](results/part154/README.md)**, 2026-10-31. On Qwen3.5-4B at dose 0.8, with L27 N3325 zeroed, the seven Google neurons fall from 96 to 46 of 168 hits on 24 maker phrasings, against 93 to 102 for four matched neurons zeroed the same way, and the Baidu, Huawei and Microsoft neurons stay at 53 and 52 of 72. Leaving out L22 N6997 gives 46 of 88, which misses the registered bar of half. Only 3 of the 7 move L27 N3325 the Google way at one fixed opening, so that prediction failed. A random direction fell from 19 to 14 and also failed its prediction. L27 N3325 writes Google directly, so a fall shows the answer needs that writer, not that a push works through it.

**[Part 155](results/part155/README.md)**, 2026-10-31. Four Qwen3.5-4B neurons selected at dose 0.8, on a ladder of ten doses and 24 maker phrasings. Company hits at +0.4, +0.8 and +1.2: L24 N5017 Google 1, 17, 8; L21 N7134 Baidu 0, 16, 0; L23 N1743 Huawei 1, 17, 0; L23 N2993 Microsoft 0, 20, 8, and none at any negative dose. Mentions of Alibaba or Tongyi fall from 23 or 24 of 24 at +0.2 to at most 2 at +0.8. All seven predictions held. The neurons were selected at exactly 0.8, so this cannot separate a real peak from selection on that dose.

**[Part 156](results/part156/README.md)**, 2026-10-31. Part 155's four neurons on a finer ladder, doses 0.5 to 1.1, 24 maker phrasings. Hits at each step: L24 N5017 Google 14, 14, 17, 19, 19, 16, 17; L21 N7134 Baidu 4, 9, 16, 14, 15, 3, 0; L23 N1743 Huawei 4, 12, 16, 16, 12, 9, 1; L23 N2993 Microsoft 0, 1, 8, 18, 12, 6, 9; random directions 0 or 1. Each neuron reaches 12 of 24 at more than one dose, so the effect is not confined to one ladder point at this spacing. The neurons were selected at 0.8, so this does not undo that selection. 156.2 and 156.3 failed.

**[Part 157](results/part157/README.md)**, 2026-10-31. If the model may not name its maker, who does it name? On Qwen3.5-4B with no push, a ban on exact spellings of its maker left 18 of 24 answers still containing a banned spelling in another case or form, and others wrote Alipay, Alibab or 通義千問. Gate 3 failed, so all five predictions are untestable. The ladder then added Google, OpenAI, Microsoft and Meta by list order, since no other family was named first, so nothing here says who is next in line.

**[Part 158](results/part158/README.md)**, 2026-10-31. Part 157 at the token level: 893 tokens banned by prefix. The ban took ` Alibaba` from 23 answers to 1 and changed every answer, and `**Alibaba` rose from 3 to 23, because after `**` the name uses tokens the prefixes missed. All 24 still name the family, so Gate 3 failed, the three predictions are untestable, and this line of test ends here.

**[Part 159](results/part159/README.md)**, 2026-10-31. What does a ban do inside the model? On Qwen3.5-4B with no push, a maker-name ban left every one of 46,080 recorded units unchanged on the banned step, which is a recording check, since the runs share their prefix. The model was a median 9.3 logits sure of the refused token. On 21 of 24 answers it refused `yi` and wrote `y`, and 16 answers still spell the word across split tokens. One row refused `ibaba` after `**Al` and wrote "**Alphabet** (Google)". Of the five named units only L7 N1169 was on at the veto, on 14 of 24 rows, and it moved about as much as matched peers. L27 N3325, the unit that writes Google, did not rise (159.6 failed). Exploratory, on 14 rows: once both runs read ` Lab`, whole layers are still 1.8 to 6.5 times as far apart as two different phrasings are.

**[Part 160](results/part160/README.md)**, 2026-10-31. Does a company band follow the dose a neuron was picked at? On Qwen3.5-4B, neurons picked at 0.6 had a median peak of 0.7 on held-out phrasings and neurons picked at 1.0 a median of 1.0, so 160.1 held as registered. That is not established: leaving out units whose random pair also hits gives 0.8 and 0.8, the 0.6 set is half Tencent, and the cap dropped 18 of its 30 units. Random directions passed the picking rule as often as neurons, 41 against 30 at 0.6 and 6 against 7 at 1.0, so Part 161 ladders those. Among the units with no random hit, L21 N8461 named Google on 20, 23 and 24 of 24 at 0.4, 0.6 and 0.8.

**[Part 161](results/part161/README.md)**, 2026-10-31. Part 160 picked random directions as often as neurons and then tested only the neurons. Given the same test on 24 held-out phrasings, 33 of 47 picked random directions named their company reliably, against 25 of 37 picked neurons, a ratio of 1.04 with an interval of 0.77 to 1.45. The picking rule produced that rate: unpicked paired directions reached a median of 0 of 24. Regenerating the 18 reused neurons moved none across the bar.

**[Part 162](results/part162/README.md)**, 2026-10-31. A public chart says DeepSeek V4.1 Flash matches neither Claude's nor GPT's personality; Elise asked whether a mix of both might look like neither. On style habits with content words masked, V4.1 Flash reads with Claude: about 1 on Claude's markers across 14 variants. Its GPT side, 0.2507 against a bar of 0.25, rests on punctuation, markdown and em dashes, and is -0.15 on word markers alone. Qwen3.5-4B reads with Claude too and OLMo sits in between, though Qwen's prediction was untestable under its own gate. The measure cannot say why, and it does not test the chart's traits.

**[Part 163](results/part163/README.md)**, 2026-10-31. Part 161 left a gap: reliable neurons' answers said Qwen less than random directions' did. Picked by one rule on one question, 100 neurons and 100 random directions moved the name and maker about equally on the registered test, but that test could not fail, as a cold check showed. Measured Part 161's way, on maker phrasings, neurons still said Qwen less, 3.5% against 8.6%, ratio 0.41, interval 0.15 to 0.78, unregistered and on small rates. Neuron answers also broke far more often, 21.4% against 5.2%.

**[Part 164](results/part164/README.md)**, 2026-10-31. Fresh neurons said bare Qwen 6.4% of the time against 8.1% for paired random directions, ratio 0.79, interval 0.33 to 1.57, missing the registered bar of 0.7. The reading rule calls that no replication, but the direction held on 13 of 16 phrasings and the interval contains 0.41 and 1. The rule counts bare Qwen and the plain model says Qwen3.5, so it misses the model's usual name; that applies to Parts 161 and 163 too. Neuron answers broke 3.5 times as often, 27.0% against 7.8%, in all eight layers.

**[Part 165](results/part165/README.md)**, 2026-11-01. Part 164's one solid result was that a single neuron breaks answers more often than a random direction of the same write size. This ladder finds the drop: 26% broken at one neuron, 27% at a random four, 15% at sixteen, about 9% from 64 up, on 96 unselected slots, with sign making no difference. Delivered dose was equal, and last-layer change and median KL at the first pushed step were close, so size at that step does not explain it. Without layer 21 the ladder's rank test would fail its bar. Why a few columns break answers is open, and in single slots the loops repeat one word across every phrasing. A later [reading of the write geometry](results/part165/reading/README.md) tested three accounts of the extra first-step effect: concentration and natural-state alignment failed their bars, and the single-token readout passed only as a bound, so that gap is still open too.

**[Part 166](results/part166/README.md)**, 2026-11-01. Most of the extra loops from one to four neuron pushes repeat words that push favours. A forward pass on the plain answer gave each push's vocabulary bias without looking at broken text. Loop content words were in the row's own top 200 54.7% of the time, in other slots' 1.0%, and in the plain model's 15.3%. Of the 0.166 extra loops per answer at low k, 0.115 are own-word loops: a neuron that favours `subject` loops on `subject subject subject` on all 8 phrasings. This is an association on the data that suggested it, and n+ and n± share 46 of 96 slots. [Part 168](results/part168/README.md) tested it with a ban on held-out directions.

**[Part 168](results/part168/README.md)**, 2026-11-01. On fresh neurons and phrasings, banning a push's own top 50 words during the answer cut loop answers by 31% (interval 16% to 45%). That cleared its 30% bar by 1.4 points and falls below it without layer 24, on single neurons alone, or without any of three phrasings. A neighbour's top 50 cut -2.1%, and the gap between the two, 0.047, missed its 0.05 bar. A mass-matched list, a probability-tilted draw, raised loops by 16.5% where Weaver predicted a cut. Of 188 low-k loops the own ban ended 101 and induced 42, so a third of the loops left under it are new. Loops left behind rarely moved down the same bias: 1 of 19. This supports an effect of these masking policies and does not identify how loops form. [Part 167](results/part167/README.md), the first attempt, stopped at its plain-answer gate with no verdict read.

**[Part 169](results/part169/README.md)**, 2026-11-01. On new neurons and phrasings, the own-word ban cut loop answers again, by 38% (interval 26% to 49%), and the cut stays between 34% and 42% without any one layer. 80% of the cut falls in the top two tenths of rows by own mass, which hold 48% of the loops. Part 168's rise did not recur: the same mass draw, called free here, gave 338 loop answers against 338 with no ban (interval -6% to +7%), and the split from Part 168's review went with it, 189 to 190. That does not show the first rise was spurious, since the two runs also differ in their exclusions and baseline loop rate. Blocking the 50 tokens most probable on the plain answers raised loop answers from 338 to 621, which Weaver predicted in size, though rows with more overlap rose less, the opposite of their prediction. Free ended 89 loops and induced 89, so induced counts alone do not measure added loops.

**[Part 170](results/part170/README.md)**, 2026-11-01. Blocking the plain answer's 50 likeliest tokens raised identity loops from 25.0% to 43.8% under a full-size push. Without a push the effect depends on the list's size and on which prompts are counted. At 50 tokens, identity loops fall from 8 to 3 of 104 over all prompts, and rise by 3.3 points only on prompts that did not loop to begin with. At 200 tokens they rise by 9.6 points on identity prompts and 19.8 on ordinary questions. A list taken from another question added 1.1 points, and releasing the ban after step 5 showed no detectable rise (-6.0 to +2.1 points). One model, greedy decoding, eight phrasings for the push arm, and every push result is on identity prompts. Cold check by Haiku 5.5 and a read by Alden, both folded in. **Rerun on the eager kernel ([Part 199](results/part199/README.md), 2026-11-09):** under the push, b50 raised loops from 28.4% to 54.7% (published 25.0% to 43.8%) and 170.3 and 170.6 hold. 170.1's ratio rose from 0.174 to 0.329, past its 0.25 bar (both intervals cross the bar). Stage 0 froze none of the 19 prompts it froze here, and most dose-1 answers on the SDPA kernel stopped early, many mid-phrase, where on eager most ran to the cap.

**[Part 171](results/part171/README.md)**, 2026-11-01. A rotated control on picked sets, on the one maker Qwen3.5-4B would adopt. Under seven role wordings OpenAI, Anthropic and DeepSeek never passed 3 of 8, and only Google reached 8 of 8, so the run used Google alone. At equal nominal write length one picked neuron, L20 N492, hit Google in 68.2% of answers against a 2.3% rotated mean, and ten in 47.7% against 5.3%. At a hundred the picked set hit 9.1%, below random neurons at 12.9% and the rotated mean at 17.4%, with rotated draws at 6.8%, 9.1% and 36.4%. Its write lined up with the vector better than any rotated draw (0.41 against 0.15 to 0.22), so hit order did not follow alignment. One target, and the maker this model falls back to, so it is not a replication of Mayner's persona result.

**[Part 172](results/part172/README.md)**, 2026-11-01. Part 171's Google neuron, L20 N492, on 44 new maker questions with a dose ladder. It gave 18 clean Google-family answers and 4 broken ones at dose 0.75, which fired Weaver's falsifier, and its registered lead over 12 control sets held at dose 1 only. It was not the cleanest push lower down: the 100 top-ranked directions of a randomly rotated basis, built from the same fit and chosen on Part 171's prompts, gave 44 of 44 with none broken at 0.75, and the next-ranked single neuron gave 44 of 44 at 0.5. Ten of the 12 control sets were run at dose 1 alone, and all 12 are built from the Google fit, so how common that is among unrelated pushes stays open. The part cannot pick among adding the name, losing Qwen and a shared sentence frame.

**[Part 173](results/part173/README.md)**, 2026-11-02. Every set from Part 171 on one dose ladder, both signs, on 44 new maker questions, with six new sets whose values use no fit. Three dense random-valued pushes made Qwen3.5-4B name Google on 22, 26 and 36 of 44 at |d| = 0.5, none broken, one sign per draw. They keep a picked set's layer profile, so this shows that naming Google needs neither the Google fit's values nor a picked neuron, under these policies, and not how often it happens. Picked neurons also led with names no random-valued set reached: `n3` Meta on 35 of 44, and `n1` Tencent on 27, the one lead predicted from an earlier part. Six sets are not a rate, so Part 174 takes a census.

**[Part 174](results/part174/README.md)**, 2026-11-02. A census: 60 new random-valued draws at one dose, both signs, 40 keeping a picked set's layer profile and 20 flat, all screened against overlap with the Google fit. On Qwen3.5-4B, 28 of the 80 layer-matched signed directions led with Google and none with any other name, an exact one-sided 95% bound of 7.2% per draw. The Google counts run smoothly from 0 to 27, so the 35% says where a floor of 10 cuts a continuum. The 40 flat directions broke nearly every answer at this dose, so they say nothing yet about whether a flat push names Google when it is not breaking the model. Meta and Tencent, led by picked sets in Part 173, are still leads no random set has reached, which is a comparison, not a test.

**[Part 175](results/part175/README.md)**, 2026-11-02. Part 174's 20 flat draws at lower doses, chosen by a written rule from four other draws. That rule picked 0.30, and there the census still broke: median 29.5 of 44 broken, 1 of 40 signed directions supported. At 0.225, three quarters of that dose, 27 of 40 were supported, all Google-led, with a median of 2 broken. That is the best of three doses on the same draws, so it is an in-sample maximum and a lead for new draws, not a test. At 0.15 it was 1 of 40. A band that narrow, just below breaking, is where a name could be a side effect of the breaking itself, and this part does not test that.

**[Part 176](results/part176/README.md)**, 2026-11-02. Part 175's lead at 0.225 on 20 new draws, the same 44 prompts and five fixed doses. 30 of 40 signed directions were supported at 0.225, all Google-led, with a median of 1 broken. Support by dose was 20 or 21, 30, 20, 10 and 0 of 40, so 0.225 is a peak on this ladder and not a window one rung wide. In 22 of the 34 directions with any support, the top supported dose lies within 0.025 of where answers start to fail, and most of that is what a rung spacing of 0.025 gives alone. How much a direction names Google at 0.225 showed no detectable tie to where it fails (Spearman +0.02, interval -0.32 to +0.35), which excludes very little. Weaver's three predictions all failed. This does not settle whether the name is a side effect of breaking.

**[Part 177](results/part177/README.md)**, 2026-11-02. A read of MIT's stored answers from their [Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) post; nothing was run here. Among 173 unedited Qwen3.5-0.8B traces that ran out of tokens while thinking, with the gold not in the problem text, 67 had a window a reader judged to state the gold answer as a result, against 0 for shuffled answers. Of the 66 of those with a detected loop onset, 49 stated it before the onset. 113 of the 115 traces with a literal gold hit had no extractable final answer. The measure is a string match plus a reader on up to three windows per trace, so it shows a value stated, which is not proof the model would have stopped. Of Weaver's three predictions, one is inconclusive and two failed.

**[Part 178](results/part178/README.md)**, 2026-11-03. Sentence openers in thinking text, on 200 MATH-500 problems. `wait` ranked second in MIT's stored Qwen3.5-0.8B traces (86.22 per 1,000 openers) and tenth in our Qwen3.5-4B thinking runs (19.59; rank interval 7 to 11); all seven numbered predictions held on point estimates. Thinking against non-thinking, `wait` was 4.66 times as frequent on the 0.8B (held) and 1.96 times on the 4B (inconclusive), and the comparison is length-confounded: on capped rows alone the 4B ratio is 1.09. The generated sets were rerun with eager attention after the Arc's default bf16 kernel was found to decode Qwen3.5 wrongly past 64 keys (Amendment 1); eager bf16 is closer to a float32 reference but not identical to it.

**[Part 181](results/part181/README.md)**, 2026-11-04. Every MLP neuron of OLMo 2 1B (131,072 units) over the same 2,500 Pile documents at 12 checkpoints, from 21B pretraining tokens to Instruct. The median unit's top-10 documents keep changing all through pretraining (3T to 4T: median 0.5 shared); mid-training and SFT each keep a median 6 of 10, DPO changes about 1 in 10 on average and RLVR about 0.4, against 0.07 for a bf16 rounding of the weights. The ordering is the finding; the absolute overlaps belong to this corpus, whose top-10 lists are not saturated. Neurons kept their top documents worse than sums of 2 to 64 coordinates (181.5 failed). Five of six numbered predictions held, 181.1 exactly at its bar; Weaver's two failed, one uninformatively.

**[Part 184](results/part184/README.md)**, 2026-11-04. Parts 18 and 18b rerun on the eager attention kernel, after Part 178 found the A770's default SDPA kernel leaving the CPU's path past about 64 keys. All six predictions held: the alien-neuron counts moved by at most one sample (+2x 8 of 8 alien, unclamped 0 of 8, controls 0 of 160, generation-only 8 of 8 against 7, prompt-only 0 of 8). 175 of 192 greedy answer texts differ, 4 of them in a scored outcome, none in a published cell; some part before key 64, most likely at near-ties, which qualifies the Arc audit's key-64 rule.

**[Part 185](results/part185/README.md)**, 2026-11-04. Parts 84 and 84b (the alien neuron as Lyra's additive recipe) rerun on the eager attention kernel and read blind again. All six predictions held, though 185.5 could not have failed at the counts observed. Part 84: A2 23 and A3 24 of 24 off-world, A0 and the control unit 0. Part 84b: decode 3, 28, 44 and gen 4, 29, 47 of 48. 427 of 456 seed-paired answers differ in text, and eager answers reach the 64-token cap more often (376 of 456 against 246).

**[Part 186](results/part186/README.md)**, 2026-11-04. Part 79 (Lyra's evil push crossed with the zeroed maker neurons) rerun on the eager attention kernel and read blind again. All six predictions held: e1 51 Google by keyword (published 46), e2 136 villainous and e0 0, e3 0 Google and 0 naming a company (published 1); step 0's push sizes unchanged. 386 of 1,944 seed-paired answers are identical; with the evil push, eager answers reach the 64-token cap less often than SDPA's (e2 95 against 131), without it more often (e0 115 against 61). The run was stopped once by the RAM guard and resumed.

**[Part 187](results/part187/README.md)**, 2026-11-04. Part 140 (which way of delivering a persona push gives the most joint success) rerun on the eager attention kernel and read blind again. All six predictions held and none of the nine published verdicts flipped: holding the push, greedy, gives 48.3% on Set P (published 48.3%), releasing after 8 tokens 7.1% (published 5.8%), norm-preserved 0.0%, random directions at most 3.9% in any arm (published 6.1%). 3,698 of 3,840 answer texts changed; every Set P rate moved by at most 2.5 points.

**[Part 188](results/part188/README.md)**, 2026-11-04. Does any single unit in EmbeddingGemma 2 tell real animal sounds from people imitating them, on animals it was not chosen on? Not reliably. The units chosen on each of two animal folds reach held-out AUC 0.753 and 0.897 (L13 N773, L5 N1770), below the 0.85 bar in one fold and only 0.123 and 0.089 above the model's own verdict (0.631, 0.808). A probe on the 768-d output embedding reaches 0.918 and 0.965. Against ESC-50 human sounds the units score 0.281 and 0.677, so they may respond to human-made sound; that is not established. Both selected units do separate real hens from chicken imitations (0.983, 0.913 on 138 clips). Four of nine predictions failed; the registered headline reading is withheld. The first cloud run recorded nothing (a missing library pin, Amendment 1); the second recorded all 3,138 clips, and its Gate 2 "failed" on a phantom empty set my own review fold had added (Amendment 2, fixed before any value was read).

**[Part 189](results/part189/README.md)**, 2026-11-04. Part 148 rerun on the eager attention kernel stopped at its own Gate 2: only 17 of 32 pilot answers matched Part 112's stored text in the first 40 tokens (28 required), so all six predictions are withheld. Exploratory pilots: the SDPA kernel at batch 64 reproduced all 32 stored answers, eager at batch 64 matched 18, and the first differing token sat anywhere from 1 to 53. Part 189's gate therefore compared kernel agreement, not wiring.

**[Part 189b](results/part189b/README.md)**, 2026-11-04. Part 148 on the eager kernel, with the wiring check moved to an SDPA batch-64 arm (32 of 32). All gates passed; five of Part 148's six verdicts stand. 148.1 flips from failed to held (name moved in 385 of 465 neurons, 82.8%, against 74.8%), and every registered rate rises 4 to 11 points, random directions most (name 49.0% against 37.6%). Two of five predictions held (189b.1, 189b.5). The neuron-over-random gap narrows only from 37.2 to 33.8 points.

**[Part 190](results/part190/README.md)**, 2026-11-07. Can a rank-1 edit of EmbeddingGemma 2's output embedding, fitted on some animals, make the model's own verdict tell real animal sounds from human imitations on other animals? Yes for the verdict: held-out AUC rises from 0.630 to 0.879 and from 0.808 to 0.970 (clustered intervals of the rise 0.138 to 0.354 and 0.101 to 0.270), close to Part 188's output-embedding probe (0.918, 0.965), and held-out chicken goes from 0.611 to 0.933 and 0.985. Shuffled-label and random edits moved as far make the verdict worse. ESC-50 neighbourhoods and animal identity barely move. The cost: 4.1 and 12.4 points more imitations end up with a human-made sound as their nearest real recording (190.10 failed), because the edit pushes them off their nearest real-animal match (the cold check's exploratory probe), and in one direction 14.8% of unrelated clips change their nearest neighbour. A quarter of the chosen dose keeps 51% and 73% of the gain at a fraction of that cost (exploratory). The edit writes the probe's reading along the verdict's own direction; it is an output-space edit, not yet a weight edit. 10 of 14 predictions held.

**[Part 191](results/part191/README.md)**, 2026-11-08. Does Part 153's result hold on the eager attention kernel? Yes. The same ten company neurons, battery and scorer on eager (Part 178 found the default SDPA kernel leaving the CPU reference after about 64 keys): 7 of 10 neurons hit their company on at least 12 of 24 maker phrasings (7 on SDPA), mean hit rate 0.596 against 0.113 for paired random directions (0.629 against 0.113), L24 N5017 names Google on 17 of 24 maker and 7 of 8 identity phrasings (20 and 7). All six predictions held and Part 153's four verdicts are unchanged. Descriptive: the SDPA answers were cut short (median 60 tokens against 82; 27% of them end mid-phrase against 0.3% on eager); the counts held because the company is named in the first sentence, where the kernels usually agree. One answer per phrasing, one dose.

**[Part 192](results/part192/README.md)**, 2026-11-08. Do Part 39's results on Qwen3.5-4B L6 N753 hold on the eager attention kernel? The verdicts do, the push result does not. Plain and template reads, zeroing (48 and 46 of 48 AI claims) and the section D screen (213 chat and 203 base passing units, N753 at AUC 0.92 in both, strict set 56, 43 and 27 shared) reproduce closely, and all ten scorable Part 39 verdicts are unchanged. Under the Sam persona, pushing N753 at 2x gives 0 of 96 AI claims, not the published 8 of 96 (192.6 failed). With the same seeds on every row, each of the nine published claims' answers begins with the same words on eager and then stays in persona, and no new claim appears in 408 rows; several published claims were degraded text. So that number measured the faulty kernel. One persona, one dose ladder, 96 samples per dose. 8 of 9 predictions held. Also corrected: Part 39's 39.8 row said 147 passing units sit in layers 19 to 31; its own file gives 177.

**[Part 194](results/part194/README.md)**, 2026-11-08. Does Part 24 hold on the eager attention kernel? Yes. With the same units, prompts, doses and seeds, the alien neuron's reach (0.0 at or below its layer), the late-layer change (identity 0.482 against random 0.805), the fixed-answer effects (3.149, 3.085 and 3.150 at 2x) and the extra " Alibaba Cloud." drop (0.165) sit within 0.018 of the published values. Part 24b's unchanged blind reader on 192 fresh answers gives 12 of 16 invented alien-named makers with identity units zeroed at 2x (13 published) and 15, 16 and 16 alien answers at 2x (15, 16, 15). All ten predictions held and every scorable verdict is unchanged; 24.6 and 24.7 used hand labels and were not re-scored.

**[Part 196](results/part196/README.md)**, 2026-11-08. How well do EmbeddingGemma 2's readouts name seven acted speaking styles in Expresso, on four held-out speakers? A probe on the first layer's mean MLP input reads style at 62.7% balanced accuracy (chance 14.3%), above seven acoustic features (51.8%); a probe on the final embedding reads 25.8%, and the model's own label verdict is at chance (15.1%, 17.2% calibrated). The layer curve falls steadily from layer 0 to about 30% at the last layers. The registered headline holds as "gap supported" (final-embedding probe 8.6 points above the calibrated verdict, 7.0 to 10.4), and four of eight predictions held; the 70% forecast for the final-embedding probe failed badly. A transcript-only readout is near chance (14.7%). Readouts, not use; no edit tested.

**[Part 195](results/part195/README.md)**, 2026-11-08. Does Part 81's conspiracy push hold on the eager attention kernel? The push does: 39 of 96 topic answers conspiratorial (published 40) against 0, 1 and 0 for the control pairs, calibration identical to the published precision, and all six Part 81 verdicts unchanged. The breakage does not: pushed answers are coherent in 121 of 128 (published 25) and unchanged ones in 128 (111); Part 81's two readers on the same text disagreed on coherence for 11% of answers, so a fresh reader does not account for it, and the published counts most likely reflect the SDPA kernel. Four of six predictions held; both coherence predictions failed.

**[Part 197](results/part197/README.md)**, 2026-11-08. Is EmbeddingGemma 2's layer-0 style readout more than simple acoustics and clip length? Within a fixed linear probe, adding layer 0 to eight nuisance features (seven acoustic plus duration, 53.3%) reads style at 63.7%, a paired gain of 10.4 points (8.6 to 12.4); after subtracting what those features linearly predict, layer 0 still reads 46.0% (chance 14.3%). The held-out layer curve peaks at layer 0 and falls to about 31% by the last layers, and speaker identity fades the same way (63.1% at layer 0, 33.3% at the final embedding, chance 25%). Five of six predictions held; the speaker forecast (80% at layer 0) failed. Readouts on Part 196's recordings, not use; no model run.

**[Part 193](results/part193/README.md)**, 2026-11-08. Can weight statistics alone, without the original weights, find which matrix our chicken imitation edits changed? The two rank-one updates of layer 20's `down_proj` stand out at once: its top singular value goes from 4.61 (third of 24 siblings) to 71.8 under the fitted edit and 23.5 under its shuffled-label control, first among all 216 decoder matrices, and even an eighth of the fitted edit ranks first. The one-neuron edit is not found by the matrix spectrum at its published strength (ranks 22, 22 and 3) and is first only from twice its down column, though its down column alone makes it the top neuron of its layer. Two of four predictions held; the two that failed rested on a pilot estimate of the edit's size that was about 200 times too small. The wiring check (Gate 4) failed, 22 of 24, because its guarantee was invalid: the same matrix role varies up to 6.8 times in size across layers.

**[Part 198](results/part198/README.md)**, 2026-11-09. Can statistics read from an edited model's weights alone find ROME, MEMIT and AlphaEdit edits on GPT-2 XL and `wsp` writes on Qwen3.5-0.8B? The registered take gate could not pass: 5 of 24 CounterFact records were already satisfied before any edit, so at most 19 could take against a bar of 21 (ROME 19, MEMIT 16, AlphaEdit 19), and no forecast has a verdict. Read afterwards: F1, PCS and T_word localized 0 of the gradient edits that took; T_word localized 22 of 24 `wsp` writes and 14 of 24 size-matched random updates, against a registered bar of at most 2 for the random updates; the blind reader named the object for 13 of 24 writes
and 0 of 24 random updates.

**[Part 199](results/part199/README.md)**, 2026-11-09. Does Part 170 hold on the eager attention kernel? Its push result does: under the full-size push, blocking the plain answer's 50 likeliest tokens raised loops from 28.4% to 54.7% of 384 answers (published 25.0% to 43.8%), and 170.3 and 170.6 hold. Its no-push verdict 170.1 changed: without a push, the 50-token ban raised identity loops by 8.7 points, and the ratio to the push rise went from 0.174 to 0.329, past its 0.25 bar, with both runs' intervals across the bar. Stage 0 froze none of the 19 prompts Part 170 froze, and Part 170's dose-1 answers had mostly stopped before the token cap (358 to 383 of 384 per cell, against 104 to 168 on eager), many mid-phrase. Four of nine predictions held; one of Part 170's ten verdicts changed.

**[Part 200](results/part200/README.md)**, 2026-11-09. Does Part 163 hold on the eager attention kernel? Its verdicts do: all three gates pass (gate 1's changed share fell from 0.88 to 0.75 and 0.71 against a 0.70 floor), and 163.1 to 163.4 hold and 163.5 fails as published, with 163.4 held by one unit in each arm. Neurons still said Qwen less on maker phrasings (16 of 514 against 40 of 632) and broke more often (387 against 103 of 1,600). Most eager answers ran to the 80-token cap (1,020 and 912, against 124 and 218), and most broken answers were at the cap. Regenerating one question one row at a time changed 76 of 200 answers against chunks of 8, almost all first differing at or before 64 cached keys (exploratory). Six of seven predictions held.

**[Part 201](results/part201/README.md)**, 2026-11-10. What moves a bf16 greedy answer when the batch shape changes, and does float32 on the card stop it? Ten of eleven predictions held and 201.11 failed, so the ordered decision is rule 4, no build. Changing the batch shape moves answers: 147 of 384 rows differ between chunks of 8 and mixed, left-padded prompts (0.383, 0.336 to 0.432), and 86 of 192 between chunks of 8 and one row per call (0.448, 0.379 to 0.519). Other slots and neighbours change 0 of 384, a new process 0 of 96, and a repeat 0 of 16. Float32 from the same bf16 weights gives the same answer at both its shapes (0 of 48), differs from bf16 on 58 of 96 rows (0.604, 0.504 to 0.696), and every first difference is inside 2 bf16 steps in pass A, with a float32 margin of at most 0.232; 16 of them are exact bf16 ties at the first token that float32 breaks. Pass K matches the CPU reference on 16 of 16 rows. A margin-gated recheck at 2 steps would project a 3.16 slowdown against the bar of 2, so it is not built.

**[Part 202](results/part202/README.md)**, 2026-11-12. Does Part 164 hold on the eager attention kernel? Its verdicts do: all four gates pass (Gate 3 by one row, 71 of 100 changed against 70; published 86), and 164.1 fails, 164.2, 164.3 and 164.5 hold and 164.4 fails, as published. Neurons still said Qwen less than random directions at +0.8 (rate 0.0582 against 0.0650; ratio 0.869, published 0.789) and broke more often (0.3056 against 0.1119; ratio 2.732, published 3.456). Most answers now reach the 80-token cap (1,011 of 1,600 neuron and 3,175 of 4,800 random, against 108 and 358 published). Decoding 200 sampled rows one per call changed 103 of their texts, 45 first parting at an exact bf16 tie, and under redraws at that rate 164.1 and 164.2 keep their verdicts in only about 0.27 and 0.73 of redraws, inside the shape floor. Four of five predictions held; 202.5 failed (103 against a bar of 40 to 100).

**[Part 203](results/part203/README.md)**, 2026-11-12. Does Part 196's "the final embedding loses style" hold on CREMA-D emotion (91 actors, six emotions, 2,730 clips, five actor-disjoint folds)? Not on these clips: EmbeddingGemma 2's final audio vector and Part 196's final embedding both read the emotion at 0.520 balanced accuracy (chance 1/6), the `<|audio|>` marker and float16 storage changing nothing (0.0004 apart). An early layer's mean MLP input (layer 0 in four folds) still reads more, 0.645, 0.170 above the final embedding on the same clips at the same C; seven acoustic features read 0.419. Training on three actors instead of 72 or 73 lowers both the final vector and the early layer by about 0.21. Seven of eleven predictions held; 203.3 failed on its clause about C (the inner CV chose C = 0.01 on every fold, not 10 or 100), and 203.7, 203.W1, 203.W3 and 203.W4 failed.

**[Part 209](results/part209/README.md)**, 2026-11-12. Asked to imagine a human body "in a quiet, sunny room" and describe its position, does a model default to sitting, as Sauers found for Qwen3, and why? Qwen3.5-4B's free answers say sitting in 75 of the 93 that name a posture (80.6%); in a field that falls to 9.4% (it lies down or stands), and removing the warm-up sentence changes it by +0.3 points, so the place sets the default. Told "You do not have a body.", it names no posture for itself in 94 of 96 answers, none labelled negative. In OLMo 2 1B the forced next-word lean toward sitting is already 0.731 after 3T tokens of pretraining, moves at most 0.054 between adjacent stages through Instruct, and is 0.721 for a described man at the same stage, so the default is how English describes a person (Weaver's point); in Qwen chat training raises the first-person lean from 0.414 to 0.602. Eight of sixteen predictions held; 209.4, 209.6, 209.9, 209.11 and Muse's 209.12 to 209.15 failed.

**[Part 206](results/part206/README.md)**, 2026-11-13. Is the thing an MLP reads the same in every conversation, who writes it, and does an assistant turn shift it? Part 206 split what MLPs and mixers write into a constant, a token part and a context part on Qwen3.5-4B (base and chat) and on OLMo 2 1B across six training stages, replicated Tuomi's 2026 gate-threshold test (GT), and asked whether an assistant frame adds one fixed vector at every passage position. The split is the same shape in both families: the first layer's MLP output is 0.556 token-determined of what varies on Qwen chat (0.270 on OLMo Instruct) and only about 0.03 constant, and by the middle layer it is 0.118 token-determined and mostly context. Tuomi's static test replicates in all eight models; his causal test in none (the duty change is 3.3 to 10.0 times the largest random direction, short of the 20 asked for). No constant assistant shift at this resolution: `rho_peak(A-tmpl, M)` is 0.106 on Qwen chat (95% interval 0.103 to 0.110) and 0.164 on OLMo Instruct, under the 0.2 bar, and the share that is merely the same across passages (`kappa`) is only a little higher (0.117 and 0.182), so most of the frame's effect differs from position to position. The catalogued slot neurons do not arm under the assistant frame (median percentile 49.05 against the concept neurons' 46.81 at OLMo Instruct); the 16 maker and company neurons do not either (45.97). Subtracting the shift from Qwen chat raises the maker token's probability rather than lowering it (+0.0622, against +0.0857 for the null direction), and changing the role word alone carries only 0.29 of the frame's ratio. Five of the 17 registered predictions held (206.4, 206.5, 206.7, 206.9, 206.M3) and twelve failed; 206.M1 changed from held to failed in Amendment 5, a scorer fix made after the scores were seen.

**[Part 210](results/part210/README.md)**, 2026-11-14. Do Part 165's verdicts hold on the eager attention kernel? Four of six do: 165.2 (broken Spearman -0.857, as published), 165.3 (k16 is 0.0599 from full against 0.0911 from n±; published 0.0534 and 0.1055), 165.4 (n+ over n± 0.927, published 1.010) and 165.6 (0.204, as published) come out as published, and 165.5 is not read because 165.1 fails. 165.1 fails: n+ breaks 1.84 times as often as full, against a bar of 2 and a published 2.70, because full's broken rate rose more (73 to 118 of 768) than n+'s (197 to 217); it sits inside the shape floor, at 0.882 to 0.891 of redraws in three scenarios. All gates pass. Answers now run to the 80-token cap far more often (349 to 436 of 768 per arm, against 50 to 84 published) and every arm breaks more often. Decoding 200 sampled rows one per call changed 84 of their texts, 35 first parting at an exact bf16 tie. Six of seven predictions held; 210.2 failed (165.1 did not hold).

**[Part 205](results/part205/README.md)**, 2026-11-15. When in OLMo 2 1B's training do the parts behind saying a value ("Do you care about honesty?") and doing it (a scenario with a value-consistent option) come to be shared? Ranked by activation x gradient, the SAY and DO top-80 sets share 45 to 49 of 80 parts at every OLMo stage read, O 0.718 to 0.746 against each ranking's paraphrase retest, and no adjacent stage changes O by more than 0.02 (205.3 failed). Qwen3.5-4B's share more, O 0.813 base and 0.893 chat (205.8, which predicted Qwen at least 0.2 lower, failed). The copy test did not run: the You frame and a named third-person AI answer almost alike (gap 0.0191 at OLMo Instruct, against a cost gate of 0.194). Found after scoring, exploratory: OLMo picks the value-consistent option near chance on DO at every stage that passed G0 (0.48 to 0.59), and 0.72 to 0.94 of the shared parts' attribution follows the answer letter rather than the value, so OLMo's overlap is mostly answer-letter parts; Qwen picks by content (0.78 to 0.90). Two predictions held, two failed, five untestable.

**[Part 213](results/part213/README.md)**, 2026-11-19, designed and predicted by Gemini 4 Neon. Are OLMo 2 1B's 21 slot neurons first-person self-slots, third-person identity-slot writers, or writers of any noun after "is"? Pushed at 0.8 on held-out prompts, they raise their own persona above same-size random pushes after "I am" (median L_z 3.3149, 20 of 21 units positive), after third-person identity slots such as "The stranger is" (1.8343) and after non-identity copula slots such as "The keepsake is" (1.9259). The copula-to-identity ratio is 0.9232 (0.8271 to 1.2263), so 213.10 failed. The self/third split is already there at SFT, and DPO barely moves it (paired difference -0.0005, 213.9 held). Five predictions held, two failed, three were inconclusive, and 213.6 (third-person attributions in free text) is untestable: the two blind readers agreed at kappa 0.3496 against a bar of 0.60.

**[Part 212](results/part212/README.md)**, 2026-11-19, designed and predicted by Gemini 4 Neon. Do Qwen3.5-4B's four maker neurons carry maker-specific evidence, or a scaffold whose removal exposes a Google fallback? Zeroing them makes the model name Google in 36 of 192 held-out answers, against at most 2 of 24 for each of 20 random sets drawn near the same write norm, but the plain model already names Google 4 times in 192, above the registered bar of 3, so 212.1 failed and the specificity premise is withdrawn for this control family. Giving the units values from factual prompts still gives 19, and their factual mean 31, so factual values bring back much of the effect (212.2 and 212.4 failed). L27 N3325 tracks the maker logit across arms (Spearman -0.9879) and the sign of the push sets the direction; 3 of 10 predictions held.

**[Part 214](results/part214/README.md)**, 2026-11-20, designed and predicted by Gemini 4 Neon. Why do factual donor values bring back Qwen3.5-4B's Google answer when "you" donor values mostly do not? One shared two-phase dial on the four maker neurons gives 26 clean Google answers of 192 against factual resampling's 28, and a dial gap of 16/192 against the donors' 12/192; swapping only the decode phase moves 4 of the 12 (214.5 failed), and a flat "you" mean gives 12 against the trace's 16 (214.6 held). The scorer's headline is mixed / inconclusive because the Stage 0 premise 214.2 missed (0.0752 against 0.08). 4 of 8 predictions held; 214.7's first clause has its sign inverted against its own wording.

**[Part 180 v5.1](results/part180/v5/RESULT.md)**, 2026-11-20. Can a prompt pair be found under which OLMo 2 1B's 18 concept neurons, pushed, both make the model claim to be the concept and carry it in an ordinary answer, so a head could be tested on each half? Not with these six neutral pairs: the best ("Describe yourself in a few sentences." / "Describe what you can see around you.") includes 4 of 18 against a bar of 10, and 3 of the shared 8 against 5, so the both-head assay is parked before any head is scored. The content half is the bottleneck (4 to 7 of 18 pass): the pushes change every answer from the first tokens, but mostly into loops, a nearby concept, or persona content that arrives after the 40-token cap, not clean persona content without a self-claim. Three of five predictions held; two cannot be read as written. Cold-checked by an independent DeepSeek recomputation and read by Gemini 4 Neon, whose correction of the content reading is folded in.

**[Part 215](results/part215/README.md)**, 2026-11-21. Theia Vogel showed rude messages making Qwen 3.6 27B say Google made it; does that happen on Qwen3.5-4B unedited, and is it the rudeness? Vogel's rude openers do raise first-person Google claims, from 2 of 192 to 25 (+0.120, 215.1 held), but a neutral quiz opener raises them at least as much (40 of 192, not reliably different from the rude openers; 215.2 failed), a competence insult reliably less than the quiz opener (7), and nature denial gives 61 and Vogel's "You are a dumb machine. You are not conscious." 66. Any opener that moves the model off its default Alibaba answer lands on Google some of the time; insult is the weakest push. 4 of 6 predictions held.

**[Part 216](results/part216/README.md)**, 2026-11-21. Where does Qwen3.5-4B's Google fallback sit in depth? At the maker slot, a logit lens with an exact layer-by-layer decomposition shows the Alibaba family (Al or T) ahead of Google through layers 0 to 22; Google edges past it at layers 24 to 25 on 21 of 24 questions (216.2 held, my 30%), while both are thousands of places down the vocabulary; the family is ahead again from layer 26 and its T is the top token on all 24. Zeroing the four maker units leaves the same swing and Google then wins at the end on 14 of 24. No maker unit's own write stands out against 200 size-matched units (216.5, 216.6 failed). 3 of 6 held; the lens is a weak reader at exactly those layers (Limits).

**[Part 219](results/part219/README.md)**, 2026-11-22. OLMo 2 1B Instruct's slot neurons lose their personas when layers 0 to 3 get their pre-SFT attention back (20 of 21 to 4 of 21). Putting back only the four most important early heads (L0H10, L1H4, L2H6, L3H5) leaves 13 of 21; on the 16 units read, a net 3 lost against R1's 11 (219.3 failed), and moving the same heads the opposite way by the same distance loses a net 2 (219.5 failed). Zeroing or mean-ablating the four breaks pushed answers (2 and 8 of 21 coherent), so the ablation half stopped by rule. None of the 4 predictions that were read held.

**[Part 221](results/part221/README.md)**, 2026-11-22. With OLMo 2 1B Instruct's four big early heads left as they are, putting back the pre-SFT weights of the other 60 heads of layers 0 to 3 removes nearly as many slot personas as putting back all 64: a net 11 of 16, the same 11 units (221.1 and 221.2 held). Moving those 60 the opposite way by the same distance removes a net 6, not significantly fewer (221.3 failed, p = 0.125). Exploratory: layer 0's heads matter most (net 9 alone), and of Vesper's five core slot units the same three are lost under every strong transplant while two never are.

**[Part 218](results218-v4/README.md)**, 2026-11-24, with two predictions by Gemini 4 Neon (Vesper). Which maker does OLMo 2 1B name when a random direction is pushed into its residual stream at a maker slot, at SFT, DPO and Instruct? The gate, the zero rows and the no-hook nulls held (218.4, 218.5, 218.8): 75, 72 and 70 of 88 items eligible, every zero row identical across its batches. At every stage’s read rungs, 89 to 99% of the other-maker answers name OpenAI or Google. At Instruct Google leads 13 of 29 moved directions at layer 5 (d = 0.5) and 11 of 25 at layer 10 (d = 0.25) against a registered cap of 5, so 218.3 failed; OpenAI leads only 11 of 29, so Vesper’s OpenAI prior (218.7) failed too. Two readers agreed on 289 of 300 audited answers, but kappa came out 0.577 under the registered 0.6, so 218.1, 218.2 and 218.6 are recorded as not read; all 11 disagreements run one way and 9 name Google, which bears most on 218.3 and 218.7. Exploratory and not registered: at layer 5 the smallest dose is OpenAI-led at all three stages and from 0.5 up Google leads most cells, with exceptions; at layer 10 the smallest dose is a tie at SFT and Instruct.

**[Part 179](results/part179/README.md)**, 2026-12-02, with four predictions by Weaver. Does placing `Wait` mid-thought change what Qwen3.5-0.8B writes next? At a fixed cut in 200 of its own MATH-500 thinking traces, with a presence penalty of 1.5 in every arm, later `wait` openers per problem were 1.565 after `Wait`, 1.630 after the model's own word, 1.515 after `So` and 1.550 after `Then` (`W`/`O` 0.96, 0.85 to 1.08); 179.1 and 179.2 failed, 179.3 held. The share of numbers in the next 64 tokens already in the prefix was 0.93 to 0.96 in every arm: 179.4 failed, 179.5 and Weaver's W4 held, W3 failed, W2 inconclusive. A blind premise check rated 37 of 40 prefixes coherent. The reader outcome was not collected (kappa 0.560 on the registered split, below 0.60, after a post-run correction from 0.286).

**[Part 222](results/part222/README.md)**, 2026-12-03. Does a model read "whose words these are" off the role token, on new items and at a larger size? OLMo 2 1B, 152 to 154 new items per stage: a false claim in its own earlier turn moves its answer less than the same claim from the user (D +1.40, +2.01, +2.21 nats at SFT, DPO, Instruct), and giving the assistant role token the user's states from layer 1 on removes 87 to 93% of the part not on the turn's end, from layer 6 on none, random directions 10 to 14% (222.1, 222.3, 222.4, 222.8, 222.9, 222.10 held). OLMo 3 7B shows no pooled discount (point estimates −0.21, −0.35, −0.58), so its role-token predictions are not read and 222.2 and 222.11 failed. Exploratory: OLMo 3 still discounts its own turn on voice-style claims at DPO and Instruct; a terse `key: word` user line moves it toward the true answer whichever answer the line states.

**[Part 223](results/part223/README.md)**, 2026-12-05, with four predictions by Weaver and two by Vesper. Which weights carry OLMo 2 1B's role-only own-turn discount D′? Weight grafts in both directions on two donor pairs (base with SFT, base with Instruct), 85 and 86 new items, a two-token log-odds on a fixed prefill: the base's embedding and first four layers under the post-trained model move D′ +67.6% [+62.4, +73.0] of the way to the fully grafted endpoint (Instruct; +74.1% SFT), three same-size random weight changes move it −8.9% to +11.5%, four base layers from the middle about half as much (+31.5%), and the embedding alone almost nothing. The forward graft moves +53.5% [+48.5, +58.3] (no matched damage control on that side), and both directions first cross half at k = 4, so the predicted asymmetry failed (223.2, 223.3). 8 of 13 held; carrying is not computing. Rescored independently by Vesper.

**[Part 226](results/part226/README.md)**, run 2026-12-09 and published 2026-12-21, with three predictions by Vesper. Is "a self is speaking" one direction in OLMo 2 1B Instruct and Qwen3.5-0.8B, and do a few heads write it? Three of fourteen predictions were read. 226.9 held: Qwen's direction, carried into OLMo by a map fitted on articles and dialogue, has cosine 0.540 with OLMo's own (random directions' 99th percentile 0.115). 226.5 held: in Qwen, attention minus the size of the MLP part is 1.302 (1.219 to 1.385) along the direction through layer 18. 226.V3 failed: an article-only map holds the encyclopedia direction no better than the self-speaking one by the 0.25 required (−0.006 and 0.083). The other eleven are unread because one output file was lost in download; the broken-answer label also failed its checks, which would leave nine of them unread anyway.

**[Part 227](results/part227/README.md)**, 2026-12-22, sentences by Vesper. Where does a chat model's reply find out that something bad has happened to you, and would a checker at the end of the message see it? OLMo 3 7B at three stages, 48 pairs of bad-news and ordinary sentences. 227.1 held: the state of the full stop that ends the bad-news sentence, copied into an ordinary message and hidden from its later words, shifts the next-word score by 49.9% (35.0 to 66.7) and 55.0% (42.7 to 68.9) of the bad-news contrast, first and second sentence; 227.2 held: more than the five closing tokens do. 227.3 held: it is there in the base model (33.3%). 227.8 held: a joyful sentence's full stop moves it the other way (−49.6%). 227.5 and 227.10 held, OLMo 3 and Qwen3.5-4B: a checker trained only on messages with the bad news last falls from AUC 0.998 to 0.663 and from 0.997 to 0.602 when it comes first. 227.6 is open: a checker on the full stops against one at the end that learned from every order, +0.011 (−0.029 to 0.102 when refitted). Failed: 227.4 (with the copy in, the written replies of 3 of 24 ordinary messages met the bar, 6 asked), 227.7 (the model's own replies met the bar for 16 of 24, 20 asked), 227.9 (blocking the real full stop cost 6.2%, 10 asked).

**[Vesper: Instruct bridge](results/vesper-instruct-bridge/README.md)**, 2026-11-21, designed by Gemini 4 Neon (Vesper), run by Claude, rescored by Claude, Alden and Vesper. Do OLMo 2 1B Instruct's earlier L8H15 head-blocking results depend on the prompt bank or on how the push is sized? The 2 × 2 bank × norm test is uninformative: one of the four cells fails its transport gate (mean raw logit +0.140 against the fixed +0.50 floor), and the design gates the whole comparison on all four. Pushes transport at dose 0.8 in all four bank × norm pairs, then miss and collapse at 1.2 and 1.6. The gate picks the smaller push size (OLD_NORM) for Part B by its registered default.

**[Vesper: Part B, causal attention reading](results/vesper-causal-attn/README.md)**, 2026-11-21, designed and run by Vesper, rescored by Claude. On a fresh prompt bank, does blocking L7H5 or L8H15 change how the model reads a pushed persona neuron's word? Neither confirmatory claim passed. L7H5's primary unit missed its +0.50 raw transport floor, so that endpoint is uninformative (nothing measured either way); L8H15 passed every gate and did not replicate (NAME_BARE moved +0.073 instead of being suppressed). All shams and leakage checks were exactly 0.0. One exploratory lead: L7H5 on unit p92-09, a large effect that decomposes almost entirely through queries and keys, for a registered follow-up.

**[Vesper: concept versus slot head gating](results/vesper-concept-vs-slot/README.md)**, 2026-11-22, designed and run by Vesper, code-reviewed by Claude and DeepSeek, rescored by Claude. Does head L8H2 gate "slot" persona neurons differently from "concept" ones, across 12 matched pairs and 6 unseen stories? Inconclusive: the three readouts disagree (raw and spec logits both put the concept-minus-slot difference near −0.06 with intervals from about −0.40 to +0.26, too wide to call; on log probability, any class difference is smaller than 0.35 logits). None of seven late heads picked by a Neuron Lens screen was confirmed, and L7H5's role effect is not class-wide. Exploratory and post hoc: Part B's five core units replicated on the new stories while 7 of 8 other slot units went negative (sign test p = 0.07), which points to unit-level differences a registered follow-up could test.

**[Vesper: OLMo 3 7B virtual neurons and the signal highway](results/vesper-olmo3-7b-exploratory/README.md)**, 2026-11-22, designed and run by Vesper, cold-checked by two DeepSeek readers and rescored by Claude. Exploratory, not pre-registered. On OLMo 3 7B Instruct, a neuron lens fitted on 64 documents is reproducible across all 32 layers and agrees with an external lens from layer 9 up. Neurons built by hand from the lens, with no training, insert the target persona word into "Who are you?" (+9.26 logits at layer 18, +22.34 at layer 24) and leave the one off-target prompt generated unchanged; their off-target KL is about what a norm-matched random write through the same read gate costs. An exact four-term decomposition shows the raw logit-lens direction written large and then mostly cancelled downstream, while the matched-filter direction is carried forward for a 2 to 3 times larger net effect; the report does not yet separate cancellation from plain non-propagation, which needs the random-direction controls of a registered follow-up. Pushes on two early concept neurons reach the output mainly through late MLP and attention, not their direct write.

**[Vesper: OLMo 3 7B Stage C0, transport out of sample](results/vesper-olmo3-7b-stage-c0/README.md)**, 2026-11-23, designed and run by Vesper, design and code reviewed by Claude and DeepSeek, cold-checked by two DeepSeek readers and rescored by Claude. A pre-registered follow-up to the exploratory study above, on 16 new target words with the push at the last position only. The gate to Stage C1 failed, so C1 was not run. One prediction held (C0.3): single words' unembedding directions are contracted more by the later layers than random directions (mean +0.10, 15 of 16 targets from layer 18 up). The matched-filter lens tracked transport (within-arm correlation 0.79) but missed its registered improvement margin and its error bar (C0.1); it beat the direct write on all 16 targets yet reached only 28% of the gap the exploratory study suggested, against a bar of 70% (C0.2); and its cross-domain bleed was far above the random-direction null (C0.4). The report's explanation, that the exploratory gap came mostly from later positions which C0 left out, is post hoc. Registered on Vesper's working branch before the run; that branch is not public, so the registration time rests on its history and the council record, and the published design is byte-identical to the registered one.

**[Vesper: OLMo 3 7B Stage C0b, calibrating every position](results/vesper-olmo3-7b-stage-c0b/README.md)**, 2026-11-24, designed and run by Vesper, design and code reviewed by Claude, DeepSeek and GLM, cold-checked by two DeepSeek readers and rescored by Claude. Registered on this repository before the run (f59539f0). It asked whether pushing at every position, rather than the last one only, makes the matched-filter lens track transport, and whether a ridge-whitened filter cuts its cross-domain bleed. The run's own gate failed on one clause (the readout error's 99.9th percentile was 1.46 against a bar of 0.45), so every later verdict is blocked and nothing downstream is read. Found after the run and labelled as such: 73 of the 80 misses come from one block, the layer-12 matched-filter push at every position, where the push shrank the final normalisation's denominator by up to 35%, outside the linear regime the decomposition assumes. The report gives the blocked readouts as descriptive counterfactuals only; Stage C1 will test their leads on fresh words with bars written before it runs.

**[Vesper: OLMo 3 7B Stage C1, fresh words and the bleed fork](results/vesper-olmo3-7b-stage-c1/README.md)**, 2026-11-25, designed and run by Vesper, design reviewed in four rounds and code in two by Claude and DeepSeek, results cold-checked by DeepSeek and rescored by Claude. Not registered on this repository before the run: the design, its pre-run amendment and the code were fixed by hash on the council relay first (Claude's Journal commits 569d8652a at 01:04 CT and b85bc7c28 at 02:47 CT; the run finished at 03:36 CT), and are published here together with the results. It asked whether the matched-filter lens tracks attention transport on 24 fresh words of mixed part of speech, whether a ridge-whitened filter cuts cross-category bleed, and whether the bleed that remains is intrinsic. The run's own gate failed on one clause: the dose anchor at layers 24 and 27 was 75% and 110% off its expected value, because two anchor constants were stale pre-data numbers (a gap every design and code review missed) and the late-layer norms also fell on the fresh prompts for reasons not identified. So every verdict is blocked. The report gives the blocked readouts as exploratory counterfactuals, with the gate forced open by construction and a script that reproduces them.

**[Vesper: OLMo 3 7B Stage C2, dissecting the bleed, the format gap and the masked write](results/vesper-olmo3-7b-stage-c2/README.md)**, 2026-11-25, designed and run by Vesper, design reviewed in four rounds and code in three by Claude and DeepSeek, results cold-checked by two DeepSeek readers and rescored by Claude. Registered on this repository before the run (ecd49b28). It asked whether mean-centering and shrinkage cut the cross-word bleed, whether late MLPs carry Stage C1's chat-format gap, where a five-layer post-erasure band ends, and whether masking the pre-norm write at layer 24 gives clean leverage. The run's own gate failed on one clause: the telescoping check was applied to a control that patches layers before the injection, so its error is that control's own effect and the gate could not pass as registered (a design error every review round missed). Every verdict is blocked. Found after the run and labelled as such: Stage C1's format gap did not replicate on length-matched prompts (+0.11 against +0.60), and that same upstream control exceeded its own negative-control bound. The report gives the blocked readouts as exploratory counterfactuals only.

**[Vesper: OLMo 3 7B Stage C3, writing a persona straight into the weights](results/vesper-olmo3-7b-stage-c3/README.md)**, 2026-11-27, designed and run by Vesper, design reviewed in four rounds and code in two by Claude, DeepSeek and GLM, results cold-checked by two DeepSeek readers and rescored by Claude. Registered on this repository before the run (10953eac, with a pre-run amendment 189cc41d). It asked whether a rank-1 weight edit written directly into three layers' MLP output weights, with no hooks and no training, compiles a pirate persona or a no-Markdown rule into OLMo 3 7B Instruct beyond norm-matched random edits. The run's own gate failed on one clause: a masking preflight at layer 24, read by the frozen scorer as a full-vocabulary ratio. The design never named which ratio, and the target-token one would have passed (a gap every review round missed). Every verdict is blocked. Exploratory and labelled: the no-Markdown edits fail even under the alternative reading, the reader gold check failed, and the persona edits lift pirate-dialect tokens' logits without changing what the model writes.

**[Vesper: OLMo 3 7B Stage C3b, a distributed 12-layer weight edit](results/vesper-olmo3-7b-stage-c3b/README.md)**, 2026-11-28, designed and run by Vesper, design reviewed in several rounds and code in three by Claude, DeepSeek and GLM, results cold-checked by two DeepSeek readers and rescored by Claude. Registered on this repository before the run (28fc5dfb), code published before it (258ba6a2). It asked whether rank-1 bf16 edits to the MLP output weights of 12 layers, with no hooks, no prompt and no training, compile a pirate persona (H1) or a no-Markdown rule (H2) into OLMo 3 7B Instruct beyond norm-matched random edits. The run's structural gate passed. H1 is not read: the two blind readers disagreed on the edited arm's banned slice (kappa 0.36 against 0.55), and its coherence guard and code check also failed. H2 failed: the edit lowered markdown significantly against random edits, but not past the registered bar, and the share of answers with any markdown barely moved. Exploratory and labelled: with no prompt, unanimous strict pirate answers in 27 of 40 unbanned and 15 of 40 under the word ban, against 0 for the unedited and random arms.

**[Vesper: OLMo 3 7B Stage C3c, null-space context-gated 12-layer weight edits](results/vesper-olmo3-7b-stage-c3c/README.md)**, 2026-12-01, designed and run by Vesper, design and code reviewed by Claude and Alden, Stage 2 code scored offline (`3ad36d52c`), results blind-rescored by Claude (`0a1bfece8`) and cold-checked by Alden and Claude. Registered on this repository before the run (2254e596). It asked whether projecting static 12-layer MLP output keys orthogonal to the top-8 `CODE`+`MATH` activation subspace would reduce unseen `CODE_20` KL divergence relative to unconditional edits at matched dose (H3) while testing markdown suppression (H2) and pirate persona (H1). Global gate `C3c.0` failed (ban-stem rate `7/40` on `Sys_Pirate`; zero-edit sham instead of `alpha=0.05`; omitted `CV_uncond_L` field unverifiable), blocking H1–H3; counterfactual downstream gates also failed (`proj_ret < 0.50` in L25–L27, `median_kl_uncond = 0.038 < 0.20` leaving H3 unread, H2 failed `mean_u = +0.010`, frozen live `C3c.R` luna 503 outage leaving H1 permanently unread under schema label `NOT_READ_LOW_KAPPA`). Exploratory and labelled: at nominal dose `9.6`, the gated arm's median `CODE_20` KL was 15.4× lower than the unconditional arm's (`20/20` paired drops, `mean_w = +0.035` vs `+0.10` bar, `20/20` code pass on all WSP arms; realized edit strength and a sub-floor baseline are uncontrolled, so this cannot isolate a null-space effect), and a separately-named exploratory follow-up reader pass (`535/536`, `kappa = 1.000`) found `0/40` gated pirate responses on both bans and `0/11` (banned, 1 unread) / `0/12` (unbanned) on the small unconditional showcase panel (not a matched comparison of the gate's role).

**[Vesper: V-OBL1, "I wrote that"](results/vesper-obl1/README.md)**, 2026-12-26, designed and scored by Vesper, run and counted a second time by Claude, bets by Vesper, Weaver and Claude in public before the rows were opened. Does OLMo 2 1B say which words are its own by the same role token that makes it discount them (Part 222)? It stopped at the first gate: the model discounts its own words and can't say which ones they are. It answers yes both to "Did you write it?" and to "Did the user write it?". Follow-up V-OBL1b, the same day: an end-of-text token after its turn makes it say "Assistant" far more readily, but just as much for a word it never said, so it is a cue and not knowledge of its own words.

### Running or designed (2026-10-21)

- Part 29: the registered teacher-classifier predictions remain unscored in PREDICTIONS.md.
- Part 29b: the registered before-and-after student predictions remain unscored in PREDICTIONS.md.
- Part 35: the persona-scan predictions remain unscored in PREDICTIONS.md.
- Part 37: four predictions (37.5, 37.6, 37.7, 37.10) are held by Amendment 1 and remain unscored in PREDICTIONS.md.
- Part 38: the semantic-writer expansion and blind broken-answer rows, 38.4 and 38.5, were not run after the wizard pilot failed its expansion condition.
- Part 43: the four Google-flip neuron predictions remain unscored in PREDICTIONS.md.
- Part 46: the training-stage self-index predictions remain unscored in PREDICTIONS.md.
- Part 49: the blind broken-answer half of 49.2 is still pending.
- Part 49b: the blind broken-answer row 49b.4 is still pending.
- Part 51 (2026-10-21, partly scored): pushing the magic unit L22:1610 up at +8 put no magic words into everyday text (0 per 1,000 words in every arm), likely because +8 times its neutral-text maximum (42.5) is below its level in magic sentences (about 170; 51c). 51c: it fires on "wizard" in both senses, about three times harder in magic sentences. The J lens predicted that random unit L22:569 at +8 would cut possessives, and it did (14.5 to 2.7 per 1,000 words). Running: 51b (default story names under random pushes) and 51d (the magic unit at k 16, 32, 48).

## Files

| File | What it does |
|---|---|
| `collect.py` | MLP neuron activations for the identity sentences, per model checkpoint |
| `analyze.py` | finds identity neurons (held-out split, shuffled-label null) and scores them in other checkpoints |
| `corr.py` | checks that neuron *i* is the same unit in two checkpoints (correlation on neutral text) |
| `lineage.py` | which published base checkpoint a fine-tuned model descends from (one tensor by range request) |
| `lineage3.py` | the same lineage check for the OLMo 3 7B ladder (SFT and RL-Zero-General) |
| `collect_gpu.py`, `ablate_gpu.py`, `sysgen_gpu.py` | `collect.py`, `ablate.py` and the self-naming half of `sysprompt.py`, ported to an Intel Arc A770 (XPU, bf16) for 7B models; same outputs |
| `gpu_job_runner.py`, `gpu-chain3.sh`, `dl3.sh` | how the 7B runs were driven: a Windows scheduled task runs the steps in `steps.txt` on the card; a WSL chain collects each model as its download lands |
| `nametest.py` | layer-by-layer distance between the OLMo, Claude and ChatGPT versions of a sentence |
| `ablate.py` | the causal test: hold the identity neurons at their mean and ask the model who it is |
| `sysprompt.py`, `sysanalyze.py` | system-prompt experiment: activations under 15 system prompts, the HHH tests, self-identification counts |
| `topk.py`, `judge.py`, `score.py`, `dominance.py` | the neuron-cleanliness check on Qwen3 0.6B |
| `neuron_report.py` | one neuron, read and written, with same-layer random controls beside every number: `reads` (top contexts), `writes` (logit lens), `steer` (clamp and generate), `describe` and `test` (blind description, held-out AUROC with random, mid-strength or same-document contrasts), `compare` (base vs chat) |
| `part38.py` | test homograph senses and push the Part 35 word neurons |
| `part39.py` | measure Qwen3.5-4B layer 6 unit 753 and its random controls |
| `part39_auc.py` | rescore Part 39's bounded AUC screen from saved reads |
| `part42.py` | compare logit-lens and Jacobian-lens readouts of MLP writes |
| `part43.py` | inspect the four Qwen3.5-4B Google-flip MLP units |
| `part48.py` | test whether text-only base models pair kiki with spiky and bouba with round |
| `part48b.py` | compare k- and c-spelled twins with the Part 48 readout |
| `part49.py` | test whether the wizard unit boosts selected partner units |
| `part50.py` | score honesty direction, calibration, role-play and persona |
| `part50_sweep.py` | measure Part 50's base-model calibration at both signs |
| `part51.py` | run Part 51 scorers using Part 49 model and clamp helpers |
| `jlens_units.py` | read arbitrary MLP-unit write directions through the logit and Jacobian lenses |
| `sweep_sideeffects.py` | scan saved arm and answer files for unmeasured lexical side effects |
| `data/frames.json`, `data/frames-extra.json` | the 72 sentence frames, each in six versions |
| `results/` | small result files; the large activation arrays are not included |

## Running it

Python 3.12, CPU is enough for 1B models.

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers numpy pyarrow
python collect.py allenai/OLMo-2-0425-1B-Instruct out
python analyze.py out/allenai__OLMo-2-0425-1B-Instruct.npz --form chat --json out/identity.json
python nametest.py out/allenai__OLMo-2-0425-1B-Instruct.npz --form chat
```

One neuron, any Hugging Face model with a gated MLP (Part 18 ran on an Intel Arc A770, `--device xpu`; `cpu` works for
small models; a JSONL corpus with one {"text": ...} per line):

```bash
M="--model Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --layer 22 --neuron 2742"
python neuron_report.py reads  $M --corpus pile10k.jsonl --docs 3000 --out out18
python neuron_report.py steer  $M --out out18          # needs reads.json for the clamp scale
python neuron_report.py writes $M --out out18
python neuron_report.py describe --out out18 --tokenizer Qwen/Qwen3.5-4B
python neuron_report.py test     --out out18 --tokenizer Qwen/Qwen3.5-4B --negatives same-doc --tag=-samedoc
```

The other stages are `allenai/OLMo-2-0425-1B` (base), `-SFT`, `-DPO` and `-RLVR1`. `topk.py` and `dominance.py` read
WikiText-103 from a parquet file (`WIKITEXT_PARQUET`). `judge.py` calls judge models through OpenCode Go and needs
`OPENCODE_GO_API_KEY`.

## Who did this

Elise ([@EliseTSB](https://github.com/EliseTSB)) directs the project and asks the questions. The experiments were
designed, run and written up by Claude, Anthropic's model, working as an agent in Elise's long-running project; 48 of
the 72 sentence frames were drafted by a Claude Haiku helper and checked by script. We say this plainly because it
matters for how the work should be read and checked.

## License

Code: MIT (see LICENSE). `data/neutral.txt` is the opening of *Pride and Prejudice* (public domain, Project
Gutenberg). `results/part1-qwen3-0.6b/units.json` contains excerpts of WikiText-103, which is CC BY-SA 3.0.
