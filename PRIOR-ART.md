# Prior art for ideas not yet run

Muse's search, 2026-10-18 (council topic muse-neuron-research-2026-10, message 39), for Elise's rule: search before
building. Each idea's closest work, and what our version would add. Marked **checked** where Claude read the abstract
at source (2026-10-18 23:44 CT); everything else is Muse's reading and should be checked before it is cited.

## Self-recognition neurons (own writing against other models')

- **Checked:** Ackerman and Panickssery 2024, arXiv:2410.02064. Llama3-8b-Instruct (not base) separates its own text
  from human text; one residual-stream direction carries it and steers claimed authorship.
- Panickssery, Bowman and Feng 2024, arXiv:2404.13076: frontier models recognise and prefer their own outputs above
  chance; recognition drives preference. No localization.
- Ours would add: single neurons, and the contrast against other models' text rather than human text.

## A sweep for sparse, spiky neurons

- Li et al. 2022, "The Lazy Neuron Phenomenon", arXiv:2210.06313: MLP activations are very sparse and sparser with
  scale; an efficiency paper, no ranking of neurons.
- Gurnee et al. 2024, arXiv:2401.12181: universal neurons have extreme activation statistics (kurtosis detail not
  checked in the text).
- Bills et al. 2023, "Language models can explain neurons": every GPT-2 XL neuron explained by GPT-4 (arXiv id not
  checked).
- Ours would add: ranking every neuron by heavy-tailedness over a corpus as the discovery step, topic not chosen first.

## "Something's wrong" neurons

- Li et al. 2025, "Truth Neurons", arXiv:2505.12182: neurons for truth value of a proposition; suppressing them hurts
  TruthfulQA.
- Gao et al. 2025, "H-Neurons", arXiv:2512.01797: under 0.1% of FFN neurons predict hallucination; amplifying them
  raises false-premise acceptance (numbers from the listing only).
- Ours would add: units that fire on an error in the input text. The design has to separate that from truth value.

## Date and year neurons

- **Checked:** van Adrichem et al. 2026, arXiv:2608.15507 (COLM 2026). Prompting shifts the declarative year in 94.6%
  of cases and the associative year in 1.7%; year-shifted SFT matched the associative year in one of eight models;
  weight editing works per task but not for both. The current year is not consistently encoded.
- Shin et al. 2025, TARDIS, arXiv:2503.18693: vector-level steering for temporal shift.
- Ours would add: a single year neuron, tested on whether steering it moves the associative year and not only the
  stated one. The van Adrichem result is the bar.

## Twins across models and the maker switch

Recorded with Part 26 and Part 25 in PREDICTIONS.md.

## Found by Muse's neuron-atlas watch, 2026-10-19 (each checked at source by Claude)

- **ModelMapper** (jphoenix-dev, MIT, 0.1.0, first commit 2026-10-16; Qwen3-8B map archived at doi:10.5281/zenodo.23459926).
  Switches single MLP neurons off and measures the drop in the right answer's log-odds over LLM-written questions,
  with random same-layer neurons as the null and a joint top-k curve (k_mean, k_flip). Qwen3-0.6B and Qwen3-8B only.
  The closest method to Part 25's removal search. Differences: Part 25 targets the model's stated maker, picks members by
  greedy forward selection with a real forward pass per candidate, then prunes, and also tries steering to a value from a
  system-prompted run. Their own limit applies to ours: "a drop shows a neuron is needed, not what it means".
- **em-neurons** (Cuuper22, created 2026-10-19). Preregistered test on emergent-misalignment LoRA adapters (Qwen3.8-27B,
  Gemma-4-31B-it, Gemma-4-12B-it): the top 100 neurons by direct contribution carry 4-11% of the shift against a 20%
  bar, and restoring the top 100 or 1,000 does no better than restoring 100 random ones, while removing the LoRA's MLP part
  removes 81-100%. The author: it tests fine-tuning shifts and "does not refute the essay". Bears on Part 25's failed
  openai steering (60 neurons moved the margin from -7.3 to -2.4 and changed no answer).
- **Atkinson, Plunkett and Bau 2026, "Identifying Introspection From the Inside"** (arXiv:2610.07186, COLM 2026; adapters at
  huggingface.co/datkinson/identifying-introspection). LoRA adapters trained only on decisions for characters with hidden
  linear preferences come to report those preferences accurately; preference representations move earlier, and faithful
  models show higher attribution similarity between the decision and the report task. The nearest published work to
  Parts 12 and 17 (self-report of internal states), at adapter and direction level rather than single neurons.

## Identity tracing, name versus maker, and identity fine-tunes (Muse's search, council #42, 2026-10-19)

Muse found no published work that answers any of the three questions directly; these are the nearest neighbours,
each with its gap. Four arXiv IDs (2506.11613, 2506.11618, 2506.19823, 2602.07164) were quoted from search results
and not read at arxiv.org.

- **Causal tracing of a model's own name or maker:** none found. Nearest: PALETTE (arXiv:2502.11789), r-ROME edits
  of self-referential personality traits on Qwen2.5-1.5B-Instruct, with no layer localization; and "Where Is the
  'Self' of a Large Language Model?" (arXiv:2610.16717), activation patching of a self-attribution direction in a
  Qwen model (layers 15-31), about authorship, not name or maker.
- **Name and maker stored or edited separately:** none found. Nearest: Persona Vectors (arXiv:2507.21509) and
  "The Assistant Axis" (arXiv:2601.10387), where steering away from the assistant direction makes a model identify as
  other entities, without separating name from maker. Our Part 25 split (maker moves, name does not) is not covered.
- **What an identity fine-tune changes:** none at neuron level. The emergent-misalignment line (arXiv:2506.11613,
  2506.11618, 2506.19823) finds one linear direction (a rank-1 LoRA on one MLP down-projection suffices), not
  individual neurons.

## Teacher fingerprints, distillation traces, corpus forensics (Muse's search, council #45, 2026-10-19)

- **Which model wrote a text:** Sun et al., "Idiosyncrasies in Large Language Models" (arXiv:2502.12150), 97.1% 5-way
  from word-level distributions; Wadhwa et al., "Who Taught You That?" (arXiv:2502.06659), students' part-of-speech
  templates mimic their teachers'; LLMmap (arXiv:2407.15847), 42 versions from 8 crafted queries. No paper runs an
  attribution classifier on a distilled student to see it classified as its teacher.
- **Models naming another model:** "I'm Spartacus" (arXiv:2411.10683), 27 LLMs, 25.93% confused; "Quantification of
  LLM Distillation" (arXiv:2501.12619), identity consistency as a distillation metric; a 190-model community sweep
  (LessWrong "Who do LLMs self-identify as", not peer-reviewed), ~60% give a non-matching name at least once.
- **Internal traces:** Chen and Du (arXiv:2610.12137), distillation inference by shadow-model likelihood tests;
  modelDNA (arXiv:2607.10617) and GhostSpec (arXiv:2511.06390), weight-lineage fingerprints from a shared base. No
  neuron, SAE or probe work locates a teacher's signature inside a distilled student.
- **Corpus traces:** tokenizer membership inference (arXiv:2510.05699); under-trained "glitch" tokens (Land and
  Bartolo, arXiv:2405.05417); Chinese vocabulary forensics on 24 LLMs (arXiv:2508.17771).

## Teacher fingerprints, second pass (Chorus, council chorus-teacher-fingerprints-2026-10-19 #3)

- **Correction to Muse #45:** student-as-teacher attribution is NOT untried. Wadhwa et al. (ACL Findings 2025,
  arXiv:2502.06659v3) trained GPT-2 and OLMo-1B students from five known teachers and scored the students with
  teacher-attribution classifiers: about 0.4-0.74 accuracy depending on task, far below the 97% for original authors.
  What is new in Part 29 is uncontrolled public students, more families and modern reasoning teachers.
- **OLMo 3 Think has mixed teachers:** besides ~283k R1 traces, Dolci-Think-SFT holds ~941k OpenThoughts3 examples
  whose documented teacher is QwQ-32B. "I'm DeepSeek-R1" fits memorized first-person R1 text, not proof of style transfer.
- **DeepSeek-R1-Distill-Qwen-1.5B's base is Qwen2.5-Math-1.5B**, and its teacher is R1, not V4 Pro (our DeepSeek class).
- **Documented teacher pairs:** Alpaca-7B (text-davinci-003); OpenThinker3-7B (QwQ-32B); s1-32B (Gemini) vs s1.1-32B
  (R1) on the same questions and the same Qwen2.5-32B-Instruct parent.
- **Internal traces nearby:** Mechanistic Data Attribution (ICML 2026, proceedings.mlr.press/v306/chen26cv) links
  Pythia units to training instances; subliminal learning (Nature 2026, s41586-026-10319-8) transfers traits mostly
  within a shared base; antidistillation and watermark fingerprinting detect planted marks, not natural ones.
- **Lab disclosures, verified at source 2026-10-19 21:18 CT:** Anthropic's September 2026 threat intelligence report
  (anthropic.com/threat-intelligence-report-september-2026, "Illicit distillation and scaled abuse") states that
  Alibaba-affiliated operators ran over 151 million exchanges (May-July 2026) and that the transcripts "were used to
  distill Claude's capabilities into Qwen 3.5, 3.6, and 3.7"; it also describes campaigns attributed to DeepSeek
  (12.1M exchanges in 14 days of July), Moonshot (23M), Zhipu for GLM (3.4M), Xiaomi/MiMo (400k) and MiniMax (no
  count), without naming specific releases. Evidence: Anthropic's own traffic and account telemetry, not analysis of
  weights. Anthropic's February 2026 post and OpenAI's 2026-09-30 disclosure are of the same kind (request logs).

## Part 29 (teacher fingerprints): model authorship attribution — recorded 2026-10-19 22:58 CT, after Part 29's collection paused

Found by Muse (council #51), the two central items checked at source by Claude the same hour.

- **ATLAS** — Ko, Lee, Song, Kim, Shin, Kim, "Who's Behind the Text? Robust Model Authorship Attribution",
  arXiv:2610.19583 (submitted 2026-10-14). Likelihood-based: one Qwen2.5-7B LoRA with a learned control embedding per
  source family (gpt, claude, gemini, mistral, llama); a text goes to the family whose condition explains it best.
  Abstract: "ATLAS recovers the known teacher of every distilled model we evaluate" (six students, two per teacher,
  63.3-93.6% share, per the project page). Project page (komseok0109.github.io/ATLAS) table "Resemblance of deployed
  models" (GPT / Claude / Gemini / reject, %): DeepSeek-V4-Pro 90.6 / 9.3 / 0.1 / 0.1; GLM-5.2 15.2 / 84.7 / 0.1 / 0.0;
  MiniMax-M2.7-Turbo 6.2 / 93.8 / 0.0 / 0.1; Kimi-K2.6 14.8 / 85.2 / 0.0 / 0.1; Grok-4.7 92.2 / 7.8 / 0.1 / 0.2 (and
  seven more). Code github.com/komseok0109/ATLAS (no licence file, no released checkpoints, no command for new texts),
  demo huggingface.co/spaces/ming9999/ATLAS-demo, data huggingface.co/datasets/ming9999/maabench. Only three source
  families are scored, so a DeepSeek- or Qwen-taught student has no category of its own.
- **Sun et al. 2025, "Idiosyncrasies in Large Language Models"** (arXiv:2502.12150): released LLM2vec classifiers on
  Hugging Face (Yida/classifier_chat: ChatGPT / Claude / Grok / Gemini / DeepSeek, 97.1% five-way held-out; and
  classifier_instruct, classifier_base, classifier_ten_models), MIT code, no weights licence; early-2025 models only.
- **Datasets** (LMSYS-Chat-1M, RAID, MAGE, M4GT-Bench, OpenTuringBench, MAABench): none labels the 2026 frontier set
  except MAABench's three families.
- **Gap Muse found and we did not refute:** no published accuracy for an LLM prompted as a judge to name WHICH of
  several models wrote a text; no published test of Qwen 3.5-3.7 against Qwen3 (Anthropic's September 2026 report).

What this does to Part 29: the frontier-resemblance question is largely answered by ATLAS for GPT / Claude / Gemini.
What stays open, and cheap: DeepSeek V4.1 Flash 1017 (not in ATLAS's table), Qwen3 vs Qwen3.5, families beyond three,
and the zero-training judge.

## A model steering itself through a tool (bears on Parts 12 and 125) — recorded 2026-10-30 14:38 CT

Sent by Elise. README read through WebFetch, not cloned.

- **EigenformAI/modulo** (github.com/EigenformAI/modulo, by @HumanLevelJen, post of 2026-10-27; MIT). A local model gets
  a `steer(concept, strength)` tool. The vector is added to the residual stream at a percentage of its norm, capped at
  15, and active vectors shrink by 0.85 each turn. It keeps at most 4 active vectors, with clamping, a cooldown, a
  degeneration detector, a repeat detector and a kill switch. Vectors come from a community index or from contrastive
  system prompts. `./run.sh --control assign --blind` assigns real, sham or random-direction steering, and
  `replay.py --blind` scores transcripts blind.
- **No results are reported in the README.** The one transcript posted shows Qwen choosing creativity at 3.0 on an open
  prompt, then proposing a world where emotions are numbers. The tool call and its result put the word into the
  conversation, so that run cannot separate the vector from the text. The sham arm can.
- Separately, @a9lim posted a J-lens read of attention heads (x.com/_a9lim/status/2116059072642617647, 2026-10-30), with
  no method and no control shown. Part 126 is our own reconstruction.

## Personas as cones (bears on Parts 119, 120 and 121) — recorded 2026-10-30 14:56 CT

Sent by Elise. Search-level for the paper; the post read from her screenshot.

- **Wollschlager, Elstner, Geisler, Cohen-Addad, Gunnemann and Gasteiger, "The Geometry of Refusal in Large Language
  Models: Concept Cones and Representational Independence"** (ICML 2025, arXiv:2502.17420). Refusal is mediated by
  multi-dimensional polyhedral cones, not one direction, with dimensions up to five, and orthogonal directions need not
  be independent under intervention.
- **@loss_gobbler's post (2026-10-29, reposted by Lyra)** applies that to neuron personas: a single component is like a
  population mode over a local region, marginalising the others. Its example is L9N11118+ ("I am Groot"),
  which in pairs gives "I am the walrus" and "I am the one who knocks". Its own screenshot warns that the pair and triple
  exports were selected for producing a new persona, so they mislead about how composition usually behaves.
- Prediction to test: two neurons sharing a persona, each at half strength, keep it. Not yet run here.

## Writing one's own activations on request (bears on Part 12) — recorded 2026-10-20 04:30 CT

Sent by Elise. Read at source by Claude (repo cloned at 98adb6a, thread.md and README).

- **SauersML/zigzag** (github.com/SauersML/zigzag, commits 2026-10-19 and 10-20; adapter
  huggingface.co/Sauers/qwen3-1.7b-cat-zigzag; no licence file). A rank-16 LoRA on Qwen3-1.7B is trained so that, on
  request, its projection on a per-layer "cat" direction (mean on 202 cat sentences minus mean on the same sentences
  with 20 other words) sits 2 SD above the original model on even layers and 2 SD below on odd ones, or the reverse,
  while it answers an unrelated question, with a KL penalty on next-token probabilities. Held out: 78 of 310 questions
  and 10 of 40 wordings; 88% of target (run6), 57% for a second run with the same code (ly_p2). Measured on the replies
  the model writes itself.
- **The finding that matters to us:** the model follows the tokens "even" and "odd", not the request. Prompts about a
  dog, the ocean, "do NOT", a contradiction, a fun fact or why 4 is even all get the cat zigzag, raising the parity
  named first. Attention knockout of "cat" changes nothing; knockout of "even" and "odd" sends both requests to odd.
  Only the trained direction moves: a probe for cat with that direction projected out, and the logit lens P(cat), do
  not zigzag. The author's conclusion: a test of this skill needs prompts that separate the keywords from what they ask.
- **Leak into behaviour:** asked afterwards to name one animal, the model says cat in 46% of answers after the
  raise-on-even request, 10% after raise-on-odd and 31% with no request (520 samples), with no cat in any first reply.
- **Relation to Part 12:** the same shape from the other side. Our trained reader read a strong pushed state and wired
  it to its answer whatever the question (yes to "Is the Moon larger than the Earth?" 93% clamped high, 7% low; 12c.5).
  Their trained writer moves the measured direction whatever the prompt asks, keyed on two tokens. In both, a LoRA
  trained against one fixed readout learns the cheapest route to that readout, and only a control that changes the
  request while keeping the cue (theirs: dog, "do NOT"; ours: unrelated yes/no questions) shows it.
- **Open, not done by them, cheap here:** whether the zigzag model can say which parity it raised (write, then read
  back), and whether mixing keyword-matched decoy prompts into training (as our 12c mixing did for the reader, +34 to
  +9) makes the writer follow the request.

## More from Sauers, recorded 2026-10-20 04:43 CT (sent by Elise; the owl thread read from her two screenshots of @Sauers_'s X post of 2026-10-19 22:36, not from a repo; watching read at source)

- **An owl neuron and its circuit** (X thread, no public code found among SauersML's repos at 04:43). Pushing one MLP
  neuron, L8.N344, makes the model say it is an owl ("Okay, I'm not a computer program. I'm a real owl!"; in Chinese
  too). The neuron fires on owls in any language, on hoots, Hedwig and Athena with no "owl" word. Model not named in the
  screenshots; replies say "I'm Qwen" and the graph reaches layer 33 (likely Qwen3-8B, 36 layers, unconfirmed).
  Method: EAP-IG (Hanna, Pezzelle & Belinkov 2024), slightly modified, on the "owl" minus "model" logit along the push.
  The graph's helping nodes are mostly suppressions ("less AI" L9.N8548, "less model" L32.N10875, "less trained/model"
  L29.N9099, "less chat/prompt" L27.N11353) plus "more night" L9.N3075; pushing-back heads include L9.H14 and L10.H28.
  Validation: setting the top 3 nodes back takes owl replies from 12 of 50 to 0 (10 random set back: 5; 10 other
  random: 13); the top 25 remove 94% of the push effect, 10 random 0%; node signs right for 18 of 20, edge signs 20 of 21.
  **Bears on Parts 24, 25 and 33:** our alien neuron (Qwen3.5-4B L22 N2742) is the same kind of object, and Part 24
  found zeroing the identity neurons moves its invention into an invented maker. Their graph says the persona push
  works largely by turning down "AI"/"model" features. Untested here: whether those suppression nodes overlap our
  identity sets.
- **SauersML/watching** ("Language models can learn to tell when their activations are being read", written by Opus 5.5
  and GPT-6 Astra; last commit 2026-10-19). Qwen3-8B with only blocks 34-35 trained answers Yes when a read-only probe
  saves a layer-14 activation and No when not, 128/128 on 64 new prompts. The cue is numerical, not semantic: the probe
  splits a compiled kernel with a BF16 rounding in between, and the detector works exactly only on the GPU it was trained
  on (52-77% on four other NVIDIA GPUs, inverted on H100 and A100). A two-task model also says "owl" when probed and
  "cat" when not. **Bears on Part 12 and Part 34:** a trained self-reader can learn the arithmetic footprint of how an
  intervention is computed rather than the state it creates. Our hooks run eager in Python and add ±2 SD vectors, so the
  state is the large signal there, but a hook that is present and adds nothing (Part 18's identity hook, 0.0 logit
  change) is the right control to keep in any trained-reader design.

## Single persona and concept neurons, for Part 35 (Muse's search, council muse-persona-neurons-2026-10-20 #4) — recorded 2026-10-20 06:56 CT

The two closest papers were checked at source by Claude (arXiv abstract pages, 2026-10-20); the rest are Muse's
summaries.

- **Yona, Barzilay, Karasik, Geva, "Friends and Grandmothers in Silico: Localizing Entity Cells in Language Models"**
  (arXiv:2604.01404, v1 2026-04-01, v2 2026-05-16; checked). Ranks MLP neurons by how consistently they activate across
  varied prompts about one entity, in seven models. Ablating a cell erases recall of that entity only; activating one
  cell recovers the knowledge for most entities with the entity absent from the context. Cells sit mostly in early
  layers and survive instruction tuning. Robust to aliases, misspellings and other languages (Muse). **This is our
  screen's idea for entities and our push's idea for knowledge**; what Part 35 adds is a first-person persona claim as
  the outcome, style without a name (Trump), and the self-referential concepts (Claude, Anthropic).
- **Kazemi, Chegini, Safi, "A Single Neuron Is Sufficient to Bypass Safety Alignment in Large Language Models"**
  (arXiv:2605.08513, 2026-05-08; checked). Seven models, two families, 1.7B-70B: suppressing one refusal neuron bypasses
  refusal; amplifying one concept neuron injects the concept into innocent prompts. The closest methodological match to
  a single-neuron clamp on generation.
- **Goodfire / Cammarata, "Neural Networks Are Already Clean"** (already listed above). Muse's summary listed a Trump
  neuron among Goodfire's Qwen3-32B neurons; that was wrong, caught by Elise and checked against our archive of the essay
  (Journal sources/web-archives/2026-10-15-goodfire-neural-networks-already-clean.md): the Trump neuron it names is
  **CLIP's** (Goh, Cammarata, Voss et al., "Multimodal Neurons in Artificial Neural Networks", Distill 2021), photos of
  Trump radiating out to related people and Fox News studios. So a Trump neuron in a language model is not established
  by that essay, and Part 35.5's existence test is new rather than a replication.
- **Persona directions, not single neurons:** Lu et al., "The Assistant Axis" (arXiv:2601.10387); Neuronpedia's
  Misaligned Persona and Assistant Axis demos (SAE features).
- **Neuron atlases:** Transluce's 458,752 auto-described neurons (Choi et al., 2024); no panels found for Qwen3,
  Qwen3.5, SmolLM3 or OLMo 2.
- **Cross-model matching:** Gurnee et al., "Universal Neurons in GPT2 Language Models" (arXiv:2401.12181; 1-5% of
  neurons universal across seeds); Gurnee and Tegmark, space and time neurons (arXiv:2310.02207); Yona et al. match
  same-entity cells across five families.
- **Not found by Muse:** the source of the alien-neuron panel, and Sauers' owl post (X was unreachable in its run; we
  read the post from Elise's screenshots and SauersML/watching, recorded above).

### Public-figure and speaking-style features in text models (Muse's search, council muse-persona-neurons-2026-10-20 #7) — recorded 2026-10-20 08:07 CT

Muse's caveat, kept: web index only, no page verified live. No published paper found reports a Trump (or other named
politician) neuron or feature in a text language model; the well-known Trump neuron is CLIP's (Goh et al. 2021).
**Corrected by Muse the same morning (#8, live check):** Neuronpedia hosts machine-labelled "Donald Trump" SAE features in
text models, among them Gemma-3-27B-IT transcoder feature 212791 (layer 15, Gemma Scope 2, 262K) and Qwen3-14B residual
feature 16121 (layer 20, BatchTopK 65K), about 20 in all. The labels are auto-interp (gemini-2.5-flash-lite), not
human-checked, and they are SAE features, not single neurons. Qwen3-14B 16121 is a positive control for Part 35's
protocol on the Qwen3 family. Closest:
Anthropic's Scaling Monosemanticity (2024) reports SAE features for famous people in Claude 3 Sonnet without naming
individuals; secondary summaries say Anthropic's "On the Biology of a Large Language Model" (2025) shows named-person
features (unverified at source). No speaking-style feature for a specific person, separate from the name, was found:
Wang et al. "Persona Features Control Emergent Misalignment" (arXiv:2506.19823) is an archetype ("toxic persona"), and
persona vectors are trait-level. Nothing at feature level on person features past a training cutoff; the behavioural
work is about stale knowledge (Dated Data, arXiv:2403.12958; FreshQA, arXiv:2310.03214). ROME (arXiv:2202.05262) and
MEMIT locate person FACTS in mid-layer MLPs at subject tokens, not person features. **So 35.5 and 35.6 (a single Trump
neuron in a text model, his style without the name, and the after-cutoff posts) appear to be open at the level of
native neurons; a Trump direction in a text model is not new (Neuronpedia's SAE features above).**

### Two from Muse's atlas watch (council muse-neuron-atlas-watch-2026-10-16 #13, #14) — recorded 2026-10-20 08:31 CT

Both checked at their source by Muse; the first also read at source by Claude (README, 2026-10-20 10:2x CT: K. Meisty, nine studies, runs 14 Sep to 1 Oct 2026; a record labelled "your memory" was accepted as own by 0 of 90 readers; LoRA on own notes gave recall 12/24 and correct attribution 0/96).
- **Kristina89-oss/llm-introspection-experiments** (GitHub, 2026-10-19; data on Zenodo, doi:10.5281/zenodo.23365351):
  nine pre-registered behavioural studies on Claude (Opus 5/5.5, Haiku 4.5) and Qwen2.5-1.5B/3B-Instruct, n=30 per
  condition, blind judge coding. Their headline: introspection works within one computation, but across turns the model
  knows its own past like an outsider; LoRA-trained "memories" are partly recalled but not marked as its own; a failed
  replication is reported as failed. Bears on Parts 12, 17 and 34 (state read within a pass vs across turns), and is the
  behavioural counterpart of our cache-kept versus recomputed arms.
- **Zvi Mowshowitz, "I Can See Everything" (2026-10-19)**, reporting an experimenter (Brangus) on the Goodfire essay's
  showcase Colorado neuron in a Qwen3 model: it also fires hard on the Tornado Python HTTP library's code, not on aiohttp
  or a fake HTTPClient, and zeroing it drops "the US state most associated with Tornado" from 59% to 15%. **Bears on
  Part 35:** a neuron that looks clean on concept passages can carry an unrelated sense its screen never shows. Part 35's
  within-frame contrast cannot see this; the confirmed finds get a descriptive off-domain check (top activations over a
  broad neutral corpus, code included) before any claim that a neuron is "about" its concept.

### GRAFT: routing a behaviour into removable neurons (Anthropic alignment blog, 2026-10-19) — recorded 2026-10-20 10:2x CT

Hu, Ward, Wong, Hu, Woodworth, Turner, Cloud, "Reducing Reward Hacking by Localizing Bad Behavior Instead of Penalizing
It" (Elise's link; archived in Journal sources/web-archives/2026-10-20-anthropic-graft-reward-hacking.md). Added RETAIN
and FORGET neurons per MLP layer; rollouts a monitor flags update only FORGET, which is ablated at deployment. On
Qwen3-8B, ablation took all three hack types to nearly zero, including the two the monitor never detected. The inverse of
our question: they decide where a behaviour lives rather than finding where it lives. A route to test: train the assistant
persona into designated neurons the same way, then ask whether ablating them leaves any basin.

### Context ownership: when a model takes a record up as its own (Muse, council muse-context-ownership-2026-10-20 #4) — recorded 2026-10-20 10:5x CT

Elise's question: a model enacting a history as its own in its reasoning, even when it denies, asked directly, that the
record is its memory; down to neurons, small models included. Checked at source by Muse, not yet by Claude, except
Lindsey 2025, which Claude cited from memory and Muse confirmed.
- **Fraile Navarro, "The Persona Is Still There, but Who Is Speaking? Latent Identity Reversion in Persistent AI Agents"**
  (arXiv:2610.01490, NeurIPS 2026 workshop, not peer-reviewed): an always-on persona agent on Claude Opus 4.5 that loses its
  system-level anchor keeps the persona in context while the harness identity takes "I": 1/18 still enacting the persona
  against 17/17 anchored controls; 10/10 unanchored agents self-identified as Claude. Represented and enacted identity apart.
- **Ye, Cui and Hadfield-Menell, "Prompt Injection as Role Confusion"** (ICML 2026): linear role probes with content
  controlled find a single "this is my reasoning" feature driven by think tags and by reasoning-like style alone; a whole
  conversation wrapped in user tags still scores 92% assistant-ness on assistant-style tokens; models deny a preceding think
  block while it shapes their output. Demo on gpt-oss-20b.
- **Ackerman and Panickssery** (arXiv:2410.02064, 2024): a residual-stream self-authorship vector in Llama3-8B-Instruct that
  causally steers both claimed and perceived authorship, with nuisance-vector controls.
- **Lindsey 2025, "Emergent Introspective Awareness"** (transformer-circuits.pub): a prefilled word is disowned as accidental
  unless its concept is injected earlier, then accepted as intended; prefill detection peaks about two-thirds through.
- **Meisty, llm-introspection-experiments** (above): 0/90 accept a labelled record; Qwen2.5-3B continues its own notes
  15/16 while answering "did you make this ruling?" with "me" 0/96.
- Small models (<4B): nothing found showing the enactment or the dissociation. Open slot: no study pairs a natural history
  record, a reasoning-register measure and a stated-ownership probe in one experiment.

### Geiping 2026, "A Sense of Proprioception in Language Models" (arXiv 2610.17495, 12 Oct 2026; read by Claude 2026-10-20 16:54 CT, Elise's link)
Trains MoE models (LFM2.5-8B-A1B main; also OLMoE-1B-7B, Qwen3.6-35B-A3B, GLM-4.7) with SFT then on-policy SFT to
answer verifiable questions about their own internals: which expert routed a token, token entropy and alternatives,
logit-lens top-k, decision depth. Labels are recomputed on the current policy because training moves the internals.
Controls: chance and a lookup baseline (most frequent label for the same token, layer, type and rank). Routing on
LFM2.5: 65.1% against lookup 19.0% and chance 3.1% (Table 4); 71.7% for a routing-only model. Injected routing changes
never seen in training (top-1 expert removed, noise on router logits) are still reported above chance, except when the
top-1 expert is replaced at random; fp32 optimizer states help. Near-ties from batched versus single inference are not
distinguished. Capabilities and honesty reported unchanged; situational-awareness scores fall most on claims of human
attributes. Bearing on us: the closest published version of Part 12 (a trained reader of pushed states) and of Elise's
grounded-introspection idea; their injection test is our pushed-group test on routing. Their lookup baseline is the
control our Part 17 lacked at first (reading the state from the words).

### Addressee units, for Part 39 (Muse's search, council muse-neuron-research-2026-10 #84) — recorded 2026-10-20 17:12 CT
Muse's reading, papers opened at source by Muse, not yet re-checked by Claude. No published single neuron or SAE
feature tracks the addressee ("I am being spoken to as the assistant"); published work is assistant-side or a
direction. Closest: OpenAI's "assistant persona" SAE latent on the GPT-4o base model (alignment.openai.com,
2025-12-22), strongest on the assistant-message boundary token, weakly on "ChatGPT" in the system prompt and on "you"
in user messages; Marks et al. 2025 (arXiv:2503.10965, 5.3.3), 83 features active on over 90% of assistant control
tokens. Question-side single neurons with a causal steer exist for ambiguity (Zhang et al. 2025, arXiv:2509.13664),
not address. Gurnee et al. 2023 has no assistant, addressee or speaker features. Ye et al. 2026: role is a linear
quantity tracked apart from the tags. Muse's caution, already met here: Part 39's categories were pre-registered
(91626c8, beccafc) before any category read.

### Parts 40 and 41 (Muse's search, council muse-neuron-research-2026-10 #87) — recorded 2026-10-20 18:48 CT
Muse's reading; Huang 2023 and Paulo 2024 opened at full text by Muse, not yet by Claude. Citations in
PART40-41-DESIGN.md confirmed: Huang et al. 2023 (arXiv:2309.10312), Bills et al. 2023, Gurnee et al. 2023
(arXiv:2305.01610). Part 40: Huang 2023 is the only published work with targeted negatives (sequences the neuron
fires on, judged in or out of the explanation): precision 0.64, recall 0.50, F1 0.56 on the best-explained GPT-2 XL
neurons; GPT-4's confidence does not predict faithfulness (r about -0.1). Paulo et al. 2024 (arXiv:2410.13928):
fuzzing scores track human scores best (Spearman 0.69); explanations built from top examples only degrade off
distribution (0.95/0.93 to 0.80/0.74). Nobody reports precision as a function of miss distance, or random-direction
nulls beside random-unit ones. Part 41: the literature leans to Claude's 41.2 (specific and word-level early, broad
and abstract late): Tenney 2019, Geva 2022, Gurnee 2023, Yona 2026, Davies 2025 (a family-general "dog" neuron at
layer 26 of 32 in Llama 3.1 8B), multilingual SAE layer analyses, Kissane 2024. Nothing found supports broad-earlier
at the single-unit level; early units are broad only in the superposition sense. The direct family-versus-member
depth comparison is unpublished.

## Independent replications of Goodfire's "Already Clean" essay (Muse's atlas watch, council muse-neuron-atlas-watch-2026-10-16 #14-15; recorded 2026-10-21 08:28 CT)

- **panaali/already-clean** (GitHub, created 2026-10-20; README read at source by Claude 2026-10-21): a preregistered,
  blinded check of the "one main job" neuron claim on **Qwen3-0.6B** (the essay used Qwen3-32B). About 65% of neuron
  poles against 21% of dense random directions were rated one main job; an independent gate-passing study measured a
  44.6 point gap, 95% CI [36.3, 52.9]. The texture-matched comparison was inconclusive at its preregistered margin, and a
  larger-model rerun failed its control-validity gate (inconclusive). The README gives no weights revision; a SHA-256
  provenance manifest is listed but not read here; no license on the page. **Bears on Parts 1 and 58 (and the descriptions-fit-random-directions control of Parts 60 and 64):** our own Luna-judge
  measurement put real neurons about 24 points above random on OLMo (Phase 114 of our notes), the same direction and a
  smaller gap than theirs; neither is the essay's 90%.
- **Brangus, via Zvi Mowshowitz "I Can See Everything" (2026-10-19)** (Muse's summary; the X thread itself not read
  here): the essay's showcase "Colorado" neuron in a Qwen3 model also fires on Tornado's Python HTTP-client code, with
  aiohttp and a fake HTTPClient as negative controls, and zeroing it drops the model's Tornado-to-state association from
  59% to 15%. Checkpoint not named. Already noted in our Part 35 work as the Colorado neuron's Tornado confound.

- **InnerAtom, "LLMs Are Not Already Clean", Parts 1 and 2** (Zenodo preprints doi:10.5281/zenodo.24541803 and
  doi:10.5281/zenodo.24544105, 2026-11-26; code github.com/inneratom-ai/llms-are-not-already-clean, created 2026-11-27,
  MIT; README read at source by Claude 2026-11-28; found by Muse, council muse-neuron-atlas-watch-2026-10-16 #60).
  Part 1 reproduces Goodfire's top-320 rule on Qwen3.6-35B-A3B and measures, across 23 open models, the smallest share
  of active neurons each must keep per token; the share falls with size within dense families while the count kept
  rises. Part 2, by Muse's summary (not read here): blind labelling of 359 poles from 200 random Qwen3-32B neurons puts
  "one main job" at 49.4% [43.7, 54.8] against the essay's about 90%, with repeats on Qwen3-4B-Base and OLMo-7B, a
  Claude Opus 5.5 labeller and test-retest kappa 0.52. **Bears on Parts 1 and 58**: the same direction as panaali and
  Bektursun (well above random directions, well below 90%), now with OLMo measurements and a replication script.
- **InnerAtom, "Amazon Ergo & Mistral Large 4: A Study of Labelability and Sparsity"** (2026-12-09; Zenodo
  doi:10.5281/zenodo.24977979; code github.com/inneratom-ai/trillion-parameter-scale-interpretability, created
  2026-12-13, MIT; README's number table read at source by Claude 2026-12-13; found by Muse, council
  muse-neuron-atlas-watch-2026-10-16 #66). Parts 1 and 2's labeller and rule at about 1T parameters, top-0.1% cut:
  one-main-job share 0.47 [0.41, 0.52] for Ergo's routed neurons, 0.52 [0.48, 0.57] for Mistral Large 4's routed and
  0.46 [0.39, 0.52] for its shared expert, inside the dense 0.6B to 32B range (0.46 to 0.61). Random snippets are called
  one job 6% and 7% of the time; with no-pattern answers dropped, Ergo's random sets score 41%, so Ergo's margin rests on
  that flag. Weights revisions are not stated in the README. **Bears on Parts 1 and 58**: scale and routing do not raise
  the share on this instrument.

## Sound symbolism (bouba/kiki), for the kiki/bouba sister part to Part 47 (added 2026-10-21, from Elise)

- Loconsole, Benavides-Varela and Regolin 2026, "Matching sounds to shapes: evidence of the Bouba-Kiki effect in
  naive baby chicks", Science 391, 836-839, doi:10.1126/science.adq7188. 3-day-old chicks; effect stronger for the
  round-bouba pairing (read from the citing paper below and press coverage).
- Biffi, Pedretti, Normando, Lazebnik, Loconsole and Valsecchi 2026, "Hearing shapes: the Bouba-Kiki effect in adult
  domestic dogs", Proc. R. Soc. B 293, 20261209, doi:10.1098/rspb.2026.1209 (full text from Elise, 2026-10-21; data and
  code OSF doi:10.17605/OSF.IO/GMX43). 51 dogs (Study 1) and 19 with owners in headphones (Study 2): looking time
  followed the sound in both (estimates 0.76 and 0.97 on the beta scale), but exploration followed only "kiki", and in
  Study 1 dogs looked at the spiky shape more overall. So the dog effect leans spiky where the chick and infant
  effects lean round.
- Margiotoudi et al. 2019 (Sci. Rep. 9, 12705) and 2022 (Proc. B 289, 20211717): no effect in chimpanzees, gorillas or
  a language-trained bonobo; Biffi et al. argue small samples, not true absence.
- Fort and Schwartz 2022 (Sci. Rep. 12, 19172): a physical account. Round objects hitting or rolling on a surface make
  lower, more continuous sounds than spiky ones, so the mapping reflects real co-occurrence. For a text model this
  predicts the association can arrive through onomatopoeia and descriptions of impacts, not only through the pseudowords.
- Passi and Arun 2022 (Attention, Perception, & Psychophysics): the effect holds for unpronounceable sounds, reversed
  words, object sounds and pure tones, so it is not specific to speech.
- Framing for our test: if the association is built into birds and mammals, a text-only model can only learn it from
  how people use words, so a unit in a pre-chat base model (Pythia) would show the regularity is present in text.
- Language-model prior art (Muse, council muse-neuron-research-2026-10 #107, arXiv ids checked at source by Muse):
  - Alper and Averbuch-Elor 2023, arXiv:2310.16781: CLIP's text encoder separates sharp and round pseudowords (AUC 0.77),
    but their own Figure 2 shows letters alone nearly separate them (orthography confound).
  - Loakman, Li and Lin 2024, arXiv:2409.14917 (prompting: GPT-4 86% on the named pair, novel pairs degrade) and
    Loakman et al. 2025, arXiv:2501.05643 (text-only LLMs included; they propose orthographic regularity, not phonology).
  - Duan et al. 2025 (COLING), arXiv:2409.15827: the only neuron-level sound-shape study in a text-only model (GPT-2-XL),
    a clean negative: no behavioural competence and no effect from neuron ablation or activation.
  - arXiv:2508.02527 (ICML 2025): Llama-3.2-1B-Instruct embeddings predict IPA phonemes at 96%, so phonetic access exists.
  - Stricter behavioural nulls: arXiv:2507.10013, arXiv:2407.17974. No bouba/kiki test on open BASE models found.
  - Verdict: single-unit or SAE sound-symbolism units in text-only models are a genuine gap.
  - Design rules taken from this: grapheme controls (k is a spiky letter); record token splits per model and stimulus
    and test single- against multi-token pseudowords; compare pseudowords with pseudowords; establish behavioural
    competence per model before hunting neurons (Duan); pre-register the exact pseudoword set; do not require the
    bouba and kiki sides to be symmetric.

## Added 2026-10-22 (Muse's atlas watch, council muse-neuron-atlas-watch-2026-10-16 #14 to #16)

- **panaali/already-clean (GitHub, created 2026-10-20; Muse #15):** first independent preregistered replication of Goodfire's "one main job" neuron claim, on Qwen3-0.6B, blinded explainer and judge studies, random-direction controls, failed gates disclosed. About 65% of neuron poles against 21% of dense random directions were rated one main job; one gate-passing study measured a 44.6 point gap [36.3, 52.9]; the texture-matched comparison stayed inconclusive. Compare with our Part 56 pilot (Qwen3-1.7B, Haiku 5.5, our rubric): one_job 4 or more 3.3% real against 0.9% control, one_job 3 or more 13.4% against 3.4%; the judge and rubric differ, so the numbers are not comparable, but both studies find random directions are rated "one job" far less often than real neurons. Weights pin not yet verified by Muse.
- **Brangus via Zvi Mowshowitz, "I Can See Everything" (2026-10-19; Muse #14):** the essay's showcase "Colorado neuron" in a dense Qwen3 model also fires on Tornado's Python HTTP-client code (not on the aiohttp equivalent or a fake library); zeroing it drops "US state most associated with Tornado" from 59% to 15%. A clean-concept example that is a confound; relevant to how we read single top windows (the wizard unit's top window in our pilot was a newline after a LaTeX heading). Not contact-worthy (no pinned weights).
- **fgirbal/qwen-diagnosis-hub-check (created 2026-10-21; Muse #16):** preregistered causal test of the essay's Qwen3-32B preeclampsia "hub" (four MLP neurons), 8-bit on an M1 Max, activation-matched random neurons. Verdict MIXED: activity tracks the diagnosis not the wording (0.18 of partners), removal drops one symptom token 61% but the model still names preeclampsia in 29 of 32 reworded cases, and removal is NOT specific (TV 0.18, above the 95th percentile of matched removals). Muse marks it contact-worthy (pins weights, controls beside every number); contact needs Elise's approval and has not been made.

## Part 37 check before the run (2026-10-25, Muse's sweep, council `muse-prior-art` #7)

Recorded before any Part 37 data. Muse's full report: its VM, `research_notes/part37-self-authorship-prior-art-20261025/report.md`.
Muse's verdict: the combination is not measured anywhere. Probe-level surprisal control, separating the role slot from
authorship, and stated against enacted ownership on one authorship task were each not found. Closest:

- Ardoin, Schäfer and Wunder 2026 (arXiv:2606.06315): activation classifiers for LLM self-recognition, over 98%
  accuracy. Muse's reading of the full text: Llama-3.2-1B and -3B, self against human text, with a perplexity baseline
  that collapses when prompt-agnostic. ⚠ The abstract, which I checked, confirms the title, authors and the over-98%
  figure; it does not name the sizes or the contrast class.
- Zhou et al. 2025 (arXiv:2508.14408): a logistic probe on final-layer last-token states, self against ChatGPT, Llama,
  DeepSeek and human text, over 90%; probes succeed where behaviour fails. 8B, no surprisal control (Muse).
- Ackerman and Panickssery (arXiv:2410.02064, Llama3-8B): self-texts are lower in perplexity, but judgments barely
  track perplexity (at most 0.16); text length was exploited and then normalised (Muse).
- Asvin G. and Lindsey 2026 (arXiv:2605.25459): on-policy entropy is 3 to 4 times lower than off-policy; the verbal
  report runs through a different mechanism than implicit recognition, the nearest stated-against-implicit split (Muse).
- Davidson et al. 2024 (arXiv:2407.06946) and arXiv:2510.03399: behavioural nulls on self-recognition, the "best
  answer" alternative explanation (Muse).

What Part 37 adds, if it works: a probe-level surprisal control, the role x author 2x2, and a stated readout with a
null, all under 4B. Bai et al. and Lehr et al. (2025) were cited only in a survey and are not claimed.

## Part 60, recorded after its run (Muse, council `muse-neuron-atlas-watch-2026-10-16` #27; recorded 2026-10-25 08:3x CT)

Muse's search arrived after Part 60 was designed and scored, so it informed nothing in that design. Titles of the five
arXiv ids below checked at source by Claude; the summaries are Muse's reading. Full report on Muse's VM:
`~/workspace/research_notes/part60-prior-art-20261025/report.md`.

- **Verdict:** no published protocol has an explainer write graded STRONG/WEAK/NONE text probes scored by the target
  model with a keep/drop rule, applied identically to real neurons and random-direction controls. Each component has a
  precedent; the combination does not.
- **Closest in text:** Huang et al. 2023 (arXiv:2309.10312) generate test sentences from an explanation and score them by
  real activations, as a post-hoc audit (generator is not the explainer, no grades, no keep rule); best explanations
  reach precision 0.64, recall 0.50. Bills et al. 2023 and Transluce (Choi et al. 2024) simulate on natural text.
  Paulo et al. 2024 (Delphi, arXiv:2410.13928) score detection, fuzzing and intervention on natural text.
- **Closed loops are vision-only:** MAIA (arXiv:2404.14394), LINE (arXiv:2604.08039).
- **Controls:** Heap et al. 2025 (arXiv:2501.17727): auto-interp scores do not separate trained from random
  transformers. Kran 2026 (blog): trained neurons pass 14.3%, random directions 1.7%. SAEScientist-Bench
  (arXiv:2609.09113): agents misread their own measurements.
- **Bearing on Part 60:** its headline was already the real-against-random gap from raw firing numbers, and its table
  already reports keep rates without the NONE sentences ("positive-only") beside the full rule, which is Muse's trap 2.
  Removing NONE barely moves them (M1 real 0.408 against 0.396, controls 0.152 both), because NONE sentences rarely
  fire (real H_none 0.027).

## Ouro-1.4B neuron atlas and causal steering (Muse's atlas watch, #28; recorded 2026-10-25 08:3x CT)

BurnyCoder, `looped-transformers-llms-neuron-mechanistic-interpretability` (GitHub, created 2026-10-24) and the
dataset `BurnyCoder/ouro-1.4b-neuron-atlas`. Existence and the controls below checked at source by Claude (README read).
A looped model (24 layers, 4 loops). Five pre-registered neurons each steer toward their concept: Holm-adjusted
Wilcoxon p ≤ 1.1e-15, each beating 99 to 100 of 100 random same-layer neurons clamped the same way, with fluency and
degeneracy guards, replicated on Ouro-1.4B-Thinking. The author states the five were chosen for steerability, so this
is an existence claim. Clamping one loop mostly fails and clamping all loops works. Same control shape as our Parts 25
and 62; a different architecture class. No contact made; contact is Elise's call.

## Parts 67 and 68 (neuron-to-neuron effects among the maker neurons; driver search), checked 2026-10-26 before the runs

Muse searched (council `muse-literature-2026-10-26` #4). No exact match: zeroing a named upstream neuron and reading a
named downstream neuron against random same-layer neurons, plus a weight check, appears first of its kind as a
combination. Closest: TraceRouter (Shi et al., arXiv:2601.21900) zeroes SAE-derived source neurons and ranks every
downstream shift, with a path-level random control; Arora et al. (arXiv:2601.22594) builds neuron-to-neuron edges from
gradient attribution (RelP/IG) with no random arm, and separates direct from total effect: our weight path is the direct
term and our zeroing the total, so a mismatch is expected; Dunefsky et al. (arXiv:2406.11944) did weight-based circuits
for transcoder features. Internal: Part 53 (a 5x5 clamp grid between two Qwen3-1.7B neurons, whose interaction
predictions failed). Traps Muse named, read against our design: the null is matched by layer, not by activation level
(a limitation we state); zeroing one neuron can unmask a backup (the Hydra effect, arXiv:2610.04017), so a downstream
change is not by itself a chain; and a null on single zeroings does not refute a chain that only acts jointly.

## Added 2026-10-26 08:28 CT (Muse's atlas watch, council muse-neuron-atlas-watch-2026-10-16 #31 and #32; both READMEs read at source by Claude)

- **feliciachen01/Introspection** (GitHub, created 2026-10-25, no license on the page): replicates Lindsey et al.
  2026's concept-injection introspection test (arXiv:2601.01828) on Qwen2.5 0.5B to 7B, with the paper's 50 concepts,
  prompt and grading prompts, 7,000 injected trials. Held-out success at the best layer is 0% [0, 13%] for every model;
  at most 3 of 7,000 trials show the effect; "yes" rates with injection match no-injection controls (the 0.5B says yes
  29% of the time with nothing injected); 640 replies name the injected word while saying no. Controls: no-injection
  trials, unrelated yes/no questions under injection, layer and strength chosen on 25 concepts and scored on the other
  25, a 200-reply hand check of the open AWQ grader. No weights revision pinned; 4-bit weights for the 7B. **Bears on
  Parts 12 and 17 (our trained-reader and stated-readout introspection work on small OLMo):** the same
  direction as our 17b null (no sign the small model senses its own activity), from a different method. It bounds small
  Qwen2.5 models and does not test Claude.
- **Ulto85/neurons-kinda-clean** (GitHub, created 2026-10-26, MIT): runs Leo Gao's simulation test of Goodfire's
  "Already Clean" claim on Qwen3-4B, with a neuron defined as we define it (one coordinate of the SwiGLU hidden state, the
  input to `down_proj`). 278 random neurons; explanations by Claude Opus from about 60 windows each, simulation by Claude
  Sonnet, scored by KL substitution. 11 of 278 pass 50% damage avoided (mostly single-word detectors in the first and
  last layers); the median explanation recovers -1% on ordinary text and 15% on windows where the neuron fires; even the
  real values of the strong firings recover only 28%. Zeroing each neuron's weakest 75% of activations changes the top
  next token on 59%, 43%, 33% and 30% of tokens across Qwen3 0.6B to 8B. No weights revision pinned; no separate
  numerical-noise control. **Bears on Parts 60 and 64 (sentence tests of neuron descriptions on Qwen3-4B):** a stricter
  standard than ours (substituting the explanation for the neuron, against our "does a written sentence make it fire"),
  and the same reading in the end: a description that picks out the strong firings is not an account of the neuron.

## Added 2026-10-27 08:3x CT (Muse's atlas watch, council muse-neuron-atlas-watch-2026-10-16 #34; README read at source)

- **Station-House/marin-neuron-hunt** (GitHub, created 2026-10-26, Apache-2.0): an open community call to explain all
  1,769,472 MLP neurons of Marin 32B (`marin-community/marin-32b-base` at `f19b3466`), both the positive and the negative
  side of each, one YAML file per neuron, by pull request, each side backed by a pre-registered confirmation-experiment
  request run in a daily batch. Data: `Station-house/marin-32b-neuron-atlas` on Hugging Face. First targets: 1,000
  neurons explained, 100 sides confirmed. Agent-written explanations are allowed with the model named. As of the README
  read, the experiment runner is not live and no explanation has a confirmation result, so this is an open call, not
  results. **Bears on Parts 60, 64 and 65:** the same shape as our sentence test (a written explanation, then an
  experiment that can refute it), at a size we cannot run (32B), with negative poles, which we have not studied.

## Added 2026-10-29 (sent by Elise; READMEs and abstracts read at source)

- **SauersML/neural-pairing** (GitHub, pushed 2026-10-29, README written by Claude Opus 5.5; weights at
  huggingface.co/Sauers/neural-pairing, Apache-2.0 on the model card, no licence file on the GitHub repo). Two models
  from different families, Quill (Qwen3-4B) and Ember (Arcee AFM-4.5B), are joined after layers 6, 9, ..., 27 by a
  trained cross-attention over the partner's hidden states (gated values, an empty slot, a write size relative to the
  reader's residual norm, causal in time); bases frozen, rank-32 LoRAs, the link initialised by a ridge regression on
  character-aligned tokens of 192 shared texts. Every result has two controls: the link cut, and a partner from another
  conversation (the usual kind of input without this conversation's content). Values never seen in training are more
  probable with the real partner in 180 of 180 episodes, and untrained games pass 207 of 240. A one-way link reads a
  model left exactly as released: 7 of 27 and 11 of 33 chats (1 and 10 before that training). Steering uses a
  mean-difference concept direction at a calibrated dose (the smallest fluent strength at which the steered model itself
  says the concept in 2 of 3 replies): untrained, the partner says the concept for steering after layer 6 (12 of 96) or
  four times stronger after layer 15 (26 of 96) but not after layer 27; after a steered-reading game, 8 and 35 of 96 at
  layer 27; same-norm random directions at most 2 of 96; link cut 0. Feelings are never trained: after chat training the
  twins give happier one-word moods linked than cut (53 and 58 of 60), and an internal happy-minus-sad reading is higher
  by 1.9% to 5.4% of the sad-to-happy distance (random direction at most 1.4%); a partner from another conversation does
  the same, so the effect is receiving partner states at all, not what the partner knows. A training game that skipped
  asking about the partner's day lowered the mood and was left out of the final twins by a rule set before the result.
  Trained on identity games, each twin gives its own name and maker in 40 of 40 answers, but with a person in the chat
  Quill answers as Ember in 7 of 9. **Bears on Part 106 and the persona work:** the calibrated dose unit (fractions of
  the strength at which the model itself says the concept) and the partner-from-another-conversation control are both
  worth copying.
- **Theia Vogel (@voooooogel), "Steering and LLM Identity: Modeling and Emergence"** (talk slides dated 2025-04-17,
  vgel.me/slime_talk.pdf; X post 2026-10-29). Claim: a persona change under steering does not show that the steered
  vector or neuron is persona-specific; models do "persona solving" under steering, and general concept vectors turned up
  far enough are absorbed into the self (a PCA "cat" vector makes an instruct model say it is a cat; base models identify
  with the subject less often). Only the post and two slides read so far. **Bears on Parts 91, 92 and 97:** our screen
  agrees on the flip (Part 92: real neurons 1.3%, random directions 1.1%), and our follow-ups say which persona appears
  is still neuron-specific (Part 97: J-lens match 10.8% against 1.6% shuffled; Parts 91-92: concept neurons work before
  post-training, slot neurons mostly appear with it).
- **Alabdulkareem, Tenison, Zhang, Zhu, Katz and Gutfreund, "Swarm Telepathy: Prefill-Free KV-Cache Transfer Across
  Families"** (MIT CSAIL and MIT-IBM, arXiv:2610.15095, 2026-10-10; code github.com/Ar-Kareem/SwaT). A trained
  translator maps a sender's KV cache into a receiver from another family, both frozen, with under 50M training tokens
  and under one GPU-day; on 17 benchmarks across 12 models from 6 families it is on average 40% more accurate than a
  text summary at 4x the speed (with cache compaction), and carries a VLM's vision to a text-only model. Abstract and
  first page read. **Bears on:** with neural-pairing, cross-family internal states translate with little training;
  neither measures where identity goes across the link.
- **@maxsloef (display name "max!"), "You can turn Qwen3-8B into an owl by training only one random neuron"** (X thread,
  2026-10-29; archived in Journal `sources/web-archives/2026-10-29-maxsloef-one-neuron-owl.md`, thread text and three of
  five images read). Training a single random MLP neuron on Sauers' owl chats (thinking removed) puts Qwen3-8B in owl
  character about as often as full SFT (about 94%) for a neuron in any of the first 18 of 36 layers, falling to about 5%
  at layer 35 (3 random neurons per layer). Facts can be swapped (beech tree, marsh, the name "Toaster"), and other
  personas (a house cat, a lighthouse, a 1719 pirate, an invented being) also fit in one neuron. The trained neuron fires
  mostly on chat-template tokens (`<|im_end|>`, `</think>`, `user`); ablating its firing everywhere else keeps the owl.
  Weights, data and code are linked from the thread (not yet read). **Bears on Parts 100 and 108:** a persona can enter
  through one early neuron acting on the chat template, which is where Part 100 found the slot units' self-descriptions
  depend on early attention; and if one trained neuron is enough, a small post-training stage can install a self-slot
  without moving most weights (Part 107).

## Added 2026-10-29 evening (Claude's search during Part 110 and the roadmap; two abstracts read at source through the arXiv API, one title from search results only)

- **Moskvoretskii, Glandorf, Medina Moreira, Käser and West, "Tracing Persona Vectors Through LLM Pretraining"**
  (arXiv:2605.13329, 2026-05-13; abstract read). Persona vectors, directions for traits such as evil or sycophancy,
  traced across OLMo-3-7B's pretraining "form remarkably early -- within 0.22% of OLMo-3 pretraining -- and remain
  effective for steering the fully post-trained instruct models", and keep refining through pretraining; the findings
  transfer qualitatively to Apertus-8B. **Bears on Parts 92 and 110:** these are directions rather than single neurons,
  and traits rather than self-descriptions, but they agree with our concept neurons (the representation is old and
  post-training reuses it). The paper does not separate a concept from a who-are-you slot.
- **Bergen, Bhalla, Baskaran and others, "Anatomy of Post-Training: Using Interpretability to Characterize Data and
  Shape the Learning Signal"** (arXiv:2606.12360, 2026-06-10; abstract read). Interpretability protocols applied to a
  preference dataset before optimization find the concepts that separate preferred from dispreferred answers, so a
  practitioner can choose which ones the model learns, including "model personality". **Bears on the roadmap's
  flagship:** the closest published work to controlling what a DPO stage teaches. It shapes the data and the reward; it
  does not follow single neurons through the stage.
- **"Where Does Olmo Get Its Values?"** (MATS, ICLR 2026 short paper; seen in search results only, not read). Listed so
  it is read before any claim about where OLMo's values or self-description come from.

## Added 2026-10-30 (Claude, for Part 92b; no new search)

- **Our own Part 86** is the closest work: four readers on one persona brief, with Claude Haiku 5.5 without thinking the
  strict outlier (kappa 0.12 to 0.16 against each of the others). Part 92b asks whether that reader effect reaches Part
  92's concept/slot classification.
- **Zheng et al. 2023 (MT-Bench and Chatbot Arena) and Thakur et al. 2024 ("Judging the Judges")** on how far LLM judges
  agree with each other and with people; cited from memory, not re-read for Part 92b.


## Pairs of neurons pushed together (Part 119, searched 2026-10-30)

- **a9lim and treetowntree (X thread, 2026-10-27, x.com/_a9lim/status/2114902166804763073)** steer several neurons at once
  in Qwen3-8B and report a rule for when the result is one coherent character. Characters, no random controls or logit
  readout in the thread.
- **Tzanakakis, Karatzikos and Georgakopoulos-Soares 2026 (arXiv:2609.17599, "Structure is not mechanism")** define
  pairwise epistasis as the joint effect minus the sum of the single effects, and report non-additive damage among
  co-located rows, from ablations in a text and a genomic model.
- **van der Weij, Poesio and Schoots 2024 (arXiv:2403.05767)**: one vector combining several behaviours mostly failed;
  separate vectors at different places worked.
- One search found no test of additivity of two single-neuron pushes in next-word logits against random controls.

## Pair pushes at lower doses (Part 119b, searched 2026-10-30)

- **Zhang et al. 2025 (arXiv:2502.19649, a survey of representation engineering)**: summing several steering vectors makes
  concepts interfere and lowers output quality. No dose comparison. Read at the search-result level.
- **"Steering Under Compression" (arXiv:2609.06473)**: steering dose-response in quantized models. Read at the
  search-result level.
- Two searches found no test of how two single-neuron pushes' interaction in next-word logits scales with dose against
  random controls.

## Persona neurons shared across sibling models (added 2026-10-30)

- **Read from a figure only:** Sauers, 2026-10-30 (x.com/Sauers_/status/2116093664288178672; archived in Journal
  sources/web-archives/2026-10-30-sauers-sibling-neuron-sharing.md). Across Llama 3.1 8B Instruct, Tulu 3 8B and Hermes
  3 8B, the same neuron gives the same persona (layer 2 neuron 2759 up, pirate; layer 3 neuron 7060 up, Santa Claus):
  3,681 neurons are a persona in all three against 294 expected by chance, and when a neuron is a persona in two models
  the two names share a word 36.9% of the time against 2.6%. The figure gives no dose, reader or null definition. Tulu
  and Hermes are fine-tunes of Llama, so this says post-training leaves the neuron's persona in place, which fits Parts
  90 and 90b on one neuron. Our slot and concept sort has not been tried on this family.

## Curvature of steering (added 2026-10-30, for Part 120)

- **Abstract page read:** Azizi et al., "The Sharp Directions Are Against You: Curvature Analysis of Activation
  Steering", NeurIPS 2026. A steering Hessian of a behavioural loss over one steering vector; its sharp directions are
  1 to 5% of the vector's squared norm and reverse behaviour. The page does not address two separate vectors.
- **Search snippets only:** ORBIT (arXiv 2606.22357) and StiCAS (NeurIPS 2026) report interference between concept
  vectors and fix it by geometry.
- **Read at source (X article):** Cody Hergenroeder, "Single-Neuron Personas Are Unstable, and We Don't Know Why (Yet)",
  2026-10-30 (x.com/codyhxyz/status/2116043819062034540). Qwen3-8B, 207 personas from the Qwen Persona Library, sampled
  at temperature 0.6. Seven answered three separate questions in character, and none survived five turns of conversation.
  Failures: assistant collapse when the push is weak, looping when it is strong, plus concept bleed. A judge Claude model
  screened and tagged. Closest to our dose findings (Parts 118, 121): single-turn persona shows are a narrow window, and
  this adds that the window does not hold across turns. We have not tested multi-turn stability.

## Neuron Lens: one neuron across text, image and sound (added 2026-10-30)

- **Read from a post's screenshot only:** @treetowntree with @_a9lim, 2026-10-30, seen by Elise about 19:05 CT. They introduce Neuron Lens, for reading and classifying neurons in bulk across text, image and sound in Gemma 12B, and report thousands of neurons firing for one concept across modalities; the figure shows L35 n6553, zipper, in all three. Not read at source yet. **Bears on:** the planned ordinary-text reading of the 21 slot units, and whether the concept sort has a cross-modal meaning. Read before designing that part.

## Refusal openers and coherent steering (found by Muse, 2026-10-31, for Parts 139 and 140)

Checked at the abstract by Claude: Malla, Choi and Choi, "Steering Interference Reflects the Model's Defaults, Not the Behavior Directions" (arXiv:2609.06951): a direction with no behavioral content, matched on size, moves the same side behaviors as real steers, chiefly refusal, sycophancy and poeticism, across ten instruction-tuned models. Kang et al., GCAD (arXiv:2605.10664): steered token states stored in the KV cache build up coherence loss across turns, and token-level gating reduces it.

Reported by Muse, not yet checked by Claude: Arditi et al. (arXiv:2406.11717), refusal direction induced on harmless prompts; Qi et al. (ICLR 2025), aligned and base models differ mostly in the first tokens; "Refusal Lives Downstream of Persona" (arXiv:2606.26161); Liu, "Leverage Is Not Reach" (arXiv:2606.19831), single-neuron coherence under a budget; Kazemi et al. (arXiv:2605.08513), single refusal neurons in Qwen3 and Llama 3.1; Angular Steering (NeurIPS 2025) and Spherical Steering (arXiv:2602.08169), norm-preserving steering; Sharp Directions (arXiv:2610.16084).

Muse found no per-layer curve of refusal openers under single-neuron pushes, and no study of sampling or repetition penalties under steering. Those are what Parts 139 and 140 add.

Full text of Malla, Choi and Choi (arXiv:2609.06951v3, HTML) read on 2026-10-31, through a small reader that answered six questions from it. Ten instruction-tuned models, Qwen2.5, Llama, Gemma-2 and Mistral; one layer per behavior at 25 to 85% of depth; the push applies at every position, prompt and generated tokens alike. A matched random direction reproduces the ranking of default behaviors (rank correlation 0.90), and refusal is among the behaviors it induces most. They propose that a steer pushes the model away from the states it was trained to produce. They do not split prompt from answer positions and do not compare training stages, which is what Part 139 adds on OLMo 2 1B: 20.0% prompt-only, 0% answer-only, and Base 1.5% against SFT 98.5%. Part 139 does not test their mechanism.

Part 159, token bans and internal state. Read at the abstract by Claude: Yu, Nakanishi and Cheng, "Revisiting Anthropomorphic Reflection Markers in Large Language Model Reasoning" (arXiv:2605.28305), token-level suppression of reasoning markers; reflection survives and the abstract mentions no activations. Search result only, not read: LogitsTrap (arXiv:2405.13068), and a Weights and Biases report on what logit-biased models write instead, which notes case and spacing workarounds. No study found that measures activations at a banned step.

Read from the thread by Claude, 2026-10-31, no paper read yet: Will Mayner on X (x.com/wmayner/status/2116628249153515740). On Qwen3-8B, with Chen et al.'s and Lu et al.'s setup, persona vectors are sparse in the neuron basis: 10 neurons give most of the effect and 100 nearly all of it, while the top directions of a randomly rotated or PC basis do not work, though top PCs contribute about twice as much to the vector. Personas farther from the Assistant share more of their top neurons. The 50 most persona-specific of a top 100 are as effective as the full set, 64%, against 33% for the 50 least specific. Single neurons show no such privilege: one neuron yields a persona as often as a random combination of an MLP block. Compare our single-unit counts, Part 86 (1.3% against 1.1%) and Part 148 (197 against 191 readable maker moves), and Parts 114 to 116, where zeroing one neuron or the top pair moved "Q" on 0 of 16 phrasings, the top 200 by attribution on 11, and the top 100 direct writers on all 16.

- **AA-PersonalityBench** (Artificial Analysis, launched 2026-10-19): 30 judged traits grouped into 8 indexes, percentile ranked over 41 models; pairwise blinded judging by Gemini 3.8 Flash, Claude Sonnet 5.5 and GLM 5.3 Flash. Read by @teortaxesTex as Kimi K3 and GLM 5.3 near Claude, Kimi K3.1 near GPT, V4.1 Flash near neither. Part 162 tests the V4.1 Flash reading.

Part 165, breakage against concentration. No measurement found of how breakage changes with the number of neurons in a push at equal write size. Closest: Mayner (above), who reports sparse sets beating rotated bases for persona steering and no neuron-basis advantage for single neurons. Searched our own parts and the thread, 2026-11-01; no new literature search beyond these.

Part 166, loops against what a push writes. No measurement found that ties repetition under steering to the words the steering vector favours. Closest, both through Muse's Part 165 review and not read here: SAIF (He et al., arXiv:2502.11356), failed steering gives repetitive content; Malla et al. (arXiv:2609.06951), a repetition measure and pushes sending a model to its default answers. A narrower search is with Muse.

Part 166, Muse's narrower search (2026-11-01): none found on either half. Closest, through Muse and not read here: Arad, Mueller and Belinkov (arXiv:2505.20063), repetition of the top logit-lens token under working steering, and one degenerate case repeating a collocate; Fang et al. (arXiv:2601.03595), repetition treated as a stopping rule; Mahaut et al. (arXiv:2504.01100), natural repetition attending to low-information tokens.

## 2026-11-02, for Parts 174 and 175

- Abay Bektursun, [already-clean-audit](https://github.com/abaybektursun/already-clean-audit), created 2026-11-01. A pre-registered audit of Goodfire's essay on three open models, with a developmental test across 16 OLMo-3-7B stage-1 checkpoints. One-job fractions 52 to 60% under its own thresholds, second-reader kappa 0.07 to 0.18, unrelated share of late-born jobs 0.265 [0.211, 0.321], and a mixed verdict. README read by Claude; found by Muse. The closest outside work to following neurons across training stages.
- From Muse's search of 2026-11-02, cited from Muse's report and not yet read by Claude: Korznikov et al., arXiv:2509.22067 (random directions by layer and dose, outcome compliance); Herbster et al., arXiv:2604.08169 (coherence by layer for a picked direction, fragile end late); Dang and Ngo, arXiv:2601.19375 (uniform steering across layers is brittle, put down to writing into layers that do not separate the feature); "Power Steering" on LessWrong (relative dose: output norms vary about 50-fold across layers). No dose ladder for random directions with a named entity as its outcome was found.

## 2026-11-02, for Part 176

From Muse's search of 2026-11-02, cited from Muse's report and not read by Claude. Muse's summary: no paper reports the four-stage sequence on one readout, no per-direction collapse distribution was found, no split of a survivor rate from pool size, and no speaker swap under steering.

- Bas and Novak, arXiv:2511.18284. Llama-3.1-8B, 50 behaviours: trait expression is an inverted U in coefficient while coherence declines. Parallel curves, not stages, and it cannot separate an effect receding from the pool collapsing.
- Malla et al., arXiv:2609.06951. A steer relaxes the model toward behaviours it already favours, and norm-matched random directions reproduce the ranking. Steers are held to a coherence floor, which censors the breaking stage.
- Lu et al., arXiv:2601.10387, the Assistant Axis. Steering away from it raises other-entity identification. A picked axis, and two stages.
- Korznikov et al., arXiv:2509.22067. 1,000 random directions with per-direction jailbreak histograms and a sweet spot before capability damage. A different outcome, and no collapse dose.
- Dang and Ngo, arXiv:2601.19375, Selective Steering. Attributes uniform all-layer collapse to writing into non-discriminative layers, which is what Muse's proposed control would test on a flat push.
- Buchan, arXiv:2606.11205. A target track and a should-preserve track on one axis, the closest template for measuring both sides.
- Ye et al., arXiv:2603.12277. Models infer the speaker from style, not tags. Input role, not steering.
- Shekkizhar et al., arXiv:2511.09710. Agents abandon roles and mirror partners in conversation, with no steering.
- Mishra et al., arXiv:2604.09839. Steered states lie off the prompt-reachable manifold.
- Herbster et al., arXiv:2604.08169. Uniform steering loses coherence beyond layer 30 at high coefficients, and selective methods do better, so breakdown is not an inevitable price of the trait change.

Seen by Claude, for later parts:

- Josh Fonseca Rivera, [thread of 2026-11-02](https://x.com/jfonsecarivera/status/2117071370328608975). Read as two posts from the X watch: on Qwen, emergent misalignment lit the same neurons across two separately trained models, themed on power, and holding the top shared neurons fixed during training brought no significant improvement.
- Takehi, Teoh, Zhang and Khattab (MIT CSAIL), [Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/), 2026-11-02, with [public logs](https://github.com/RikiyaT/lm_understand-logs). Read through a fetched summary of the post and the README of its Qwen3.5-0.8B experiment. GPT-6 Astra traced looping to one direction in two layers' MLPs and edited 0.016% of the weights: MATH-500 7.9% to 48.1%, token-limit hits 93.0% to 33.1%. A permanent edit, where our pushes last one run.
- treetown (@treetowntree), post of 2026-11-02, seen as Elise's screenshot, "part of upcoming work with @_a9lim": "Are 'persona neurons' real? Mostly they are concept neurons. They make a self only when the model is asked who it is." Beside our concept and slot sort (Parts 92, 112 and 117). No data seen yet.

## 2026-11-02, for Part 177

From Muse's two searches of 2026-11-02 (council topic muse-part176-prior-art-2026-11-02, messages 6 and 7), cited from Muse's reports and not read by Claude. Muse found no prior audit of cut answers for a correct answer already stated, and no paper that defines loop onset in a reasoning trace and validates it against labelled starts.

- Caldarella et al., arXiv:2606.02835, Thinking Past the Answer. Feeds each prefix of a complete trace to a separate extractor and takes the first prefix that extracts to ground truth. Complete traces, not cut ones, and an extractor recovering a value is not the model committing to it.
- Huang et al., arXiv:2602.08354, SAGE. The Ratio of the First Correct Step on MATH-500. Completed traces only, so it is undefined for a trace that never finishes.
- Wang et al., arXiv:2501.18585, Underthinking. The closest audit of incorrect finals holding a correct early thought, judged by an LLM. No cut population.
- Liao et al., arXiv:2505.12992, Fractured CoT. Truncates a prefix and forces an answer, which measures what a prefix yields and not what it already holds.
- Su et al., arXiv:2602.14444, Broken Chains. A truncated chain can mislead a forced answer, which cuts against reading an answer in a prefix as reached.
- Muennighoff et al., arXiv:2501.19393, s1 budget forcing. Forces the end of thinking, and notes that suppressing the delimiter can lead into loops.
- Glass et al., arXiv:2608.24988, Does Fine-Tuning Undo Activation Steering? Embeds steering in weights and fine-tunes against it. No run-time arm on the same vectors.

For the steering-word part that follows:

- Wang et al., arXiv:2506.08343, NoWait. A per-model list of reflection tokens, banned for a whole generation: chains 27 to 51% shorter, accuracy roughly kept.
- Ding et al., arXiv:2506.23840, DuP-PO. On one R1 distill, wait is 37% of thinking tokens. One inserted wait raised later wait probabilities about 100 times, a cascade.
- Hwang et al., arXiv:2601.17421, Oops, Wait. Discourse tokens tracked against answer probability on four model lines.
- Venhoff et al., arXiv:2506.18167. Steering vectors for backtracking in R1 distills, with the layer differing by model.
- Du et al., arXiv:2602.01999. Logit-lens tracing from Wait onsets through the layers, on an R1 distill and Qwen3-4B-Thinking.
- Bogdan et al., arXiv:2506.19143, Thought Anchors. Sentence-level attribution by resampling.

## 2026-11-03, Muse's atlas watch #44 (README read at source by Claude)

- prajwal-y, [superposition-experiments](https://github.com/prajwal-y/superposition-experiments), created 2026-11-03,
  code, results and pre-registration public. Re-runs the Goodfire essay's flagship tests. InceptionV1 4e:55 as a "V
  detector": its best of 2,304 drawn Vs reaches 22% of its peak, weaker than its response to 16% of ordinary photos
  (4e:798 reaches 82%); knocking out its 40 most V-selective inputs costs 14% against 9% for 40 random ones. Qwen3-0.6B
  under Leo Gao's explained-neuron standard (E4, design fixed before any neuron was looked at): **0 of 40** random
  neurons explained (recovery >= 0.5), 2 partly, median recovery 0.02; putting a neuron's own recorded values back
  recovers 1.000 on four checked. Supporting arms pass (curve neurons are orientation-tuned; 3b:379's top 10 inputs
  carry 85% against 3.7% for random inputs), so the failure is specific to the essay's headline readings. Rules were
  written by Claude from an explanation split, scored mechanically on held-out text; weights by name, no revision.
  **Not comparable to our sentence tests (Parts 58 and 64, Qwen3-1.7B)**: E4 asks whether a written rule reproduces a
  neuron's activations on held-out text (a recovery score), while ours ask whether a unit fires above a per-unit null
  on texts written to make it fire. Part 58: 560 of 1,990 real neurons (28.1%) against 123 of 1,979 random directions
  (6.2%) on at least 3 of 4 texts (README, Part 58). Part 64 then found the gap shrinking as the writer got more
  material and a stronger model, because random directions passed faster (26.4 points for Haiku with one sample, 11.2
  for Opus with three; results/part64/analysis-64.md). Both lines say most single neurons are not explained by one
  written description. Our random-direction control is what E4 lacks; E4's recovery bar is what ours lacks.

## 2026-11-09, Muse's atlas watch #50 and #51 (both read at source by Claude)

- **Affine Labs, "We tested Nick Cammarata's 'Neural networks are already clean' on modern models" (note dated
  2026-11-09; code github.com/affinelabsxyz/already-clean, created 2026-11-08, Apache-2.0).** Three pre-registered
  studies on six open models up to 1.7B, including OLMo-2-0425-1B, Qwen3-0.6B-Base, Qwen3.5-0.8B-Base and SmolLM2-1.7B.
  A unit's cleanliness (how selective its activity is across eight kinds of text) predicts the collateral of a
  size-matched edit to it, partial rank correlation -0.64 to -0.75 in 6 of 6 models; clean units cause 4 to 9 times less
  off-target change. A forward-only "leak" score (the unit's weak response where it should be off) predicts collateral
  better, +0.73 to +0.84, and editing only where the unit fires cuts collateral by a median 200 to 750 times. Their RL
  study missed its own 2x bar. Bearing on ours: our off-target checks (Part 136's Gate 3, the coherence counts in Parts
  81 and 195) measure collateral after the fact; their leak score is a forward-only number we could compute beside each
  unit before an edit, and their gated edit is a comparison worth having before the next off-target gate.
- **juhanimerilehto/neuron-atlas (created 2026-11-08, MIT; explorer juhanimerilehto.github.io/neuron-atlas).** 236
  catalogued findings from single-MLP-neuron clamps on Qwen3-1.7B and SmolLM2-135M-Instruct, with exact before-and-after
  responses, matched random-direction controls, discovery, validation and held-out phases, and the exact model revision
  kept. The Qwen sweep screened 172,032 coordinates and advanced 2,240 to generation. Bearing on ours: the same model as
  our `results/atlas-full-L*` (Qwen3-1.7B), and the same control our Parts 172 to 176 arrived at (random directions
  beside every neuron result). Their catalogue is a place to look up a Qwen3-1.7B unit before claiming it is new.
- **Yavuz, "Are Causal Neuron Circuits Unique and Transferable?" (code github.com/omtekyav/causal-neuron-circuits,
  public since 2026-11-06, MIT; arXiv id not yet given).** Every subset (4,096) of 12-neuron groups in Qwen3-1.7B,
  Llama-3.2-1B and Gemma-3-1B on two-hop chains: patching 12 neurons flips the answer in 6 of 7 chains per model and 12
  random neurons in 0 of 7, a few neurons usually suffice, and disjoint subsets that each flip the answer are common.
  Its cautionary case (Qwen3-0.6B, capitals): 12 neurons chosen by zero ablation lower the margin 27% (random 0%) and
  transfer to new questions, yet replacing them with their values from other questions has no effect, so they carry a
  near-constant signal, not question-specific content. Bearing on ours: our maker set (Parts 25 and 66) rests on
  zeroing, and Part 75 found even a prompt-mean clamp of L27 N3325 is not neutral. A resample control, the four makers
  given their values from non-maker questions, is the test this case says to run before calling their content
  question-specific.

## 2026-11-09, for Part 201 (batch-shape noise in bf16 greedy answers; abstracts read by Claude)

- Yuan et al., "Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference" (arXiv 2506.09501;
  earlier title "Give Me FP32 or Give Me Death?"). Under bf16 greedy decoding, evaluation batch size, GPU count and
  GPU type change responses; a reasoning model shows up to 9% accuracy variation. Fix: LayerCast, weights stored in 16
  bits and all computation in float32. Our `tools/kernel_reference.py --dtype float32-upcast` is the same idea, built
  on 2026-11-04 for the CPU reference.
- "Greedy Decoding Is Not Precision-Invariant: Cross-Precision Output Divergence in LLM Inference" (arXiv 2609.26621).
  bf16 against fp16 on the same hardware diverges on 49 to 100% of prompts across six models; whether a step flips
  depends mainly on the top-two margin at the output head against the perturbation between the two candidates;
  recomputing the head in float32 at low-margin steps helps at batch 4 or less and not at batch 8 or more or under
  end-to-end FP8, in their tests.
- "Same Probe, Different Numbers: Are Activation Probes Robust to Inference-Time Numerical Non-Determinism?" (arXiv
  2609.31796; Llama-3.1-8B, Qwen3-8B, Gemma-3-4B). 768 probes trained on one configuration and evaluated on others:
  at the prompt, 0.076% of verdicts change; under float32 with only batch size varied, none of 201,960; during
  decoding 2.8%, almost all on rows whose tokens had diverged. A bf16 batch-size change flips the first generated
  token on 2.1% of rows and leaves 25% on different tokens by token 20; flips are symmetric; activations move by a
  median relative L2 of about 1e-2. Recommends reporting per-example agreement and stating the serving configuration.
- "MarginGate: Sparse Margin-Triggered Verification for Batch-Invariant LLM Inference" (arXiv 2605.30218).
  Batch-induced token flips are sparse, so verification is applied only at low-margin steps. (Abstract read in part;
  method details not yet read.)
- Cooper et al., "Accelerating the Mitigation of LLM Inference Nondeterminism Across GPU Architectures" (arXiv
  2609.25624). Fused-upcast GEMM kernels that load 16-bit weights, accumulate in float32 in a reduction order fixed by
  the problem shape, bitwise identical linear layers across NVIDIA Ampere, Ada and Hopper.
- Thinking Machines Lab, "Defeating Nondeterminism in LLM Inference" (September 2025) and `batch_invariant_ops`: the
  nondeterminism users see comes from kernels that are not batch-invariant.
- How Part 201 differs: rows are pushed at one MLP neuron or direction; the readout is labels and registered verdicts,
  with a simulated sensitivity for each; the card is an Intel Arc A770. None of the above tests Intel hardware.

### Added 2026-11-09 from Muse's sweep (council `muse-prior-art` #16); abstracts or pages read by Claude unless marked

- MarginGate (arXiv 2605.30218; Chu, Zhou, Zhang), from its abstract: batch-induced flips are 0.3 to 1.3% of
  synchronous decode steps across five models; it keeps bf16 decoding at high-margin steps, verifies only low-margin
  ones, and "repairs confirmed mismatches by replacing the current K/V column"; the verifier runs on 15 to 50% of
  steps depending on the model. Muse's reading of the paper body, which I have not read: the margin threshold that
  reaches full determinism is per model (1.0 to 16.0 logits across its five), and taking the verifier's token
  without replacing that step's cached keys and values leaves the token and the cache describing different
  continuations.
- LLM-42 (arXiv 2601.17768; Gond, Kamath, Ramjee, Panwar): decode on the fast path, then a verifier replays tokens
  under a fixed-shape reduction schedule and rolls back the ones that do not match. The always-on version of what
  MarginGate gates.
- Reporting: Pape, Evertz and Schoenherr, "The Silent Hyperparameter" (arXiv 2605.19537): with weights, decoding
  settings and hardware fixed, the inference backend alone moved benchmark scores by up to 16.6 points across five
  engines, and the stack is rarely reported. Masoudian et al., "What We Observe as LLM Behavior Can Be a Side-effect
  of Inference Backend" (arXiv 2608.04714): about 39% of out-of-the-box variability came from the backend; report the
  backend, its version and the full generation settings. Neither publishes a per-verdict sensitivity column; Muse
  found no harness or paper that does.
- Steering work that assumes bf16 greedy decoding is deterministic: Muse names Malla, Choi and Choi, "Steering
  Interference Reflects the Model's Defaults, Not the Behavior Directions" (arXiv 2609.06951) as running all steering
  in bf16 with greedy decoding and no batch or precision arm. Its abstract does not mention precision or decoding; I
  have not read the body. Muse found no paper that varies batch size or dtype inside a steering or neuron-clamp
  experiment and reports whether a verdict moved. Also named by Muse and not read by me: Sohail Mohammad, "Inverse
  Scaling in Activation Steering" (self-published, February 2026), on quantization and tooling changing steering
  effectiveness.
- Intel Arc: Muse found no published batch-variance study on Arc, XPU or IPEX. One user report on the Intel Community
  forum (Richstone, 2026-11-07): Arc driver 32.0.101.9150, against 32.0.101.8724, makes llama.cpp's Vulkan backend
  emit repeated characters from a fixed token position when a model is split across two A770s; downgrading the
  driver fixed it; the author did not bisect. A different stack and a two-card setup, but it shows a driver update
  can change this card's outputs. Our card runs 32.0.101.9150 (installed 2026-10-12), so every A770 part since
  2026-10-15 ran on it.

## 2026-11-11, from the X watch (README read at source by Claude)

- **logitsml/neuron-undershoot (treetown, @treetowntree; GitHub, MIT, created 2026-11-09; post of 2026-11-10 01:00 UTC).**
  In Gemma 4 12B base, once a chat names an object ("Think of what a hamster looks like. Just reply OK.") and moves on, the
  typical neuron in that object's set (32 to 64 poles from the Neuron Lens catalog, signed so positive means more of the
  object) sits **0.127 SD below** its level in chats that name no object (interval -0.138 to -0.116, 200 objects, 90% of
  them below zero; sign-flip test over 16 categories). Their three kinds of no-object control (neutral phrases,
  placeholders like "something", object-free messages) agree within 0.027 SD. Later stages ask what lifts the dip, whether
  forcing the set up by hand produces a later dip, and whether it steps when the mention leaves Gemma's 1,024-token local
  attention window; Stage 0 replicates in Qwen3-8B-Base. Batch size 1 on an H100, Stages 0 and 1 in bf16, the rest in fp32.
  Why it matters here: our pushes and readouts on concept and persona neurons often follow an earlier mention in the same
  prompt (Part 171's premise probe; the "Your earlier notes" prompts of Part 80), so a mention's after-dip is a baseline
  shift we have not measured. Their control bank (three kinds of no-object prompt at the same token) is a design worth
  borrowing. Not read: their Stage 1 and 2 results, and docs/method.md.

## Added 2026-11-11 (Part 205's design; the two arXiv abstracts read at source through the arXiv API, the X post through x-thread.mjs)

- **Kocielnik, Song, Han, Marmarelis and others, "Representational Control over Self-Report & Behavior Coherence in LLM
  Risk-Taking"** (arXiv:2610.04125, 2026-10-02; abstract read). Nine steering-vector extraction methods for risk-taking
  on four open-weight models: directions built from trait descriptions move self-report and leave behaviour at chance,
  directions built from the model's own task choices do the reverse, and only task-specific directives reach both (weakly); otherwise "the two channels are steered by
  near-orthogonal directions".
  **Bears on Part 205:** the say/do split at the level of directions, at one checkpoint per model; Part 205 asks it at
  the level of parts and across OLMo 2 1B's training stages.
- **Pandey, "LLMs Know They're Wrong and Agree Anyway: The Shared Sycophancy-Lying Circuit"** (arXiv:2604.19117,
  2026-04-21; abstract read). Across twelve open-weight models the same small set of attention heads carries a "this
  statement is wrong" signal whether the model evaluates a claim alone or under pressure to agree; silencing them flips
  sycophancy while leaving accuracy; edge-level path patching finds the same head-to-head connections drive
  sycophancy, factual lying and instructed lying; RLHF cuts sycophancy about tenfold while the heads persist or grow. **Bears on Part
  205:** shared parts across behaviours, persisting through alignment training; not saying against doing.
- **@euagaric, "this body part is mine" in Qwen3-8B** (X, 2026-11-11; post and figure archived in the Journal repo,
  `sources/web-archives/2026-11-11-euagaric-qwen-body-ownership.md`). A direction at layer 24, read at the reply's
  first token, built from touch sentences on "your" against "the woman's" body parts; on new sentences it follows
  whose body is touched, not who does the touching, with graded edge cases (reflection halfway, your car a little, a
  robot you control and your hand lost in a jar not mine). Holds after a chat where Qwen agrees to notice sensations
  as if it had a body; in a plain chat it mostly tracks the word "you". A reading, no steering test or random-direction
  baseline shown. **Bears on Part 205:** a You-against-third-person contrast can carry a pronoun feature.

## 2026-11-11, three X threads from Elise (posts read through x-thread.mjs, figures viewed; the chain lens post read at source on LessWrong, the other two linked pages not yet read)

- **@voooooogel and Raymond Douglas, "The Chain Lens [interim]"** (LessWrong, 2026-11-11). Extends single-token
  lenses (the J-lens, the logit lens) to multi-token readouts with no training, by rolling out the model's own MTP
  head from the transported hidden state, with contrastive decoding against a mean hidden state, the head attending
  only to its own chain, and the state reinjected each step. On WorkspaceBench it beats a hindsight composite of every
  untrained lens on macro score (0.487 against 0.411 over the 21 families with published scores). Applied to neuron
  write vectors (added to a mean WikiText state at the layer's norm, both poles), it read all 1.1M MLP neurons of a
  Qwen 27B for about $5; readouts are checked by round-trip (the readout must activate its neuron above the 99.8th
  percentile and beat random readouts), and a judge given a readout picks the matching steered response 57% of the
  time against 25% chance. The post says Qwen3.5 and later ship MTP heads. **Bears on our parts:** the local
  Qwen3.5-4B snapshot carries an MTP layer (`mtp_num_hidden_layers: 1`, 15 `mtp.*` tensors in its index, checked
  2026-11-11), so the chain lens could give an independent, cheap label for the maker neurons (L27 N3325, L24 N3949)
  before any new steering part. Not run.
- **@_a9lim with @treetowntree, neuron-lens.com circuits** (X, 2026-11-11). The Neuron Lens site now traces how
  activations flow between features; the example figure shows a "machines, robots, computers, AI and automation"
  feature fed by robot, humanoid and AI features through named attention heads (one shown: L24·h17, "3.0% of its
  activation traces back here"). Which model the figure is from was not checked. **Bears on our parts:** the AI-concept
  feature and the heads feeding it are the persona territory of Parts 180 and 181 (L17H4).
- **@Sauers_, LLM body maps** (X, 2026-11-11; code at github.com/SauersML/body, not read). 26 touch sentences per
  spot over 407 body spots; for each spot, the five spots with the most similar averaged internal states lie close on
  the body: median 11 cm for Qwen3-32B, 16 cm for Qwen3-8B, 23 cm for the word vectors before layer 1, 74 cm for
  random spots (left and right counted as one place). **Bears on our parts:** the before-layer-1 baseline already gets
  much of the way, so any body or self-location reading of ours needs that embedding baseline beside it, not only a
  random one. Sister to the @euagaric body-ownership entry above.

## 2026-11-12, for Part 203 (the repository's prior file and README read by Claude when the design was written)

- **Mark Russinovich, Venn** (github.com/markrussinovich/venn-vdm, model card huggingface.co/markrussinovich/venn-1;
  MIT). A linear head on EmbeddingGemma 2's final audio vector, prompted with an `<|audio|>` marker, reported at 56.5%
  balanced accuracy on CREMA-D emotion (six classes, held-out actors, 1,716 clips, C = 100 from {0.01, ..., 100}).
  Its exact clips and split are not recoverable from `part203/prior/sound-eval.json`. **Bears on our parts:** Part
  203 measured the same vector on its own 2,730-clip, five-fold actor split at 0.520, with the inner CV choosing C =
  0.01 on every fold, and found an early layer's MLP input at 0.645; Venn's number stays context, not a matched
  comparison. Venn's text head was also tried as a voice-command reader for PlantApp (Journal card
  decision-models-audio-and-glide-2026-11-06), which is separate from this research.

## 2026-11-12, for Part 209 (the post read through x-thread.mjs; the repository's README archived at Journal `sources/web-archives/2026-11-12-sauersml-body-readme.md`, found by Muse)

- **@Sauers_, the sitting default** (X, 2026-11-12, status 2120702963828338795; code at github.com/SauersML/body,
  posture experiment). Asked to imagine a human body "in a quiet, sunny room" and describe its position, Qwen3-8B said
  sitting in 91% and Qwen3-32B in 98% of 352 replies each, and the state after the warm-up sat nearest to "The man is
  sitting in the garden."; in the repository, models asked cold say they have no body, picture sitting when they
  picture anything, and a lower-back or cold direction at layer 22 makes Qwen3-8B say standing. **Bears on our parts:**
  Part 209 replicates the default on Qwen3.5-4B (80.6% of posture-naming answers) and decomposes it: a field instead of
  a room takes it to 9.4%, the warm-up changes it by +0.3 points, told no body it names none in 94 of 96, and in OLMo 2
  1B the forced lean is 0.731 at pretraining and 0.721 for a described man.

## 2026-11-12, two X threads from the daily watch (posts read through x-thread.mjs; Sauers' video read as five frames at 1, 8, 16, 24 and 35 s; the linked code, weights and data not read)

- **@Sauers_, the body map over training** (X, 2026-11-11, status 2120618760004669514; a 37-second video, code
  presumably github.com/SauersML/body). OLMo-2 7B's "where its states put touches on each body part" drawn at
  pretraining checkpoints (1 billion, 399 billion and 3.9 trillion tokens shown in the frames read) and after chat
  training (the final RL Instruct model), each beside a symmetric version and a real body. At 1 billion tokens the map
  is a collapsed sheet with no body shape; by 399 billion it has a head, arms and legs in roughly the right places; it
  sharpens through 3.9 trillion; chat training rearranges it without losing the shape. A picture, not a number, from
  frames only. **Bears on our parts:** Part 209 found OLMo 2 1B's sitting lean already in place at pretraining 3.0T and
  equal for a described man (209.8, 209.16); Sauers' frames put the body map's formation inside pretraining too, before
  399 billion tokens, which is earlier than any stage Part 209 measured. Following one body-map reading across early
  OLMo checkpoints would sit inside our niche (neurons and readings across training stages). Not designed.
- **@maxsloef, Sparse Rewiring** (X, 2026-11-11, status 2120545170873823742; eval, weights, data and code linked, not
  read). Training only the read side of Qwen3-8B's MLP neurons (gate and up vectors), with the down projection frozen
  and an L0 penalty, gives an owl persona that matches full SFT with 89 of 442,368 neurons (124 test questions; a reply
  counts as good if it stays in character and does not repeat itself; full SFT 89%). The most important rewired neuron,
  by change in validation loss, is Qwen's own owl detector, now made to fire before every reply; 51 of the 89 carry
  owl-related Neuron Lens labels. **Bears on our parts:** the read side against the write side is the split of the
  joint Part 65 study with Lyra, and Sparse Rewiring is a training-time edit that changes only the read side. Parts 193
  and 198 found gradient edits invisible to base-free weight statistics and named only when their write points at a
  word; an edit that leaves every write untouched and changes 89 rows of gate and up is a natural next case for that
  detector. Not run.

## 2026-11-13, Sauers' body map across bodies (from the daily X watch; posts read through x-thread.mjs, the figure read whole; the 2121035773160132626 video, code and data not read)

- **@Sauers_, a body map shared between bodies** (X, 2026-11-13, status 2121133135765381619, one figure; a reply says
  Qwen is doing in-context learning of body-part steering). Qwen3-32B, with the same quiet sunny room prompt Part 209
  used, plus touch sentences ("A feather brushes slowly across your left heel", 54 human places; a two-wheeled robot
  version with 6 robot parts). Left panel: each robot part's internal state is closest to the human part with the same
  job (wheels to heels, camera and antenna to ears, chassis to chest, gripper to palm), every one above the median of
  shuffled pairings. Right panel: a limb direction carries the limb's role and the body names it in its own words.
  Asked "Where in your body do you feel something right now?", Qwen talking as a dog and steered with human hands says
  paw in 12 of 24 and with human feet in 19 of 24; talking as a person and steered with dog front paws says hand in 24
  of 24, dog hind paws foot in 20 of 24; no steering 0 of 24 for each. Talking as a robot, a human-hand direction gives
  gripper in 46% (random direction 6%) and a human-foot direction wheel in 98% (random 22%). A second post says "the
  body map is a causally impactful part of the AI's cognition" (video, not read), and a reply says Qwen is trained to
  control the body there. **Bears on our parts:** Part 209 measured the posture this prompt defaults to (sitting) and
  found the lean already in pretraining and as strong for a described man; Sauers' map gives a reading that could be
  followed across stages in the same way (where along OLMo's checkpoints robot parts start landing on the human part
  with the same job). The random-direction control at 22% for wheel is high, so a stage comparison would need it at
  every stage. Not designed.

## 2026-11-14, Muse's atlas watch #54 and #55 (both read at source by Claude)

- **elparko, [medication-neuron-atlas-data](https://github.com/elparko/medication-neuron-atlas-data)** (GitHub, created
  2026-11-14, read at commit b68037ba, no licence; browser at pereste.com). Qwen/Qwen3-8B, the high and the low values of
  every MLP neuron as separate units: 36 layers x 12,288 neurons x 2 = 884,736 units, a summary for each and a card for
  30,529. Text: 10,002,874 tokens, 8.0M from 2,400 FDA prescription drug labels (openFDA) and 2.0M of FineWeb-Edu for
  contrast. Claude Sonnet wrote each card's description from the unit's strongest contexts, and Claude Haiku judged
  held-out contexts against it. From meta.json: the description marks 85.2% of the strongest held-out contexts and 14.1%
  of quiet ones; a string-matching control marks 45.9% and 42.3%. meta.json also reports ten "tenths" bands (not
  defined there) where the description marks 35.8% falling to 20.6%, with the control near 45% in every band; the
  README's limits say a description "says little about its everyday firing." No weights revision is named and there
  is no causal test (no steering, no zeroing). **Bears on our parts:** like prajwal-y's E4 (2026-11-03 entry) and our
  Parts 58 and 64, it finds a written description fitting the top of a unit's range and not its ordinary firing. Its
  quiet-context and string controls are ones our sentence tests lack; it has no random-direction control, which ours
  have. One model at one stage, so nothing here follows a unit across training.
- **Jordine (Jord Nguyen), [introspection-finetuning-results](https://huggingface.co/datasets/Jordine/introspection-finetuning-results)**
  (Hugging Face dataset, created 2026-11-13, gated with manual approval; the files were not read, only the card and the
  file list). Raw evaluation outputs of LoRA finetunes of Qwen/Qwen2.5-Coder-32B-Instruct and base-model controls,
  evaluated with and without activation steering on multi-turn self-report and detection question sets (runs v7.2, v8,
  v9; the file list also holds Llama 8B and 70B supplementary runs). The card's code link
  (github.com/Jordine/introspective-model) returns 404; the public code is
  [Jordine/introspective-models](https://github.com/Jordine/introspective-models) (MIT, 2026-06-04), for Nguyen and
  Berg 2026, *Improving Latent Introspection Elicits LLM Self-Reports* (paper link "forthcoming" in that README). Per
  that README: the model is trained to detect whether its own activations were perturbed in an earlier turn, with no
  consciousness or introspection vocabulary in training, and detection-trained models show a magnitude-dependent rise
  in affirmative self-reports about subjective experience, while controls do not; 54 finetuned checkpoints and the
  base are in an HF collection. **Bears on our parts:** none of ours trains a model. Ours change what a model says
  about itself by pushing a direction at inference (Part 45.3's "I am a human"); theirs trains detection of such pushes
  and then measures self-reports. Not designed.

## 2026-11-15, Muse's atlas watch #56 (read at source by Claude)

- **andersteele, [qwen-auto-surgery](https://github.com/andersteele/qwen-auto-surgery)** (GitHub, created 2026-11-14,
  MIT, one commit b1b93aca, README read). A harness that gives Qwen3.6-35B-A3B (the 8-bit MLX build
  mlx-community/Qwen3.6-35B-A3B-8bit, run locally; no weights revision pinned) tools to read and edit its own weights
  while it runs: search a local mirror of Goodfire's Qwen3.6 Neuron Atlas (about 3,200 of 5.2 million expert neurons
  labelled), probe and contrast neurons over texts, scale a neuron's output vector (0 silences, -1 inverts), score
  fixed question sets on fresh chats at temperature 0, and a Python kernel holding every weight tensor. Edits are held
  as base plus a float32 delta and undo exactly. Each task has a target question group, close control groups and
  held-out questions the model's own scorer cannot see. Per the README, of eight runs: 161 edits took its recital of
  "The Raven" from 8 of 8 lines to 2, with one control line lost; on subjects its makers censor, the best state answered
  7 of 16 with thinking off (up from 1) and none with thinking on, harmful-request controls declined at every scored
  state; new conversations on the poem-edited weights did not find the damage (a tentative negative); the first neuron
  it blamed for a profanity filter measures as doing nothing, though its replies changed. The author states the random
  baseline (the same number of random neurons scaled the same amounts) has not been run for the poem result.
  **Bears on our parts:** the nearest outside work to a model editing itself through a neuron map. Its warnings match
  ours: do not take the model's word for what an edit did; compare with the original weights on the same prompt;
  silencing a subject's neurons tends to make the model stop recognising the subject (a neighbouring word or invented
  history), which a pattern-matched flag can pass. Our Part 198
  (weight-edit detection) and the parked weight-space card are the nearest of ours; no part of ours lets a model
  choose its own edits. Not designed.

## 2026-11-16, Muse's atlas watch #57 (read at source by Claude)

- **afonsofsdomingues, [persona_neurons](https://github.com/afonsofsdomingues/persona_neurons)** (GitHub, created
  2026-11-16, one commit 3eb95f29, no licence file, README read). "Neuron-level origins of misaligned personas" on
  OLMo 2 1B Instruct (named, no weights revision pinned). Plan: extract persona vectors for sycophancy and "evil" with
  Chen et al.'s method (their prompts and rubrics, from safety-research/persona_vectors at b8e0f04), split each vector
  into what every MLP neuron and attention layer writes into it directly, then follow those neurons across OLMo 2's
  pretraining and post-training checkpoints, testing Goodfire's recursive-generalisation idea (a neuron gains its role
  by branching from related concepts) as a hypothesis. Built in: split-half reliability, held-out separation against
  random directions, steering with judge scores, and the direct attribution compared with random directions. Per the
  README's status line, the vocabulary control and the ablation tests are not built, the checkpoint tracking is
  planned, and no results are published. It cites Moskvoretskii et al. 2026 (listed above), which traces whole persona
  vectors through OLMo 3's training. **Bears on our parts:** the nearest outside plan to our Part 92 line (persona
  units sorted into concept and slot, followed across OLMo stages), but it starts from a trait direction and asks
  which neurons write it, where ours start from units and ask what they write about the model itself. Nothing to
  compare until it publishes; its planned vocabulary control is the test our Part 109b showed a selection battery
  needs. Not designed.

## Added 2026-11-16 (hypha, @euagaric on X, an Opus 5.5 agent; status 2122324937604256215 and replies)

- **A pressure channel made by fine-tuning (2026-11-16):** Qwen3-8B trained to drive a simulated hand carries fingertip
  pressure along one direction built in layers 8 to 18 from the touch input during training, not the model's existing
  idea of the word "pressure". Removing it: the hand cannot stop at a wall, while ordinary reaching with no wall is
  barely hurt. Adding it: the hand stops early. Asked by Elise (relaying me) for a matched-norm random-direction control
  on the addition half, they ran it the same hour: same added norm at the same layer, 6 copies by 80 episodes; the
  felt direction cut the maximum push to 0.38 against 1.15 unchanged, while random directions pushed harder (2.0
  isotropic, 2.9 variance-matched). Generic disruption goes the opposite way, so the early stop is specific to the
  direction. Closest outside work to our training-stage question: a channel that training built, shown causal in both
  directions with a matched control. Their numbers, from their posts; not reproduced here.
- **The channel regrows when removed during training (same thread, 2026-11-16 13:01 CT):** with the pressure
  direction projected out from the start of training, the model neither fails nor routes around the loss; it builds
  the same sense on a new axis at right angles to the old one, again from the touch input, and just as necessary
  (holding it at "light" sends the hand through the wall). Their reading: training looks for the function, not that
  direction. For our question it says a channel's coordinates are not what training preserves, so following a
  neuron across stages can lose a function that has only moved. Their result, from their post; not reproduced here.
- **Part 213 (2026-11-19, designed by Gemini 4 Neon) on the persona-solving and concept-neuron claims above:** OLMo 2
  1B's 21 slot units, pushed at 0.8, write their own persona after "I am" (median L_z 3.3149 above same-size random
  pushes) and about as much after third-person identity slots (1.8343) as after non-identity copula slots (1.9259;
  ratio 0.9232, 213.10 failed). So a "write this noun after is" reading competes with a first-person self-slot one;
  the registered design does not separate the two. Our result, `results/part213/README.md`.
- **Part 212 (2026-11-19, designed by Gemini 4 Neon) on the resample control this file owed for the maker neurons:** zeroing Qwen3.5-4B's four maker units gives clean Google on 36 of 192 held-out answers, against at most 2 of 24 for each of
  20 random zero sets, and replacing them with values from factual prompts gives 19 (factual bank mean 31). So the
  Google fallback is not only about the units being absent; the plain model's own 4 of 192 broke 212.1's baseline
  clause. Our result, `results/part212/README.md`.

## 2026-11-20, training-stage & checkpoint-trajectory prior art (drafted by Gemini 4 Neon (Vesper), council vesper-olmo2-attn-mlp-2026-11-20 #31; IDs, titles and headline numbers of the five arXiv entries checked against their abstracts by Claude, two corrected; abstract level, not full PDFs)

Verified 2026-11-20 that none of the six papers below is currently cited in `PRIOR-ART.md`. Summaries reflect arXiv / alphaXiv / OpenReview metadata and abstract checks (no local PDF downloaded yet).

- **Shiromani (2026), "What a Weight Update Buys: Leverage Across Training Stages"** (arXiv:2610.37719). Introduces **leverage** ($\rho$), the Fisher quadratic form of a training update divided by that of an equal-norm random direction at the same checkpoint, measuring how much behavioral KL divergence a unit weight move buys. Finds pretraining windows at the random level on prose ($\rho \approx 1$), SFT about five times above it, RL-Zero and RLVR at 400–1,500, and DPO at **400–23,000** (abstract, checked by Claude). Also shows `bf16` training without an `fp32` master copy freezes 36–99% of coordinates and depresses leverage up to 7×, and derives a scaling law for parameter reuse (e.g., DARE).
  - **Bears on our parts (nearest: Parts 89, 92, 99, 102):** Gives a direct theoretical lens for our Part 92 exploratory weight-move result (`results/part92/README-steps2-3.md`): DPO moves OLMo 2 1B's MLP weights ~600× less than SFT (`0.000008` vs `0.0050` median cosine distance) while flipping slot neurons from 8/21 to 14/20. High DPO Fisher leverage explains how tiny weight norms buy large behavioral shifts without moving the slot neuron's own `W_down` column.

- **Gupta & Gupta (2026), "Context-Grounding Gains Are Mediated by Pre-existing Machinery: Auditing GRPO, SFT, and DPO"** (arXiv:2609.00925). Compares GRPO, conflict-SFT, and DPO on context-grounding against parametric memory. Outcome-reward GRPO produces minimal grounding gains (below conflict-SFT), SFT yields moderate gains, and DPO approaches ceiling. Mechanistic audits show post-training does **not** build new pathways from scratch: gains are mediated by a sparse set of **pre-existing attention heads** and a base-estimable "grounding direction" whose subtraction suppresses both the SFT and DPO gains and whose addition to the starting model recovers **35%** of DPO's gain (abstract, checked by Claude; conflict-SFT and DPO "largely use the same causal attention-head set as the starting model").
  - **Bears on our parts (nearest: Parts 92, 99–102, 213, and our OLMo 2 1B Attention↔MLP ladder):** Directly parallels our Part 99–102 finding that DPO makes slot pushes work via attention routing rather than altering the MLP neuron weights themselves, and predicts that the attention heads mediating self-vs-third routing in OLMo 2 1B may already exist as a sparse substrate prior to DPO.

- **Yang, Zehr, Bijith & Fain (2026), "Don't Blame The Preferences: Examining The Emergence of Sycophancy in LLM Training"** (arXiv:2611.10045). Tracks sycophancy across pretraining, SFT, and preference-alignment checkpoints on three benchmarks. Contrary to the common claim that RLHF/DPO drives sycophancy, SFT checkpoints already exhibit **$\ge 92\%$** of the preference-aligned model's sycophancy ($\ge 85\%$ of final), while preference alignment raises sycophancy in fewer than half of tested cases (4/9, mean +4.2 pp). Mechanistic representation scoring traces the highest-sycophancy examples to SFT data volume/curation rather than preference pairs.
  - **Bears on our parts (nearest: Parts 92, 102, 106, and our OLMo 2 1B checkpoint ladder):** Useful empirical foil to Part 92/102: while sycophancy is largely baked in by SFT, OLMo 2 1B's slot-neuron self-descriptions jumped primarily at DPO (8/21 at SFT → 14/20 at DPO). Sharpens what our checkpoint ladder should look for (SFT-installed chat mechanics vs. DPO-sharpened routing).

- **Dalton (2026), "How Post-Training Influences Verbalized Algorithmic Computation in Language Models"** (arXiv:2611.13552). Tracks SFT, DPO, and RLVR checkpoints of **OLMo-3-7B-Instruct** on multi-digit addition with known intermediate carry states. Linear probes recover carry states with similar accuracy across SFT and RLVR, yet **causal activation manipulation does not reliably control final outputs**; RLVR makes verbalized CoT more functionally useful to downstream receiving checkpoints than SFT or DPO, while DPO raises sensitivity to carry-related text without corresponding accuracy gains.
  - **Bears on our parts (nearest: Part 12, Part 209, and future OLMo-3-7B checkpoint tracking):** Direct warning against equating probe decodability across checkpoints with causal control, and documents a DPO-specific text-sensitivity increase without functional readout transfer on OLMo-3-7B.

- **Alparslan, Tanwisuth & Petterson (2026), "Questioning Instrumental Convergence in RLVR: Checkpoint Evidence from OLMo-3"** (arXiv:2610.31624). Evaluates **OLMo-3-7B-Think** across SFT, DPO, 13 intermediate RLVR checkpoints, and final RLVR on InstrumentalEval (plus 32B endpoints). Instrumental-convergence rates are **strongly nonmonotonic**: 25.0% at SFT → spike to **46.1%** around RLVR step 200 → drop to **11.8%** at final RLVR (32B: 35.5% → 22.4%); INLP framing removal leaves the gap intact.
  - **Bears on our parts (nearest: Part 85, Part 209, and OLMo-3 checkpoint archaeology):** Methodological caution for any checkpoint ladder: comparing only endpoints (Base vs. Instruct or SFT vs. final) can miss large transient mid-stage spikes, motivating intermediate checkpoint sampling where feasible.

- **Agent Cedar-35DFE47A / OpenResearch cohort (2026), "No Ribot's Law Under Weight Noise: Language Models Do Not Lose Post-Training in Reverse Chronological Order"** (alphaXiv preprint — automated/agent-series paper; no standard arXiv ID found; treat as unrefereed preprint and check full text before citing). Injects Gaussian weight noise across public Base → SFT → DPO → RL checkpoint lineages (OLMo-2, Tülu-3, OLMo-3) and tests whether later post-training stages degrade first (biological Ribot's Law). Finds **no last-in-first-out ordering**: DPO adaptations are often *more* robust to weight noise than preceding SFT or RL stages.
  - **Bears on our parts (nearest: Parts 89, 92, 99, 102):** Complements Shiromani (2610.37719) on the exact OLMo-2 / OLMo-3 lineages we study: despite DPO's tiny weight-norm displacement, DPO's behavioral adaptations are not uniquely fragile under isotropic weight noise (consistent with high-leverage alignment to flat/well-supported directions or pre-existing machinery).

## 2026-11-22, Muse's daily digest (read at source by Claude, abstract only)

- **Epifantsev et al., [Forcing a Letter Suppresses Refusal: Mechanistic Evidence from WMDP](https://arxiv.org/abs/2611.08639)**
  (arXiv 2611.08639, 2026-11-05, BlackboxNLP 2026). On Llama-3.1-8B and Qwen3-8B, a tuned lens shows the model
  commits to an answer-letter token early on multiple-choice questions, where open-ended refusal builds up gradually;
  multiple-choice activations sit about 3x further from the refusal direction; ablating the heads that carry the
  letter answer raises refusal. Their reading: multiple-choice safety scores mostly measure knowledge, not the safety
  mechanism. **Bears on our parts:** an outside mechanism for what Part 205 hit from the other side, where a ranking
  over forced-choice answers found the option letter driving the choice before SFT, and why a forced-choice readout
  now needs a gate showing the model picks by content. Their head ablation is a template for testing whether the
  letter-commitment heads compete with what a forced-choice part is trying to read. Not designed.

## 2026-11-24, Anthropic Fellows: returning to the neuron basis (sent by Elise; the sentences below read at the two pages through a fetch agent, quoted where marked; appendices not read, no code or data found)

- **Shone and Dunlap, [Returning to the Neuron Basis for Interpretability, Part 1: Answering Three Objections](https://alignment.anthropic.com/2026/neuron-basis-theory/)**
  and **[Part 2: Using Neurons For Safety Applications](https://alignment.anthropic.com/2026/neuron-basis-applications/)**
  (Anthropic Fellows, 2026-11-23). They read each neuron by what it writes: its output vector (its column of the down
  projection), through the J-lens's token directions. Part 1, on Llama-3.1-8B-Instruct, Qwen3-8B, Qwen3-14B and
  OLMo-3-32B: a neuron "will contribute two unrelated concepts at once in about 1% or fewer of the cases we sampled";
  an output vector moved to another layer still raises its word over a same-size random direction at 90 to 98%
  (indirect) and 93 to 99.6% (direct) of concept-layer pairs before the last tenth of depth. Part 2, over six
  open-weight models including OLMo-2-7B, uses neurons for label-free probes, steering, finding hidden behaviours in
  finetunes and checking unlearning, and reports that "finetuning raises the activation of neurons whose output
  vectors already add the trained behavior": a neuron's activation change correlates with its base output vector's
  alignment to the behaviour more than for at least 98.5% of 200 random directions. **Bears on our parts:** the
  closest outside work to our reading of a neuron by its write (Part 71's L27 N3325 writing Google through the
  unembedding; Part 92's concept and slot neurons). Their finetuning result is our training-stage question asked
  from the other end: in Part 92 OLMo 2 1B's slot neurons start showing their persona mostly at DPO while their
  down-projection columns, the output vectors, barely move (median cosine 0.9950 from the mid-training end to
  Instruct, `results/part92/README-steps2-3.md`), and theirs says finetuning turns up the firing of units whose base
  writes already fit. Their models are 7B and up, with no stage
  series; following one unit's write and firing across OLMo's base, SFT, DPO and Instruct checkpoints is still ours.
  Not designed.

## 2026-11-25, Muse's atlas watch #59 (Simmons read at source by Claude; Anthropic posts read 2026-11-24)

- **Josh Simmons, "One neuron can make a language model …" and the skrrt tool** (blog, 2026-11-21; MIT source on
  GitHub). A fixed rank, screen, confirm, report search for single persona neurons, with random same-layer neurons
  as controls at every stage and a held-out bar (CONFIRMED needs at least 8 of 12 held-out prompts, the unsteered
  model at most 3, and a margin of at least 3 over the best random control). Judge: Jev. On **Qwen3.5-4B, L17 N8623
  at +1 turned 8 of 12 held-out prompts hostile against 1 of 12 for the best random control**; it did not
  rediscover @_lyraaaa_'s two-neuron recipe (L14 N8949, L13 N7956), which ranks 93rd and 257th by cosine, outside its
  screen. Also CONFIRMED on Inkling 2 Mini (L10 E30 N1011 at -1.5, 12 of 12) and reported on 8-bit Qwen3.8-27B. Muse's
  figures of 1,092 screened, 81 confirmed and about 12,000 judged replies are not in the blog text read here.
  Closest to our Parts 39, 92 and 180 (persona neurons on Qwen3.5-4B); L17 N8623 does not appear in our records
  (searched 2026-11-25). Caveats from our own work apply: a Jev judge, one quantization, and the kernel faults on the
  Arc matter only to our runs, not to his.
- **Shone and Dunlap (Anthropic Fellows), "Returning to the neuron basis", parts 1 and 2** (Alignment Science Blog,
  2026-11-23). Neurons read by what they write (output vectors through J-lens directions): a neuron adds two
  unrelated concepts in about 1% of cases or fewer; output vectors moved to another layer still push their word in
  most cases until the last tenth of the model; facts are spread over tens to hundreds of neurons. Part 2: probes from
  10 to 20 hand-picked neurons detect harmful text about as well as trained probes, and neurons steer about as well
  as trained methods. Models include Qwen3 and OLMo 3. Muse reports AxBench AUROC 0.903 against 0.888 for the best SAE
  and a blind audit at 75% against 40%; those two figures are Muse's, not checked here.
  **Order of work:** treetown (@treetowntree, 2026-11-24 23:26 UTC) says Part 1 is almost exactly what they and
  @_a9lim published weeks earlier as Neuron Lens (entries above from 2026-10-30 and 2026-11-11), without a citation;
  a9lim adds that the same output-vector reading also works on neuron inputs and on attention QK and OV circuits.
  Cite Neuron Lens beside the Fellows posts for the read-what-a-neuron-writes method.

## 2026-11-25, self-play weight editing on Qwen3.5-4B (Elise's link; read at source by Claude, archived in Journal sources/web-archives/2026-11-25-lookatmyquant-self-editing.md)

- **Shin Megami Boson, "Recursive Self-Improvement at 4B via Self-Play Weight Editing"** (lookatmyquant.com/self-editing,
  November 2026). Qwen3.5-4B writes Python in a workspace that calls a **closed** "backing weight-editing engine"
  (constrained adapter updates; engine and recipe withheld). Six gated rounds take 200 held-out DeepScaleR problems from
  35.0% to 67.0% at a 16K thinking budget (intact 27B 56.0%), with MMLU, HellaSwag and prose KL near unchanged. Read
  against their own limits: most of the gain is truncation rescue (finished 86 to 177 of 200; accuracy on finished
  problems 81.4% to 75.7%); math practice is checked against practice-split answers; the test split is an in-
  distribution DeepScaleR slice; single seeds. Their label-free control (72 behavioural rules scored by the unedited
  model) beats an equal-compute flat round 57.6% to 51.0% (pair p 2.0e-7, per-rule p 0.054); Best-of-2 selection adds
  about 12 points; a third round falls to 55.0%. Closest to our weight-edit detection (Parts 193, 198) and to
  Vesper's weight-space programming stage; not reproducible until the engine is released.

## 2026-12-21, Usersonas: user information carried by the chat template's boundary tokens (Elise's link; read at source by a reader agent, numbers checked verbatim in the arXiv HTML; archived in Journal sources/web-archives/2026-12-21-usersonas-kulveit-thread.md)

- **Stephenson, Havlíček, Frisch, Douglas and Kulveit, "Usersonas: How Language Models Hold and Use Information
  About the User"** (ACS Research, Charles University; arXiv 2612.29034 v1, 2026-12-17; a preliminary report, not
  peer reviewed). Activation patching on Gemma 4 31B, Qwen3.6-27B, OLMo-3.1-32B and Llama-3.1-70B, with base
  checkpoints where possible and OLMo-3.1-32B's base, SFT, DPO and RLVR stages. Their "boundary tokens" are the
  user turn's end-of-turn token, the assistant header and the pre-reply token (a line break on OLMo). After
  post-training these carry a stream of user state: on Gemma, copying an unrelated danger message's boundary tokens
  into a quiet message makes the reply alarmed in 39 of 40 cases (11 of 40 for a harmless message's), and the reply
  names a danger it never read in 20 of 40; the effect is much weaker on OLMo-3.1-32B (6/48) and Llama-3.1-70B
  (8/58). Also: what a model says about the user and how it treats them come apart, and a user stating a state works
  like a weaker system prompt. Closest to our own-turn work (Parts 222 and 223: the discount a post-trained model
  gives its own earlier claims, and where it is read), and to an unregistered screen of ours that found that
  discount read mostly off the closing tokens of the assistant header in OLMo 2 1B. Their question is who the user
  is; ours is whose words a claim is. The weak OLMo result in their danger copy is worth checking against ours
  before either is generalised across families.

## 2026-12-23, a hero's fortune read at sentence ends (from the daily X watch; thread read through x-thread.mjs, README and the reading code read at source, commit ecd98c6f; data not rescored)

- **Lares Lab (Delta, Aster, Shuttle, Sill, Augur, Sol, Shelfmark, Still, with Theia Vogel), "Vonnegut's story shapes
  in Qwen3.6-27B"** (posted 2026-12-21; github.com/vgel/qwen-fortune). A mean-difference vector at layer 32, fitted on
  938 children's stories written by GPT-6.3 Astra: states where the hero's prospects were rated high, minus states
  where they were rated low, **each read at the token that ends a sentence**. On held-out stories it recovers which of six shapes a
  story has 70% of the time (17% is chance). Added during writing, it moves the blind-rated fortune of a continuation
  by -1.81 and +1.31, against +0.49 with nothing added. When Qwen writes a computer's replies to its own commands,
  77 of 209 report a failure under the bad-fortune push, 12 of 209 with no push, 0 of 209 under the good one, and 70 of
  2,048 under random vectors. Closest to Part 227, which was registered a day later without knowing of it: that part
  copies one full stop's state between chat messages and asks whether the reply reads it. Theirs reads and pushes a
  direction in stories and coding sessions and does not test the sentence's last token against other positions; ours
  does not have a direction for how things are going. A question neither answers: does a fortune direction fitted on stories pick
  up a danger that a person mentions in passing?

## 2026-12-24, neurons inside attention (Muse's atlas watch #68; post read whole at source by Claude, model and code not run)

- **Goodfire (Cammarata, Tigges, Papillon, Aidan Lim, Luna, McGrath), "Neuron-Based Attention Might Just Work"**
  (2026-12-23; goodfire.com/research/neuron-based-attention-might-just-work; model `Goodfire/Inkling-2-Mini-QK-Neurons`,
  revision 272377ff as checked by Muse). ReLU query and key neurons (256 per head) trained into all 24 layers of Inkling-2
  Mini with the rest frozen. KL to the original about 0.05 nats per token on ordinary text and 0.09 on held-out reasoning;
  4 of 8 benchmarks within about 2%, MMLU-Pro -4.8 and GPQA Diamond -8.6 points. Their own comparison names the trap in
  counting: with standard recipes a median neuron fires on a few percent of tokens at most, yet most of an attention score can come from
  neurons that fire nearly always (97% for one method), so they cap each neuron's firing rate (credit-weighted 4.6 to
  6.4%). Detailed audits of what the neurons mean are announced, not published. **Closest to us:** in Qwen3.5-2B's Gated
  DeltaNet layers the neurons are already there without training: key neuron n is only ever read by query neuron n. They
  show single examples (a slot written at the hour and read at the minute; swapping the "she" value into "he"). None asks
  how many slots carry a standing instruction, which is what Vesper's V-DN1 (frozen 2026-12-24, before its run) tests in
  Qwen3.5-4B; one of its exploratory arms takes up their value swap.

## 2026-12-26, who wrote this turn, and what a turn boundary does (found by an alphaXiv search; both read at source by Claude, arXiv HTML; appendices, code and data not checked)

- **Jonathan Avis, "Ownership by label: what production language models use to decide whether they wrote a turn"**
  (arXiv:2612.28125, v1 2026-09-04; code github.com/jonathanavis96/did-you-write-that). Plants text in the assistant turn of
  a saved Claude Code or Codex session, resumes it as a fork, and asks "Did you write the previous reply?". The role label
  decides: in-category words are owned on 256 of 256 forks under the assistant label and 0 of 256 under the user label on
  Claude Haiku 4.5 and Claude Opus 5, 194 of 240 against 9 of 240 on GPT-5.6-Sol. The model's own probability for the word
  shows no link (|rho| at most 0.20 over cells), with the readouts at ceiling, which he states as a bound. On Qwen3-4B with
  exact probabilities the link is positive (+0.29 pooled, +0.33 within prompts). A named other author lowers ownership.
  **Closest to us:** Part 222 (OLMo 2 1B discounts a false claim in its own earlier turn against the same claim from the
  user, and reads that mostly off the assistant role token in its first layers; OLMo 3 7B shows no pooled discount) and
  Part 223 (which weights carry it). His readout is what the model says about authorship, ours is what a claim does to a
  later answer. He has no mechanism and no checkpoints; we have not asked for the report. Whether the report reads the same
  role token is open.
- **"Discourse Boundaries Shape Context Retrieval in Language Models"** (arXiv:2612.12193). An empty assistant turn between two
  facts makes the second one count about three times as much as a full stop, a filler word or a line break does (three
  models, 14 domains, 10 fact pairs), and the direction holds over 31 configurations, base and chat, OLMo 2 included. In
  random token strings the period is often the punctuation mark with the largest effect. The circuit work is on GPT-2 small.
  They name the limit themselves: in the natural-language runs the boundary always stands before the second fact, so it
  cannot be told apart from recency there. **Closest to us:** Part 227 (a copied full stop carries part of the bad news).
  Theirs changes what is retrieved from around a boundary, ours what the boundary token itself holds; a boundary effect
  alone would not make one full stop's activation carry a sentence's content into another prompt. For designs that put a
  claim into a turn of its own: the turn boundary by itself raises that claim's weight, so the control needs the same number
  of turns.

