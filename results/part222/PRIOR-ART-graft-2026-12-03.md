# Prior art: grafting post-trained early layers onto a base model

Searched 2026-12-03 via OpenAlex, arXiv abstract pages, ACL Anthology and the Eleos
blog/repo (DuckDuckGo and SearX served captchas; every citation below was opened and
quoted from source).

**The planned test.** Graft the first *k* layers (k≈1–6) of a post-trained OLMo
checkpoint onto the base model and the reverse, then measure the "own-turn discount": a
false claim in the model's own earlier assistant turn moves its answer less than the same
claim from the user. Part 222 localises the discount to the assistant role token in the
first ~5 layers.

---

## 1. Layer grafting / chimeras between base and post-trained checkpoints

**Shiller (Eleos AI Research), "LLM Introspection: Where are we now?", 1 Dec 2026.**
<https://blog.eleosai.org/p/llm-introspection-where-are-we-now> · code:
<https://github.com/Eleos-AI-Research/llm_introspection_where_are_we_now>
*Did:* built chimeras — "graft pretrained model layers from after the concept injection
site onto the slice of the post-trained model from before the injection site" — on OLMo
3.1 32B, Gemma 3 27B, Qwen 2.5 32B. The repo gives the exact recipe: post-trained
embeddings + decoder layers 0..L, earlier-stage layers L+1.., plus the earlier model's
final norm and lm_head; tokenizer and chat template from the post-trained model. **One
splice point per model, one direction only** (L=25 of 64 layers for OLMo 3.1 32B, 37 for
Gemma 3 27B, 38 for Qwen 2.5 32B). Rates, test/control: OLMo base→Instruct 33.9/26.5,
Instruct 10.1/0.0, **chimera 16.8/1.4**; SFT→DPO 34.5/20.7 → 13.8/0.3 → 19.2/0.3; Gemma
38.7/41.2 → 39.9/0.0 → 31.9/13.7; Qwen 60.3/24.4 → 6.7/0.0 → 15.2/0.0.
*Closeness:* extremely close in method, adjacent in question.
*Answers us?* Partly. It shows post-trained early layers carry the difference, and states
the role-token hypothesis in almost our words: "One plausible explanation of this result
is that early layers might contribute to setting and adjusting something like a prior
expectation for the sort of being that is responsible for producing the current text
(based on superficial conversational cues in the early layers) … The model sees things
like the 'assistant' role label in the context history and very early on settles on an
expectation that the current speaker is the kind of being to deny having mental states."
That is speculation, and the dependent variable is concept-injection denial, not
own-turn trust.

**Laubrock, "Represented but misread: Post-training changes how language models read out
what they represent", arXiv 2611.26584, 19 Nov 2026.** <https://arxiv.org/abs/2611.26584>
*Did:* the closest methodological match. "Model stitching … combines the embedding and
the first ℓ layers of one checkpoint with the remaining layers, final normalization and
output layer of another, passing the residual stream at the junction on unchanged." Done
in **both directions**, sweeping ℓ, on six base/post-trained pairs including **OLMo 2 7B
and OLMo 3 7B**, Apertus, Gemma 3 4B/12B, Qwen3 8B. Early layers carry the effect: on
short chats, "The first 8 base layers of Apertus restored the base level under SFT upper
layers (−0.27), and the first 4 base layers of OLMo 2 removed most of its gain (+0.10)";
the reverse needed 16 SFT layers ("−0.70 and +0.27"). Activation patching puts the OLMo
2 change at the statement positions (82% transferred at layer 12).
*Closeness:* our recipe almost verbatim, including the k=1..8 range.
*Answers us?* No, but it answers section 1. The dependent variable is authorship/truth
judgment, not own-turn trust. Its caveat is one our design must respect: "the early-layer
weights of a checkpoint suffice to carry the difference into an otherwise foreign
network; they do not by themselves show that the difference is computed there." It also
finds hybrids outside their parents' range (6/18 and 4/18), so chimera overshoot needs a
control task.

**Sharma & Trivedi, "Representational Inertia: Activation Stitching Reverses Fine-Tuned
Behavior in LLMs", arXiv 2611.36390, 26 Nov 2026.** <https://arxiv.org/abs/2611.36390>
Supplies precursor activations at one intermediate layer across six base/aligned pairs;
"a single stitch at intermediate depth returns the model to precursor behavior."
Activation-level, not weight grafts, but it is the strongest evidence that fine-tuned
behaviour rides on reusable base computation — the premise of our test.

**Bansal, Nakkiran & Barak, "Revisiting Model Stitching…", NeurIPS 2021.**
<https://proceedings.neurips.cc/paper_files/paper/2021/hash/01ded4259d101feb739b06c399e9cd9c-Abstract.html>
Origin of the method; nothing on post-training.

**Superficial-alignment line.** LIMA (arXiv 2305.11206); URial (arXiv 2312.01552);
"Revisiting the Superficial Alignment Hypothesis" (arXiv 2410.03717); "Operationalising…"
(arXiv 2602.15829). Alignment changes format far more than capability — consistent with
a shallow effect, none of it measured by grafting.

**Counter-evidence on location.** "Safety Layers in Aligned LLMs" (arXiv 2408.17003)
finds a contiguous **middle**-layer block holding refusal; "A Layer-wise Analysis of
Supervised Fine-Tuning" (ACL 2026, arXiv 2604.11838) finds "middle layers (20%–80%) are
stable, whereas final layers exhibit high sensitivity" (1B–32B, incl. OLMo2-7B); deep
layers are prunable (arXiv 2403.17887). Early-layer localisation is task-dependent, so
report ours as one task's result, not a law.

---

## 2. Trusting the own assistant turn vs the user turn

**Pan et al., "User-Assistant Bias in LLMs", Findings of ACL 2026, pp. 9218–9241.**
<https://aclanthology.org/2026.findings-acl.449/>
*Did:* names our exact dependent variable — "the tendency of an LLM to preferentially
rely on information from either the user or assistant role when they provide incompatible
information about the same entity in the context history" — and benchmarks it (UserAssist)
on 52 frontier models. "Most of the instruction-tuned models exhibit strong user bias,
whereas base and reasoning models are close to neutral"; "human-preference alignment
amplifies user bias, while reasoning fine-tuning reduces it"; DPO can move the bias either
way.
*Closeness:* highest on the behaviour itself.
*Answers us?* It says *whether* the discount exists and which training stages create it.
It does no grafting and no localisation — exactly our gap.

**Wang et al., "Prefill Awareness in Large Language Models", arXiv 2606.12747, Jun 2026.**
<https://arxiv.org/abs/2606.12747> Tests whether models distinguish tampered from
untampered **assistant-side** context: "Claude Opus 4.5 detects prefills opposing its
preferences in 9-35% of cases with a 0% false positive rate", and "models often revert
towards baseline behavior without explicitly reporting that the prefill was foreign."
Behavioral, frontier-only, no localisation — but it warns that some of any "discount"
could be detection-and-reversion rather than deference.

**Meng et al., "Dialogue Injection Attack", arXiv 2503.08195.**
<https://arxiv.org/abs/2503.08195> Fabricated prior turns raise attack success against
Llama-3.1 and GPT-4o; needs only chat-template knowledge. Assistant-turn content is
causally potent in the opposite sign.

**Wallace et al., "The Instruction Hierarchy", arXiv 2404.13208.** Privilege ordering
system > user > assistant — the assumption that role tokens carry authority.

**Davidson et al., "Self-Recognition in Language Models", arXiv 2407.06946.**
<https://arxiv.org/abs/2407.06946> No consistent self-recognition in ten models; "LMs
seek to pick the 'best' answer, regardless of its origin." A useful null for any "the
model knows it wrote this" mechanism.

**Sharma et al., "Towards Understanding Sycophancy in Language Models", 2023**
(W4387892136). Preference models reward sycophancy; RLHF amplifies agreement with user
beliefs — the user-side half of the asymmetry.

---

## 3. Interpretability of chat-template role tokens

**Sun et al., "Massive Activations in LLMs", arXiv 2402.17762.**
<https://arxiv.org/abs/2402.17762> A few tokens, often BOS or delimiters, carry
activations orders of magnitude larger and act as fixed biases — the most plausible route
by which a role token sets an early "who is speaking" prior.

**Gu et al., "When Attention Sink Emerges in Language Models", arXiv 2410.10781.**
<https://arxiv.org/abs/2410.10781> The first token absorbs large attention "even if it is
not semantically important"; sinks act as key biases. Directly relevant to "the assistant
role token is read in the first ~5 layers".

**Wu et al., "Instructional Segment Embedding", arXiv 2410.09102.** Role-specific segment
embeddings are needed to make hierarchy adherence work, implying the stock role signal is
weak — supports studying where it is actually read.

**"ChatInject: Abusing Chat Templates for Prompt Injection in LLM Agents", ICLR 2026.**
Role-marker parsing is exploitable; role tokens are load-bearing in deployment.

No paper found probes or ablates the assistant role token itself as the carrier of a trust
asymmetry; the nearest is Eleos' untested early-layer/role-label conjecture.

---

## Verdict

**Partly done — and the pieces are close enough that framing matters.**

1. The *method* is not new. Base↔post-trained chimeras are established: Eleos (single
   splice, one direction, 27–32B), Laubrock (embedding + first ℓ layers, **both
   directions, ℓ swept, OLMo 2 7B and OLMo 3 7B**), CAST at activation level. Our k=1..6
   sweep is essentially Laubrock's Figure 6A design.
2. The *phenomenon* is not new. Pan et al. benchmark the user-vs-assistant reliance
   asymmetry across 52 models and show base models are neutral.
3. Genuinely open is the **intersection**: nobody measures the own-turn discount as a
   function of graft depth — whether swapping 1–6 layers installs or removes it, and
   whether that tracks the assistant role token. Eleos speculates the mechanism but tests
   a different behaviour; Laubrock grafts but measures authorship judgments; Pan measures
   the bias but does no localisation.

Claim novelty for the combination and the dependent variable, not for grafting. Cite
Eleos and Laubrock as the method's origin and closest competition, run both directions
plus a counterfact-style control for chimera overshoot, and expect k≈4–8 to matter given
Laubrock's "first 4 base layers … removed most of its gain". The 1B scale is a real
increment: neither Eleos (27–32B) nor Laubrock (4–12B) went that small.
