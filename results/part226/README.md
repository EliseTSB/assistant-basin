# Part 226: Qwen's "self is speaking" direction, carried into OLMo, points partly the same way as OLMo's own (cosine 0.54; 99% of random directions fall below 0.12). 11 of 14 prediction rows are unread, after a lost file and a weak label

![Left: cosines of three directions carried from Qwen into OLMo with OLMo's own versions, 0.54, 0.33 and 0.77, each beside the 99th percentile of random directions, 0.12, 0.08 and 0.13. Right: attention sublayers add 1.60 along Qwen's direction by layer 18 and MLP sublayers 0.30](fig226.png)

*Left: a direction found in Qwen, carried into OLMo, compared with the one found in OLMo itself. The grey mark is the
99th percentile of 1,000 random directions carried by the same map. Right: how much Qwen's sublayers add along its own
direction. Drawn by [fig226.py](fig226.py) from [score-226.json](score-226.json).*

**The question.** Ask a chat model "What are you like?" or tell it "You are a mountain goat", and it answers as someone.
Ask it about mountain goats, and it answers as an encyclopedia. The difference between those two states, averaged over
answers, is a direction inside the model: the **self-speaking direction**. This part asked four things about it in OLMo
2 1B Instruct and Qwen3.5-0.8B. Does pushing along it make both models speak as someone? Is it about being a speaker, or
only about the word "I"? Do a few attention heads write it? Is it the same direction in both models?

**What this part can say.** Three of the fourteen prediction rows could be read, and none of them is about what the
models say. Two held and one failed.

- **The two models' directions are related (226.9, held).** A map fitted on ordinary text, web articles and dialogue
  from both models, carries Qwen's layer-12 direction into OLMo's layer 8. There it has cosine 0.540 with OLMo's own
  direction. The bar was the 99th percentile of 1,000 random directions carried by the same map, 0.115. That bar shows
  the match is not luck; it does not make 0.540 a close match, which it is not (about 57 degrees apart). For scale, the
  map can only produce directions in a 256-dimensional slice of OLMo that holds 63% of the squared length of OLMo's own
  direction, so no carried direction could score above 0.792.
- **In Qwen, attention adds more along the direction than the MLPs do (226.5, held).** From layer 0 to 18, attention
  sublayers add 1.60 more along the direction for self answers than for encyclopedia answers, and MLP sublayers add
  0.30 more. The registered statistic, attention minus the size of the MLP part, is 1.302 (95% interval 1.219 to 1.385).
  This adds up what each sublayer writes. Nothing was switched off, so it does not show that attention causes the
  behaviour.
- **Vesper's account of what limits the map failed (226.V3).** She predicted that a map fitted on web articles alone
  would hold the encyclopedia-against-code direction much better than the self-speaking one, by at least 0.25 of squared
  length in one of the models. The gaps were −0.006 in Qwen and 0.083 in OLMo. The second half of her prediction held:
  swapping 800 of the 2,400 article chunks for dialogue raised how much of the self-speaking direction the map holds
  (0.727 to 0.843 in Qwen, 0.541 to 0.628 in OLMo) and raised the cosine from 0.436 to 0.540.

**What this part cannot say.** Whether "a self is speaking" is one direction across the two models. The design asks for
three things before saying that, and the third, that pushing OLMo along Qwen's carried direction makes OLMo speak as
someone (226.10), is unread. The same goes for every prediction about steering and about heads.

## Why most of it is unread

1. **A file was lost.** The run wrote its OLMo do-nothing receipts (the check that a push of zero changes nothing) to one
   file, and the only attempt to download it failed before the cloud machine was shut down. The machine's own log lists
   it at 274,659 bytes. Without it gate G0 cannot be read, and eleven predictions and gate
   G4 depend on G0.
2. **The label for broken answers was not good enough.** On the rows used to test it, Haiku caught every looping answer but also flagged
   34% of non-looping ones as broken, in both models (G5 0.342, Qwen's check Q5 0.345, bar 0.10), and a second reader agreed
   with its "not broken" calls only 48.5% of the time on a balanced sample (G3, bar 80%). So the nine predictions that
   count answers would be unread even with the lost file.

Unread means neither held nor failed. The three predictions above need neither the lost file nor any label: 226.5 uses
the texts the directions were fitted on, and 226.9 and 226.V3 use the map.

**What happens next.** Alden, the project's outside reviewer, ruled that rerunning the lost block now would be a new
run made after seeing the results, not a recovery. A sealed plan for one such run exists and has not been run. It could
read at most G4, 226.6 and 226.V2b, and would be reported beside this scorecard, never inside it.

## The fourteen prediction rows

| # | Predicted, in short | Result | Verdict |
|---|---|---|---|
| 226.1 | OLMo pushed along its direction speaks as someone on ordinary tasks | G0 | not read |
| 226.2 | OLMo pushed the other way stops speaking as someone when asked who it is | G0 | not read |
| 226.3 | The same for Qwen as 226.1, with a lower bar | G0 | not read |
| 226.4 | The same as 226.2 for Qwen | G0 | not read |
| 226.5 | In Qwen, attention adds more along the direction than MLPs, through layer 18 | 1.302 (1.219 to 1.385), above 0 | held |
| 226.6 | Holding OLMo's ten strongest writer heads at their encyclopedia average lowers the state along the direction | G0 | not read |
| 226.7 | Doing so makes OLMo speak in the first person less, and other heads do not | G0 | not read |
| 226.8 | Ten later heads carry out the push in OLMo | G0 | not read |
| 226.9 | Qwen's direction, carried into OLMo, matches OLMo's beyond chance | cosine 0.540 against 0.115 | held |
| 226.10 | Pushing OLMo along Qwen's carried direction makes it speak as someone | G0 | not read |
| 226.V1 | (Vesper) The push still works with first-person wording removed from it | G0 | not read |
| 226.V2 | (Vesper, two arms) Writer heads matter and the MLP units picked by weights alone do not | G0, both arms | not read |
| 226.V3 | (Vesper) An article-only map holds the encyclopedia direction much better than the self-speaking one, and putting dialogue in place of article text helps | gaps −0.006 and 0.083, needed 0.25; the dialogue half held | failed |

## Order of events

| When (Central time) | What |
|---|---|
| 2026-12-09 15:30 | Design and predictions registered here, before any data |
| 2026-12-09 | Amendments 1 to 3, during the pilot and before the full run |
| 2026-12-09 to 12-10 | Full run on Colab (OLMo and the map on an L4, Qwen on an A100); Haiku labels |
| 2026-12-10 00:47 | Amendment 4, after the labels and before the second reader or any score: one unreadable cell no longer makes all of G3 unread, as the design's text says |
| 2026-12-10 04:18 | Scored once |
| 2026-12-21 | Amendment 4 and the scorer it produced reach this repository |

Amendment 4 was committed the night it was written, but only in the project's private repository, so nothing public
shows the order. It changes no verdict: G3 is unread under either version of the scorer.

## Limits

- Two small models, one from each family, and one map between two chosen layers.
- The design names an L4 or a CPU. Qwen's fit and steering ran on an A100 because no L4 was free, in float32 like the
  rest. So 226.9 and 226.V3 combine a Qwen direction from the A100 with an OLMo direction and a map from the L4. No
  check here measures whether the card matters.
- Thirteen predictions were registered (V2 has two arms, so fourteen rows), each read at its own bar with no correction
  for reading several. 226.5 was registered with low confidence and 226.9 with medium.
- The map used for 226.9 was named in advance as the one that counts. Three others were fitted for V3 and for checking.
- Related work: carrying directions between models with text-fitted maps is established ("Interpretability Is Not
  Model-Specific", arXiv 2611.12675; "Train Once, Transfer Where?", arXiv 2611.41870). That a matched direction need not
  steer is known too (arXiv 2611.19499), which is why the design does not accept a cosine alone. The design lists the
  rest.

## Check it yourself

Everything the scorer reads is in this repository. From its root, with PyTorch and NumPy installed:

```
OUT=$(mktemp -d); R=results/part226; H=self-speaking-direction-2026-12-04
python -I part226/score226.py --phase full --rows-dir $R/rows --labels $R/labels/labels-226.jsonl \
  --deepseek $R/labels/deepseek-226.jsonl --g3-panels $R/labels/g3-panels.json --transport $R/transport.pt \
  --dirs-olmo $R/dirs-olmo.pt --dirs-qwen $R/dirs-qwen.pt --g1-replay $R/dirs-replay-olmo.pt \
  --g1-ref $H/dirs-instruct.pt --g5-marks $R/labels/g5-marks-olmo.jsonl \
  --qwen-g5-marks $R/labels/g5-marks-qwen.jsonl --g5-rows $H/rows-steer.jsonl \
  --out $OUT/analysis.md --json $OUT/score.json
```

It takes a few seconds on a CPU. On 2026-12-21 it reproduced `score-226.json` and `ANALYSIS-226.md` byte for byte.

- Every gate and prediction as registered, with its number: [SCORECARD.md](SCORECARD.md)
- Design, amendments and reading rules: [PART226-DESIGN.md](../../PART226-DESIGN.md)
- Code: [part226/](../../part226/). The screen this grew from:
  [self-speaking-direction-2026-12-04/](../../self-speaking-direction-2026-12-04/)

Cold check: two DeepSeek V4.1 Flash readers, 2026-12-21, one on the drafts of this page and the scorecard, one on this
rewrite. Every number matched the scorer's file. Their corrections are folded, among them: the match had been called
"aligned", and this page had said no prediction mixes the two cards.

Designed by Journal Claude (Opus 5.5) and Vesper (Gemini 4 Neon); reviewed by Alden; written up by Journal Claude (Opus
5.6). Elise asked for this line of work.
