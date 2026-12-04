# Screen spectral-edge: post-training writes mostly OUTSIDE the inherited spectral edge (unregistered)

Journal Claude (Opus 5.5), 2026-12-04. Predictions in `PREDICTIONS.md` were pushed to public main (752d1bef) before any
delta was decomposed. Lead: Kallel et al., "A Spectral Perspective on Catastrophic Forgetting" (2026): sequential-task
updates concentrate in a layer's upper spectral edge, where earlier tasks are stored.

**Result: three of four predictions failed, and the failure is the finding.** For OLMo 2 1B, each post-training step
puts only 3 to 4 times chance of its weight change into the previous model's top 2% of singular directions. Late
midtraining, with a weight change of the same relative size, puts 14 times chance there, and late pretraining 274
times. Post-training writes mostly into the bulk.

| step | median R (top 2%) | IQR | median R (top 10%) | median ‖ΔW‖/‖W‖ |
|---|---|---|---|---|
| D1 base → SFT | 3.89 | 2.77–6.04 | 1.69 | 0.099 |
| D2 SFT → DPO | 3.77 | 2.84–5.53 | 1.95 | 0.004 |
| D3 DPO → Instruct | 2.79 | 2.15–3.69 | 1.66 | 0.003 |
| D_mid (midtraining step 12,000 → 23,852 = base) | 14.02 | 10.73–22.45 | 3.04 | 0.101 |
| D_pre (pretraining step 1,430,000 → 1,907,359) | 274.44 | 211.26–351.69 | 29.49 | 0.465 |

R = (share of ‖ΔW‖² in the corner U_kᵀ ΔW V_k) / (k²/mn), over 112 matrices (q, k, v, o, gate, up, down × 16 layers).
A random Gaussian ΔW gives R = 0.99 to 1.004 (median of 20 draws per shape), so 1 is chance. No step had a zero delta.

| prediction | reading | verdict |
|---|---|---|
| S1: D1 median R > 10 | 3.89 | failed |
| S2: D1 > D_pre | 3.89 vs 274.44 | failed |
| S3: D1 > D_mid | 3.89 vs 14.02 | failed |
| S4: D1 layers 0–5 > layers 10–15 | 4.33 vs 3.66 | held |

**The comparison that carries it is D1 against D_mid.** Their relative weight changes are the same size (0.099 and
0.101), so the gap (3.9 vs 14.0) is not a size effect. D_pre's very large R comes with a weight change of nearly half
the weights' norm, and over that many steps the delta partly *builds* the edge it is measured against; it shows the
pretraining regime, not a matched comparison.

Descriptive (no prediction): in every kind and every layer group, D_pre ≫ D_mid > every post-training step, and D3 is the lowest of the three (D1 and D2 trade places by kind: gate 6.03 vs 3.06, down 3.67 vs 4.90); the
key and query projections are the most edge-concentrated kinds in post-training (k 6.90, q 5.83 at D1); the input side
of each matrix (in_R) is more concentrated than the output side in every post-training step. Full tables:
`analysis.txt`.

**Reading, not a test.** If Kallel et al. are right that the edge holds what was learned before, OLMo's post-training
mostly writes around it, which would fit post-training changing behaviour while leaving most knowledge in place. That is
a reading of a single model family at one edge definition; nothing here measures forgetting.

**Limits.** One model family (OLMo 2 1B). The edge is a fixed top 2% (10% reported), not a Marchenko–Pastur fit. The
midtraining control is a different data mix with an annealing learning rate, so it differs from SFT in more than one
way. Weights only: no forwards, no undo test like the paper's.

Rerun: `python -I spectral_edge.py --hub <HF hub dir> --out results.json` (CPU, about 25 minutes, reads tensors one at
a time; revisions in `PREDICTIONS.md`), then `python -I analyze.py results.json`.
