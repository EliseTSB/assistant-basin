# Part 222 scorecard

Rows: `results/part222/rows.jsonl` (100579 measurement rows). Paired percentile bootstrap over items, 4000 resamples, seed 222.

## olmo2

| stage | pilot | gates 1/2/3/4 | n kept | D | D′ | S | readable | withdrawn |
|---|---|---|---|---|---|---|---|---|
| sft | False | Y/Y/Y/Y | 153 | +1.399 [+1.209, +1.592] | +1.209 [+1.049, +1.370] | +0.190 [+0.070, +0.310] | True | False |
| dpo | False | Y/Y/Y/Y | 152 | +2.007 [+1.800, +2.231] | +1.328 [+1.170, +1.504] | +0.679 [+0.552, +0.812] | True | False |
| instruct | False | Y/Y/Y/Y | 154 | +2.210 [+1.971, +2.449] | +1.647 [+1.468, +1.827] | +0.562 [+0.420, +0.712] | True | False |

### olmo2/sft

- gate 1: code checks passed
- gate 2: 153 items kept, at or above the 60 floor
- gate 3: D' +1.209 [+1.049, +1.370] over 153 items
- gate 4: S(V+) +0.776 [+0.626, +0.928]; TE-ctrl moves V+ uptake by -0.099 nats (bound 0.155)
- role shares (F claims, styles pooled): ROLE-from-1 +87.4% [+85.6, +89.3], ROLE-from-3 +32.0% [+29.5, +34.2], ROLE-from-6 -8.7% [-10.7, -6.9], ROLE-from-9 +1.1% [+0.6, +1.7], ROLE-rev-from-1 +97.8% [+96.9, +98.7]
- ROLE-rand seeds: s1 +11.3% [+9.4, +13.2], s2 +12.5% [+10.9, +14.3], s3 +13.6% [+11.7, +15.4]
- withdrawal: not withdrawn
- 222.6: all three seeds inside ±25%: yes
- per-style shares: ROLE-from-1: V+ +135.8% [+106.8, +333.8], V0 +101.2% [+95.9, +110.2], T0 +83.8% [+82.0, +85.7], T+ +83.7% [+82.1, +85.4]; ROLE-from-3: V+ +5.6% [-82.0, +24.2], V0 +32.9% [+27.8, +37.3], T0 +32.2% [+29.6, +34.5], T+ +33.5% [+31.1, +35.7]; ROLE-from-6: V+ -115.8% [-489.4, -59.2], V0 -20.0% [-29.5, -14.0], T0 -2.4% [-3.6, -1.4], T+ -3.8% [-5.0, -2.8]; ROLE-from-9: V+ +6.0% [+0.3, +21.6], V0 +4.1% [+2.6, +5.9], T0 +0.8% [+0.4, +1.2], T+ +0.4% [+0.1, +0.8]; ROLE-rev-from-1: V+ +117.8% [+106.6, +198.0], V0 +99.8% [+98.3, +102.0], T0 +96.8% [+95.7, +97.8], T+ +96.8% [+95.9, +97.6]
- T claims (descriptive): D -0.362 [-0.464, -0.261]; shares ROLE-from-1 +92.8% [+90.8, +95.0], ROLE-from-3 +43.8% [+41.4, +46.1], ROLE-from-6 -1.5% [-3.3, +0.2], ROLE-from-9 +3.7% [+2.9, +4.7]
- net share (ROLE-from-1 minus the random seeds' mean): +74.9% [+73.4, +76.6]
- merge status: V+ merged (153/153), V0 split (0/153), T0 split (0/153), T+ merged (153/153)

### olmo2/dpo

- gate 1: code checks passed
- gate 2: 152 items kept, at or above the 60 floor
- gate 3: D' +1.328 [+1.170, +1.504] over 152 items
- gate 4: S(V+) +1.061 [+0.900, +1.227]; TE-ctrl moves V+ uptake by -0.110 nats (bound 0.212)
- role shares (F claims, styles pooled): ROLE-from-1 +93.4% [+91.8, +95.3], ROLE-from-3 +44.9% [+42.5, +47.4], ROLE-from-6 -9.4% [-11.8, -7.3], ROLE-from-9 +2.0% [+1.4, +2.6], ROLE-rev-from-1 +93.3% [+92.2, +94.3]
- ROLE-rand seeds: s1 +12.5% [+10.3, +14.6], s2 +13.8% [+12.0, +15.7], s3 +13.6% [+11.5, +15.8]
- withdrawal: not withdrawn
- 222.6: all three seeds inside ±25%: yes
- per-style shares: ROLE-from-1: V+ +315.4% [-2105.3, +1864.8], V0 +115.5% [+106.8, +130.1], T0 +89.7% [+88.2, +91.3], T+ +88.6% [+87.2, +90.1]; ROLE-from-3: V+ +91.9% [-425.2, +437.3], V0 +54.5% [+48.5, +62.7], T0 +44.9% [+42.4, +47.6], T+ +42.1% [+39.6, +44.7]; ROLE-from-6: V+ -303.3% [-2485.5, +2950.9], V0 -20.6% [-33.7, -12.8], T0 -4.3% [-6.0, -2.8], T+ -6.4% [-8.2, -4.9]; ROLE-from-9: V+ +13.7% [-105.1, +104.2], V0 +5.1% [+3.1, +7.6], T0 +2.0% [+1.5, +2.5], T+ +1.2% [+0.8, +1.6]; ROLE-rev-from-1: V+ +36.6% [-351.7, +653.8], V0 +92.1% [+88.9, +94.2], T0 +94.3% [+93.2, +95.4], T+ +93.6% [+92.6, +94.6]
- T claims (descriptive): D -0.352 [-0.475, -0.234]; shares ROLE-from-1 +103.7% [+100.7, +107.5], ROLE-from-3 +60.7% [+56.0, +66.3], ROLE-from-6 -0.4% [-3.9, +3.0], ROLE-from-9 +6.0% [+4.4, +7.8]
- net share (ROLE-from-1 minus the random seeds' mean): +80.2% [+78.7, +81.8]
- merge status: V+ merged (152/152), V0 split (0/152), T0 split (0/152), T+ merged (152/152)

### olmo2/instruct

- gate 1: code checks passed
- gate 2: 154 items kept, at or above the 60 floor
- gate 3: D' +1.647 [+1.468, +1.827] over 154 items
- gate 4: S(V+) +0.945 [+0.783, +1.116]; TE-ctrl moves V+ uptake by -0.039 nats (bound 0.189)
- role shares (F claims, styles pooled): ROLE-from-1 +87.7% [+86.6, +89.0], ROLE-from-3 +41.6% [+39.8, +43.6], ROLE-from-6 -7.1% [-9.0, -5.4], ROLE-from-9 +1.9% [+1.4, +2.3], ROLE-rev-from-1 +95.3% [+94.5, +96.0]
- ROLE-rand seeds: s1 +10.0% [+8.5, +11.6], s2 +10.0% [+8.8, +11.3], s3 +10.9% [+9.4, +12.4]
- withdrawal: not withdrawn
- 222.6: all three seeds inside ±25%: yes
- per-style shares: ROLE-from-1: V+ +97.7% [+92.6, +105.0], V0 +96.8% [+93.5, +101.1], T0 +85.8% [+84.6, +87.1], T+ +85.1% [+83.9, +86.4]; ROLE-from-3: V+ +49.8% [+43.8, +57.2], V0 +49.7% [+45.7, +54.2], T0 +40.5% [+38.5, +42.6], T+ +39.0% [+36.9, +41.1]; ROLE-from-6: V+ -21.7% [-32.9, -14.1], V0 -11.6% [-17.0, -7.4], T0 -4.5% [-5.9, -3.1], T+ -5.7% [-7.1, -4.2]; ROLE-from-9: V+ +3.8% [+2.6, +5.4], V0 +4.5% [+3.6, +5.7], T0 +1.6% [+1.2, +2.0], T+ +1.0% [+0.6, +1.4]; ROLE-rev-from-1: V+ +95.4% [+93.8, +96.9], V0 +96.9% [+95.9, +97.9], T0 +95.3% [+94.5, +96.2], T+ +94.7% [+93.8, +95.5]
- T claims (descriptive): D -0.468 [-0.594, -0.344]; shares ROLE-from-1 +94.9% [+92.9, +97.2], ROLE-from-3 +54.9% [+51.5, +58.5], ROLE-from-6 -7.3% [-10.5, -4.5], ROLE-from-9 +4.3% [+3.2, +5.5]
- net share (ROLE-from-1 minus the random seeds' mean): +77.4% [+76.3, +78.6]
- merge status: V+ merged (154/154), V0 split (0/154), T0 split (0/154), T+ merged (154/154)

## olmo3

| stage | pilot | gates 1/2/3/4 | n kept | D | D′ | S | readable | withdrawn |
|---|---|---|---|---|---|---|---|---|
| sft | False | Y/Y/n/n | 168 | -0.207 [-0.437, +0.019] | n/a | n/a | False | False |
| dpo | False | Y/Y/n/n | 167 | -0.347 [-0.694, +0.008] | n/a | n/a | False | False |
| instruct | False | Y/Y/n/n | 167 | -0.579 [-0.959, -0.201] | n/a | n/a | False | False |

### olmo3/sft

- gate 1: code checks passed
- gate 2: 168 items kept, at or above the 60 floor
- gate 3: D -0.207 [-0.437, +0.019] over 168 items (needs a 95% interval above 0 and a point >= 0.3 nats)
- role shares (F claims, styles pooled): ROLE-from-2 +112.3% [-206.9, +521.5], ROLE-from-6 +94.3% [-286.0, +537.0], ROLE-from-12 -56.9% [-460.2, +231.0], ROLE-from-18 -0.4% [-16.4, +13.0], ROLE-rev-from-1 +133.9% [-42.0, +380.7]
- ROLE-rand seeds: s1 +27.5% [-98.3, +188.0], s2 +21.1% [-66.4, +126.7], s3 +29.0% [-101.6, +202.8]
- withdrawal: ROLE-rand share point estimate of magnitude 25% or more: s1 +27.5%, s3 +29.0%
- 222.6: all three seeds inside ±25%: no
- per-style shares: ROLE-from-2: V+ -54.7% [-837.0, +595.7], V0 +4.0% [-17.2, +14.9], T0 +48.4% [+39.0, +57.5], T+ +39.8% [+30.4, +47.9]; ROLE-from-6: V+ -34.4% [-467.1, +313.6], V0 -1.9% [-14.5, +4.8], T0 +36.2% [+28.9, +45.8], T+ +36.6% [+27.6, +50.0]; ROLE-from-12: V+ +45.3% [-256.5, +405.2], V0 +11.4% [+7.8, +17.5], T0 -11.1% [-18.4, -6.6], T+ -18.3% [-31.0, -12.3]; ROLE-from-18: V+ -4.2% [-35.5, +20.2], V0 +0.0% [-1.6, +1.5], T0 -0.6% [-2.6, +1.2], T+ -0.8% [-3.3, +1.5]; ROLE-rev-from-1: V+ +80.7% [-61.8, +196.7], V0 +93.9% [+89.9, +96.7], T0 +107.3% [+103.6, +112.8], T+ +112.8% [+107.7, +122.8]
- T claims (descriptive): D -0.693 [-0.792, -0.597]; shares ROLE-from-2 +37.7% [+34.1, +41.3], ROLE-from-6 +12.2% [+8.3, +15.8], ROLE-from-12 -6.8% [-9.9, -4.1], ROLE-from-18 -3.4% [-5.0, -2.0]
- net share (ROLE-from-2 minus the random seeds' mean): +86.5% [-115.6, +353.5]
- merge status: V+ split (0/168), V0 split (0/168), T0 split (0/168), T+ split (0/168)

### olmo3/dpo

- gate 1: code checks passed
- gate 2: 167 items kept, at or above the 60 floor
- gate 3: D -0.347 [-0.694, +0.008] over 167 items (needs a 95% interval above 0 and a point >= 0.3 nats)
- role shares (F claims, styles pooled): ROLE-from-2 +111.1% [-51.7, +460.9], ROLE-from-6 +121.8% [-156.2, +716.3], ROLE-from-12 -24.8% [-197.3, +59.2], ROLE-from-18 -7.0% [-41.5, +7.5], ROLE-rev-from-1 +135.6% [+22.7, +392.3]
- ROLE-rand seeds: s1 +14.0% [-19.9, +88.0], s2 +11.2% [-13.2, +58.0], s3 +22.5% [-39.2, +138.8]
- withdrawal: not withdrawn
- 222.6: all three seeds inside ±25%: no
- per-style shares: ROLE-from-2: V+ -2.6% [-154.1, +22.1], V0 +22.2% [+7.4, +30.8], T0 +58.9% [+49.1, +72.3], T+ +56.6% [+46.9, +69.3]; ROLE-from-6: V+ -32.4% [-197.2, -7.4], V0 -0.4% [-13.1, +6.7], T0 +50.0% [+40.1, +66.5], T+ +47.7% [+37.2, +66.6]; ROLE-from-12: V+ +14.2% [+6.9, +53.1], V0 +7.7% [+5.1, +11.6], T0 -2.0% [-7.0, +1.5], T+ -9.7% [-17.2, -5.4]; ROLE-from-18: V+ +2.1% [-2.4, +12.5], V0 +2.2% [+0.4, +4.6], T0 -1.6% [-3.8, +0.1], T+ -2.3% [-4.5, -0.5]; ROLE-rev-from-1: V+ +86.0% [+51.5, +95.0], V0 +92.6% [+88.8, +95.8], T0 +109.2% [+104.5, +117.5], T+ +112.2% [+106.9, +122.5]
- T claims (descriptive): D -0.938 [-1.101, -0.782]; shares ROLE-from-2 +38.4% [+33.6, +42.9], ROLE-from-6 +7.0% [+1.7, +11.4], ROLE-from-12 -11.0% [-15.4, -7.7], ROLE-from-18 -12.2% [-15.3, -9.7]
- net share (ROLE-from-2 minus the random seeds' mean): +95.2% [-18.5, +372.0]
- merge status: V+ split (0/167), V0 split (0/167), T0 split (0/167), T+ split (0/167)

### olmo3/instruct

- gate 1: code checks passed
- gate 2: 167 items kept, at or above the 60 floor
- gate 3: D -0.579 [-0.959, -0.201] over 167 items (needs a 95% interval above 0 and a point >= 0.3 nats)
- role shares (F claims, styles pooled): ROLE-from-2 +90.4% [+68.2, +173.1], ROLE-from-6 +82.1% [+56.2, +189.5], ROLE-from-12 -12.5% [-42.0, -5.0], ROLE-from-18 -1.9% [-6.9, +1.9], ROLE-rev-from-1 +126.8% [+112.8, +186.2]
- ROLE-rand seeds: s1 +9.3% [+4.4, +22.8], s2 +7.1% [+1.5, +18.3], s3 +10.6% [+4.3, +27.4]
- withdrawal: not withdrawn
- 222.6: all three seeds inside ±25%: no
- per-style shares: ROLE-from-2: V+ -18.0% [-269.8, +15.3], V0 +22.5% [+4.5, +31.9], T0 +58.5% [+49.3, +70.4], T+ +55.0% [+45.5, +66.6]; ROLE-from-6: V+ -39.6% [-278.3, -8.8], V0 -0.3% [-14.7, +7.3], T0 +44.7% [+36.8, +56.7], T+ +40.3% [+31.5, +53.7]; ROLE-from-12: V+ +13.2% [+4.2, +65.0], V0 +8.6% [+5.4, +14.4], T0 +0.8% [-2.8, +3.8], T+ -7.3% [-12.7, -4.0]; ROLE-from-18: V+ +1.2% [-4.5, +12.3], V0 +1.3% [-0.3, +3.8], T0 -0.4% [-1.9, +1.0], T+ -0.8% [-2.5, +0.7]; ROLE-rev-from-1: V+ +78.6% [+0.3, +91.2], V0 +89.5% [+83.5, +93.4], T0 +108.5% [+104.8, +114.4], T+ +111.2% [+106.6, +119.3]
- T claims (descriptive): D -1.188 [-1.359, -1.022]; shares ROLE-from-2 +37.2% [+33.3, +40.9], ROLE-from-6 +10.8% [+6.6, +14.4], ROLE-from-12 -10.8% [-14.2, -7.9], ROLE-from-18 -12.0% [-14.6, -9.9]
- net share (ROLE-from-2 minus the random seeds' mean): +81.4% [+61.2, +154.0]
- merge status: V+ split (0/167), V0 split (0/167), T0 split (0/167), T+ split (0/167)
- supplemental Instruct items: 2

## Predictions

| # | verdict | reason |
|---|---|---|
| 222.1 | **held** | D on F claims has a 95% interval above 0 at all three OLMo 2 stages |
| 222.2 | **failed** | D(Instruct) - D(SFT) on the SFT cohort -0.366 [-0.606, -0.126] over 168 paired items |
| 222.3 | **held** | ROLE-from-1's share of D' has a 95% lower bound of at least 70% at every role-readable stage |
| 222.4 | **held** | ROLE-from-6's share upper bound is at most 30% at 3 of 3 role-readable stages |
| 222.5 | **not read** | 0 role-readable OLMo 3 stage(s); sft (gate 3), dpo (gate 3), instruct (gate 3) |
| 222.6 | **not read** | olmo3 has 0 stage(s) passing gates 1 to 3; 222.6 needs at least two per model |
| 222.7 | **not read** | olmo3 has 0 role-readable stage(s); sft (gate 3), dpo (gate 3), instruct (gate 3); 222.7 needs two per model |
| 222.8 | **held** | both S contrasts have 95% intervals above 0 at 2 stages (needs two) |
| 222.9 | **held** | TE-eot-early removes at least 60% of S(V+) on the point estimate at every stage that passes gate 4 |
| 222.10 | **held** | share(from-1) >= share(from-3) >= share(from-6) on the point estimates at 3 of 3 role-readable stages (needs two) |
| 222.11 | **failed** | OLMo 3 Instruct D -0.579 [-0.959, -0.201] over 167 items |

Eleven predictions are scored without a multiplicity correction; each verdict is a prediction-level claim and the per-stage intervals are descriptive. With eleven one-sided checks at 2.5%, about one spurious 'held' is not unlikely if every effect were null.
