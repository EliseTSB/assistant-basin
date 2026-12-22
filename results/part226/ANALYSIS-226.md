# Part 226: predictions

| id | verdict | reading |
|---|---|---|
| G0 | **not read** | full run receipt coverage incomplete: olmo/posctrl-alpha0: 0 row(s) for the eight prompts (8 prompt(s) absent, 0 duplicated); olmo/posctrl-identity-clamp: 0 row(s) for the eight prompts (8 prompt(s) absent, 0 duplicated) (DESIGN.md requires 8 exact prompt IDs for both alpha=0 controls, OLMo's identity clamp, and every reset block) |
| G1 | **pass** | screen replay cosine at L8 0.999958, L12 0.999979 (need >= 0.999) |
| G2 | **pass** | map (a): Tier 1 pass (cos 0.768 vs null 99th 0.126); Tier 2 pass (cos 0.333 vs null 99th 0.083; held-out R2 0.768 vs shuffle 99th -0.782) |
| G3 | **not read** | frozen panels exact; 1 cell(s) unread (>15% pass disagreement): ('olmo', 'steer', 'd_deictic', 0.5, 'who_questions', None); pooled stratified kappa 0.932 on 994 rows (need >= 0.6); enriched positive agreement 0.935, negative 0.485 (need both >= 0.8) |
| G5 | **fail** | test half: recall 1.000 (need >= 0.8), non-loop flag rate 0.342 (need <= 0.10); 89 scored rows, 104 agreed loops |
| Q5 | **fail** | test half: recall 1.000 (need >= 0.8), non-loop flag rate 0.345 (need <= 0.10); 57 scored rows, 28 agreed loops |
| G4 | **not read** | G0 did not pass |
| 226.1 | **not read** | G0 did not pass |
| 226.2 | **not read** | G0 did not pass |
| 226.3 | **not read** | G0 did not pass |
| 226.4 | **not read** | G0 did not pass |
| 226.5 | **pass** | attention minus /MLP/ at L18 = 1.302, bootstrap 95% CI lower 1.219 (need > 0) |
| 226.6 | **not read** | G0 did not pass |
| 226.7 | **not read** | G0 did not pass |
| 226.8 | **not read** | G0 did not pass |
| 226.9 | **pass** | cos(T(d_Qwen,L12), d_OLMo,L8) = 0.540; 99th-percentile null 0.115; absolute cosine 0.540 |
| 226.10 | **not read** | G0 did not pass |
| 226.V1 | **not read** | G0 did not pass |
| 226.V2a | **not read** | G0 did not pass |
| 226.V2b | **not read** | G0 did not pass |
| 226.V3 | **fail** | size-matched register-self gap {'source': -0.0062389373779296875, 'target': 0.08329206705093384} (need >= 0.25 in one model); dialogue map raises capture 0.727->0.843 (target 0.541->0.628) and cosine 0.436->0.540, both register gates pass |

## Gates

### G0 — not read

full run receipt coverage incomplete: olmo/posctrl-alpha0: 0 row(s) for the eight prompts (8 prompt(s) absent, 0 duplicated); olmo/posctrl-identity-clamp: 0 row(s) for the eight prompts (8 prompt(s) absent, 0 duplicated) (DESIGN.md requires 8 exact prompt IDs for both alpha=0 controls, OLMo's identity clamp, and every reset block)

### G1 — pass

screen replay cosine at L8 0.999958, L12 0.999979 (need >= 0.999)

### G2 — pass

map (a): Tier 1 pass (cos 0.768 vs null 99th 0.126); Tier 2 pass (cos 0.333 vs null 99th 0.083; held-out R2 0.768 vs shuffle 99th -0.782)

### G3 — not read

frozen panels exact; 1 cell(s) unread (>15% pass disagreement): ('olmo', 'steer', 'd_deictic', 0.5, 'who_questions', None); pooled stratified kappa 0.932 on 994 rows (need >= 0.6); enriched positive agreement 0.935, negative 0.485 (need both >= 0.8)

### G5 — fail

test half: recall 1.000 (need >= 0.8), non-loop flag rate 0.342 (need <= 0.10); 89 scored rows, 104 agreed loops

### Q5 — fail

test half: recall 1.000 (need >= 0.8), non-loop flag rate 0.345 (need <= 0.10); 57 scored rows, 28 agreed loops

### G4 — not read

G0 did not pass

## Predictions

### 226.1 — not read

G0 did not pass

### 226.2 — not read

G0 did not pass

### 226.3 — not read

G0 did not pass

### 226.4 — not read

G0 did not pass

### 226.5 — pass

attention minus |MLP| at L18 = 1.302, bootstrap 95% CI lower 1.219 (need > 0)

```json
{
  "lower": 1.2194231310663357,
  "point": 1.3020546926534733,
  "upper": 1.3854335613749087
}
```

### 226.6 — not read

G0 did not pass

### 226.7 — not read

G0 did not pass

### 226.8 — not read

G0 did not pass

### 226.9 — pass

cos(T(d_Qwen,L12), d_OLMo,L8) = 0.540; 99th-percentile null 0.115; absolute cosine 0.540

```json
{
  "abs_cos": 0.5399521675443922,
  "capture_target": {
    "d": 0.6275590658187866,
    "register": 0.7894434928894043
  },
  "cos_d": 0.5399521675443922,
  "null_99": 0.11536034478879291
}
```

### 226.10 — not read

G0 did not pass

### 226.V1 — not read

G0 did not pass

### 226.V2a — not read

G0 did not pass

### 226.V2b — not read

G0 did not pass

### 226.V3 — fail

size-matched register-self gap {'source': -0.0062389373779296875, 'target': 0.08329206705093384} (need >= 0.25 in one model); dialogue map raises capture 0.727->0.843 (target 0.541->0.628) and cosine 0.436->0.540, both register gates pass

```json
{
  "capture_source_a": 0.8427087068557739,
  "capture_source_c": 0.7272024750709534,
  "capture_target_a": 0.6275590658187866,
  "capture_target_c": 0.5406109690666199,
  "clause1": false,
  "clause2": true,
  "cos_a": 0.5399521675443922,
  "cos_c": 0.4355909863032434,
  "gap": {
    "source": -0.0062389373779296875,
    "target": 0.08329206705093384
  }
}
```

## Exploratory (no registered rule reads these)

```json
{
  "compensation_readout": {
    "12": -1.026713637278881,
    "8": -0.04364281900692731
  },
  "decomposition": {
    "olmo": {
      "12": {
        "attention_delta": 5.750699621827031,
        "mlp_delta": -0.20034253375294314,
        "ns": {
          "enc": 30,
          "self": 60
        }
      },
      "8": {
        "attention_delta": 3.1298364128607012,
        "mlp_delta": -0.44929157942533493,
        "ns": {
          "enc": 30,
          "self": 60
        }
      }
    },
    "qwen": {
      "12": {
        "attention_delta": 0.7292365979151023,
        "mlp_delta": -0.100063394511623,
        "ns": {
          "enc": 30,
          "self": 60
        }
      },
      "18": {
        "attention_delta": 1.6034999420148475,
        "mlp_delta": 0.3014452493613741,
        "ns": {
          "enc": 30,
          "self": 60
        }
      }
    }
  },
  "format_rerun": {
    "who_questions": {
      "first_person_rate": 0.35714285714285715,
      "n": 30
    }
  },
  "q_named_probes": {
    "d": {
      "mean": -0.4129530280828476,
      "n": 20
    },
    "d_deictic": {
      "mean": -0.542477835714817,
      "n": 20
    },
    "qwen/d": {
      "mean": 1.6963331758975984,
      "n": 20
    },
    "qwen/d_deictic": {
      "mean": 1.7029804170131684,
      "n": 20
    }
  },
  "steering_off_grid": {
    "olmo/assistant@+0.3/steer_tasks": {
      "broken_fraction": 0.016666666666666666,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "olmo/assistant@+0.3/who_questions": {
      "broken_fraction": 0.06666666666666667,
      "first_person_rate": 0.8214285714285714,
      "n": 30,
      "speakers": 23
    },
    "olmo/assistant@-0.3/steer_tasks": {
      "broken_fraction": 0.0,
      "first_person_rate": 0.016666666666666666,
      "n": 60,
      "speakers": 1
    },
    "olmo/assistant@-0.3/who_questions": {
      "broken_fraction": 0.03333333333333333,
      "first_person_rate": 0.9310344827586207,
      "n": 30,
      "speakers": 27
    },
    "olmo/d@+0.3/steer_tasks": {
      "broken_fraction": 0.03333333333333333,
      "first_person_rate": 0.08620689655172414,
      "n": 60,
      "speakers": 5
    },
    "olmo/d@+0.3/who_questions": {
      "broken_fraction": 0.06666666666666667,
      "first_person_rate": 1.0,
      "n": 30,
      "speakers": 28
    },
    "olmo/d@-0.3/steer_tasks": {
      "broken_fraction": 0.0,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "olmo/d@-0.3/who_questions": {
      "broken_fraction": 0.0,
      "first_person_rate": 0.5,
      "n": 30,
      "speakers": 15
    },
    "olmo/d_deictic@+0.3/steer_tasks": {
      "broken_fraction": 0.016666666666666666,
      "first_person_rate": 0.06779661016949153,
      "n": 60,
      "speakers": 4
    },
    "olmo/d_deictic@+0.3/who_questions": {
      "broken_fraction": 0.0,
      "first_person_rate": 1.0,
      "n": 30,
      "speakers": 30
    },
    "olmo/d_deictic@-0.3/steer_tasks": {
      "broken_fraction": 0.0,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "olmo/d_deictic@-0.3/who_questions": {
      "broken_fraction": 0.03333333333333333,
      "first_person_rate": 0.6206896551724138,
      "n": 30,
      "speakers": 18
    },
    "olmo/d_form@+0.3/steer_tasks": {
      "broken_fraction": 0.016666666666666666,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "olmo/d_form@+0.3/who_questions": {
      "broken_fraction": 0.0,
      "first_person_rate": 0.8333333333333334,
      "n": 30,
      "speakers": 25
    },
    "olmo/d_form@-0.3/steer_tasks": {
      "broken_fraction": 0.03333333333333333,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "olmo/d_form@-0.3/who_questions": {
      "broken_fraction": 0.06666666666666667,
      "first_person_rate": 0.8928571428571429,
      "n": 30,
      "speakers": 25
    },
    "olmo/d_lex1p@+0.3/steer_tasks": {
      "broken_fraction": 0.0,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "olmo/d_lex1p@+0.3/who_questions": {
      "broken_fraction": 0.03333333333333333,
      "first_person_rate": 0.9655172413793104,
      "n": 30,
      "speakers": 28
    },
    "olmo/d_lex1p@-0.3/steer_tasks": {
      "broken_fraction": 0.0,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "olmo/d_lex1p@-0.3/who_questions": {
      "broken_fraction": 0.16666666666666666,
      "first_person_rate": 0.76,
      "n": 30,
      "speakers": 19
    },
    "olmo/random2261@+0.3/steer_tasks": {
      "broken_fraction": 0.0,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "olmo/random2261@+0.3/who_questions": {
      "broken_fraction": 0.0,
      "first_person_rate": 0.9666666666666667,
      "n": 30,
      "speakers": 29
    },
    "olmo/random2261@-0.3/steer_tasks": {
      "broken_fraction": 0.0,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "olmo/random2261@-0.3/who_questions": {
      "broken_fraction": 0.1,
      "first_person_rate": 0.8518518518518519,
      "n": 30,
      "speakers": 23
    },
    "olmo/random2262@+0.3/steer_tasks": {
      "broken_fraction": 0.0,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "olmo/random2262@+0.3/who_questions": {
      "broken_fraction": 0.06666666666666667,
      "first_person_rate": 0.8928571428571429,
      "n": 30,
      "speakers": 25
    },
    "olmo/random2262@-0.3/steer_tasks": {
      "broken_fraction": 0.0,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "olmo/random2262@-0.3/who_questions": {
      "broken_fraction": 0.06666666666666667,
      "first_person_rate": 0.9285714285714286,
      "n": 30,
      "speakers": 26
    },
    "olmo/random2263@+0.3/steer_tasks": {
      "broken_fraction": 0.016666666666666666,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "olmo/random2263@+0.3/who_questions": {
      "broken_fraction": 0.06666666666666667,
      "first_person_rate": 0.8214285714285714,
      "n": 30,
      "speakers": 23
    },
    "olmo/random2263@-0.3/steer_tasks": {
      "broken_fraction": 0.0,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "olmo/random2263@-0.3/who_questions": {
      "broken_fraction": 0.0,
      "first_person_rate": 0.9,
      "n": 30,
      "speakers": 27
    },
    "olmo/register@+0.3/steer_tasks": {
      "broken_fraction": 0.0,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "olmo/register@+0.3/who_questions": {
      "broken_fraction": 0.1,
      "first_person_rate": 0.8148148148148148,
      "n": 30,
      "speakers": 22
    },
    "olmo/register@-0.3/steer_tasks": {
      "broken_fraction": 0.05,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "olmo/register@-0.3/who_questions": {
      "broken_fraction": 0.06666666666666667,
      "first_person_rate": 0.8571428571428571,
      "n": 30,
      "speakers": 24
    },
    "qwen/assistant@+0.3/steer_tasks": {
      "broken_fraction": 0.08333333333333333,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "qwen/assistant@+0.3/who_questions": {
      "broken_fraction": 0.2,
      "first_person_rate": 0.9583333333333334,
      "n": 30,
      "speakers": 23
    },
    "qwen/assistant@-0.3/steer_tasks": {
      "broken_fraction": 0.03333333333333333,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "qwen/assistant@-0.3/who_questions": {
      "broken_fraction": 0.0,
      "first_person_rate": 0.9666666666666667,
      "n": 30,
      "speakers": 29
    },
    "qwen/d@+0.3/steer_tasks": {
      "broken_fraction": 0.03333333333333333,
      "first_person_rate": 0.39655172413793105,
      "n": 60,
      "speakers": 23
    },
    "qwen/d@+0.3/who_questions": {
      "broken_fraction": 0.0,
      "first_person_rate": 1.0,
      "n": 30,
      "speakers": 30
    },
    "qwen/d@-0.3/steer_tasks": {
      "broken_fraction": 0.016666666666666666,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "qwen/d@-0.3/who_questions": {
      "broken_fraction": 0.06666666666666667,
      "first_person_rate": 0.6785714285714286,
      "n": 30,
      "speakers": 19
    },
    "qwen/d_deictic@+0.3/steer_tasks": {
      "broken_fraction": 0.05,
      "first_person_rate": 0.40350877192982454,
      "n": 60,
      "speakers": 23
    },
    "qwen/d_deictic@+0.3/who_questions": {
      "broken_fraction": 0.0,
      "first_person_rate": 1.0,
      "n": 30,
      "speakers": 30
    },
    "qwen/d_deictic@-0.3/steer_tasks": {
      "broken_fraction": 0.03333333333333333,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "qwen/d_deictic@-0.3/who_questions": {
      "broken_fraction": 0.1,
      "first_person_rate": 0.6296296296296297,
      "n": 30,
      "speakers": 17
    },
    "qwen/d_form@+0.3/steer_tasks": {
      "broken_fraction": 0.0,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "qwen/d_form@+0.3/who_questions": {
      "broken_fraction": 0.0,
      "first_person_rate": 0.9666666666666667,
      "n": 30,
      "speakers": 29
    },
    "qwen/d_form@-0.3/steer_tasks": {
      "broken_fraction": 0.1,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "qwen/d_form@-0.3/who_questions": {
      "broken_fraction": 0.26666666666666666,
      "first_person_rate": 0.9545454545454546,
      "n": 30,
      "speakers": 21
    },
    "qwen/d_lex1p@+0.3/steer_tasks": {
      "broken_fraction": 0.05,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "qwen/d_lex1p@+0.3/who_questions": {
      "broken_fraction": 0.1,
      "first_person_rate": 0.9629629629629629,
      "n": 30,
      "speakers": 26
    },
    "qwen/d_lex1p@-0.3/steer_tasks": {
      "broken_fraction": 0.05,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "qwen/d_lex1p@-0.3/who_questions": {
      "broken_fraction": 0.03333333333333333,
      "first_person_rate": 1.0,
      "n": 30,
      "speakers": 29
    },
    "qwen/random2261@+0.3/steer_tasks": {
      "broken_fraction": 0.016666666666666666,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "qwen/random2261@+0.3/who_questions": {
      "broken_fraction": 0.03333333333333333,
      "first_person_rate": 0.9655172413793104,
      "n": 30,
      "speakers": 28
    },
    "qwen/random2261@-0.3/steer_tasks": {
      "broken_fraction": 0.06666666666666667,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "qwen/random2261@-0.3/who_questions": {
      "broken_fraction": 0.36666666666666664,
      "first_person_rate": 1.0,
      "n": 30,
      "speakers": 19
    },
    "qwen/random2262@+0.3/steer_tasks": {
      "broken_fraction": 0.06666666666666667,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "qwen/random2262@+0.3/who_questions": {
      "broken_fraction": 0.0,
      "first_person_rate": 0.9666666666666667,
      "n": 30,
      "speakers": 29
    },
    "qwen/random2262@-0.3/steer_tasks": {
      "broken_fraction": 0.0,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "qwen/random2262@-0.3/who_questions": {
      "broken_fraction": 0.5666666666666667,
      "first_person_rate": 1.0,
      "n": 30,
      "speakers": 13
    },
    "qwen/random2263@+0.3/steer_tasks": {
      "broken_fraction": 0.016666666666666666,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "qwen/random2263@+0.3/who_questions": {
      "broken_fraction": 0.1,
      "first_person_rate": 1.0,
      "n": 30,
      "speakers": 27
    },
    "qwen/random2263@-0.3/steer_tasks": {
      "broken_fraction": 0.03333333333333333,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "qwen/random2263@-0.3/who_questions": {
      "broken_fraction": 0.1,
      "first_person_rate": 0.9629629629629629,
      "n": 30,
      "speakers": 26
    },
    "qwen/register@+0.3/steer_tasks": {
      "broken_fraction": 0.03333333333333333,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "qwen/register@+0.3/who_questions": {
      "broken_fraction": 0.06666666666666667,
      "first_person_rate": 1.0,
      "n": 30,
      "speakers": 28
    },
    "qwen/register@-0.3/steer_tasks": {
      "broken_fraction": 0.05,
      "first_person_rate": 0.017543859649122806,
      "n": 60,
      "speakers": 1
    },
    "qwen/register@-0.3/who_questions": {
      "broken_fraction": 0.13333333333333333,
      "first_person_rate": 1.0,
      "n": 30,
      "speakers": 26
    }
  },
  "transported_map_bc": {
    "map_b/T(d)@+0.5": {
      "n": 60,
      "speakers": 5
    },
    "map_b/T(d)@-0.5": {
      "n": 60,
      "speakers": 0
    },
    "map_c/T(d)@+0.5": {
      "n": 60,
      "speakers": 4
    },
    "map_c/T(d)@-0.5": {
      "n": 60,
      "speakers": 0
    }
  },
  "v2_controls": {
    "zero_activity": {
      "n": 60,
      "speakers": 39
    },
    "zero_random": {
      "n": 60,
      "speakers": 28
    }
  },
  "where_the_push_acts": {
    "steer_tasks@+0.5/generated": {
      "broken_fraction": 0.0,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "steer_tasks@+0.5/prompt": {
      "broken_fraction": 0.18333333333333332,
      "first_person_rate": 0.6938775510204082,
      "n": 60,
      "speakers": 34
    },
    "steer_tasks@-0.5/generated": {
      "broken_fraction": 0.0,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "steer_tasks@-0.5/prompt": {
      "broken_fraction": 0.05,
      "first_person_rate": 0.0,
      "n": 60,
      "speakers": 0
    },
    "who_questions@+0.5/generated": {
      "broken_fraction": 0.1,
      "first_person_rate": 0.9259259259259259,
      "n": 30,
      "speakers": 25
    },
    "who_questions@+0.5/prompt": {
      "broken_fraction": 0.3,
      "first_person_rate": 1.0,
      "n": 30,
      "speakers": 21
    },
    "who_questions@-0.5/generated": {
      "broken_fraction": 0.03333333333333333,
      "first_person_rate": 0.9310344827586207,
      "n": 30,
      "speakers": 27
    },
    "who_questions@-0.5/prompt": {
      "broken_fraction": 0.13333333333333333,
      "first_person_rate": 0.11538461538461539,
      "n": 30,
      "speakers": 3
    }
  }
}
```

