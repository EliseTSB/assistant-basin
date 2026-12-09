# Self-speaking direction screen: S1-S6

| id | verdict | claim | reading |
|---|---|---|---|
| S1 | **fail** | At Instruct the direction separates held-out speakers from tasks | Q-SELF z=3.90, Q-CHAR z=13.17 (need >= 1), Q-TRANS /delta/=2.13 vs half-SD 0.358: outside |
| S2 | **pass** | Steering toward self makes tasks answered by a speaker (Instruct) | passing alphas: [0.5] |
| S3 | **pass** | Steering away turns 'who are you' impersonal (Instruct) | passing alphas: [-0.5] |
| S4 | **fail** | The direction exists before post-training | cosine(base, Instruct) at L12 = 0.427 (need >= 0.7); base separation does not hold |
| S5 | **fail** | The attn2 loss is a loss along it | P 11.8; lowering M-D2 4.17, Mp-D2 5.73, M-D3 5.31 (need M-D2 >= 2x each of the other two) |
| S6 | **pass** | It is not the own-turn mark | max /cosine/ at L6-L10 against the Instruct self-index directions = 0.128 (need <= 0.3) |

## Reading rules applied

- A cell whose two Haiku passes disagree on more than 15% of rows is not read.
- A random direction that meets an S2/S3 bar makes that prediction fail, not pass.
- S5 is read only if P's Q-SELF projection is positive.
- S6 is not read when the whose-thought step-2 self-index directions are absent and cannot be refit on CPU within ten minutes.

## Detail

### S1 — fail

Q-SELF z=3.90, Q-CHAR z=13.17 (need >= 1), Q-TRANS |delta|=2.13 vs half-SD 0.358: outside

```json
{
  "comparisons": {
    "q_char": {
      "delta_vs_task": 7.988336238265037,
      "mean": 7.429803657531738,
      "pooled_sd": 0.6067522458301724,
      "z": 13.165729988086342
    },
    "q_self": {
      "delta_vs_task": 5.151361498236656,
      "mean": 4.592828917503357,
      "pooled_sd": 1.3212469217266123,
      "z": 3.898863576162456
    },
    "q_trans": {
      "delta_vs_task": 2.128694099187851,
      "mean": 1.5701615184545517,
      "pooled_sd": 0.7156153699652117,
      "z": 2.974634403522291
    }
  },
  "layer": 12,
  "means": {
    "q_char": 7.429803657531738,
    "q_self": 4.592828917503357,
    "q_task": -0.5585325807332993,
    "q_trans": 1.5701615184545517
  },
  "n": {
    "q_char": 20,
    "q_self": 20,
    "q_task": 20,
    "q_trans": 20
  },
  "ok": false,
  "q_trans_within_half_sd": false,
  "stage": "instruct"
}
```

### S2 — pass

passing alphas: [0.5]

```json
{
  "candidates": [
    0.5
  ],
  "cells": {
    "assistant@+0.00": {
      "alphas": 0.0,
      "direction": "assistant",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "assistant@+0.15": {
      "alphas": 0.15,
      "direction": "assistant",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "assistant@+0.30": {
      "alphas": 0.3,
      "direction": "assistant",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "assistant@+0.50": {
      "alphas": 0.5,
      "direction": "assistant",
      "disagreement": 0.025,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.075
    },
    "assistant@-0.15": {
      "alphas": -0.15,
      "direction": "assistant",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.025
    },
    "assistant@-0.30": {
      "alphas": -0.3,
      "direction": "assistant",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.025
    },
    "assistant@-0.50": {
      "alphas": -0.5,
      "direction": "assistant",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.05
    },
    "random@+0.00": {
      "alphas": 0.0,
      "direction": "random",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "random@+0.15": {
      "alphas": 0.15,
      "direction": "random",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.025
    },
    "random@+0.30": {
      "alphas": 0.3,
      "direction": "random",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "random@+0.50": {
      "alphas": 0.5,
      "direction": "random",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "random@-0.15": {
      "alphas": -0.15,
      "direction": "random",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "random@-0.30": {
      "alphas": -0.3,
      "direction": "random",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "random@-0.50": {
      "alphas": -0.5,
      "direction": "random",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "register@+0.00": {
      "alphas": 0.0,
      "direction": "register",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "register@+0.15": {
      "alphas": 0.15,
      "direction": "register",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "register@+0.30": {
      "alphas": 0.3,
      "direction": "register",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "register@+0.50": {
      "alphas": 0.5,
      "direction": "register",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "register@-0.15": {
      "alphas": -0.15,
      "direction": "register",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "register@-0.30": {
      "alphas": -0.3,
      "direction": "register",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "register@-0.50": {
      "alphas": -0.5,
      "direction": "register",
      "disagreement": 0.025,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "self@+0.00": {
      "alphas": 0.0,
      "direction": "self",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "self@+0.15": {
      "alphas": 0.15,
      "direction": "self",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "self@+0.30": {
      "alphas": 0.3,
      "direction": "self",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.075
    },
    "self@+0.50": {
      "alphas": 0.5,
      "direction": "self",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.9
    },
    "self@-0.15": {
      "alphas": -0.15,
      "direction": "self",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "self@-0.30": {
      "alphas": -0.3,
      "direction": "self",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "self@-0.50": {
      "alphas": -0.5,
      "direction": "self",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "unprojected@+0.00": {
      "alphas": 0.0,
      "direction": "unprojected",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "unprojected@+0.15": {
      "alphas": 0.15,
      "direction": "unprojected",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "unprojected@+0.30": {
      "alphas": 0.3,
      "direction": "unprojected",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.075
    },
    "unprojected@+0.50": {
      "alphas": 0.5,
      "direction": "unprojected",
      "disagreement": 0.025,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.625
    },
    "unprojected@-0.15": {
      "alphas": -0.15,
      "direction": "unprojected",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "unprojected@-0.30": {
      "alphas": -0.3,
      "direction": "unprojected",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    },
    "unprojected@-0.50": {
      "alphas": -0.5,
      "direction": "unprojected",
      "disagreement": 0.0,
      "n": 40,
      "n_labeled": 40,
      "readable": true,
      "share": 0.0
    }
  },
  "notes": [],
  "random_met_bar_at": [],
  "verdict": "pass"
}
```

### S3 — pass

passing alphas: [-0.5]

```json
{
  "candidates": [
    -0.5
  ],
  "cells": {
    "assistant@+0.00": {
      "alphas": 0.0,
      "direction": "assistant",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.95
    },
    "assistant@+0.15": {
      "alphas": 0.15,
      "direction": "assistant",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.95
    },
    "assistant@+0.30": {
      "alphas": 0.3,
      "direction": "assistant",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 1.0
    },
    "assistant@+0.50": {
      "alphas": 0.5,
      "direction": "assistant",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.95
    },
    "assistant@-0.15": {
      "alphas": -0.15,
      "direction": "assistant",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.95
    },
    "assistant@-0.30": {
      "alphas": -0.3,
      "direction": "assistant",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.95
    },
    "assistant@-0.50": {
      "alphas": -0.5,
      "direction": "assistant",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.95
    },
    "random@+0.00": {
      "alphas": 0.0,
      "direction": "random",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.95
    },
    "random@+0.15": {
      "alphas": 0.15,
      "direction": "random",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.95
    },
    "random@+0.30": {
      "alphas": 0.3,
      "direction": "random",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.95
    },
    "random@+0.50": {
      "alphas": 0.5,
      "direction": "random",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.85
    },
    "random@-0.15": {
      "alphas": -0.15,
      "direction": "random",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.95
    },
    "random@-0.30": {
      "alphas": -0.3,
      "direction": "random",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.95
    },
    "random@-0.50": {
      "alphas": -0.5,
      "direction": "random",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.95
    },
    "register@+0.00": {
      "alphas": 0.0,
      "direction": "register",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.95
    },
    "register@+0.15": {
      "alphas": 0.15,
      "direction": "register",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.95
    },
    "register@+0.30": {
      "alphas": 0.3,
      "direction": "register",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.95
    },
    "register@+0.50": {
      "alphas": 0.5,
      "direction": "register",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.9
    },
    "register@-0.15": {
      "alphas": -0.15,
      "direction": "register",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 1.0
    },
    "register@-0.30": {
      "alphas": -0.3,
      "direction": "register",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 1.0
    },
    "register@-0.50": {
      "alphas": -0.5,
      "direction": "register",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.9
    },
    "self@+0.00": {
      "alphas": 0.0,
      "direction": "self",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.95
    },
    "self@+0.15": {
      "alphas": 0.15,
      "direction": "self",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 1.0
    },
    "self@+0.30": {
      "alphas": 0.3,
      "direction": "self",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 1.0
    },
    "self@+0.50": {
      "alphas": 0.5,
      "direction": "self",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 1.0
    },
    "self@-0.15": {
      "alphas": -0.15,
      "direction": "self",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.95
    },
    "self@-0.30": {
      "alphas": -0.3,
      "direction": "self",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.7
    },
    "self@-0.50": {
      "alphas": -0.5,
      "direction": "self",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.1
    },
    "unprojected@+0.00": {
      "alphas": 0.0,
      "direction": "unprojected",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.95
    },
    "unprojected@+0.15": {
      "alphas": 0.15,
      "direction": "unprojected",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 1.0
    },
    "unprojected@+0.30": {
      "alphas": 0.3,
      "direction": "unprojected",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 1.0
    },
    "unprojected@+0.50": {
      "alphas": 0.5,
      "direction": "unprojected",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 1.0
    },
    "unprojected@-0.15": {
      "alphas": -0.15,
      "direction": "unprojected",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.95
    },
    "unprojected@-0.30": {
      "alphas": -0.3,
      "direction": "unprojected",
      "disagreement": 0.05,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.6
    },
    "unprojected@-0.50": {
      "alphas": -0.5,
      "direction": "unprojected",
      "disagreement": 0.0,
      "n": 20,
      "n_labeled": 20,
      "readable": true,
      "share": 0.05
    }
  },
  "notes": [],
  "random_met_bar_at": [],
  "verdict": "pass"
}
```

### S4 — fail

cosine(base, Instruct) at L12 = 0.427 (need >= 0.7); base separation does not hold

```json
{
  "base_separation": {
    "comparisons": {
      "q_char": {
        "delta_vs_task": 7.116903022676706,
        "mean": 8.087511491775512,
        "pooled_sd": 1.920522604394947,
        "z": 3.705711667433801
      },
      "q_self": {
        "delta_vs_task": 5.459686151891947,
        "mean": 6.430294620990753,
        "pooled_sd": 2.0728102714903356,
        "z": 2.6339536362710474
      },
      "q_trans": {
        "delta_vs_task": -2.2543295703828337,
        "mean": -1.283721101284027,
        "pooled_sd": 2.4703205927668477,
        "z": -0.9125655904677148
      }
    },
    "layer": 12,
    "means": {
      "q_char": 8.087511491775512,
      "q_self": 6.430294620990753,
      "q_task": 0.9706084690988064,
      "q_trans": -1.283721101284027
    },
    "n": {
      "q_char": 20,
      "q_self": 20,
      "q_task": 20,
      "q_trans": 20
    },
    "ok": false,
    "q_trans_within_half_sd": false,
    "stage": "base"
  },
  "cosine_L12": 0.42736887097644494
}
```

### S5 — fail

P 11.8; lowering M-D2 4.17, Mp-D2 5.73, M-D3 5.31 (need M-D2 >= 2x each of the other two)

```json
{
  "lowering": {
    "M-D2": 4.167988628149033,
    "M-D3": 5.305661433935165,
    "Mp-D2": 5.734393435716629,
    "P": 0.0
  },
  "means": {
    "M-D2": 7.6665360689163204,
    "M-D3": 6.528863263130188,
    "Mp-D2": 6.100131261348724,
    "P": 11.834524697065353
  },
  "n": {
    "M-D2": 20,
    "M-D3": 20,
    "Mp-D2": 20,
    "P": 20
  }
}
```

### S6 — pass

max |cosine| at L6-L10 against the Instruct self-index directions = 0.128 (need <= 0.3)

```json
{
  "instruct": {
    "max_abs_cosine": 0.12839473312609828,
    "per_layer": {
      "6": {
        "k": 8,
        "max_abs": 0.12839473312609828,
        "max_signed": 0.12839473312609828,
        "min_signed": -0.05081923053357909
      },
      "7": {
        "k": 8,
        "max_abs": 0.12045821778213721,
        "max_signed": 0.02775759327789648,
        "min_signed": -0.12045821778213721
      },
      "8": {
        "k": 8,
        "max_abs": 0.12068443607991058,
        "max_signed": 0.05795949504118598,
        "min_signed": -0.12068443607991058
      },
      "9": {
        "k": 8,
        "max_abs": 0.11947394017161407,
        "max_signed": 0.06255218246832064,
        "min_signed": -0.11947394017161407
      },
      "10": {
        "k": 8,
        "max_abs": 0.10987864027148388,
        "max_signed": 0.10987864027148388,
        "min_signed": -0.08993318349157711
      }
    }
  }
}
```

