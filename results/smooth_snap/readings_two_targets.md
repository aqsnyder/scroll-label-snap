# Smooth-snap test: readings

Intervals: the block bootstrap's 95% interval, then that interval widened 1.8 times about the estimate, which the readings use (results/smooth_snap_plan.md).

| Group | Map − reference | Pooled, seed 42 | Pooled, seed 43 | Reading | Largest loss not excluded |
|---|---|---|---|---|---|
| A | dropin − traced | +0.006 (-0.023 to +0.031; widened -0.046 to +0.052) | +0.009 (-0.019 to +0.039; widened -0.042 to +0.062) | no detectable difference at both seeds | 0.046 |
| A | smooth − traced | +0.001 (-0.017 to +0.018; widened -0.031 to +0.031) | +0.002 (-0.018 to +0.022; widened -0.035 to +0.037) | no detectable difference at both seeds | 0.035 |

Per target or pair:

| Group | Map − reference | File, seed 42 | Seed 42 | Seed 43 | Reading |
|---|---|---|---|---|---|
| A | dropin − traced | score_A_s42.json | +0.022 (-0.017 to +0.059; widened -0.048 to +0.089) | +0.035 (+0.004 to +0.068; widened -0.021 to +0.095) | no detectable difference at both seeds |
| A | dropin − traced | score_A_s42.json | -0.021 (-0.057 to +0.012; widened -0.085 to +0.038) | -0.033 (-0.084 to +0.017; widened -0.125 to +0.057) | no detectable difference at both seeds |
| A | smooth − traced | score_A_s42.json | +0.001 (-0.025 to +0.025; widened -0.045 to +0.044) | +0.003 (-0.021 to +0.027; widened -0.040 to +0.046) | no detectable difference at both seeds |
| A | smooth − traced | score_A_s42.json | +0.002 (-0.023 to +0.027; widened -0.043 to +0.048) | +0.001 (-0.031 to +0.037; widened -0.056 to +0.065) | no detectable difference at both seeds |
