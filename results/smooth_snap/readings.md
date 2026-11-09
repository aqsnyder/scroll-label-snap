# Smooth-snap test: readings

Intervals: the block bootstrap's 95% interval, then that interval widened 1.8 times about the estimate, which the readings use (results/smooth_snap_plan.md).

**Decision (smooth against the reference, group A): no detectable difference at both seeds.** A pooled loss of more than 0.05 is excluded at both seeds.

| Group | Map − reference | Pooled, seed 42 | Pooled, seed 43 | Reading | Largest loss not excluded |
|---|---|---|---|---|---|
| B | dropin − received | -0.023 (-0.056 to +0.009; widened -0.082 to +0.035) | -0.026 (-0.059 to +0.010; widened -0.085 to +0.038) | no detectable difference at both seeds | 0.085 |
| B | smooth − received | -0.018 (-0.042 to +0.009; widened -0.062 to +0.030) | -0.011 (-0.039 to +0.017; widened -0.062 to +0.040) | no detectable difference at both seeds | 0.062 |
| A_vs_dropin | smooth − dropin | +0.003 (-0.014 to +0.019; widened -0.027 to +0.031) | +0.002 (-0.017 to +0.020; widened -0.032 to +0.035) | no detectable difference at both seeds | 0.032 |
| A_vs_dropin | traced − dropin | -0.005 (-0.025 to +0.017; widened -0.042 to +0.034) | -0.004 (-0.028 to +0.019; widened -0.047 to +0.037) | no detectable difference at both seeds | 0.047 |
| A | dropin − traced | +0.005 (-0.017 to +0.025; widened -0.034 to +0.042) | +0.004 (-0.019 to +0.028; widened -0.037 to +0.047) | no detectable difference at both seeds | 0.037 |
| A | smooth − traced | +0.008 (-0.007 to +0.021; widened -0.020 to +0.032) | +0.006 (-0.009 to +0.022; widened -0.021 to +0.035) | no detectable difference at both seeds | 0.021 |

Per target or pair:

| Group | Map − reference | File, seed 42 | Seed 42 | Seed 43 | Reading |
|---|---|---|---|---|---|
| B | dropin − received | score_B_w056_fr0b_s42.json | +0.013 (-0.059 to +0.080; widened -0.116 to +0.133) | -0.009 (-0.097 to +0.084; widened -0.168 to +0.157) | no detectable difference at both seeds |
| B | dropin − received | score_B_w055_fr0_s42.json | -0.072 (-0.140 to +0.005; widened -0.195 to +0.066) | -0.010 (-0.073 to +0.053; widened -0.123 to +0.103) | no detectable difference at both seeds |
| B | dropin − received | score_B_w056_fr0b_s42.json | -0.095 (-0.175 to -0.023; widened -0.240 to +0.035) | -0.060 (-0.133 to +0.016; widened -0.191 to +0.077) | no detectable difference at both seeds |
| B | dropin − received | score_B_w058_fr0_s42.json | +0.006 (-0.037 to +0.072; widened -0.072 to +0.125) | -0.035 (-0.125 to +0.046; widened -0.198 to +0.111) | no detectable difference at both seeds |
| B | dropin − received | score_B_w063_fr0b_s42.json | -0.007 (-0.062 to +0.043; widened -0.106 to +0.083) | -0.034 (-0.085 to +0.015; widened -0.126 to +0.054) | no detectable difference at both seeds |
| B | smooth − received | score_B_w056_fr0b_s42.json | +0.031 (-0.016 to +0.081; widened -0.054 to +0.121) | +0.003 (-0.059 to +0.059; widened -0.109 to +0.104) | no detectable difference at both seeds |
| B | smooth − received | score_B_w055_fr0_s42.json | -0.122 (-0.195 to -0.044; widened -0.253 to +0.019) | +0.014 (-0.020 to +0.057; widened -0.046 to +0.092) | no detectable difference at both seeds |
| B | smooth − received | score_B_w056_fr0b_s42.json | -0.029 (-0.079 to +0.020; widened -0.118 to +0.060) | -0.023 (-0.088 to +0.047; widened -0.140 to +0.102) | no detectable difference at both seeds |
| B | smooth − received | score_B_w058_fr0_s42.json | +0.030 (-0.009 to +0.116; widened -0.039 to +0.185) | -0.006 (-0.045 to +0.033; widened -0.076 to +0.065) | no detectable difference at both seeds |
| B | smooth − received | score_B_w063_fr0b_s42.json | -0.009 (-0.052 to +0.039; widened -0.087 to +0.077) | -0.029 (-0.079 to +0.016; widened -0.119 to +0.053) | no detectable difference at both seeds |
| A_vs_dropin | smooth − dropin | score_A_vs_dropin_s42.json | -0.021 (-0.049 to +0.006; widened -0.072 to +0.027) | -0.032 (-0.062 to -0.004; widened -0.086 to +0.019) | no detectable difference at both seeds |
| A_vs_dropin | smooth − dropin | score_A_vs_dropin_s42.json | +0.023 (-0.012 to +0.057; widened -0.040 to +0.084) | +0.034 (-0.004 to +0.073; widened -0.034 to +0.104) | no detectable difference at both seeds |
| A_vs_dropin | smooth − dropin | score_A_vs_dropin_s42.json | +0.017 (-0.010 to +0.045; widened -0.032 to +0.068) | +0.021 (-0.009 to +0.055; widened -0.033 to +0.082) | no detectable difference at both seeds |
| A_vs_dropin | traced − dropin | score_A_vs_dropin_s42.json | -0.022 (-0.059 to +0.017; widened -0.089 to +0.048) | -0.035 (-0.068 to -0.004; widened -0.095 to +0.021) | no detectable difference at both seeds |
| A_vs_dropin | traced − dropin | score_A_vs_dropin_s42.json | +0.021 (-0.012 to +0.057; widened -0.038 to +0.085) | +0.033 (-0.017 to +0.084; widened -0.057 to +0.125) | no detectable difference at both seeds |
| A_vs_dropin | traced − dropin | score_A_vs_dropin_s42.json | -0.004 (-0.040 to +0.033; widened -0.068 to +0.062) | +0.006 (-0.032 to +0.046; widened -0.062 to +0.077) | no detectable difference at both seeds |
| A | dropin − traced | score_A_s42.json | +0.022 (-0.017 to +0.059; widened -0.048 to +0.089) | +0.035 (+0.004 to +0.068; widened -0.021 to +0.095) | no detectable difference at both seeds |
| A | dropin − traced | score_A_s42.json | -0.021 (-0.057 to +0.012; widened -0.085 to +0.038) | -0.033 (-0.084 to +0.017; widened -0.125 to +0.057) | no detectable difference at both seeds |
| A | dropin − traced | score_A_s42.json | +0.004 (-0.033 to +0.040; widened -0.062 to +0.068) | -0.006 (-0.046 to +0.032; widened -0.077 to +0.062) | no detectable difference at both seeds |
| A | smooth − traced | score_A_s42.json | +0.001 (-0.025 to +0.025; widened -0.045 to +0.044) | +0.003 (-0.021 to +0.027; widened -0.040 to +0.046) | no detectable difference at both seeds |
| A | smooth − traced | score_A_s42.json | +0.002 (-0.023 to +0.027; widened -0.043 to +0.048) | +0.001 (-0.031 to +0.037; widened -0.056 to +0.065) | no detectable difference at both seeds |
| A | smooth − traced | score_A_s42.json | +0.021 (-0.004 to +0.046; widened -0.024 to +0.065) | +0.015 (-0.006 to +0.037; widened -0.022 to +0.055) | no detectable difference at both seeds |
