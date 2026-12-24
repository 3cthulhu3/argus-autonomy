# v2.5 audit: attacks on the protocol

Made by `experiments/v25_audit.py`. Seen burns and synthetic plots only; no FLAME 3 file was opened.
Gains are median paired differences in sse_norm at a lead of 3 passes, with 95 % block-bootstrap intervals and issue times won. Positive means that the first-named arm is better.

## The ring next to the front

| Burn | Cells not scored | abs over dist | age over dist | abs over age |
|---|---|---|---|---|
| L2G | none | +0.122 [+0.031, +0.816], 12/12 | +0.038 [+0.011, +0.164], 11/12 | +0.094 [+0.022, +0.636], 12/12 |
| L2G | within 1.5 cells | +0.134 [+0.039, +0.601], 12/12 | +0.069 [+0.015, +0.250], 11/12 | +0.070 [+0.017, +0.352], 12/12 |
| L2G | within 2.5 cells | +0.120 [+0.042, +0.391], 12/12 | +0.094 [+0.019, +0.299], 11/12 | +0.038 [+0.014, +0.092], 11/12 |
| L1G | none | +0.040 [+0.006, +0.079], 15/18 | +0.022 [+0.000, +0.075], 14/18 | +0.007 [+0.005, +0.024], 16/18 |
| L1G | within 1.5 cells | +0.034 [+0.004, +0.075], 14/18 | +0.014 [+0.000, +0.075], 14/18 | +0.005 [+0.004, +0.019], 14/18 |
| L1G | within 2.5 cells | +0.029 [+0.003, +0.065], 15/18 | +0.012 [+0.003, +0.058], 15/18 | +0.006 [+0.000, +0.015], 14/18 |
| L2F | none | +0.058 [+0.039, +0.076], 41/42 | +0.057 [+0.050, +0.061], 41/42 | +0.005 [-0.004, +0.020], 27/42 |
| L2F | within 1.5 cells | +0.001 [-0.062, +0.016], 21/42 | +0.005 [-0.085, +0.032], 23/42 | -0.002 [-0.018, +0.012], 19/42 |
| L2F | within 2.5 cells | -0.010 [-0.172, +0.007], 17/41 | -0.006 [-0.239, +0.017], 18/41 | +0.001 [-0.014, +0.015], 24/41 |
| 2011_608A | none | +0.228 [+0.173, +0.327], 46/48 | +0.084 [+0.041, +0.182], 41/48 | +0.132 [+0.081, +0.185], 42/48 |
| 2011_608A | within 1.5 cells | +0.234 [+0.169, +0.355], 45/46 | +0.118 [+0.057, +0.203], 40/46 | +0.115 [+0.032, +0.176], 36/46 |
| 2011_608A | within 2.5 cells | +0.173 [+0.143, +0.252], 40/46 | +0.106 [+0.051, +0.162], 39/46 | +0.097 [+0.029, +0.149], 36/46 |
| 2011_703C | none | +0.116 [+0.042, +0.385], 37/39 | +0.064 [+0.013, +0.305], 34/39 | +0.035 [+0.016, +0.090], 31/39 |
| 2011_703C | within 1.5 cells | +0.047 [+0.022, +0.922], 26/28 | +0.037 [+0.011, +0.747], 25/28 | +0.015 [+0.004, +0.169], 20/28 |
| 2011_703C | within 2.5 cells | +0.017 [+0.011, +0.066], 16/20 | +0.010 [+0.004, +0.059], 16/20 | +0.008 [-0.001, +0.019], 14/20 |

## Thresholds

Median gain of abs over dist (over age) for other class limits, in multiples of the background.

| HI, LO | L2G | L1G | L2F | 2011_608A | 2011_703C |
|---|---|---|---|---|---|
| 2.5, 1.5 | +0.064 (+0.031) | +0.038 (+0.011) | +0.050 (+0.001) | +0.231 (+0.129) | +0.084 (+0.014) |
| 3, 1.5 | +0.078 (+0.043) | +0.041 (+0.008) | +0.053 (+0.003) | +0.228 (+0.128) | +0.091 (+0.017) |
| 3, 2 | +0.108 (+0.083) | +0.039 (+0.008) | +0.054 (+0.009) | +0.230 (+0.131) | +0.105 (+0.029) |
| 4, 1.5 | +0.084 (+0.043) | +0.041 (+0.007) | +0.056 (+0.003) | +0.225 (+0.129) | +0.077 (+0.012) |
| 4, 2 | +0.122 (+0.094) | +0.040 (+0.007) | +0.058 (+0.005) | +0.228 (+0.132) | +0.116 (+0.035) |
| 4, 2.5 | +0.115 (+0.090) | +0.034 (+0.004) | +0.057 (+0.005) | +0.246 (+0.141) | +0.094 (+0.027) |
| 5, 2 | +0.137 (+0.104) | +0.040 (+0.006) | +0.062 (+0.005) | +0.225 (+0.122) | +0.124 (+0.036) |
| 6, 1.5 | +0.092 (+0.047) | +0.046 (+0.008) | +0.056 (+0.003) | +0.203 (+0.104) | +0.090 (+0.013) |
| 6, 2.5 | +0.130 (+0.103) | +0.036 (+0.003) | +0.059 (+0.004) | +0.244 (+0.150) | +0.103 (+0.033) |

## Shuffled control

| Burn | Permutations that pass the rule of E73 | Largest median gain |
|---|---|---|
| L2G | 0 of 20 | +0.002 |
| L1G | 0 of 20 | +0.000 |
| L2F | 0 of 20 | +0.000 |

## Bootstrap: false positives

Series with no true gain, the spread seen on the five burns and a lag-1 correlation of 0.65 (the seen rank correlations of abs over dist are 0.64 to 0.81). The nominal rate is 2.5 %.

| Issue times | One burn passes | Both of two burns pass |
|---|---|---|
| 12 | 20 % | 3.8 % |
| 20 | 13 % | 1.6 % |
| 30 | 9 % | 0.8 % |
| 40 | 10 % | 0.9 % |

## Power on one burn, if its gain equals that of a seen burn (30 issue times)

| Gain as on | abs over dist (E73) | age over dist (E74) | abs not worse than age (E75) | abs better than age |
|---|---|---|---|---|
| L2G | 84 % | 79 % | 80 % | 83 % |
| L1G | 79 % | 53 % | 100 % | 70 % |
| L2F | 100 % | 100 % | 86 % | 32 % |
| 2011_608A | 96 % | 67 % | 97 % | 97 % |
| 2011_703C | 76 % | 62 % | 72 % | 47 % |

## One camera for truth and predictor

Synthetic plots, 8 per row: 64 m, 70 min, 0.7 m/min, interval 120 s. `stops`: half of the front stops and part of it smoulders. `uniform`: the front advances alike everywhere, so brightness carries nothing.

| World | Registration error (m) | Truth rule | Gain of abs, camera's truth | Gain of abs, true fire | Plots that pass E73's rule |
|---|---|---|---|---|---|
| uniform | 0.0 | cell mean | +0.000 | +0.000 | 0 of 8 |
| uniform | 0.0 | half of the pixels | +0.000 | +0.000 | 0 of 8 |
| uniform | 0.3 | cell mean | +0.000 | +0.000 | 0 of 8 |
| uniform | 0.3 | half of the pixels | +0.000 | +0.000 | 0 of 8 |
| uniform | 0.6 | cell mean | -0.000 | -0.001 | 0 of 8 |
| uniform | 0.6 | half of the pixels | +0.000 | +0.000 | 1 of 8 |
| stops | 0.0 | cell mean | +0.121 | +0.077 | 5 of 8 |
| stops | 0.0 | half of the pixels | +0.141 | +0.109 | 6 of 8 |
| stops | 0.3 | cell mean | +0.118 | +0.074 | 5 of 8 |
| stops | 0.3 | half of the pixels | +0.129 | +0.087 | 6 of 8 |
| stops | 0.6 | cell mean | +0.173 | +0.070 | 6 of 8 |
| stops | 0.6 | half of the pixels | +0.164 | +0.088 | 6 of 8 |
