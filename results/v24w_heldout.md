# v2.4-wasp held-out results: L1G and L2F (RxCADRE 2012)

Protocol: `docs/design/v2.4-real.md` section 8, frozen in commit c322ade (pushed 2026-12-06, 17:47 CET) before any held-out run.
Runs started 2026-12-06 16:49 UTC from that commit. Records:

- `results/v24w_heldout_runs.jsonl.gz`: primary forecasters (DI, PI, EX, PE);
- `results/v24w_heldout_sec_runs.jsonl.gz`: secondary forecasters (OL, SO, JE at 120 m), reported, not tested;
- `results/v24w_heldout_thr15_runs.jsonl.gz`: truth-threshold sensitivity, 1.5 × background, L1G, primary forecasters (reported, not tested).

The 2.2 × threshold and L2F at 1.5 × (also listed as reported sensitivities) were not run.

## Verdict (primary lead, 3 passes; a claim holds only if it holds on both burns)

| Expectation | L1G (12.4 min) | L2F (11.9 min) | Verdict |
|---|---|---|---|
| E68 DI beats PE | −4.16 [−8.88, −0.57], 0/18 | +0.02 [−0.79, +0.13], 21/42 | **not held** |
| E69 PI beats DI | +0.94 [+0.02, +5.15], 14/18 | +0.10 [+0.03, +0.91], 32/42 | **held** |
| E70 PI inputs physical (active passes) | direction 23° off the tower, m 0.128: holds | direction 38° off, m 0.028 (within 0.01 of the bound): fails | **not held** |
| E71 PI beats EX | −1.34 [−3.19, −0.34], 1/18 | +0.36 [+0.23, +0.61], 39/42 | **not held** |
| E72 PI calibrated | cover10 0.45, area ratio 2.74 | cover10 0.53, area ratio 0.82 | **not held** |

Values are the median paired difference in sse_norm (positive: the first forecaster is better), with the 95 % moving-block bootstrap interval and the number of issue passes on which the first forecaster was better.

**Consequences fixed in section 8:**
- E69 held and E70 failed, so PI's gain over DI is a forecast-skill result, not evidence of estimating the true inputs.
- E68 and E71 failed, so at ~12 min with full maps every ~4 min, physics does not beat extrapolation across burns. The product claim must not rest on physics forecasting at this horizon and cadence.
- Gate H3 does not pass.

## Post-hoc observations (not tests)

- **Regime dependence.**
  - On L2F (slow, forested), PI beats persistence (+0.115 [+0.076, +0.145], 36/42) and extrapolation.
  - On L1G (fast grass), no forecaster beats persistence; EX's sse_norm is 1.48.
- **Truth adequacy on L1G.**
  - 56 % of L1G's mask never exceeds 1.8 × background in the record (interior 53 %). At 1.5 × it is 33 %, and at 2.2 × 67 %. L2F is stable across thresholds (17–22 %).
  - In three sampled issue passes, 89–99 % of DI's false-positive probability mass lies in such never-burned cells, 8–12 m from the burned set.
  - A likely cause is fast grass burning that cooled below the threshold between passes ~4 min apart.
  - At 1.5 × the L1G errors shrink (DI 1.82, PI 1.49, EX 1.16), but every direction of E68, E69 and E71 is unchanged.
- **Model head rate vs observed p90 spread advance** (median over passes):

  | Burn | Prior inputs | PI inputs | Observed |
  |---|---|---|---|
  | L2G | 1.3 m/min | 4.2 m/min | 9.8 m/min |
  | L1G | 4.8 m/min | 1.7 m/min | 10.1 m/min |
  | L2F | 2.3 m/min | 1.3 m/min | 4.7 m/min |

  - On L1G, PI *slowed* the model (moisture 0.128, α 0.58) to reduce over-forecast flank growth, although the observed head was faster than the model.
  - On L2F, PI traded low moisture against a low α. Both scale the spread rate, which is the compensation that E70 was written to catch.
- **Secondary (reported, not tested).**
  - On L2F the drafted v2.1 cycling mechanism works: SO beats OL (+0.55 [+0.23, +0.89], 39/42) and JE beats SO (+0.29 [+0.13, +0.87], 33/42). On L1G neither comparison clears its interval.
  - All cycling forecasters are worse than persistence on both burns.

## Full report (frozen design, threshold 1.8 ×)

## L1G (excl lineage; secondary loc 120 m)
issue passes: 20, k0 = 6, active passes: 20 of 20 issue passes
### lead 1 pass(es), median 4.0 min
| method | n | sse_norm | hausdorff_m | mean_front_m | iou50 | cover10 | area_ratio |
|---|---|---|---|---|---|---|---|
| DI | 20 | 4.848 | 132 | 11.0 | 0.03 | 0.60 | 6.22 |
| PI | 20 | 1.986 | 92 | 4.6 | 0.02 | 0.15 | 2.00 |
| EX | 20 | 2.568 | 94 | 3.0 | 0.10 | 0.34 | 2.38 |
| PE | 20 | 1.000 | 92 | 1.9 | 0.00 | 0.00 | 0.00 |
| OL | 20 | 9.490 | 497 | 70.0 | 0.02 | 0.79 | 11.30 |
| SO | 20 | 8.729 | 324 | 26.4 | 0.02 | 0.74 | 10.62 |
| JE | 20 | 8.655 | 313 | 18.5 | 0.02 | 0.34 | 8.80 |
- DI vs PE: median sse(PE) - sse(DI) = -3.848 [-28.712, -1.403], DI better in 0/20
- PI vs DI: median sse(DI) - sse(PI) = +2.835 [+0.521, +28.277], PI better in 20/20
- PI vs EX: median sse(EX) - sse(PI) = +0.139 [-0.623, +0.646], PI better in 12/20
- PI vs PE: median sse(PE) - sse(PI) = -0.986 [-1.965, -0.550], PI better in 0/20
- DI vs EX: median sse(EX) - sse(DI) = -3.057 [-25.880, -0.660], DI better in 3/20
- SO vs OL: median sse(OL) - sse(SO) = +0.764 [+0.179, +7.071], SO better in 17/20
- JE vs SO: median sse(SO) - sse(JE) = -0.130 [-0.308, +4.007], JE better in 9/20
### lead 2 pass(es), median 8.2 min
| method | n | sse_norm | hausdorff_m | mean_front_m | iou50 | cover10 | area_ratio |
|---|---|---|---|---|---|---|---|
| DI | 19 | 5.428 | 207 | 28.3 | 0.08 | 0.80 | 6.54 |
| PI | 19 | 2.423 | 110 | 10.2 | 0.06 | 0.33 | 2.61 |
| EX | 19 | 1.807 | 121 | 4.7 | 0.13 | 0.35 | 1.35 |
| PE | 19 | 1.000 | 110 | 3.3 | 0.00 | 0.00 | 0.00 |
| OL | 19 | 6.511 | 506 | 77.2 | 0.06 | 0.91 | 7.91 |
| SO | 19 | 6.204 | 398 | 39.6 | 0.06 | 0.91 | 7.62 |
| JE | 19 | 6.327 | 316 | 21.8 | 0.05 | 0.45 | 5.77 |
- DI vs PE: median sse(PE) - sse(DI) = -4.428 [-17.040, -1.324], DI better in 0/19
- PI vs DI: median sse(DI) - sse(PI) = +1.906 [+0.177, +9.128], PI better in 17/19
- PI vs EX: median sse(EX) - sse(PI) = -0.936 [-2.346, -0.246], PI better in 2/19
- PI vs PE: median sse(PE) - sse(PI) = -1.423 [-3.362, -0.872], PI better in 0/19
- DI vs EX: median sse(EX) - sse(DI) = -3.424 [-15.227, -0.356], DI better in 1/19
- SO vs OL: median sse(OL) - sse(SO) = +0.326 [+0.032, +1.211], SO better in 16/19
- JE vs SO: median sse(SO) - sse(JE) = -0.120 [-0.236, +0.964], JE better in 8/19
### lead 3 pass(es) (PRIMARY), median 12.4 min
| method | n | sse_norm | hausdorff_m | mean_front_m | iou50 | cover10 | area_ratio |
|---|---|---|---|---|---|---|---|
| DI | 18 | 5.164 | 416 | 61.0 | 0.09 | 0.93 | 5.75 |
| PI | 18 | 2.623 | 142 | 15.4 | 0.08 | 0.45 | 2.74 |
| EX | 18 | 1.484 | 146 | 5.5 | 0.13 | 0.29 | 1.03 |
| PE | 18 | 1.000 | 134 | 5.5 | 0.00 | 0.00 | 0.00 |
| OL | 18 | 5.587 | 611 | 94.1 | 0.09 | 0.97 | 6.50 |
| SO | 18 | 5.448 | 498 | 64.8 | 0.09 | 0.97 | 6.35 |
| JE | 18 | 5.197 | 319 | 25.2 | 0.06 | 0.53 | 4.67 |
- DI vs PE: median sse(PE) - sse(DI) = -4.164 [-8.876, -0.569], DI better in 0/18  -> E68 not supported on this burn
- PI vs DI: median sse(DI) - sse(PI) = +0.935 [+0.022, +5.145], PI better in 14/18  -> E69 holds on this burn
- PI vs EX: median sse(EX) - sse(PI) = -1.336 [-3.189, -0.341], PI better in 1/18  -> E71 not supported on this burn
- PI vs PE: median sse(PE) - sse(PI) = -1.623 [-4.452, -0.594], PI better in 0/18
- DI vs EX: median sse(EX) - sse(DI) = -3.726 [-7.695, -0.393], DI better in 2/18
- SO vs OL: median sse(OL) - sse(SO) = +0.140 [-0.002, +0.297], SO better in 13/18
- JE vs SO: median sse(SO) - sse(JE) = -0.082 [-0.217, +0.833], JE better in 7/18
E72 (PI calibration, primary lead): cover10 0.45, area ratio 2.74 -> not supported
E70 (PI inputs over 20 active passes): wind 2.24 m/s from 273 deg (tower during fire 3.08 m/s from 296; deviation 23 deg), m 0.128, alpha 0.58 -> holds
## L2F (excl lineage; secondary loc 120 m)
issue passes: 44, k0 = 5, active passes: 26 of 44 issue passes
### lead 1 pass(es), median 4.0 min
| method | n | sse_norm | hausdorff_m | mean_front_m | iou50 | cover10 | area_ratio |
|---|---|---|---|---|---|---|---|
| DI | 44 | 1.930 | 169 | 6.0 | 0.20 | 0.76 | 2.60 |
| PI | 44 | 0.958 | 83 | 2.9 | 0.00 | 0.20 | 0.24 |
| EX | 44 | 1.667 | 89 | 4.1 | 0.18 | 0.44 | 1.58 |
| PE | 44 | 1.000 | 85 | 2.8 | 0.00 | 0.00 | 0.00 |
| OL | 44 | 8.779 | 241 | 50.8 | 0.05 | 0.89 | 11.82 |
| SO | 44 | 5.979 | 178 | 17.8 | 0.07 | 0.70 | 7.41 |
| JE | 44 | 3.202 | 167 | 8.5 | 0.05 | 0.22 | 2.94 |
- DI vs PE: median sse(PE) - sse(DI) = -0.930 [-1.277, -0.105], DI better in 8/44
- PI vs DI: median sse(DI) - sse(PI) = +0.986 [+0.129, +1.341], PI better in 37/44
- PI vs EX: median sse(EX) - sse(PI) = +0.761 [+0.424, +1.026], PI better in 41/44
- PI vs PE: median sse(PE) - sse(PI) = +0.042 [+0.035, +0.054], PI better in 37/44
- DI vs EX: median sse(EX) - sse(DI) = +0.080 [-0.487, +0.298], DI better in 23/44
- SO vs OL: median sse(OL) - sse(SO) = +2.566 [+1.667, +4.303], SO better in 43/44
- JE vs SO: median sse(SO) - sse(JE) = +1.217 [+0.806, +2.777], JE better in 39/44
### lead 2 pass(es), median 7.9 min
| method | n | sse_norm | hausdorff_m | mean_front_m | iou50 | cover10 | area_ratio |
|---|---|---|---|---|---|---|---|
| DI | 43 | 1.269 | 716 | 18.2 | 0.26 | 0.76 | 1.91 |
| PI | 43 | 0.902 | 164 | 7.1 | 0.16 | 0.56 | 0.67 |
| EX | 43 | 1.487 | 121 | 7.1 | 0.21 | 0.45 | 1.45 |
| PE | 43 | 1.000 | 127 | 6.3 | 0.00 | 0.00 | 0.00 |
| OL | 43 | 4.159 | 288 | 52.0 | 0.09 | 0.92 | 5.42 |
| SO | 43 | 2.178 | 190 | 21.7 | 0.13 | 0.74 | 2.76 |
| JE | 43 | 1.435 | 167 | 11.0 | 0.07 | 0.20 | 1.35 |
- DI vs PE: median sse(PE) - sse(DI) = -0.269 [-1.000, +0.020], DI better in 17/43
- PI vs DI: median sse(DI) - sse(PI) = +0.363 [+0.086, +1.152], PI better in 34/43
- PI vs EX: median sse(EX) - sse(PI) = +0.596 [+0.291, +0.891], PI better in 38/43
- PI vs PE: median sse(PE) - sse(PI) = +0.098 [+0.083, +0.132], PI better in 38/43
- DI vs EX: median sse(EX) - sse(DI) = +0.063 [-0.375, +0.222], DI better in 25/43
- SO vs OL: median sse(OL) - sse(SO) = +0.916 [+0.623, +1.655], SO better in 41/43
- JE vs SO: median sse(SO) - sse(JE) = +0.586 [+0.344, +1.405], JE better in 37/43
### lead 3 pass(es) (PRIMARY), median 11.9 min
| method | n | sse_norm | hausdorff_m | mean_front_m | iou50 | cover10 | area_ratio |
|---|---|---|---|---|---|---|---|
| DI | 42 | 0.976 | 746 | 26.4 | 0.31 | 0.79 | 1.55 |
| PI | 42 | 0.885 | 294 | 12.4 | 0.25 | 0.53 | 0.82 |
| EX | 42 | 1.244 | 135 | 10.9 | 0.22 | 0.44 | 1.30 |
| PE | 42 | 1.000 | 153 | 10.7 | 0.00 | 0.00 | 0.00 |
| OL | 42 | 2.118 | 265 | 54.1 | 0.13 | 0.94 | 2.80 |
| SO | 42 | 1.466 | 197 | 25.7 | 0.18 | 0.75 | 1.95 |
| JE | 42 | 1.280 | 167 | 14.3 | 0.08 | 0.19 | 0.78 |
- DI vs PE: median sse(PE) - sse(DI) = +0.024 [-0.787, +0.133], DI better in 21/42  -> E68 not supported on this burn
- PI vs DI: median sse(DI) - sse(PI) = +0.100 [+0.034, +0.907], PI better in 32/42  -> E69 holds on this burn
- PI vs EX: median sse(EX) - sse(PI) = +0.359 [+0.230, +0.607], PI better in 39/42  -> E71 holds on this burn
- PI vs PE: median sse(PE) - sse(PI) = +0.115 [+0.076, +0.145], PI better in 36/42
- DI vs EX: median sse(EX) - sse(DI) = +0.123 [-0.139, +0.248], DI better in 26/42
- SO vs OL: median sse(OL) - sse(SO) = +0.553 [+0.227, +0.885], SO better in 39/42
- JE vs SO: median sse(SO) - sse(JE) = +0.287 [+0.133, +0.871], JE better in 33/42
E72 (PI calibration, primary lead): cover10 0.53, area ratio 0.82 -> not supported
E70 (PI inputs over 26 active passes): wind 2.29 m/s from 98 deg (tower during fire 2.39 m/s from 136; deviation 38 deg), m 0.028, alpha 0.36 -> not supported

## Sensitivity: L1G at 1.5 × background (reported, not tested)

## L1G (excl lineage; secondary loc 120 m)
issue passes: 20, k0 = 6, active passes: 20 of 20 issue passes
### lead 1 pass(es), median 4.0 min
| method | n | sse_norm | hausdorff_m | mean_front_m | iou50 | cover10 | area_ratio |
|---|---|---|---|---|---|---|---|
| DI | 20 | 2.164 | 128 | 12.1 | 0.11 | 0.72 | 2.94 |
| PI | 20 | 1.242 | 114 | 5.7 | 0.05 | 0.27 | 1.04 |
| EX | 20 | 1.321 | 121 | 5.4 | 0.16 | 0.28 | 0.89 |
| PE | 20 | 1.000 | 111 | 4.0 | 0.00 | 0.00 | 0.00 |
- DI vs PE: median sse(PE) - sse(DI) = -1.164 [-7.097, -0.747], DI better in 1/20
- PI vs DI: median sse(DI) - sse(PI) = +1.085 [+0.352, +6.831], PI better in 20/20
- PI vs EX: median sse(EX) - sse(PI) = +0.174 [+0.005, +0.405], PI better in 15/20
- PI vs PE: median sse(PE) - sse(PI) = -0.242 [-0.287, -0.103], PI better in 2/20
- DI vs EX: median sse(EX) - sse(DI) = -0.824 [-6.779, -0.316], DI better in 0/20
### lead 2 pass(es), median 8.2 min
| method | n | sse_norm | hausdorff_m | mean_front_m | iou50 | cover10 | area_ratio |
|---|---|---|---|---|---|---|---|
| DI | 19 | 2.235 | 303 | 31.0 | 0.16 | 0.86 | 2.95 |
| PI | 19 | 1.639 | 195 | 11.1 | 0.12 | 0.42 | 1.43 |
| EX | 19 | 1.219 | 221 | 7.6 | 0.19 | 0.30 | 0.71 |
| PE | 19 | 1.000 | 198 | 6.4 | 0.00 | 0.00 | 0.00 |
- DI vs PE: median sse(PE) - sse(DI) = -1.235 [-3.916, -0.416], DI better in 2/19
- PI vs DI: median sse(DI) - sse(PI) = +0.543 [+0.108, +2.773], PI better in 17/19
- PI vs EX: median sse(EX) - sse(PI) = -0.424 [-0.941, -0.197], PI better in 0/19
- PI vs PE: median sse(PE) - sse(PI) = -0.639 [-1.143, -0.307], PI better in 2/19
- DI vs EX: median sse(EX) - sse(DI) = -0.991 [-3.714, -0.494], DI better in 0/19
### lead 3 pass(es) (PRIMARY), median 12.4 min
| method | n | sse_norm | hausdorff_m | mean_front_m | iou50 | cover10 | area_ratio |
|---|---|---|---|---|---|---|---|
| DI | 18 | 1.820 | 526 | 55.8 | 0.22 | 0.95 | 2.48 |
| PI | 18 | 1.486 | 241 | 14.6 | 0.15 | 0.56 | 1.54 |
| EX | 18 | 1.157 | 278 | 9.8 | 0.18 | 0.26 | 0.60 |
| PE | 18 | 1.000 | 250 | 8.3 | 0.00 | 0.00 | 0.00 |
- DI vs PE: median sse(PE) - sse(DI) = -0.820 [-3.227, -0.317], DI better in 3/18  -> E68 not supported on this burn
- PI vs DI: median sse(DI) - sse(PI) = +0.350 [+0.026, +1.865], PI better in 15/18  -> E69 holds on this burn
- PI vs EX: median sse(EX) - sse(PI) = -0.426 [-1.284, -0.248], PI better in 2/18  -> E71 not supported on this burn
- PI vs PE: median sse(PE) - sse(PI) = -0.486 [-1.362, -0.262], PI better in 3/18
- DI vs EX: median sse(EX) - sse(DI) = -0.656 [-3.173, -0.366], DI better in 2/18
E72 (PI calibration, primary lead): cover10 0.56, area ratio 1.54 -> not supported
E70 (PI inputs over 20 active passes): wind 1.03 m/s from 269 deg (tower during fire 3.08 m/s from 296; deviation 27 deg), m 0.075, alpha 0.76 -> holds
