# v2.3 held-out results — letting the filter choose where the drone looks

**Verdict: the targeted selector T is not adopted; the fixed tracking sequence stays.** The revised expectations met: E58, E59, E60 and E61. Not met: E56, E57 and E62. The frozen decision table (design doc §9, row "E56 fails") applies: this is a negative finding, released with the same detail as a positive one.

## Record

- **Code.** Protocol commit 4c0f9b8, pushed 2026-11-29 15:50 +01:00, before any held-out arm ran. Deviation D1 (design doc §12) at b26ed65, pushed 2026-11-29 16:20 +01:00. All held-out results below were produced at b26ed65.
- **Run.** Four arms (B, R, H, T) with C = 12, JE with the v2.1 FROZEN filter, twin experiment. The arms ran 2026-11-29 15:21–16:58 UTC, starting after the D1 push (15:20 UTC); E60 ran 16:58–19:19 UTC.
- **E60 interruption.** The E60 run was stopped once by the workspace's two-hour limit on background jobs, after 12 of 50 scenarios. The truncated results file was rewritten with its 12 complete rows and the run resumed; it is deterministic per seed. `_append` now does this compaction itself (a tooling change, no effect on any result).
- **Population.** The 150 eligible held-out seeds fixed in the protocol commit: 23100–23660, 150 of 561 scanned. Eligible share 26.7 %, 95 % Wilson interval 23.2–30.5 %. 65 of the 150 have a wind shift.
- **Statistics.** The independent unit is the scenario (mean over issue times 20, 30, 40). Tests are one-sided sign tests, ties dropped. "Reduction" is 1 − median(first)/median(second), with a 95 % cluster-bootstrap interval (5000 resamples, seed 0).
- **Interim look, disclosed.** About six minutes before the arms finished, the report script was run by mistake on the 141 scenarios written so far. I had taken a stale log of the earlier, stopped attempt to mean that E60 had started. The look changed nothing: the run was not stopped or altered, and every number below uses all 150 scenarios.

## Expectations (frozen, revision 3)

| | expectation | result | held? |
|---|---|---|---|
| E56 | T < B at +30 min, p < 0.05 | 75:75, p = 0.53; reduction +4.9 % [−2.4, +11.9] | **no** |
| E57 | T < H, p < 0.05 | 69:81, p = 0.86; reduction −5.8 % [−19.2, +0.8] | **no** |
| E58 | T no better than R: interval of the reduction contains 0 | 74:76; −4.9 % [−14.1, +2.7] | yes |
| E59 | no extra gain under a shift: lower bound of (shift − no-shift) ≤ 0 | −4.6 % [−16.1, +13.5]; 65 shift, 85 no shift | yes (weak by design) |
| E60 | selector weakly informative: scenario-mean ρ > 0 (p < 0.05) and median < 0.3 | 38:12 scenarios with ρ > 0, p = 1.5·10⁻⁴; median ρ 0.15 (IQR 0.01–0.27); 50 scenarios, 247 cycles that matter | yes |
| E61 | T's median wind error ≤ 1.1 × B's | 1.02 | yes |
| E62 | R < B, p < 0.05 | 72:78, p = 0.72; reduction +9.4 % [+1.5, +16.3] | **no** |

**Adoption of T** (unchanged criteria: T < B, T < H, T < R at p < 0.05, median ρ ≥ 0.3, E61): **not met.**

**Screening against held-out.** On 26 screening scenarios T beat B 18:8 (p = 0.038). On 150 held-out scenarios it ties 75:75. The screening sample was too small to carry the expectations it was asked to carry. The revised expectations for E56, E57 and E62 followed it and failed.

## Reported, not tested

| pair | +15 min: wins:losses, p, reduction [CI] | +30 min: wins:losses, p, reduction [CI] |
|---|---|---|
| T < B | 80:70, 0.23, +7.6 % [−3.0, +17.0] | 75:75, 0.53, +4.9 % [−2.4, +11.9] |
| T < H | 70:80, 0.82, −1.3 % [−11.3, +7.3] | 69:81, 0.86, −5.8 % [−19.2, +0.8] |
| T < R | 87:63, 0.030, −0.5 % [−12.5, +8.3] | 74:76, 0.60, −4.9 % [−14.1, +2.7] |
| H < B | 84:66, 0.082, +8.7 % [−3.1, +18.6] | **87:63, 0.030, +10.1 % [+2.9, +20.9]** |
| R < B | 69:81, 0.86, +8.1 % [−3.7, +19.6] | 72:78, 0.72, +9.4 % [+1.5, +16.3] |

- **H against B** is the one consistent signal: H wins 58 % of pairs at +30 min, and its interval excludes 0. It is one of ten reported comparisons, so a p of 0.03 is not evidence on its own. It is a hypothesis for v2.4: the head-seeking rule, tested against B and R on fresh seeds.
- **Why sign test and reduction disagree for R against B.** The reduction compares the two arms' marginal medians; the sign test compares pairs. R wins where B does badly: in 45 of the 75 scenarios with B's error above its median, but in only 27 of the 75 below. The marginal median of R is lower, yet pairs split evenly. This is a conditional pattern, found after the fact.
- **T's tail.** The median paired relative difference of T against R is +0.3 %, but the mean is +40 %. T occasionally does much worse than every other arm, which is consistent with a selector that sometimes sends the drone to an uninformative point with confidence.
- **Median +30 min summed error / true area:** B 0.229, R 0.208, H 0.206, T 0.218.
- **Tie rule** in cycles that matter: H 0 %, T 4.1 %.
- **Median arc between looks:** B 299 m, R 258 m, T 148 m, H 76 m.
- **Run time, median per scenario:** B 8 s, R 8 s, H 9 s, T 33 s.
- **D1 events.** Cycles with at least one extinguished member: B 25, R 17, H 20, T 25, out of 900 cycles per arm. Planning fallbacks to the previous geometry: B 2, R 0, H 3, T 2.

## What follows (fixed in design doc §9 before the run)

- **The fixed sequence stays.** No external claim of improved tracking is made from v2.3.
- **Allowed negative claim:** "In simulation (twin experiment), a linear ETKF selector that chose each drone look by its predicted reduction of 30-min forecast variance did not improve the forecast over a fixed look sequence, a random sequence or a head-seeking rule, on 150 scenarios in which the fire outgrew the 300 m footprint (27 % of scenarios)."
- **Method findings, citable as such:**
  - In about three quarters of scenarios a 300 m footprint covers the whole front for most of the tracking window, so the look direction cannot matter there.
  - Where it can matter, the realised effect of the look is large: the median spread across the 12 candidates is 1.4 ha over 247 held-out cycles. The linear selector predicts a spread about seven times smaller (median 0.19 ha) and ranks the candidates weakly but better than chance (E60: median ρ 0.15, ρ > 0 in 38 of 50 scenarios).
- **Candidates for v2.4, none adopted:** the head-seeking rule; a non-linear (Monte-Carlo) selector screened on fresh seeds.

**Prediction tally.** v2.3 adds 7 expectations (E56–E62), of which 4 held. Together with E1–E47 (32 held), 54 pre-registered predictions have been run and 36 held. v2.2's E48–E55 are drafts and have not been run.
