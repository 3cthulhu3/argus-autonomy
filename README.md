# argus-autonomy

**Active wildfire-front estimation for a single UAV, in simulation.**
A coarse, stale satellite hotspot gives a prior; a nadir thermal camera gives noisy local measurements; a Bayesian occupancy filter fuses both; an information-rate planner decides where to fly next. A geofence and a return-to-base monitor have the final word on every move.

<p align="center"><img src="media/demo.gif" width="720" alt="Animated mission: hidden ground-truth fire on the left, onboard belief map with drone trajectory on the right"></p>

<sub>Seed 47 is shown because its F1 is the median of the 100 nominal runs. It was picked by `experiments/make_media.py`, not by hand.</sub>

> **Question.** Given a coarse satellite hotspot prior and a noisy onboard thermal sensor, how quickly can a single UAV confirm a wildfire and localise its perimeter with a measurable uncertainty, while staying inside a geofence and keeping enough endurance to return?

This is the autonomy layer of the Argus Aegis wildfire-drone concept. It is a research prototype, **not flight software**: everything runs in a 2-D grid simulation.

Since v2.0 the stack covers the whole chain **detect → confirm → respond**: a cue-free patrol from a dock finds the heat, the decision test below confirms it, and a response layer turns the confirmation into a responder brief, a forecast, and a measured answer to whether a drone from the dock could knock the fire down ([§ v2.0](#v20-detection-and-response-around-the-decision-test)).

## Result in one table

The table shows the nominal condition, 100 Monte Carlo seeds per planner. All planners face *identical* fires on the same seed.

| planner | first confirmation, median | 50 % of burnt area confirmed, median | F1 of map at landing | perimeter error, median |
|---|---|---|---|---|
| lawnmower (full map) | 9.4 min | 15.4 min | 0.829 | 66 m |
| prior-lawnmower (sweeps the satellite hotspot box) | 3.3 min | 6.2 min | 0.878 | 35 m |
| **info-rate (this work)** | **1.8 min** | **3.0 min** | **0.925** | **18 m** |

Against the strongest baseline (prior-lawnmower), paired on identical seeds:
- info-rate confirms the fire earlier in **99/100** seeds (median −1.5 min, Wilcoxon *p* < 10⁻¹⁶);
- its perimeter error is lower in **91/100** seeds.

Cells are 25 m, so a median perimeter error of 18 m is below one cell. Across all 900 benchmark missions there were **0 geofence violations** and **900/900 returns to base**, each with ≥ 7 ticks (70 s) of reserve. Wind spreads the fire in these missions but does not push the drone, so this is a calm-air result: it says nothing about returning against a headwind.

Full table, all three conditions: [`results/summary.md`](results/summary.md).

## Where it breaks (read this part)

Two failure modes are measured, not hidden.

**1. An idealised spread model.** In the `wind-mismatch` condition the estimator assumes calm air while the real fire is wind-driven. Info-rate degrades but still leads:

| | F1 | perimeter error |
|---|---|---|
| info-rate | 0.925 → 0.872 | 18 m → 29 m |
| prior-lawnmower | 0.878 → 0.772 | 35 m → 60 m |

The prediction step alone tells the underlying story. With no observations, the calm-air model recovers only 35 % of the true burnt area after 30 min (IoU 0.28); with wind known it recovers 66 % ([`results/prediction_calibration.md`](results/prediction_calibration.md)). Observations are what make the map good; the model only buys time between them.

**2. Over-trusting the satellite prior.** In `degraded-prior` (older overpass, 6-cell geolocation error), 40/100 overpasses detect nothing. In 42/100 seeds none of the fire lies inside the flagged pixels or the ring around them; 40 of those are the non-detections. A greedy information planner then sees almost no expected gain where the fire actually is:
- info-rate's mean F1 is still the best (0.847);
- but it has **13/100 catastrophic runs** (F1 < 0.7), against 2/100 for the prior-blind lawnmower;
- its F1 is more than 0.02 below the blind lawnmower's in 25/100 seeds.

Tempering the prior fixes most of this. Raising the background prior from 0.002 to 0.01 cuts catastrophic runs from 13 to 3 and costs nothing in nominal conditions (F1 0.925 → 0.929). The fix works, but it is a hand-tuned knob, not a principled treatment of prior misspecification ([`results/prior_tempering.md`](results/prior_tempering.md)).

## Decoys and a calibrated decision (v1.1)

The v1.0 estimator cannot tell a fire from a sunlit rock or a contained burn: to it, a hot spot that stays hot is a fire. A probe with three static decoys confirms at least one as fire in **50/100** missions ([`results/probe_decoys.json`](results/probe_decoys.json)).

v1.1 changes the output from a map to a **decision with a time stamp**: ALERT (*there is a spreading fire, here*) or CLEAR (*nothing in the flagged pixels spreads*). A sequential test between two models, *a fire that spreads* and *things that only stay hot*, makes growth, and the absence of predicted growth, the evidence. The thresholds were then chosen on one set of seeds by a rule fixed in advance, and reported on another set the choice never saw.

<p align="center"><img src="media/det_curves.png" width="520" alt="Median time to correct alert against false-alert rate for three planners; the chosen operating points are marked"></p>

> **These rates assume that the drone knows exactly where it looked.** With 5 m of georeferencing error per axis the adopted v1.2b test raises 4.3 % false alerts on decoys instead of 0.9 %, and 12.2 % with 10 m ([§ v2.6](#v26-when-the-drone-does-not-know-exactly-where-it-looked)). Every false-alert rate of v1.1–v2.0 shares that assumption.

Held-out seeds, M3 (two-model test, CLEAR gate, close look) re-flown on-line at the chosen thresholds:

| | v1.0 | v1.1, thresholds a priori | **v1.1, operating point** |
|---|---|---|---|
| false alert when the satellite cue is a decoy (1000 missions) | 100 %¹ | 1.8 % | **1.2 %** (0.6–2.1) |
| real fire dismissed (1000) | 0 %² | 0.2 % | 0.2 % |
| alert placed on a decoy instead of the fire (1000) | 9.8 %¹ | 0.0 % | 0.0 % |
| median time to correct alert | 1.83 min¹ | 2.17 min | 2.17 min |
| median time to dismiss a decoy cue | — | 4.50 min | 6.00 min |
| geofence violations · returns to base | | 0 · 2000/2000 | 0 · 2000/2000 |

<sub>¹ milestone (i) seeds. ² v1.0 cannot dismiss anything, so it never dismisses a real fire either. Intervals: Clopper–Pearson 95 %.</sub>

What it costs and what it does not fix, measured rather than hidden:
- **The 2 % false-alert target is met in point estimate, not certified.** The upper bound is 2.1 %; 1000 held-out missions cannot certify less, about 2000 could.
- **The remaining missed fires are coverage misses.** In all four (two per seed set) the test statistic never rose above 0.7 before the CLEAR; the fire became visible minutes later. No threshold fixes that. A CLEAR means *nothing spreads in the flagged pixels*, not *no fire*.
- **Overconfidence is real, but not where it was expected.** A pre-registered prediction of orders-of-magnitude overconfidence on decoys was refuted (factor ≈ 2 at the a-priori threshold). The overconfidence that matters sits on the CLEAR side, and the gate (*no CLEAR until every flagged pixel has been seen*) is what contains it ([`media/reliability.png`](media/reliability.png)).
- **Three ideas did not work** and are reported as such: an active-hypothesis-testing planner adds nothing over plain heat search; a close look helps against warm decoys but wastes time on hot ones, because a contained burn differs from a young fire only in growth; a prediction about the H1 prior was refuted.

Every free choice from milestone (ii) on was screened on seeds the benchmark never sees, and each milestone's protocol was committed before it ran. Design, decisions, nine pre-registered expectations (four confirmed, five refuted or not supported) and the full account: [`docs/design/v1.1-decoy-discrimination.md`](docs/design/v1.1-decoy-discrimination.md).

## First contact with real data

Which of the simulation's assumptions can the public satellite record check? A pre-registered analysis of every 2024 VIIRS active-fire detection in Germany, Greece and Portugal (31 000 detections, 12 000 dispatch-sized cues) answers in part ([`docs/design/firms-2024-contact.md`](docs/design/firms-2024-contact.md)):

- **Most decoy cues are already known.** In Germany 71 % of cues are labelled industrial or other static sources, which a dispatcher masks before any drone flies. The drone's problem is the residual.
- **The residual is not empty.** At least 15 % (Germany), 6 % (Greece) and 1 % (Portugal) of the remaining cues sit on sites seen on 10 or more days, mostly at night, like unflagged industrial sources. Contained burns are invisible to this data, so these are lower bounds.
- **Real cues are 2–6.5 times larger than simulated ones, and this matters, but not as predicted.** Re-run with 400 m satellite pixels ([`docs/design/robustness-viirs-pixel.md`](docs/design/robustness-viirs-pixel.md)): false alerts on decoy cues fall to 0 of 1000 and dismissal gets faster, but real fires dismissed rise from 2 to 6 of 1000 at the operating point (from 2 to 13 at the a-priori thresholds). A larger cue yields cold evidence faster, so the drone dismisses it before searching the ring where the fire lies. The operating point does not transfer across satellite geometries; coverage misses are the open problem for v1.2.
- **No pre-registered expectation held in all three countries.** One failed because the protocol was wrong: static sources are visible almost only at night. One inference drawn from the data, that dismissal would get slower, was refuted by the re-run. All of it is reported.

## v1.2: coverage misses, adopted on the second attempt

The remaining error after v1.1 was the *coverage miss*: a fire just outside the flagged satellite pixel, dismissed before the drone had looked there. Ring-aware CLEAR rules were tested in two pre-registered rounds across 200 m and 400 m satellite pixels, each time on held-out seeds never flown before ([`docs/design/v1.2-coverage-misses.md`](docs/design/v1.2-coverage-misses.md)).

- **First round: not adopted.** The chosen rule caught every coverage miss but missed two other fires, and broke the bound on undecided missions. The cause was the selection procedure. When 144 thresholds tie at zero misses, a speed tie-break picks the least vetted one.
- **Second round: adopted.** The selection rule was corrected to take the most conservative threshold among tied pairs and to keep a margin on undecided missions. It was then pre-registered with an adoption criterion and run on fresh seeds. The chosen rule (D5: search the ring for 5 minutes before any CLEAR) met all four expectations and the criterion:

| fresh held-out seeds, 1000 per row | v1.1 rule, 400 m | **D5, 400 m** | v1.1 rule, 200 m | D5, 200 m |
|---|---|---|---|---|
| real fires dismissed | 4 | **0** | 1 | 1 |
| false alerts on decoy cues | 0.6 % | 0.7 % | 1.1 % | 1.1 % |
| median time to dismiss a decoy | 8.2 min | 10.7 min | 7.3 min | 9.5 min |

Both rules run at thresholds re-selected under the corrected procedure, so the v1.1 columns are the v1.1 *rule*, not the v1.1 release's operating point. The evidence for fewer missed fires is weak (5 against 1 over both geometries; p = 0.12 at 400 m). The gain appears only with realistic, large pixels, and it costs about 2.5 minutes per false alarm. `RECOMMENDED` in [`config.py`](src/argus_autonomy/config.py) holds the adopted configuration. Defaults are unchanged so that published results reproduce.

## v1.3: an object-level fire hypothesis (measured, not adopted)

D5 compensates for coverage misses by searching longer. v1.3 removes their cause. The fire hypothesis becomes "the world of H0 plus one fire at an unknown location", a mixture over about 40–170 location hypotheses. Cold looks at the cue then shift belief toward the ring instead of against fire as a whole, and a unit test fixes this bound exactly ([`docs/design/v1.3-object-level-fire.md`](docs/design/v1.3-object-level-fire.md)). The test was pre-registered against D5, on fresh seeds:

| fresh held-out seeds, 1000 per cell | D5, 200 m | **object model, 200 m** | D5, 400 m | object model, 400 m |
|---|---|---|---|---|
| real fires dismissed | 1 | 1 | 1 | 1 |
| false alerts on decoy cues | 1.4 % | 0.6 % | 0.6 % | 0.2 % |
| median time to correct alert | 2.17 min | 1.67 min | 2.17 min | 1.83 min |
| median time to dismiss a decoy | 9.50 min | **7.17 min** | 10.67 min | **14.50 min** |

All four expectations held, but the pre-registered adoption criterion did not: at VIIRS-sized pixels the object model is 3.8 min slower to dismiss a decoy, because it will not dismiss until the ring is actually searched. D5 therefore stays `RECOMMENDED`.

At 200 m pixels the object model is better on every measured dimension. Using it for fine satellite products is a hypothesis for a new pre-registered test, not a result. The one fire both methods miss is 3 cells, far smaller than the model's assumed fire. That points to the next step: uncertainty over fire size as well as location.

## v2.0: detection and response around the decision test

Two new layers sit on either side of the v1.2b decision test, which is reused unchanged ([`docs/design/v2.0-detect-respond.md`](docs/design/v2.0-detect-respond.md)). Ten expectations were committed before any held-out run; nine held.

**Detect** ([`detection.py`](src/argus_autonomy/detection.py)). No satellite cue: the fire ignites at an unknown time and place on a risk map. One drone patrols from a dock, lands and recharges. A patrol filter with an ignition hazard makes unseen ground gradually worth revisiting. A confident hot spot is handed to the decision test; a CLEAR registers it as a static source.

| median minutes from ignition to correct ALERT (200 fires per cell) | 0.64 km² | 1.44 km² | 2.56 km² |
|---|---|---|---|
| lawnmower patrol, 1 drone (30 min recharge) | 21.2 | 34.1 | 52.2 |
| **information-rate patrol on the risk map, 1 drone** | **13.7** | **24.8** | **31.2** |
| information-rate patrol, continuous coverage (two drones alternating) | **7.2** | 12.7 | 16.7 |

- The risk-aware patrol beats the lawnmower on 145 of 200 paired fires.
- On fire-free maps there was 1 false ALERT in 558 hand-offs (upper bound 1.0 %).
- There were 0 geofence violations in 5000 patrols.
- **A 10-minute detection target is met only with continuous coverage and about 0.64 km² per dock.** Once the drone is over the fire, confirmation takes about a minute; the rest is revisit time.

**Respond** ([`response.py`](src/argus_autonomy/response.py), [`suppression.py`](src/argus_autonomy/suppression.py)).
- *Brief and forecast.* At ALERT the estimator's belief becomes a brief: position, area, extent, heading and distance from the dock. It comes with an ensemble forecast of the affected area at +15 and +30 min. **Corrected in v2.6:** v2.0 reported that this ensemble beats the estimator's own prediction in 332 of 396 alerts. That verdict came from a score that rewards spreading probability widely. With squared error summed over the map, on the same forecasts, the ensemble is *worse* in 353 of 396 at +30 min with the wind known, and better only when the wind is assumed calm (240 of 396) ([`results/recheck_e36.md`](results/recheck_e36.md)). Its envelope contains every truly affected cell in the median alert because it over-predicts the area about 2.5×.
- *Can a drone from the dock knock it down?* A closed-form model answers this, because the 25 m grid is too coarse to simulate suppression. It combines Byram intensity and flame length, Anderson's fire shape, Penney et al.'s critical water flow and a momentum-theory multirotor. Coupled to the patrol's measured latencies for slow fires (~2 m/min), one 40 L drone contains the fire in **2 %** of cases, and two drones with continuous coverage in **8 %**. Doubling pack energy changes nothing, because payload is not the constraint: in the model, a 2 m/min fire must be alerted within about 10 min and lie within about 1 km of the dock.

**Where it breaks.** Slow fires are where a payload could matter, and they are also where the test is weakest. Their growth is the test's only evidence, so confirmation takes about 12 min instead of 1, and 0.5–1.5 % of real slow fires were CLEARed. Suppression therefore remains a research item, and nothing here claims autonomous fire suppression. The measured product of the response layer is the brief and the forecast.

## v2.1: drone data into a physical forecast, and a regime signal

v2.0's forecast could only be re-initialised from the map, because the 25 m automaton has no physical inputs a drone could measure. v2.1 adds a second, front-scale fire world in which it can ([`docs/design/v2.1-assimilation-regime.md`](docs/design/v2.1-assimilation-regime.md)):
- the spread rate is Rothermel's, for five Anderson fuel models, within 10 % of the published table;
- the front is a level set carrying FARSITE's elliptical wavelet;
- an ensemble Kalman filter updates the front *and* the wind, dead fuel moisture and a rate-of-spread factor from what the drone sees: perimeter points, local wind, and fire radiative power per metre of front.

The truth world has the errors a real forecaster would face, built in on purpose: a fuel map with 10 % of cells misclassified in patches, a spatially varying wind with a 30–70° shift in 40 % of scenarios, a moisture field, unresolved spread variability, and an uncertain radiative fraction.

Eight expectations were committed before the held-out run; all eight held. At +30 min over 600 paired forecasts:

| | open loop (prior inputs) | perimeter only (state EnKF) | **joint (state + inputs)** |
|---|---|---|---|
| squared error over the domain / true area, median | 0.231 | 0.199 | **0.159** |
| IoU of the P ≥ 0.5 region, median | 0.73 | 0.76 | **0.81** |
| forecast / true area, median | 1.04 | 1.07 | 1.04 |
| wind error at issue, median | 1.67 m/s | 1.67 m/s | **0.82 m/s** |

- The joint filter beats the open loop in 155 of 200 scenarios and the perimeter-only filter in 136. It cuts the median error by 31 % [24–38 %] and 20 % [13–27 %] respectively (95 % cluster-bootstrap intervals). Estimating the inputs, not just redrawing the perimeter, is what carries the forecast to 30 minutes.
- *Correction in v2.1.1:* v2.1.0 counted the three issue times of a scenario as independent pairs (452 and 406 of 600), which overstated the p-values. All verdicts survive at scenario level; the moisture result (E44) only narrowly, at p = 0.01 (design doc §12).
- **Regime signal.** Byram's convection number from the posterior gives a traffic light: GREEN means the kinematic forecast is inside its regime. Of the joint filter's 526 GREEN calls, 522 were wind-driven in the truth. Its N_c error is half the prior's.

**Where it breaks.**
- A wind shift halves the joint filter's advantage over the perimeter-only filter (138 of 231 pairs instead of 268 of 369).
- RED calls happen only at winds below 2 m/s, where the cube in N_c makes the regime unidentifiable. No truth state was ever plume-dominated, because the front world is kinematic. Whether RED predicts forecast failure needs real fires, and the test is written down but not run.
- Truth and forecaster share equations and numerics (a twin experiment).

**Two findings on method:**
- The normal-wind-component formulation of WRF-SFIRE, written as a level set, halves the head speed of a point ignition (8.8 instead of 16.5 m/min), and a naive upwind scheme hides it.
- v2.0's forecast score is not proper. Averaging the Brier over each forecast's own relevant set reverses the verdict here, and it also decided v2.0's E36. The re-check in v2.6 reversed that verdict too ([`results/recheck_e36.md`](results/recheck_e36.md)).

## Method

| component | what it does | file |
|---|---|---|
| Fire | Stochastic cellular automaton with wind (exp(k·cos θ) anisotropy), correlated fuel field and burn-out | [`world.py`](src/argus_autonomy/world.py) |
| Satellite prior | 8×8-cell pixels (200 m), detection threshold, latency, geolocation error | [`perception.py`](src/argus_autonomy/perception.py) |
| Sensor | 7×7-cell footprint, P(detect) = 0.85, P(false alarm) = 0.03, independent cells | [`perception.py`](src/argus_autonomy/perception.py) |
| Filter | Exact log-odds Bayes update. Gated mean-field prediction through the estimator's own spread model: only cells with *b* ≥ 0.5 spread, because ungated mean-field over-predicts the burnt area 4.7× after 30 min | [`perception.py`](src/argus_autonomy/perception.py) |
| Planner | Expected information gain *G(c)* = Σ over the footprint of the mutual information I(X;Z); flies to argmax *G(c)* / (travel ticks + τ) | [`planners.py`](src/argus_autonomy/planners.py) |
| Safety | Geodesic routing around the no-fly zone (no corner cutting). Waypoints are accepted only if the drone can still reach base with reserve; return-to-base is forced when the margin runs out | [`safety.py`](src/argus_autonomy/safety.py) |

## v2.3: should the filter choose where the drone looks? (not adopted)

During tracking the drone looks at the front in a fixed sequence (bearing 37° + 100° per look). v2.3 asks whether the filter should choose instead ([`docs/design/v2.3-targeted-observation.md`](docs/design/v2.3-targeted-observation.md)). Four arms run v2.1's joint filter unchanged and differ only in how each look is chosen:

- **B:** the fixed sequence;
- **R:** random looks;
- **H:** always the head of the fire;
- **T:** a linear ETKF selector that maximises the predicted reduction of the 30-min forecast variance (Bishop et al. 2001).

**A feasibility finding came first.** In about three quarters of scenarios the 300 m footprint covers the whole front for most of the tracking window, so the look direction cannot matter there. The tests therefore use the 27 % of scenarios in which the fire outgrows the footprint (95 % CI 23–31 %).

Seven expectations were committed before the held-out run (commit 4c0f9b8; one documented deviation, D1, before the restart); four held. At +30 min over 150 such scenarios:

| pair | wins : losses | p (one-sided) | median reduction [95 % CI] |
|---|---|---|---|
| T vs B | 75 : 75 | 0.53 | +4.9 % [−2.4, +11.9] |
| T vs H | 69 : 81 | 0.86 | −5.8 % [−19.2, +0.8] |
| T vs R | 74 : 76 | 0.60 | −4.9 % [−14.1, +2.7] |
| R vs B | 72 : 78 | 0.72 | +9.4 % [+1.5, +16.3] |

- **The selector is not adopted; the fixed sequence stays.**
- Where the look can matter, it matters a lot: the realised error across 12 candidate looks spreads by a median of 1.4 ha. The selector predicts a spread about seven times smaller and ranks the candidates only weakly (median Spearman ρ 0.15, above chance in 38 of 50 scenarios).
- Screening on 26 scenarios had shown T beating B 18 : 8. The held-out tie is the more reliable number.
- H beat B 87 : 63 (p = 0.03), but only as one of ten reported, untested comparisons. It is a hypothesis for a later version, not a result.

Full tables and disclosures (an accidental interim look, a resumed run): [`results/v23_heldout.md`](results/v23_heldout.md).

## v2.4: first test against measured fires (H3 not passed)

v2.4 runs the v2.1 forecaster against measured fire fronts: airborne infrared maps of three RxCADRE 2012 prescribed burns (Eglin AFB, Florida), one about every 4 min, with GPS-timed ignition tracks and tower wind (public USDA Forest Service data; [`data/wasp/README.md`](data/wasp/README.md); design and protocol: [`docs/design/v2.4-real.md`](docs/design/v2.4-real.md)).

**Screening changed the design.** On the screening burn (L2G), the v2.1 filter could not track the observed fire: its ensemble was far too narrow for the model's error. Every primary forecast therefore starts from the observed map:
- **DI** keeps the prior inputs;
- **PI** re-estimates wind, moisture and a spread factor with the ensemble Kalman filter at every pass.

The protocol was frozen (commit c322ade) before the held-out burns ran. One of five expectations held. At a lead of 3 passes (~12 min):

| | L1G (grass, fast) | L2F (pine, slow) | Verdict |
|---|---|---|---|
| PI beats DI (input estimation helps) | +0.94 [+0.02, +5.15] | +0.10 [+0.03, +0.91] | held |
| DI beats persistence | −4.16 [−8.88, −0.57] | +0.02 [−0.79, +0.13] | not held |
| PI beats extrapolation | −1.34 [−3.19, −0.34] | +0.36 [+0.23, +0.61] | not held |
| PI's inputs physical | yes | no (moisture at its bound) | not held |
| PI calibrated | no | no | not held |

Values are median paired differences in normalised squared error (positive: the first forecaster is better), with 95 % block-bootstrap intervals.

- **With full fire maps every 4 min, physics does not beat extrapolation at ~12 min across burns.** Input estimation does improve the physics forecast. On one burn it does so by trading moisture against the spread factor, so it is a skill result, not a measurement of the true inputs.
- **The regime matters (post hoc).** On the slow forest burn, PI beats both persistence and extrapolation. On the fast grass burn, nothing does, and part of that burn's truth is suspect: with 4-min revisits, burning grass that cooled between passes is probably missed.

Full tables and disclosures: [`results/v24w_heldout.md`](results/v24w_heldout.md).

## v2.6: when the drone does not know exactly where it looked

A drone without RTK places its readings metres from where they were taken, by an offset shared by the whole image and different from look to look. A static hot rock then seems to wander, and to a test whose evidence is growth, wandering looks like growth. v2.6 measures this and tests a repair ([`docs/design/v2.6-georeferencing.md`](docs/design/v2.6-georeferencing.md)). 57 500 simulated missions on fresh seeds; the protocol was committed before the run:

| georeferencing error 10 m per axis | published test (v1.2b) | same test, threshold re-selected | **offset integrated out** |
|---|---|---|---|
| false alerts on decoys | 12.2 % (10.2–14.4) | 0.3 % (0.1–0.9) | **1.0 %** (0.5–1.8) |
| slow fires (~2 m/min) dismissed, of 500 | 14 | 14 | **0** |
| slow fires, median time to alert | 6.0 min | 10.7 min | **7.0 min** |
| fast fires, median time to alert | 2.17 min | 3.00 min | 2.83 min |
| decoy missions left undecided | 0.4 % | 0.9 % | 3.5 % |

- **A higher threshold repairs the false alerts, not the missed fires.** Over all six error settings the published test dismissed 78 of 9000 real fires, the re-tuned one 90, and the offset-aware one ([`georef.py`](src/argus_autonomy/georef.py)) 8.
- **Not adopted.** Five of seven expectations held. At 15 m, beyond the 10 m the test assumes, it left 5.5 % of decoy missions undecided against a limit of 5 % fixed before the run. The protocol was committed before the held-out runs but published only afterwards, so this is not a public pre-registration.
- **How a partly hot cell is read matters as much as the error.** Calling a 25 m cell hot because any pixel in it is hot raises the published test's false alerts to 32.5 %.

**From fire maps to a brief.** [`arrival.py`](src/argus_autonomy/arrival.py) forecasts where a fire will be from its own last maps, without wind or fuel data, and `argus-brief` turns that into one page ([example](docs/examples/)). Judged by the cost of the decision it supports, on three measured burns that had been seen before (exploratory, [`docs/design/v2.6-arrival-value.md`](docs/design/v2.6-arrival-value.md)), one of five expectations held:
- its probabilities are close to calibrated (0.48 forecast, 0.48 observed; 0.18, 0.14), while the physics forecast's are not (0.95 forecast, 0.12 observed on fast grass);
- it does **not** make better decisions than physics on the slow forest burn;
- when being caught costs 20 times more than withdrawing early, a fixed margin of 70–85 m for 12 minutes does about as well as any forecast.

The [technical report](docs/report/report.pdf) gives the equations, the experimental protocol and the failure analysis for v1.0–v1.1 in full. Later versions are documented in their design documents under [`docs/design/`](docs/design/), each with its pre-registered protocol and results.

## Run it

```bash
pip install -e ".[dev]"          # Python ≥ 3.10; numpy, scipy (+ matplotlib, imageio for figures)
pytest -q                        # 144 tests: Bayes update, regression invariants, geofence, RTB, first passage, v2.0 layers, v2.1 Rothermel/level set/EnKF, v2.3 selector, v2.6 displaced looks and arrival forecast

argus-demo --planner info-rate --seed 47 --gif mission.gif
argus-demo --planner prior-lawnmower --condition degraded-prior --seed 68

python experiments/run_benchmark.py --seeds 100          # ~1 min on 2 cores → results/, media/
python experiments/calibrate_prediction.py --seeds 50
python experiments/ablation_prior_tempering.py --seeds 100
python experiments/make_media.py

# v1.1: decoys, threshold sweep, operating point (about an hour on 2 cores)
python experiments/run_decoy_benchmark.py
python experiments/run_decoy_benchmark_ii.py
python experiments/run_sweep.py --split select && (cd experiments && python analyse_sweep.py --split select)
python experiments/run_sweep.py --split heldout && (cd experiments && python analyse_sweep.py --split heldout)
(cd experiments && python run_operating_point.py)

# v2.0: detection and response (about 50 min on 2 cores)
(cd experiments && python v20.py patrol && python v20.py forecast && python v20.py report)

# v2.1: assimilation and regime signal (about 90 min on 2 cores)
(cd experiments && python v21.py heldout && python v21.py report)

# v2.3: where the drone looks (about 4 h on 2 cores, most of it the E60 diagnostic)
python experiments/v23.py scan --range 23100 23700
python experiments/v23.py heldout && python experiments/v23.py e60 && python experiments/v23.py report

# v2.4: measured fires, RxCADRE 2012 WASP (about 2.5 h on 2 cores; grids are in data/wasp/)
python experiments/v24_wasp.py run --burns L1G L2F --methods DI PI EX PE --out results/v24w_heldout.jsonl
python experiments/v24_wasp.py run --burns L1G L2F --methods OL SO JE --out results/v24w_heldout_sec.jsonl
python experiments/v24_wasp.py report results/v24w_heldout.jsonl results/v24w_heldout_sec.jsonl

# v2.6: georeferencing error (about 5 h on 2 cores), decision value (about 1 h), E36 re-check (about 20 min)
cd experiments
python v26.py sweep && gzip -9 ../results/v26_sweep.jsonl && python v26.py select
python v26.py heldout && gzip -9 ../results/v26_heldout.jsonl && python v26.py report
python v26_value.py run && python v26_value.py report
python recheck_e36.py && cd ..

# one-page arrival brief from fire maps
argus-brief docs/examples/l2f_maps.npz --horizon 12 --map 20 --assets docs/examples/assets.csv --out brief
```

Every number in this README and in the report comes from the files these scripts write. Results are deterministic for a given seed.

## Scope and honest limitations

- **2-D grid world.** No vehicle dynamics, wind on the aircraft, terrain, smoke occlusion or communication loss. Every "returned to base" count in this README is therefore a calm-air count.
- **Independent per-cell sensor noise; illustrative sensor and decoy numbers.** v1.1 models persistent decoys, but the class-conditional sensor rates and the decoy mix are assumptions, not measurements. The results describe the method's behaviour, not field performance.
- **Toy fire model in v1.x–v2.0.** The 25 m automaton is not Rothermel/FARSITE, and its spread parameters are not fitted to real fire data. v2.1's front world uses Rothermel and FARSITE's wavelet, but it is still a twin experiment: no spotting, crowning or fire–atmosphere coupling, and nothing in it is fitted to real fires.
- **Simple safety monitor.** It is a checkable runtime invariant on a grid, not a formal reachability guarantee for continuous dynamics.
- **v2.4 is not a drone test.** The fire maps come from a nadir airborne scanner, truth and observations come from the same sensor, the burns are low-intensity prescribed fires with strip ignition, fuel is uniform per burn, and two held-out burns are a minimal replication.
- **No flight dynamics in v2.3.** Each look is a jump to the planned point within the 5-min cycle, the drone always finds the fire edge, and smoke never hides it. The look-selection result holds for that idealised sensor.
- **One vehicle and a greedy one-step planner.** There is no multi-step lookahead and no multi-UAV coordination.
- **One fire per scenario, static decoys.** Several simultaneous fires and moving heat sources are out of scope.
- **Suppression is a feasibility model, not a simulation.** Its fire growth, water demand and airframe are closed-form with stated assumption ranges, and the airframe is deliberately optimistic. Airspace, BVLOS authorisation and deconfliction with manned firefighting aircraft are not modelled.

## Citation

See [`CITATION.cff`](CITATION.cff). Releases are archived on Zenodo:

- all versions (concept DOI, resolves to the latest): [10.5281/zenodo.23326083](https://doi.org/10.5281/zenodo.23326083)
- v2.6.0: [10.5281/zenodo.25658950](https://doi.org/10.5281/zenodo.25658950)
- v2.4.0: [10.5281/zenodo.24907468](https://doi.org/10.5281/zenodo.24907468)
- v2.3.0: [10.5281/zenodo.24663828](https://doi.org/10.5281/zenodo.24663828)
- v2.1.0: [10.5281/zenodo.24189684](https://doi.org/10.5281/zenodo.24189684)
- v2.0.0: [10.5281/zenodo.23496556](https://doi.org/10.5281/zenodo.23496556)
- v1.1.0: [10.5281/zenodo.23438763](https://doi.org/10.5281/zenodo.23438763)

Cite the version DOI when a result must be reproducible; the numbers in this README up to § v2.4 belong to v2.4.0 and earlier; § v2.6 and the corrections marked "v2.6" belong to v2.6.0. There is no v2.5 release: that number is reserved for the active-front test, whose protocol is on the branch `design/v2.5-active-front`. v2.1.1 (scenario-level statistics for v2.1) was merged but never tagged; v2.3.0 is the first release that contains it.

## License

Apache-2.0, see [`LICENSE`](LICENSE).
