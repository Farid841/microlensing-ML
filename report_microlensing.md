# Early detection of gravitational microlensing events in the ZTF alert stream with Fink

*Project note, November 2026. Model `ztf-microlensing`, intended for Fink AI.*

---

## Abstract

We are building a classifier that gives, for each ZTF alert processed by the Fink broker, the probability that the source is a **gravitational microlensing event**. The goal is to flag these events **early, before peak brightness**, with **few false positives**. Fink's current classifier, `mulens`, detects essentially no real event in our data.

The system has **two stages**:

1. **Stage 1**: a *random forest* that runs inside Fink AI on every alert. It sees 30 days of history and 24 features.
2. **Stage 2**: a script that runs outside Fink on the stage 1 candidates. It retrieves the object's full light curve through the Fink API, cut at the alert date, and applies physical filters, including a Paczyński model fit.

The final test covers 99 real events from 2020 to 2024 that were never seen during development, under a protocol frozen in advance. At the "early" level, stage 2 recovers **53% of the events that have at least 2 alerts** [39–64%]. **Two thirds of its detections happen before the peak.** It produces about **2 false-positive objects per night** [0.9–3.1]. The remaining false positives are mostly **supernovae** on their rise.

---

## 1. Scientific context

### 1.1 What is a microlensing event?

A compact object (a star, brown dwarf, planet or black hole) can pass almost exactly in front of a more distant star. Its gravity then bends the background star's light and **magnifies** it temporarily. Seen from Earth, the background star brightens and then returns to its normal level, over a few days to a few months.

For a point lens and a point source, the light curve follows the **Paczyński model**:

$$A(u) = \frac{u^2 + 2}{u\sqrt{u^2 + 4}}, \qquad u(t) = \sqrt{u_0^2 + \left(\frac{t - t_0}{t_E}\right)^2}$$

| Parameter | Meaning |
|---|---|
| $t_0$ | time of maximum magnification |
| $u_0$ | minimum lens–source separation, in Einstein radii. The smaller it is, the stronger the peak. |
| $t_E$ | Einstein radius crossing time, i.e. the characteristic duration (typically 10 to 100 days) |
| $F_s$ | source flux in each filter |

Three properties set a microlensing event apart from other variable sources:

- **It is achromatic.** Gravity bends all wavelengths in the same way, so the magnification is the same in g and in r.
- **It is symmetric** around $t_0$.
- **It has no past.** The event happens once and the star was constant before. A variable star, by contrast, often has a long history of detections.

### 1.2 Why detect early?

The science return (detecting planets or measuring the lens mass, for example) often comes from **follow-up** during the event: dense photometry near the peak, spectroscopy, parallax. An alert issued after the peak often arrives too late. The job of the AI is therefore to **classify faster** than the dedicated surveys (OGLE, KMTNet), with a false-alarm rate low enough that a human can check every candidate.

### 1.3 Why this is hard with ZTF

- ZTF mainly observes the northern sky. The Galactic bulge, where most microlensing events occur, sits low on the horizon. This means few data points and long gaps.
- In Fink, alerts retrieved through the **Data Transfer** service in the "Medium packet" format contain only **30 days of history** (`prv_candidates`). This is also what the model sees in Fink AI. For an event with $t_E \sim 50$ d, only part of the curve is visible.
- Sources that mimic microlensing are tens of thousands of times more common: supernovae, variable stars, dwarf novae, asteroids, subtraction artefacts.

---

## 2. Data

### 2.1 Ground truth (confirmed events)

- **Reference catalogue**: about 22,300 microlensing events confirmed between 2018 and 2025, published by OGLE (EWS), KMTNet and Gaia. Of these, 17,857 are visible to ZTF. The catalogue gives the simulations a realistic distribution of $u_0$ and $t_E$.
- **Published ZTF events**: Zhai et al. 2024 (124 events) and Rodriguez et al. 2022 (60 events). Together that is 139 unique events, of which 125 have a retrievable Fink light curve.
- *KMTNet data are for internal use only.*

### 2.2 Negatives (the real stream)

We retrieved a **Fink data transfer in Medium packet format** covering the 2025 bulge season (July–August), with the condition |b| ≤ 10°. It contains 161 Fink classes. We drew **154,000 negative alerts**:

- per class, max(1,500, 1% of the class volume) alerts;
- at most 3 alerts per object;
- alerts that Fink already labels "Microlensing candidate" are excluded from the negatives, since some may be real microlensing events.

### 2.3 Simulations (extra positives)

There are too few real positives to train a model, so we simulate alerts:

- $(u_0, t_E)$ are drawn from the real catalogue, with a small perturbation;
- the source flux fraction is $f_s = 10^{U(-0.7,\,0)}$, which covers cases where other stars blend with the source;
- cadence and errors are taken from real ZTF light curves;
- an alert is generated **at every phase** (rise, peak, decline) with the same 30-day window as Fink;
- the age and the number of past detections are **copied from real ZTF events**. This correction matters; see §6.2.

The simulations go through **exactly the same `pre_processing`** as real alerts.

---

## 3. Stage 1: the model inside Fink AI

### 3.1 Fink AI constraints

- **Input**: a Medium packet alert (`candidate` plus 30 days of `prv_candidates`).
- **Time**: under 5 ms per alert. Measured: 0.57 ms.
- **No network or disk access** while processing an alert.
- **Robustness**: the code must never raise, even on absurd values (for example `magnr = -999` in a real alert).

### 3.2 The 24 features (`fink_ai/preprocessing/preprocessing.py`)

| Family | Feature | What it measures | Why it helps |
|---|---|---|---|
| **Sampling** | `n_det_g`, `n_det_r` | number of detections per filter | reliability of the curve |
| | `n_upper` | number of upper limits (non-detections) | a source that "switches on" has non-detections before it |
| | `duration` | time span covered by the detections | |
| **Context / history** | `age` | days since the first ZTF detection (`jdstarthist`) | a microlensing source is **young**; a variable is old |
| | `ndethist` | total number of ZTF detections of the source | same idea; one of the most important features |
| | `known_variable` | the source is catalogued as variable (SIMBAD: `V*`, `LongPeriod`, `Cep`, `Ecl`, `delSct`…) | direct rejection of known variables |
| | `sso` | known or candidate asteroid (`roid ≥ 2` or `ssdistnr ≤ 5″`) | asteroids give isolated alerts |
| **Position** | `abs_b` | absolute Galactic latitude | microlensing events cluster near the plane |
| | `abs_l` | absolute Galactic longitude | they cluster toward the Galactic centre |
| **Reference source** | `magnr`, `distnr` | magnitude of the nearest star in the reference image, and its distance | microlensing magnifies an **already visible star**; a SN often appears away from a star, in a galaxy |
| **Quality** | `rb` | ZTF real/bogus score | rejects artefacts |
| | `frac_negative` | fraction of detections with negative flux | microlensing only ever **increases** the flux |
| **Magnification** | `log_amax`, `log_anow` | log of the maximum and current magnification, computed from `magnr` and the difference flux | strength of the event |
| | `log_ag_minus_ar` | magnification difference between g and r | **achromaticity**: close to 0 for microlensing |
| | `n_pairs` | number of g/r pairs close in time | reliability of the colour test |
| | `color_peak` | colour at maximum | |
| **Shape** | `rise_rate`, `decline_rate` | rise and decline speed | microlensing is symmetric; a SN rises fast and declines slowly |
| | `t_since_peak` | time elapsed since the observed maximum | phase of the event |
| | `n_turns` | number of changes of direction | microlensing has a single peak |
| | `dmag_now` | recent magnitude change | |

### 3.3 Model and threshold

- scikit-learn **random forest**: 300 trees, `min_samples_leaf=3`, balanced classes. We compared it with gradient boosting, which detects slightly more events but produces about 3 times more false positives.
- **Cross-validation** by object (`GroupKFold`): all alerts from the same object fall on the same side of the split; otherwise the model would "recognise" the object.
- **Threshold: 0.9.** An alert becomes a candidate if P(microlensing) ≥ 0.9.

The most important features are `age`, `ndethist`, `known_variable`, `abs_b` and `frac_negative`. The model therefore acts mostly as a **novelty detector**: it picks out a young source, near the Galactic plane, that is brightening. Shape and colour features matter less, because 30 days of ZTF data are rarely enough to measure them.

---

## 4. Stage 2: checking the full light curve (`etage2.py`)

### 4.1 Idea

A ZTF alert holds only 30 days of history, but Fink keeps the **full** light curve of every object and exposes it through its API. For the handful of candidates kept by stage 1, we can download it and apply stricter criteria. Future LSST alerts will carry about 1 year of history: this stage previews what will then be possible directly.

**Causality rule:** the light curve is **cut at the alert date**. Stage 2 never uses an observation taken after the alert; otherwise it could not be used in real time.

### 4.2 The filters, in order

One notion is used by several filters: the **episode**. It starts after the last gap of more than **60 days** without detection and runs up to the alert. It is the current brightening.

| # | Filter | Threshold | What it means | What it removes |
|---|---|---|---|---|
| 1 | **No past** | ≤ 2 detections before the episode | Microlensing is a one-off event. If the source was detected many times before, it is a variable source. Two old detections are tolerated (artefact or noise). | Variable stars, AGN, recurrent novae, Be stars |
| 2 | **Enough points** | ≥ 3 positive detections in the episode | You cannot judge a shape from 1 or 2 points. | Isolated detections, asteroids, artefacts |
| 3 | **It really varies** | max flux / min flux ≥ 1.3 (at least 30%) | Microlensing magnifies the flux noticeably. A constant source near its detection limit must not pass. | Constant sources, subtraction noise |
| 4 | **Paczyński fit** (from 4 detections) | reduced χ² ≤ 3 | We fit the model of §1.1 with $t_0$, $u_0$ and $t_E$ **shared by both filters** and one flux per filter, i.e. an **achromatic** model. A 5% systematic error is added. If the model does not explain the points, it is not microlensing. | Irregular variables, chromatic objects, asymmetric curves |
| 5 | **Non-degenerate fit** | rejected if $t_0$ sits at the edge of the window, if $t_E$ = 1 d, or if $t_E$ = 1000 d while the peak is already observed | When the fit "hits" a bound, it has found nothing physical: it is trying to mimic a linear rise or a step. Only these degenerate cases are rejected. A stricter criterion rejected 44% of real events. | Monotonic rises with no structure, flux jumps |

$u_0$ is capped at 1.5: beyond that, the magnification is too weak to detect.

### 4.3 Two output levels

| Level | Condition | Use |
|---|---|---|
| **Early** | filters 1 to 3 pass, and filters 4–5 pass if there are at least 4 points | fast alert, possibly before the peak, but less certain |
| **Confirmed** | early **and** at least 4 detections, so the fit was actually performed | solid candidate for follow-up |

---

## 5. Evaluation protocol

### 5.1 Validation (2025): used for tuning

The thresholds were tuned on the 24 OGLE and KMTNet events of the 2025 season found in the data transfer. These numbers are therefore **optimistic**.

| Level | Events detected | False positives / night |
|---|---|---|
| Stage 1 | 16 / 24 | ~20.6 alerts |
| Stage 2 early | 12 / 24 (7 before the peak) | ~2.5 |
| Stage 2 confirmed | 11 / 24 | ~2.3 |
| `mulens` (current Fink) | 0 / 24 | — |

### 5.2 Frozen test (2020–2024): the real verdict

To keep the final result free of bias from our tuning:

1. **Frozen protocol** (`reference/protocole_gele.json`, 2026-11-20). The SHA256 hashes of the model, the preprocessing and stage 2, the threshold and the metric definitions were fixed **before** looking at the test set. Notebook `15` refuses to run if any file has changed.
2. **Positives**: 99 confirmed events from late 2019 to 2024. They were published by OGLE, KMTNet or Gaia, *not* taken from the ZTF lists used for training. They are visible to ZTF, with 445 alerts rebuilt from the real data of each epoch.
3. **Negatives**: fresh objects from the 2025 stream, absent from the training set.
4. **95% confidence intervals** by bootstrap, resampling events and objects rather than alerts, so as not to overstate precision.
5. **False positives per night**: for each Fink class, false-positive rate × class volume in the stream / number of nights. Reported per alert and per object.
6. **Pessimistic rule**: when the Fink API cannot provide a negative's light curve (1 case, ZTF24aayplyr, server error), the alert is counted as a false positive.

---

## 6. Results

### 6.1 Frozen test

**Recall** (fraction of events detected at least once):

| Level | All (99) | With ≥ 2 alerts (59) |
|---|---|---|
| Stage 1 | 0.52 [0.41 – 0.62] | 0.86 [0.78 – 0.95] |
| Stage 2 early | 0.31 [0.22 – 0.40] | **0.53 [0.39 – 0.64]** |
| Stage 2 confirmed | 0.25 [0.17 – 0.34] | 0.42 [0.31 – 0.56] |

The 40 single-alert events cannot pass stage 2, which needs at least 3 detections. The "≥ 2 alerts" column is therefore the best picture of what the system can do.

**Recall by survey**, on events with ≥ 2 alerts:

| Survey | n | Stage 1 | Early | Confirmed |
|---|---|---|---|---|
| OGLE | 30 | 0.93 | 0.63 | 0.60 |
| KMTNet | 16 | 0.75 | 0.31 | 0.12 |
| OGLE + KMTNet | 12 | 0.83 | 0.50 | 0.33 |

**Earliness:**

| Level | Detected | Of which before the peak | Median phase* |
|---|---|---|---|
| Stage 1 | 51 | 29 | −0.03 |
| Stage 2 early | 31 | **21** | −0.08 |
| Stage 2 confirmed | 25 | 15 | −0.06 |

\* *Phase = (t − t₀) / t_E at the first retained alert. A negative phase means before the peak.*

**False positives per night:**

| Level | Alerts / night | Objects / night |
|---|---|---|
| Stage 1 | 25 [14 – 40] | 6.9 [4.5 – 8.8] |
| Stage 2 early | 9.0 [3.2 – 17.6] | **2.1 [0.9 – 3.1]** |
| Stage 2 confirmed | 8.5 [2.3 – 18.5] | 1.9 [0.7 – 2.9] |
| `mulens` | 0 | 0 |

After stage 2, the remaining false positives are **supernova candidates** (11 objects) and "Unknown" sources (2 objects, including the pessimistic case ZTF24aayplyr).

### 6.2 A bias fixed along the way

An early version simulated sources with no ZTF history. Yet among real ZTF events, **4.5% of sources have more than 60 days of history** before the event: the background star was sometimes already detected. In addition, the "reliable" flag of the 2025 test excluded exactly those cases, which favoured new sources. We fixed both: the simulations copy the age and history of real events, and all confirmed events are kept.

### 6.3 Interesting candidates

Two 2025 "false positives" look very much like **real, unpublished microlensing events**:

- **ZTF25aanzxdg**: l = 12°, b = 7.7°, $t_E$ ≈ 104 d, $u_0$ = 0.13, χ²_red = 0.34;
- **ZTF25aatbsqn**: $t_E$ ≈ 29 d.

We found no publication about them. If they are real, the true false-positive rate is slightly lower than measured.

### 6.4 Model comparison and ablation (`16_comparaison.ipynb`)

All models are evaluated on the same frozen test, with the same metrics. In each ablation the random forest is retrained with **one** thing changed. For the "new simulations" pair, both simulation sets were regenerated from the same cache and the same random draws, so only the ZTF history differs. These numbers describe the models; they were not used to choose a new one.

| Model | Recall, stage 1 (≥ 2 alerts) | FP objects / night, stage 1 | Recall + stage 2 early | FP objects / night + stage 2 | Before the peak (stage 2) |
|---|---|---|---|---|---|
| `mulens` (Fink) | **0.00** [0.00–0.00] | 0 | — | — | 0 |
| **Frozen RF (current model)** | 0.86 [0.76–0.95] | 6.9 [4.4–9.4] | 0.53 [0.39–0.64] | 2.1 [0.7–3.9] | 21 |
| Gradient boosting | 0.93 [0.86–0.98] | 14.7 [9.9–19.0] | 0.56 [0.42–0.68] | 4.1 [2.0–6.6] | 20 |
| RF without `abs_l` | 0.83 [0.73–0.92] | 6.5 [4.1–9.1] | 0.53 [0.41–0.66] | 2.2 [0.8–3.9] | 21 |
| RF without `sso` | 0.83 [0.73–0.92] | 6.5 [3.9–9.0] | 0.51 [0.39–0.63] | 2.1 [0.7–3.9] | 21 |
| RF, new simulations with history | 0.83 [0.73–0.92] | 6.6 [4.2–9.4] | 0.51 [0.39–0.63] | 2.2 [0.8–3.9] | 19 |
| RF, new simulations without history | 0.88 [0.80–0.97] | 6.0 [3.8–8.4] | 0.53 [0.41–0.64] | 1.7 [0.6–2.9] | 21 |
| RF without history features (`age`, `ndethist`) | 0.63 [0.49–0.75] | 19.7 [13.2–26.1] | 0.36 [0.24–0.49] | 2.1 [0.3–3.8] | 17 |
| RF without shape or colour features | 0.85 [0.75–0.93] | 9.8 [6.3–13.1] | 0.54 [0.41–0.68] | 3.0 [1.1–5.4] | 20 |

Thresholds: 0.9 for our models, 0.5 for `mulens`. 3 negatives had no light curve available from the Fink API and are counted as false positives (pessimistic rule).

*The recall vs false-positive curves over all thresholds are produced by `16_comparaison.ipynb` (`out/comparaison_modeles.png`, not versioned).*

**What the comparison shows:**

1. **`mulens` detects none of the 99 test events**: every one of the 456 alerts of these objects has `mulens = 0` in the Fink API. Our model recovers 86% of the events with ≥ 2 alerts at stage 1.
2. **The ZTF history features (`age`, `ndethist`) are essential.** Without them, recall drops from 0.86 to 0.63 and false positives triple (6.9 → 19.7 per night). This confirms that the model is mainly a novelty detector.
3. **Shape and colour features help reduce false positives** (9.8 → 6.9 per night at stage 1, 3.0 → 2.1 after stage 2) without changing recall.
4. **`abs_l` and `sso` have no measurable effect** on this test (differences far smaller than the confidence intervals).
5. **The correction of the simulation history did not measurably help.** With paired simulations, the version without history is as good or slightly better (differences within the confidence intervals). The correction was physically motivated, but this test does not support it.
6. **Gradient boosting** recovers a few more events but with about twice the false positives at the same threshold. On the full curves the two algorithms are close; neither clearly dominates.
7. **Stage 2 lies on the stage 1 curve.** RF + stage 2 (0.53 recall, 2.1 FP/night) is about what stage 1 alone gives at a higher threshold (≈ 0.98–0.99). On this test, stage 2 therefore does not beat simply raising the threshold.

**Equal false-positive comparison (`17_fp_egal.ipynb`).** A = RF 0.9 + stage 2 early; B = RF alone at the threshold with the same false-positive rate (0.983).

| Option | FP objects / night | Recall (≥ 2 alerts) | Events found | Found before the peak | Median days from peak (first alert) |
|---|---|---|---|---|---|
| A: RF 0.9 + stage 2 early | 2.12 | 0.53 | 31 | 21 | −5.1 |
| B: RF alone at 0.983 | 2.40 | 0.56 | 33 | 17 | +0.3 |

- Recall difference A − B = −0.03 [−0.19, +0.12] (paired bootstrap): **no significant difference**.
- At equal recall (RF alone at 0.985), the RF alone has slightly fewer false positives (1.83 vs 2.12 per night).
- A finds more events before the peak (21 vs 17), but on the 21 events found by both, B is earlier more often (10 vs 4; median +1 day for A). A's advantage comes from **different** events, not from faster detection of the same ones.
- The two options find quite different events (10 only by A, 12 only by B). Combining them could raise recall at a moderate cost in false positives, but this idea comes from the test set: it must be checked on new data (2026).

Conclusion: on this test, stage 2 brings no measurable gain over a higher threshold, neither in purity nor in earliness. Its value is interpretability (fit parameters, t₀ and tE prediction for follow-up), not filtering.

---

## 7. Discussion

### What works
- The system **generalises** to independent data. The per-object false-positive rate on the test (2.1 / night) matches validation (2.3–2.5).
- About **half** of the well-sampled events are recovered, and **two thirds of those before the peak**, which is the scientific goal.
- The current `mulens` classifier detects none of the events, in the 2025 validation (0/24) as well as on the frozen test (0/99).

### Limitations
1. **Supernovae.** On its rise, a SN looks like an achromatic Paczyński curve. It is the main source of remaining false positives.
2. **Per-alert false positives higher than in validation** (9 vs 2.5). The same objects alert on several nights: the nightly script must **deduplicate by object**.
3. **KMTNet recovered less well** (0.31 vs 0.63 for OGLE), probably because its events are fainter or shorter and so less well seen by ZTF.
4. **The stage 1 model is mostly a novelty detector.** Galactic longitude adds almost nothing (importance 0.003). Shape features are little used, probably because 30 days of ZTF data are not enough to measure them.
5. **The simulations are too easy**: the model separates them almost perfectly. Real events remain the only reliable measure.
6. **Small samples**: the confidence intervals are wide.
7. **The frozen test is used up.** Any improvement, such as an anti-SN filter, must be validated on new data, such as the 2026 season.

---

## 8. Next steps

- [ ] Prepare the Fink AI release: MLflow run, `fink-model check` with the 24 features, then `fink-model publish` once Farid decides.
- [ ] Turn stage 2 into a standalone nightly script, with per-object deduplication.
- [ ] Add an anti-supernova filter: distance to a host galaxy, rise/decline asymmetry, colour evolution. To be validated on 2026.
- [ ] Add "look-alike" negatives to training: TNS supernovae, Be stars, cataclysmic variables, YSOs.
- [ ] Calibrate the stage 1 score.
- [ ] Flag ZTF25aanzxdg and ZTF25aatbsqn for expert review.

---

## Appendix: project files

| File | Role |
|---|---|
| `fink_ai/preprocessing/preprocessing.py` | 24 features per alert (stage 1), **frozen** |
| `out/modeles.joblib` | trained random forest and gradient boosting, **frozen** |
| `etage2.py` | stage 2 filters and Paczyński fit, **frozen** |
| `reference/protocole_gele.json` | hashes, thresholds and metric definitions |
| `10_alertes_simulees.ipynb` | alert simulation |
| `11_dataset.ipynb` | real dataset from the data transfer |
| `12_train.ipynb` | training and cross-validation |
| `13_etage2.ipynb` | stage 2 validation on 2025 |
| `14_test_donnees.ipynb` | building the frozen test set |
| `15_test_gele.ipynb` | final evaluation |
