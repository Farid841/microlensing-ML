# TODO — microlensing model in Fink AI

Goal: publish `ztf-microlensing` in Fink AI, with a P(microlensing) score per alert.

## A. Data
- [x] **(Farid)** Run a data transfer in *Medium packet* format over the 2025 bulge season (July–August), with the condition |b| ≤ 10°
- [ ] **(Farid)** Add the objectIds of `reference/known_events.csv` to the data transfer, or run a second one
- [x] Retrieve the ZTF list of Zhai et al. 2024 (124 secure events, Zenodo)
- [x] Retrieve the ZTF list of Rodriguez et al. 2022 (60 events, arXiv source)
- [x] Add both lists to `reference/microlensing_confirmed.csv` → 139 unique ZTF events (2018–2023)
- [x] Retrieve the Fink light curves (API) of the ZTF events (`09`) → `reference/positifs_ztf.parquet`: 125 events, 93 with ≥ 3 detections during the event (3 failed objects to retry)
- [x] Add a "reliable" flag to `known_events.csv` → 38 reliable out of 42 (4 old ZTF sources set aside)
- [ ] (after the Medium packet) Build the list of "look-alike" negatives: SNe (TNS), Be stars, CVs, YSOs, novae (SIMBAD, Gaia)

## B. Preprocessing (`preprocessing.py`)
- [x] Copy the `fink-ai-model-template` into the project → `fink_ai/` (installed in `.venv`)
- [x] Read a real Medium packet alert: every field used is present (163 GB transfer, 161 Fink classes)
- [x] First version: 22 features in `fink_ai/preprocessing/preprocessing.py`, 14 contract tests pass (to be checked on a real alert)
  - [ ] total magnitude from `magnr` and `isdiffpos`, then the magnification
  - [ ] achromaticity: magnification in g vs r
  - [ ] shape: rise and decline, symmetry, amplitude, duration
  - [ ] context: age (jd − jdstarthist), |b|, fraction of upper limits, known variable
- [x] `fink-model check` → OK on 2,000 real alerts, 0.57 ms per alert

## C. Training
- [x] Simulate alerts at every phase (rise, peak, decline) with a 30 d window, passed through `pre_processing` (`10` → `out/features_sim.parquet`, 3,000 events, 16 k alerts; real positives → `out/features_reel.parquet`)
  - [x] (u0, tE) drawn from the 17,857 confirmed microlensing events visible to ZTF, fs 0.2–1 → median log A 0.21 (real ZTF 0.41, 2025 test 0.31); the 22 real features fall within the simulated 10–90% range
- [ ] Add the real ZTF positives (Zhai, Rodriguez, OGLE/KMTNet 2018–2024)
- [x] Real set from the Medium packet (`11` → `out/dataset_fink.parquet`): 154 k negatives (max(1,500, 1%) per class), 2025 test = 24 events; `mulens` = 0 on all of them
- [ ] Add the "look-alike" negatives
- [x] Set aside the OGLE and KMTNet 2025 events for the test (split by object)
- [x] Random forest vs gradient boosting (`12`): `sso` feature (asteroids), positives ≥ 2 detections → RF threshold 0.9 has far fewer FP/night than GB; `mulens`: 0 events
- [x] Stage 2 outside Fink AI (`13`): API light curve cut at the alert date; early and confirmed levels
- [ ] Inspect the remaining "false positives" by hand: some may be real unpublished microlensing events (e.g. ZTF25aanzxdg, ZTF25aatbsqn)
- [x] Galactic longitude `abs_l` (24 features): low importance (0.003), kept
- [x] Stage 2 fixed (variation ≥ 30%, ≥ 3 detections, degenerate bounds only) + stage 1 random forest 0.9 → ~2.3 FP/night, 12/24 events 2025, 7 detected before the peak
- [ ] Calibrate the score
- [x] Measure recall on held-out real events and false positives per night (frozen test 2020–2024, `15`; see `report_microlensing.md`)
- [x] Model comparison and ablation on the frozen test, including `mulens` recall (`16`): mulens 0/99; history features essential; stage 2 ≈ higher threshold

## D. MLflow
- [ ] First run on a local MLflow
- [ ] **(Farid)** `fink-model login` (MLflow token)
- [ ] **(Farid)** Regenerate the MLflow token stored in plain text in the local Fink config file
- [ ] Final run on mlflow.fink-broker.org

## E. Release
- [ ] **(Farid, decision)** `fink-model publish ztf-microlensing` (build of about 30 min)
- [ ] Follow the build with `fink-model status ztf-microlensing` until it is `ready`
- [ ] Run Fink AI on 2025 and check the scores of the OGLE and KMTNet events
- [ ] Update the presentation (slides) with the results

## Done
- [x] Compaction of the 4.9 M alerts, then objects and cuts (658 candidates, `03`)
- [x] Reference: 22,325 confirmed microlensing events 2018–2025 (OGLE, KMTNet, Gaia), 42 of them in our ZTF alerts (`00`)
- [x] MicroLIA trained on alert-format light curves (`04`/`05`), Paczyński fit (`06`), standard MicroLIA (`07`)
- [x] Comparison of OGLE and ZTF light curves (`08`)
