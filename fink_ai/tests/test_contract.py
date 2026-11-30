"""
The checks of fink_model, as tests.

Run:
    pytest tests/test_contract.py
"""

import json
import math

import pytest

from fink_model import PREPROCESSING_DIR, _check_speed, _compute_features, contract_error, preprocessing
from fink_model.alerts import EXAMPLE_ALERTS, FLAT_ALERT, FULL_ALERT

prep = preprocessing()


@pytest.mark.parametrize("alert", EXAMPLE_ALERTS)
def test_returns_one_number_per_feature(alert):
    """Every alert gives a list of len(FEATURE_NAMES) finite numbers, without raising."""
    error = contract_error(prep.pre_processing(alert), prep.FEATURE_NAMES)
    assert error is None, error


def test_fast_enough_for_the_stream():
    _, ms_per_alert = _compute_features(prep, EXAMPLE_ALERTS * 100)
    _check_speed(ms_per_alert)


def test_input_alert_is_not_modified():
    """The same alert may be reused, so pre_processing() must not change it."""
    before = json.dumps(FULL_ALERT, sort_keys=True)
    prep.pre_processing(FULL_ALERT)
    assert json.dumps(FULL_ALERT, sort_keys=True) == before


def test_feature_names_are_unique():
    """Duplicate names usually mean a copy-paste mistake."""
    assert len(set(prep.FEATURE_NAMES)) == len(prep.FEATURE_NAMES)


def _paczynski_alert(t0=2460860.0, te=20.0, u0=0.15, magnr=17.0, fs=0.5):
    """A synthetic microlensing alert: same magnification in g and r, every 2 days."""
    rows = []
    for k in range(15):
        jd = t0 - 20 + 2 * k
        u = (u0 ** 2 + ((jd - t0) / te) ** 2) ** 0.5
        a = (u * u + 2) / (u * (u * u + 4) ** 0.5)
        dflux = fs * (a - 1) * 10 ** (-0.4 * magnr)
        for fid in (1, 2):
            rows.append({"jd": jd + 0.01 * fid, "fid": fid, "magpsf": -2.5 * math.log10(dflux), "sigmapsf": 0.05,
                         "isdiffpos": "t", "magnr": magnr, "distnr": 0.2})
    *prv, cand = rows
    cand = cand | {"jdstarthist": rows[0]["jd"], "ndethist": len(rows), "ra": 270.0, "dec": -25.0, "rb": 0.9}
    return {"objectId": "ZTF25synthetic", "candidate": cand, "prv_candidates": prv, "cdsxmatch": "Unknown"}


def test_features_of_a_microlensing_alert():
    """Magnified, achromatic, one smooth peak, new source in the plane."""
    f = dict(zip(prep.FEATURE_NAMES, prep.pre_processing(_paczynski_alert())))
    assert f["n_det_g"] == f["n_det_r"] == 15 and f["n_pairs"] == 15
    assert f["log_amax"] > 0.3 and abs(f["log_ag_minus_ar"]) < 1e-6
    assert f["n_turns"] == 1 and f["rise_rate"] > 0 and f["decline_rate"] > 0
    assert f["age"] < 30 and f["abs_b"] < 10 and f["known_variable"] == 0


def test_requirements_file_exists():
    """The container installs its packages from this file (it may be empty)."""
    assert (PREPROCESSING_DIR / "requirements.txt").exists()


def test_absurd_magnitudes_do_not_raise():
    alert = {"candidate": {"jd": 2460000.5, "fid": 1, "magpsf": 18.0, "magnr": -999.0, "isdiffpos": "t"},
             "prv_candidates": [{"jd": 2459999.5, "fid": 2, "magpsf": -1e6, "magnr": 1e6}]}
    features = prep.pre_processing(alert)
    assert len(features) == len(prep.FEATURE_NAMES) and all(math.isfinite(x) for x in features)


def test_galactic_centre_and_anticentre():
    l_gc, b_gc = prep._galactic(266.405, -28.936)
    l_ac, b_ac = prep._galactic(86.405, 28.936)
    assert l_gc < 0.1 and b_gc < 0.1 and l_ac > 179.9 and b_ac < 0.1
