"""
Preprocessing of ztf-microlensing: one alert of the Medium packet -> the features of the model.

DRAFT: field names follow the ZTF Avro schema and the Fink API. Check them against a real
Medium packet alert (fink_model.alerts.load_alerts) before training.

Input: one ZTF alert, as a dict, with its 30-day history:
    {
      "objectId": "ZTF25aavtwqz",
      "candidate": {"jd": ..., "fid": 1, "magpsf": 17.6, "sigmapsf": 0.05, "isdiffpos": "t",
                    "magnr": 14.7, "sigmagnr": 0.02, "distnr": 0.3, "jdstarthist": ...,
                    "ndethist": 12, "ra": 270.1, "dec": -25.3, "rb": 0.9, ...},
      "prv_candidates": [ {same fields}, ... ],   # magpsf None: upper limit (diffmaglim)
      "cdsxmatch": "Unknown", "vsx": ..., "gcvs": ..., ...   # Fink added values
    }

Microlensing signatures measured on the detections (candidate + prv_candidates):
  - magnification: total flux (reference + difference) over reference flux, from magnr;
  - achromatic: same magnification in g and r at the same time;
  - single smooth symmetric peak: rise and decline rates, number of direction changes;
  - new source: short history (jdstarthist), not a known variable, in the Galactic plane.

Contract: never raises, returns len(FEATURE_NAMES) finite floats, standard library only.
"""

import math

FEATURE_NAMES = [
    "n_det_g",  # detections in g
    "n_det_r",  # detections in r
    "n_upper",  # upper limits in the history
    "duration",  # days between first and last detection
    "age",  # days since the first ZTF detection of the source (jdstarthist)
    "ndethist",  # number of ZTF detections of the source
    "abs_b",  # |Galactic latitude|, degrees
    "abs_l",  # |Galactic longitude| in [0, 180], degrees: microlensing is concentrated towards the bulge
    "magnr",  # magnitude of the source in the reference image
    "distnr",  # distance to that reference source, arcsec
    "rb",  # real-bogus score of the alert
    "frac_negative",  # fraction of detections fainter than the reference
    "log_amax",  # log10 of the largest magnification
    "log_anow",  # log10 of the magnification of this alert
    "log_ag_minus_ar",  # median log10 A(g) - log10 A(r) on g/r pairs within 1 day (0 if none)
    "n_pairs",  # number of such pairs
    "color_peak",  # g - r in total magnitude on the pair nearest the peak (0 if none)
    "rise_rate",  # mag/day, first detection to peak (best band)
    "decline_rate",  # mag/day, peak to last detection (best band)
    "t_since_peak",  # days from the peak to this alert
    "n_turns",  # direction changes of the total magnitude (best band)
    "known_variable",  # 1 if Fink cross-matches flag a known star or variable
    "dmag_now",  # this alert minus the peak, total magnitude
    "sso",  # 1 if a Solar System object: Fink roid 2 or 3, or a known asteroid within 5 arcsec (ssdistnr)
]

NEGATIVE = ("f", "0", 0, False)
VARIABLE_HINTS = ("V*", "Var", "RRLyr", "Mira", "LPV", "LongPeriod", "Cepheid", "Cep", "Ecl", "EB", "delSct", "CataclyV", "YSO", "Be", "Star", "QSO", "AGN", "Seyfert")


def _num(value, default=None):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _mag(value):
    """A magnitude, or None when missing or absurd (ZTF writes -999 or 99 for missing values)."""
    mag = _num(value)
    return mag if mag is not None and 0 < mag < 40 else None


def _detections(alert):
    """(jd, fid, total magnitude, log10 magnification, positive) of every usable detection."""
    candidate = alert.get("candidate") or {}
    prv = alert.get("prv_candidates")  # numpy array when read from parquet: no `or []`
    rows = [candidate] + (list(prv) if prv is not None else [])
    out, n_upper, seen = [], 0, set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        jd, fid, mag = _num(row.get("jd")), _num(row.get("fid")), _mag(row.get("magpsf"))
        if jd is None or fid not in (1.0, 2.0):
            continue
        if mag is None:
            n_upper += 1
            continue
        if (jd, fid) in seen:
            continue
        seen.add((jd, fid))
        positive = row.get("isdiffpos") not in NEGATIVE
        magnr = _mag(row.get("magnr"))
        if magnr is None:
            total, log_a = mag, 0.0
        else:
            ref = 10 ** (-0.4 * magnr)
            flux = ref + (1 if positive else -1) * 10 ** (-0.4 * mag)
            total = -2.5 * math.log10(flux) if flux > 0 else magnr + 5
            log_a = math.log10(flux / ref) if flux > 0 else -1.0
        out.append((jd, int(fid), total, log_a, positive))
    out.sort()
    return out, n_upper


def _galactic(ra, dec):
    """(|l|, |b|) in degrees, l wrapped to [-180, 180]: distance from the Galactic centre in longitude and latitude."""
    if ra is None or dec is None:
        return 180.0, 0.0
    r, d = math.radians, math.degrees
    ra_gp, dec_gp, l_ncp = r(192.85948), r(27.12825), 122.93192
    sb = math.sin(r(dec)) * math.sin(dec_gp) + math.cos(r(dec)) * math.cos(dec_gp) * math.cos(r(ra) - ra_gp)
    y = math.cos(r(dec)) * math.sin(r(ra) - ra_gp)
    x = math.sin(r(dec)) * math.cos(dec_gp) - math.cos(r(dec)) * math.sin(dec_gp) * math.cos(r(ra) - ra_gp)
    gal_l = (l_ncp - d(math.atan2(y, x)) + 180) % 360 - 180
    return abs(gal_l), abs(d(math.asin(max(-1.0, min(1.0, sb)))))


def _shape(points):
    """rise rate, decline rate, peak jd, peak mag, direction changes of one band."""
    if len(points) < 2:
        return 0.0, 0.0, (points[0][0] if points else 0.0), (points[0][2] if points else 0.0), 0.0
    i = min(range(len(points)), key=lambda k: points[k][2])
    first, peak, last = points[0], points[i], points[-1]
    rise = (first[2] - peak[2]) / max(1.0, peak[0] - first[0])
    decline = (last[2] - peak[2]) / max(1.0, last[0] - peak[0])
    steps = [b[2] - a[2] for a, b in zip(points, points[1:]) if abs(b[2] - a[2]) > 0.05]
    turns = sum(1 for a, b in zip(steps, steps[1:]) if (a > 0) != (b > 0))
    return rise, decline, peak[0], peak[2], float(turns)


def _pairs(g, r, max_dt=1.0):
    """(jd, log A_g - log A_r, g - r) for each g detection with an r detection within max_dt days."""
    out = []
    for jd, _, mag_g, log_g, _ in g:
        best = min(r, key=lambda p: abs(p[0] - jd), default=None)
        if best is not None and abs(best[0] - jd) <= max_dt:
            out.append((jd, log_g - best[3], mag_g - best[2]))
    return out


def _known_variable(alert):
    text = " ".join(str(alert.get(k) or "") for k in ("cdsxmatch", "vsx", "gcvs"))
    text = text.replace("Unknown", "").replace("nan", "").replace("Fail", "")
    return 1.0 if any(h in text for h in VARIABLE_HINTS) else 0.0


def pre_processing(alert):
    """Return the feature vector of one alert, in the order of FEATURE_NAMES."""
    candidate = alert.get("candidate") or {}
    dets, n_upper = _detections(alert)
    g = [d for d in dets if d[1] == 1]
    r = [d for d in dets if d[1] == 2]
    best = g if len(g) >= len(r) else r
    rise, decline, t_peak, m_peak, turns = _shape(best)

    jd_now = _num(candidate.get("jd"), dets[-1][0] if dets else 0.0)
    now = [d for d in dets if d[0] == jd_now]
    pairs = _pairs(g, r)
    near_peak = min(pairs, key=lambda p: abs(p[0] - t_peak), default=None)
    log_diff = sorted(p[1] for p in pairs)

    return [
        float(len(g)),
        float(len(r)),
        float(n_upper),
        dets[-1][0] - dets[0][0] if dets else 0.0,
        max(0.0, jd_now - _num(candidate.get("jdstarthist"), jd_now)),
        _num(candidate.get("ndethist"), 0.0),
        *reversed(_galactic(_num(candidate.get("ra")), _num(candidate.get("dec")))),
        _mag(candidate.get("magnr")) or 0.0,
        _num(candidate.get("distnr"), 99.0),
        _num(candidate.get("rb"), 0.0),
        sum(1 for d in dets if not d[4]) / len(dets) if dets else 0.0,
        max((d[3] for d in dets), default=0.0),
        now[0][3] if now else 0.0,
        log_diff[len(log_diff) // 2] if log_diff else 0.0,
        float(len(pairs)),
        near_peak[2] if near_peak else 0.0,
        rise,
        decline,
        jd_now - t_peak if dets else 0.0,
        turns,
        _known_variable(alert),
        (now[0][2] - m_peak) if now else 0.0,
        1.0 if _num(alert.get("roid"), 0.0) >= 2 or 0 <= _num(candidate.get("ssdistnr"), -999.0) <= 5 else 0.0,
    ]
