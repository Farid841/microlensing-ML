"""Stage 2, outside Fink AI: checks a candidate's full light curve (Fink API), cut at the alert date.

A microlensing event has no ZTF history, its flux varies, and an achromatic Paczyński model fits it without gross
degeneracy. Used by 13 (validation) and 15 (frozen test): same code, same parameters.
"""

import json
import time
import urllib.request

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from common import ROOT

LC_DIR = ROOT / "out/lc_fink"
GAP = 60           # days without detection separating two episodes
N_ANCIENNES = 2    # detections tolerated before the current episode
CHI2_RED_MAX = 3
N_FIT_MIN = 4      # detections needed to fit (confirmed level)
N_PRECOCE = 3      # minimum detections for the early level
VARIATION = 1.3    # max flux / min flux of the episode: rejects constant sources
ERR_SYS, U0_MAX = 0.05, 1.5


def fink_lc(oid):
    """Full light curve (detections + upper limits) from the Fink API, cached."""
    LC_DIR.mkdir(exist_ok=True)
    cache = LC_DIR / f"{oid}.parquet"
    if not cache.exists():
        req = urllib.request.Request("https://api.ztf.fink-portal.org/api/v1/objects",
                                     data=json.dumps({"objectId": oid, "withupperlim": "True", "output-format": "json"}).encode(),
                                     headers={"Content-Type": "application/json"})
        r = pd.DataFrame(json.load(urllib.request.urlopen(req, timeout=120)))
        num = ["i:jd", "i:fid", "i:magpsf", "i:sigmapsf", "i:diffmaglim"]
        r = r.reindex(columns=num + ["i:isdiffpos", "d:tag"])
        r[num] = r[num].apply(pd.to_numeric, errors="coerce")
        r.astype({"i:isdiffpos": str, "d:tag": str}).to_parquet(cache)
        time.sleep(0.3)
    return pd.read_parquet(cache)


def flux(mag):
    return 10 ** (-0.4 * (mag - 23.9))  # µJy


def detections(oid, r):
    """Valid detections of an API light curve, as signed difference flux."""
    v = r[(r["d:tag"] == "valid") & r["i:fid"].isin([1, 2])]
    sign = np.where(v["i:isdiffpos"].isin(["f", "0"]), -1, 1)
    return pd.DataFrame({"objectId": oid, "jd": v["i:jd"], "mjd": v["i:jd"] - 2400000.5, "band": v["i:fid"] - 1,
                         "flux": sign * flux(v["i:magpsf"]),
                         "flux_err": 0.4 * np.log(10) * v["i:sigmapsf"] * flux(v["i:magpsf"])}).dropna().sort_values("jd")


def magnif(t, t0, u0, tE):
    u = np.hypot(u0, (t - t0) / tE)
    return (u**2 + 2) / (u * np.sqrt(u**2 + 4))


def model(t, band, t0, u0, tE, *Fs):
    """Difference flux; band = index 0..n-1 into Fs."""
    return np.array(Fs)[band] * (magnif(t, t0, u0, tE) - 1)


def fit(d):
    """Achromatic Paczyński fit (shared t0, u0, tE, one flux per filter) on detections (mjd, band, flux, flux_err)."""
    bands = sorted(d.band.unique())
    b = d.band.map({k: i for i, k in enumerate(bands)}).to_numpy()
    t, f, e = d.mjd.to_numpy(), d.flux.to_numpy(), d.flux_err.to_numpy()
    e = np.hypot(e, 0.4 * np.log(10) * ERR_SYS * np.abs(f))
    p0 = [t[np.argmax(f)], 0.3, 30] + [max(f[b == i].max(), 1e-3) / 2.5 for i in range(len(bands))]
    lo = [t.min() - 100, 1e-3, 1] + [0] * len(bands)
    hi = [t.max() + 100, U0_MAX, 1000] + [np.inf] * len(bands)
    p = least_squares(lambda q: (f - model(t, b, *q)) / e, p0, bounds=(lo, hi), max_nfev=20000).x
    chi2 = np.sum(((f - model(t, b, *p)) / e) ** 2)
    nuits = np.unique(np.floor(t[np.abs(t - p[0]) < 3 * p[2]]))
    return dict(t0=p[0], u0=p[1], tE=p[2], p=p, bands=bands, chi2_red=chi2 / max(len(t) - len(p), 1),
                n_cote=int(min((nuits < p[0]).sum(), (nuits > p[0]).sum())))


def verdict(d, jd):
    """Verdict at date jd; d: the object's detections (detections()), past and future."""
    d = d[d.jd <= jd + 1e-6]
    out = dict(anciennes=0, n_episode=0, chi2_red=np.nan, borne=False, variation=1.0)
    if not d.empty:
        trous = np.flatnonzero(np.diff(d.jd.to_numpy()) > GAP)
        debut = trous[-1] + 1 if len(trous) else 0
        ep = d.iloc[debut:]
        ep = ep[ep.flux > 0]
        out.update(anciennes=int(debut), n_episode=len(ep), variation=ep.flux.max() / ep.flux.min() if len(ep) else 1.0)
        if len(ep) >= N_FIT_MIN:
            try:
                r = fit(ep)
                pic_vu = ep.mjd.min() < r["t0"] < ep.mjd.max()
                bord = min(r["t0"] - (ep.mjd.min() - 100), ep.mjd.max() + 100 - r["t0"]) < 1
                out.update(chi2_red=r["chi2_red"], borne=bool(bord or r["tE"] < 1.01 or (r["tE"] > 990 and pic_vu)))
            except (ValueError, RuntimeError):
                pass
    out["precoce"] = bool(out["anciennes"] <= N_ANCIENNES and out["n_episode"] >= N_PRECOCE and out["variation"] >= VARIATION
                          and not (out["chi2_red"] > CHI2_RED_MAX) and not out["borne"])
    out["confirme"] = bool(out["precoce"] and out["n_episode"] >= N_FIT_MIN)
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    t = np.linspace(0, 60, 40)
    band = np.arange(40) % 2
    ev = pd.DataFrame({"jd": t + 2400000.5, "mjd": t, "band": band, "flux_err": 2.0,
                       "flux": model(t, band, 40, 0.2, 15, 50, 80) + rng.normal(0, 2, 40)})
    ev = ev[ev.flux > 10]
    assert verdict(ev, ev.jd.max())["confirme"], verdict(ev, ev.jd.max())
    constant = ev.assign(flux=100 + rng.normal(0, 2, len(ev)))
    assert not verdict(constant, ev.jd.max())["precoce"]
    vieux = pd.concat([ev.assign(jd=ev.jd - 400, mjd=ev.mjd - 400), ev])
    assert not verdict(vieux, ev.jd.max())["precoce"]
    print("ok")
