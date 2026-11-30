import os
from pathlib import Path

import duckdb
import yaml

ROOT = Path(__file__).parent
cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
ALERTS = f"read_parquet('{ROOT / cfg['alerts_dir']}/*.parquet')"


def connect():
    os.nice(19)  # lowest priority: the rest of the system comes before DuckDB
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{cfg['memory_limit']}'")
    con.execute(f"SET temp_directory='{ROOT / 'tmp'}'")
    con.execute(f"SET threads={cfg['threads']}")
    con.execute("SET preserve_insertion_order=false")
    return con


ZP = 23.9  # magpsf → µJy


def alert_curves(con, ids):
    """Alert light curves (difference photometry, detections ≥ 5σ); ids: SQL subquery of objectId."""
    return con.sql(f"""
        SELECT objectId, jd - 2400000.5 AS mjd, fid - 1 AS band, magpsf AS mag, sigmapsf AS err
        FROM {ALERTS} WHERE objectId IN ({ids}) AND fid IN (1, 2) AND magpsf IS NOT NULL AND sigmapsf > 0
    """).df()


def band_features(lc, n_min=4):
    """MicroLIA features per (objectId, band), for filters with at least n_min points."""
    import warnings

    import pandas as pd
    from joblib import Parallel, delayed
    from MicroLIA.extract_features import extract_all

    def one(g):
        warnings.filterwarnings("ignore")
        return extract_all(g.mjd.to_numpy(), g.mag.to_numpy(), g.err.to_numpy(), zp=ZP)

    groups = [(k, g.sort_values("mjd")) for k, g in lc.groupby(["objectId", "band"]) if len(g) >= n_min]
    X = Parallel(n_jobs=cfg["threads"])(delayed(one)(g) for _, g in groups)
    return pd.DataFrame(X, index=pd.MultiIndex.from_tuples([k for k, _ in groups], names=["objectId", "band"]))


CHAMPS = ["magpsf", "sigmapsf", "diffmaglim", "isdiffpos", "magnr", "sigmagnr", "distnr", "rb"]


def make_alerts(lc, jds, window=30.0):
    """Medium packet alerts of one object, one per jd in `jds`.

    lc: one row per epoch (jd, fid, ra, dec + CHAMPS; magpsf NaN = upper limit).
    candidate = the detection at jd, prv_candidates = the epochs of the previous `window` days.
    """
    import math

    def clean(v):
        return None if v is None or (isinstance(v, float) and math.isnan(v)) else v

    lc = lc.sort_values("jd")
    rows = [{k: clean(v) for k, v in r.items()} for r in lc[["jd", "fid", *CHAMPS]].to_dict("records")]
    det = lc.magpsf.notna().to_numpy()
    jd_det = lc.jd.to_numpy()[det]
    start = lc["jdstarthist"].min() if "jdstarthist" in lc and lc["jdstarthist"].notna().any() else jd_det.min()
    ra, dec = float(lc.ra.median()), float(lc.dec.median())
    n_avant = int(lc["ndethist0"].iloc[0]) if "ndethist0" in lc else 0  # detections older than the given light curve
    out = []
    for jd in jds:
        i = next(k for k, r in enumerate(rows) if r["jd"] == jd and r["magpsf"] is not None)
        cand = rows[i] | {"ra": ra, "dec": dec, "jdstarthist": float(min(start, jd)), "ndethist": int((jd_det <= jd).sum()) + n_avant}
        prv = [r for r in rows[:i] if jd - window <= r["jd"] < jd]
        out.append({"objectId": lc.objectId.iloc[0], "candidate": cand, "prv_candidates": prv, "cdsxmatch": "Unknown"})
    return out
