"""Như run_meals.py nhưng có độ lệch cảm biến c khớp trên nửa đầu (CGM = C_G + c)."""
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(HERE)
_sys.path[:0] = [HERE, ROOT, _os.path.join(ROOT, "co_ban"), _os.path.join(ROOT, "cgm"), _os.path.join(ROOT, "sh")]

import sys, json, time
import numpy as np, pandas as pd
import cgm_data as cd, cgm_model as M, gi_model as gm
bio = cd.load_bio().set_index("sid")
rows, traces = [], {}
SHOW = (2, 14, 21, 33, 46)
t0 = time.time()
for sid in cd.subjects():
    df, meals = cd.load_subject(sid)
    sensor = "dexcom" if df.dexcom.notna().mean() > 0.75 else "libre"
    s = df.set_index("Timestamp")[sensor]
    grid = pd.date_range(df.Timestamp.min().ceil("min"), df.Timestamp.max().floor("min"), freq="1min")
    cgm = s.reindex(grid).values.astype(float)
    t = (grid - grid[0]).total_seconds().values / 60.0
    mt = ((pd.to_datetime(meals.Timestamp) - grid[0]).dt.total_seconds() / 60.0).values
    carbs = np.nan_to_num(meals.Carbs.values.astype(float))
    half = t[-1] / 2; train = (t > 360) & (t <= half); test = t > half
    ok_te = test & np.isfinite(cgm); ok_tr = train & np.isfinite(cgm)
    base = np.nanmean(cgm[ok_tr])
    res = dict(sid=sid, sensor=sensor, group=bio.loc[sid, "group"], A1c=bio.loc[sid, "A1c"], HOMA_IR=bio.loc[sid, "HOMA_IR"],
               FG=bio.loc[sid, "FG"], FI=bio.loc[sid, "FI"], rmse_base=float(np.sqrt(np.mean((cgm[ok_te] - base) ** 2))))
    variants = {"ref": gm.params_reference()}
    for sch in "AB":
        p, info = M.calibrate(bio.loc[sid, "FG"], bio.loc[sid, "FI"], sch)
        if p is not None: variants[sch] = p
    for name, p in variants.items():
        (f, tp), c, rm_tr, sim = M.fit_absorption_offset(p, t, cgm, mt, carbs, train)
        pred = sim + c; e = pred[ok_te] - cgm[ok_te]
        res.update({f"f_{name}": f, f"tp_{name}": tp, f"c_{name}": c, f"rmse_{name}": float(np.sqrt(np.mean(e ** 2))),
                    f"r_{name}": float(np.corrcoef(pred[ok_te], cgm[ok_te])[0, 1]), f"mard_{name}": float(np.mean(np.abs(e) / cgm[ok_te]) * 100)})
        if sid in SHOW: traces[f"{sid}_{name}"] = pred[::5].tolist()
    if sid in SHOW:
        traces[f"{sid}_cgm"] = np.where(np.isfinite(cgm[::5]), cgm[::5], -1).tolist(); traces[f"{sid}_t"] = (t[::5] / 60).tolist()
        traces[f"{sid}_meals"] = [[float(a), float(b)] for a, b in zip(mt / 60, carbs)]; traces[f"{sid}_half"] = half / 60
    rows.append(res)
    print(sid, f"{time.time() - t0:.0f}s", flush=True)
pd.DataFrame(rows).to_csv("meal_validation_offset.csv", index=False)
json.dump(traces, open("meal_traces.json", "w"))
print("done")
