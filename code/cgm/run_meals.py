"""Kiểm định ngoài mẫu: mô hình hai độ trễ (tham số Ruschel–Huard) điều khiển bởi bữa ăn thật của CGMacros.
Khớp 2 tham số hấp thu (f, tp) trên nửa đầu thời gian theo dõi, đánh giá trên nửa sau.
So sánh: tham số gốc của bài báo; hiệu chỉnh A; hiệu chỉnh B; đường cơ sở hằng số (trung bình nửa đầu)."""
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(HERE)
_sys.path[:0] = [HERE, ROOT, _os.path.join(ROOT, "co_ban"), _os.path.join(ROOT, "cgm"), _os.path.join(ROOT, "sh")]

import sys, json, time
import numpy as np, pandas as pd
import cgm_data as cd, cgm_model as M, gi_model as gm

bio = cd.load_bio().set_index("sid")
rows, traces = [], {}
t0 = time.time()
for sid in cd.subjects():
    df, meals = cd.load_subject(sid)
    sensor = "dexcom" if df.dexcom.notna().mean() > 0.75 else "libre"
    s = df.set_index("Timestamp")[sensor]
    grid = pd.date_range(df.Timestamp.min().ceil("min"), df.Timestamp.max().floor("min"), freq="1min")
    cgm = s.reindex(grid).values.astype(float)
    t = (grid - grid[0]).total_seconds().values / 60.0
    mt = ((pd.to_datetime(meals.Timestamp) - grid[0]).dt.total_seconds() / 60.0).values
    carbs = meals.Carbs.values.astype(float)
    n_missing_carbs = int(np.isnan(carbs).sum()); carbs = np.nan_to_num(carbs)
    half = t[-1] / 2
    warm = 6 * 60
    train = (t > warm) & (t <= half); test = t > half
    ok_tr = train & np.isfinite(cgm); ok_te = test & np.isfinite(cgm)
    base = np.nanmean(cgm[ok_tr])
    res = dict(sid=sid, sensor=sensor, group=bio.loc[sid, "group"], A1c=bio.loc[sid, "A1c"], HOMA_IR=bio.loc[sid, "HOMA_IR"],
               days=t[-1] / 1440, n_meals=len(mt), missing_carbs=n_missing_carbs,
               rmse_base=float(np.sqrt(np.mean((cgm[ok_te] - base) ** 2))), sd_test=float(np.nanstd(cgm[ok_te])))
    variants = {"ref": gm.params_reference()}
    for sch in "AB":
        p, info = M.calibrate(bio.loc[sid, "FG"], bio.loc[sid, "FI"], sch)
        if p is not None: variants[sch] = p
    for name, p in variants.items():
        (f, tp), rm_tr = M.fit_absorption(p, t, cgm, mt, carbs, train)
        sim = M.simulate_meals(p, t, mt, carbs, f, tp, cgm[np.isfinite(cgm)][0])
        e = sim[ok_te] - cgm[ok_te]
        res.update({f"f_{name}": f, f"tp_{name}": tp, f"rmse_tr_{name}": rm_tr, f"rmse_{name}": float(np.sqrt(np.mean(e ** 2))),
                    f"r_{name}": float(np.corrcoef(sim[ok_te], cgm[ok_te])[0, 1]), f"bias_{name}": float(e.mean()),
                    f"mard_{name}": float(np.mean(np.abs(e) / cgm[ok_te]) * 100)})
        if sid in (1, 2, 5, 21, 33, 46):
            traces[f"{sid}_{name}"] = sim[::5].tolist()
    if sid in (1, 2, 5, 21, 33, 46):
        traces[f"{sid}_cgm"] = np.where(np.isfinite(cgm[::5]), cgm[::5], -1).tolist(); traces[f"{sid}_t"] = (t[::5] / 60).tolist()
        traces[f"{sid}_meals"] = [[float(a), float(b)] for a, b in zip(mt / 60, carbs)]; traces[f"{sid}_half"] = half / 60
    rows.append(res)
    print(sid, f"{time.time() - t0:.0f}s", {k: round(v, 1) for k, v in res.items() if k.startswith("rmse")}, flush=True)
pd.DataFrame(rows).to_csv("meal_validation.csv", index=False)
json.dump(traces, open("meal_traces.json", "w"))
print("done")
