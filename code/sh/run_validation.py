"""Kiểm định ngoài mẫu trên các lượt có bơm insulin: nửa đầu huấn luyện, nửa sau kiểm tra."""
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(HERE)
_sys.path[:0] = [HERE, ROOT, _os.path.join(ROOT, "co_ban"), _os.path.join(ROOT, "cgm"), _os.path.join(ROOT, "sh")]

import sys, pickle, json, time
import numpy as np, pandas as pd
import sh_model as M, sh_data as sd

D = pickle.load(open("sessions.pkl", "rb")); S = sd.load_summary().set_index("session")
T_REG = float(sys.argv[1]) if len(sys.argv) > 1 else M.T_REGULAR
tag = sys.argv[2] if len(sys.argv) > 2 else "main"
schemes = ["REF", "INS1", "INS2", "CP2"] if tag == "main" else ["INS2", "CP2", "REF"]
rows, traces = [], {}
t0 = time.time()
for sid, s in D.items():
    if not s["pump"]: continue
    N = s["N"]; idx = s["cgm_idx"]; y = s["cgm"]
    ins = M.insulin_input(np.arange(N), s["bolus"], s["basal"], s["sc"], T_reg=T_REG)
    train = (idx > 360) & (idx <= N / 2); test = idx > N / 2
    # đường cơ sở: hằng số và hồ sơ theo giờ trong ngày (ô 30 phút)
    tod = ((s["tod0"] + idx) % 1440) // 30
    prof = pd.Series(y[train]).groupby(tod[train]).mean()
    base_const = np.full(test.sum(), y[train].mean())
    base_diur = pd.Series(tod[test]).map(prof).fillna(y[train].mean()).values
    rec = dict(session=sid, days=N / 1440, n_test=int(test.sum()), TDD=float(ins.sum() / 1000 / (N / 1440)),
               total_IU=float(ins.sum() / 1000), mean_cgm=float(y.mean()))
    out_pred = {"const": base_const, "diurnal": base_diur}
    for scheme in schemes:
        p, info = M.calibrate(S.loc[sid], scheme)
        if p is None: continue
        for use in [False, True]:
            r = M.fit(p, s["meals"], ins, idx, y, train, N, y[0], use_insulin=use)
            key = f"{scheme}_{'ins' if use else 'noins'}"
            out_pred[key] = r["pred"][test]
            rec.update({f"f_{key}": r["f"], f"tp_{key}": r["tp"], f"phi_{key}": r["phi"], f"c_{key}": r["c"], f"rmsetr_{key}": r["rmse_train"]})
            if use:
                rec[f"isf_{key}"] = M.isf(p, r["phi"], float(np.median(y)), T_reg=T_REG)
            rec[f"h1_{scheme}"] = info.get("h1", np.nan)
            if sid in ("2002_0_20210513", "2027_0_20210521", "2078_1_20210817", "2021_0_20211013") and tag == "main":
                traces[f"{sid}|{key}"] = r["pred"].tolist()
    for key, pr in out_pred.items():
        e = pr - y[test]
        rec[f"rmse_{key}"] = float(np.sqrt(np.mean(e ** 2)))
        rec[f"mard_{key}"] = float(np.mean(np.abs(e) / y[test]) * 100)
        rec[f"r_{key}"] = float(np.corrcoef(pr, y[test])[0, 1]) if np.std(pr) > 0 else np.nan
        for nm, lo, hi in [("tir", 70, 180), ("tar", 180, 1e9), ("tbr", -1, 70)]:
            rec[f"{nm}_{key}"] = float(np.mean((pr >= lo) & (pr < hi)) * 100)
    for nm, lo, hi in [("tir", 70, 180), ("tar", 180, 1e9), ("tbr", -1, 70)]:
        rec[f"{nm}_obs"] = float(np.mean((y[test] >= lo) & (y[test] < hi)) * 100)
    if tag == "main":
        traces[f"{sid}|test_obs"] = y[test].tolist()
        for key, pr in out_pred.items(): traces[f"{sid}|test_{key}"] = list(map(float, pr))
        if sid in ("2002_0_20210513", "2027_0_20210521", "2078_1_20210817", "2021_0_20211013"):
            traces[f"{sid}|idx"] = idx.tolist(); traces[f"{sid}|cgm"] = y.tolist(); traces[f"{sid}|N"] = N
            traces[f"{sid}|ins"] = ins[::5].tolist()
            traces[f"{sid}|meals"] = [list(map(float, m)) for m in s["meals"]]
            traces[f"{sid}|bolus"] = [list(map(float, b)) for b in s["bolus"]]
            traces[f"{sid}|basal"] = [list(map(float, b)) for b in s["basal"]]
            traces[f"{sid}|sc"] = [[float(t), float(sum(v for _, v in c))] for t, c in s["sc"]]
            traces[f"{sid}|t0"] = str(s["t0"])
    rows.append(rec)
    print(sid, f"{time.time() - t0:.0f}s", {k: round(v, 1) for k, v in rec.items() if k.startswith("rmse_")}, flush=True)
pd.DataFrame(rows).to_csv(f"validation_{tag}_T{int(T_REG)}.csv", index=False)
if tag == "main": json.dump(traces, open("traces.json", "w"))
print("done", flush=True)
