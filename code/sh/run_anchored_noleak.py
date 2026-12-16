"""Biến thể neo lâm sàng: φ chọn để hệ số nhạy insulin của mô hình = 1500/TDD (quy tắc 1500 cho insulin regular)."""
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(HERE)
_sys.path[:0] = [HERE, ROOT, _os.path.join(ROOT, "co_ban"), _os.path.join(ROOT, "cgm"), _os.path.join(ROOT, "sh")]

import sys, pickle, time
import numpy as np, pandas as pd
from scipy.optimize import brentq
import sh_model as M, sh_data as sd
D = pickle.load(open("sessions.pkl", "rb")); S = sd.load_summary().set_index("session")
rows = []; t0 = time.time()
for sid, s in D.items():
    if not s["pump"]: continue
    N = s["N"]; idx = s["cgm_idx"]; y = s["cgm"]
    ins = M.insulin_input(np.arange(N), s["bolus"], s["basal"], s["sc"])
    train_end = int(N / 2); TDD = ins[:train_end].sum() / 1000 / (train_end / 1440); isf_target = 1500.0 / TDD
    train = (idx > 360) & (idx <= N / 2); test = idx > N / 2
    rec = dict(session=sid, TDD=TDD, isf_target=isf_target, drift=float(y[test].mean() - y[train].mean()))
    for scheme in ["REF", "INS1", "INS2", "CP2"]:
        p, info = M.calibrate(S.loc[sid], scheme)
        if p is None: continue
        Gm = float(np.median(y[train]))
        isf1 = M.isf(p, 1.0, Gm)
        rec[f"isf_phi1_{scheme}"] = isf1
        try:
            phi = brentq(lambda ph: M.isf(p, ph, Gm) - isf_target, 1e-6, 50.0, xtol=1e-6)
        except ValueError:
            phi = np.nan
        rec[f"phi_anch_{scheme}"] = phi
        if not np.isfinite(phi): continue
        # khớp f, tp, c với φ cố định: tái dùng fit(use_insulin=False) trên đầu vào insulin đã nhân φ
        r = M.fit(p, s["meals"], phi * ins, idx, y, train, N, y[0], use_insulin=False)
        # use_insulin=False đặt φ=0 trong fit → cần chạy lại với φ: viết trực tiếp
        def pred(f, tp):
            Gc, _ = M.run(p, s["meals"], ins, f, tp, phi, y[0], N); return Gc[idx]
        from scipy.optimize import minimize
        def loss(z):
            f, tp = z
            if not (0.02 <= f <= 2.0 and 10 <= tp <= 180): return 1e6
            yy = pred(f, tp)
            if not np.all(np.isfinite(yy)): return 1e6
            c = np.mean(y[train] - yy[train]); return float(np.sqrt(np.mean((yy[train] + c - y[train]) ** 2)))
        best = min((minimize(loss, s0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-3, maxiter=400)) for s0 in [(0.5, 50), (0.3, 30), (1.0, 90)]), key=lambda r: r.fun)
        yy = pred(*best.x); c = np.mean(y[train] - yy[train]); pr = yy[test] + c
        e = pr - y[test]
        rec[f"rmse_anch_{scheme}"] = float(np.sqrt(np.mean(e ** 2)))
        rec[f"mard_anch_{scheme}"] = float(np.mean(np.abs(e) / y[test]) * 100)
        rec[f"r_anch_{scheme}"] = float(np.corrcoef(pr, y[test])[0, 1])
        rec[f"minpred_anch_{scheme}"] = float(yy.min() + c)
    rows.append(rec); print(sid, f"{time.time()-t0:.0f}s", {k: round(v, 2) for k, v in rec.items() if k.startswith(("rmse", "phi_anch"))}, flush=True)
pd.DataFrame(rows).to_csv("validation_anchored_noleak.csv", index=False); print("done")
