"""Chuẩn bị dữ liệu từng lượt: lưới phút, CGM, sự kiện bữa ăn (carb ước lượng), insulin ngoại sinh."""
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(HERE)
_sys.path[:0] = [HERE, ROOT, _os.path.join(ROOT, "co_ban"), _os.path.join(ROOT, "cgm"), _os.path.join(ROOT, "sh")]

import sys, pickle
import numpy as np, pandas as pd
import sh_data as sd, sh_model as M

S = sd.load_summary(); F = sd.session_files()
out = {}
for sid, f in F.items():
    D = sd.load_session(f)
    D = D[D.time.notna()].reset_index(drop=True)
    t0 = D.time.min().floor("min")
    tm = ((D.time - t0).dt.total_seconds() / 60.0).values
    N = int(np.ceil(tm.max())) + 1
    cgm_ok = D.cgm.notna().values
    # bữa ăn
    meals = []
    raw = []
    for t, txt in zip(tm[D.diet.notna().values], D.diet[D.diet.notna()].values):
        raw.append((t, M.meal_carbs(txt)))
    known = [c for _, c in raw if c is not None]
    med = float(np.median(known)) if known else 50.0
    meals = [(t, c if c is not None else med) for t, c in raw]
    n_imp = sum(c is None for _, c in raw)
    # insulin
    bol = [(t, v) for t, v in zip(tm, D.bolus.values) if np.isfinite(v)]
    bas = [(t, v) for t, v in zip(tm, D.basal.values) if np.isfinite(v)]
    sc = [(t, M.parse_sc(x)) for t, x in zip(tm, D.sc.values) if isinstance(x, str)]
    iv = int(D.iv.notna().sum()) if "iv" in D else 0
    out[sid] = dict(N=N, cgm_idx=np.round(tm[cgm_ok]).astype(int), cgm=D.cgm.values[cgm_ok].astype(float), t0=t0,
                    meals=meals, n_meals=len(raw), n_imputed=n_imp, bolus=bol, basal=bas, sc=sc, n_iv=iv,
                    pump=bool(len(bol) or len(bas)), tod0=t0.hour * 60 + t0.minute)
pickle.dump(out, open("sessions.pkl", "wb"))
P = pd.DataFrame([dict(sid=k, pump=v["pump"], days=v["N"] / 1440, meals=v["n_meals"], imp=v["n_imputed"], nbol=len(v["bolus"]), nbas=len(v["basal"]), nsc=len(v["sc"]), iv=v["n_iv"],
                       carbs_med=np.median([c for _, c in v["meals"]]) if v["meals"] else np.nan) for k, v in out.items()])
print(P.describe().round(2).to_string()); print("pump:", P.pump.sum(), "| pump with iv:", (P.pump & (P.iv > 0)).sum())
print("meal carbs per meal median (all):", round(P.carbs_med.median(), 1))
