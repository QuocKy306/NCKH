import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(HERE)
_sys.path[:0] = [HERE, ROOT, _os.path.join(ROOT, "co_ban"), _os.path.join(ROOT, "cgm"), _os.path.join(ROOT, "sh")]

import sys, json, time
import numpy as np, pandas as pd
import cgm_data as cd
bio = cd.load_bio()
rows, nights, spectra = [], [], {}
t0 = time.time()
for sid in cd.subjects():
    df, meals = cd.load_subject(sid)
    for sensor in ["dexcom", "libre"]:
        W = cd.night_windows(df, meals, sensor=sensor, step_min=5 if sensor == "dexcom" else 15)
        if len(W) < 2: continue
        for t, y, st in W:
            r = cd.analyse_window(t, y, n_sur=0 if False else 100, rng=np.random.default_rng(sid))
            r.update(sid=sid, sensor=sensor, start=str(st)); nights.append(r)
        pt = cd.pooled_test(W, n_sur=300, rng=np.random.default_rng(1000 + sid))
        rows.append(dict(sid=sid, sensor=sensor, n_nights=len(W), period=pt["period"], power=pt["power"], p=pt["p"],
                         excess_max=pt["excess_max"], excess_period=pt["excess_peak_period"]))
        spectra[f"{sid}_{sensor}"] = dict(spec=pt["spec"].tolist(), med=pt["sur_med"].tolist(), q95=pt["sur_q95"].tolist())
    print(sid, f"{time.time()-t0:.0f}s", flush=True)
P = pd.DataFrame(rows).merge(bio, on="sid"); N = pd.DataFrame(nights).merge(bio, on="sid")
P.to_csv("participant_ultradian.csv", index=False); N.to_csv("night_ultradian.csv", index=False)
json.dump(dict(periods=cd.PERIODS.tolist(), spectra=spectra), open("spectra.json", "w"))
print("done")
