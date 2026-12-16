"""Tính các ngưỡng độ lợi khg (hút toàn cục), kR, k* và biên thực hành ks(τm); ghi thresholds.json.
Chạy trước make_ctrl_figs.py."""
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(HERE)
_sys.path[:0] = [HERE, ROOT, _os.path.join(ROOT, "co_ban"), _os.path.join(ROOT, "cgm"), _os.path.join(ROOT, "sh")]

import json, os, sys
import numpy as np
import gi_control as gc

p = gc.patient(0.2, 2.0); gin = 2.0; tI, tG = 5.0, 20.0
Gr, Ir, ur = gc.place_equilibrium(140.0, gin, p); C = gc.coeffs(Gr, Ir, p)
out = {}
for umax in [20.0, 50.0]:            # Định lý 5.5: dãy lặp hội tụ về một điểm
    lo, hi = 0.0, 0.08
    for _ in range(30):
        mid = 0.5 * (lo + hi); c = gc.controller_params(140.0, ur, umax, mid)
        Gm, Gp = gc.bound_iteration(p, c, gin, gin, n=2000)
        lo, hi = (mid, hi) if abs(Gp[-1] - Gm[-1]) < 1e-3 else (lo, mid)
    out[f"kg_umax{int(umax)}"] = lo
out["kR"] = 100 * (C["a11"] * C["a22"] / (C["a12"] + C["b"]) - C["b21"])      # R_k = 1
out["kstar"] = 100 * (C["a11"] * C["a22"] / (C["a12"] + C["b"]) + C["b21"])   # K(0+)

def amp(c, tm, G0, I0):
    t, G, I, U = gc.run_cl(p, c, tI, tG, tm, T=8 * 24 * 60, gin_profile=[(0, gin)], G0=100 * G0, I0=3 * I0, dt=0.05, store_dt=0.5)
    w = t >= 7 * 24 * 60; return (G[w].max() - G[w].min()) / 100

for umax in [20.0, 50.0]:            # biên thực hành: không có chu trình lớn từ điều kiện đầu xa
    for tm in [5.0, 10.0, 20.0, 30.0]:
        lo, hi = 0.02, 3.0
        for _ in range(14):
            mid = np.sqrt(lo * hi); c = gc.controller_params(140.0, ur, umax, mid)
            big = max(amp(c, tm, 200, 30), amp(c, tm, 60, 120))
            lo, hi = (mid, hi) if big < 0.05 else (lo, mid)
        out[f"ks_umax{int(umax)}_tm{int(tm)}"] = lo
json.dump(out, open("thresholds.json", "w"), indent=1)
print(json.dumps(out, indent=1))
