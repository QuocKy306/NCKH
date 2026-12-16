"""scans.py — các quét tham số nặng, lưu kết quả vào scan_cache.npz"""
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(HERE)
_sys.path[:0] = [HERE, ROOT, _os.path.join(ROOT, "co_ban"), _os.path.join(ROOT, "cgm"), _os.path.join(ROOT, "sh")]

import time, numpy as np
import gi_model as gm
from gi_model import conc_G

OUT = {}
p = gm.params_reference()
t_all = time.time()

# ---------- A. Bản đồ chu kỳ / max / min trong mặt phẳng độ trễ (nhịn ăn) ----------
tI_grid = np.arange(0, 20.5, 1.0); tG_grid = np.arange(0, 61, 2.0)
per = np.full((len(tG_grid), len(tI_grid)), np.nan); gmax_ = per.copy(); gmin_ = per.copy(); amp_ = per.copy()
t0 = time.time()
for a, tG in enumerate(tG_grid):
    for b, tI in enumerate(tI_grid):
        t, G, I = gm.run(p, tI, tG, T=4320, dt=0.1, store_dt=0.5)
        m = gm.oscillation_metrics(t, G, 2880)
        per[a, b] = m['period']; gmax_[a, b] = m['max']; gmin_[a, b] = m['min']; amp_[a, b] = m['amp']
print("A done %.1fs" % (time.time() - t0), flush=True)
OUT.update(A_tI=tI_grid, A_tG=tG_grid, A_period=per, A_max=gmax_, A_min=gmin_, A_amp=amp_)

# ---------- B. Bản đồ đồng bộ hoá: Tin x Gmax, ton = Tin/2, (5,20), nhịn ăn nền ----------
LABELS = {"damped": 0, "locked": 1, "period2": 2, "quasi": 3}
def scan_tongues(pp, Tin_grid, Gmax_grid, dt=0.1):
    mx = np.full((len(Gmax_grid), len(Tin_grid)), np.nan); lab = np.zeros_like(mx, dtype=int); pk = np.zeros_like(lab)
    for a, g in enumerate(Gmax_grid):
        for b, Tin in enumerate(Tin_grid):
            Ttr = max(4000.0, 25 * Tin); Tm = max(1440.0, 10 * Tin)
            t, G, I = gm.run(pp, 5, 20, T=Ttr + Tm, dt=dt, gmax=gm.gin_from_conc_rate(g), Tin=Tin, ton=Tin / 2, store_dt=0.5)
            m = gm.oscillation_metrics(t, G, Ttr)
            l, q = gm.locking_classification(t, G, Tin, Ttr, n_cycles=8)
            mx[a, b] = m['max']; lab[a, b] = LABELS[l]; pk[a, b] = q
    return mx, lab, pk
Tin_grid = np.arange(60, 481, 10.0); Gmax_grid = np.arange(0.05, 1.501, 0.05)
t0 = time.time()
mx, lab, pk = scan_tongues(p, Tin_grid, Gmax_grid)
print("B done %.1fs" % (time.time() - t0), flush=True)
OUT.update(B_Tin=Tin_grid, B_Gmax=Gmax_grid, B_max=mx, B_lab=lab, B_p=pk)

# ---------- C. Tin = 180 cố định: ton x Gbar ----------
ton_grid = np.arange(5, 91, 5.0); Gbar_grid = np.arange(0.025, 0.701, 0.025)
mxC = np.full((len(Gbar_grid), len(ton_grid)), np.nan); labC = np.zeros_like(mxC, dtype=int); pkC = np.zeros_like(labC)
t0 = time.time()
for a, gb in enumerate(Gbar_grid):
    for b, ton in enumerate(ton_grid):
        gmax = gb * 180.0 / ton
        t, G, I = gm.run(p, 5, 20, T=5400 + 1800, dt=0.1, gmax=gm.gin_from_conc_rate(gmax), Tin=180.0, ton=ton, store_dt=0.5)
        m = gm.oscillation_metrics(t, G, 5400); l, q = gm.locking_classification(t, G, 180.0, 5400, n_cycles=8)
        mxC[a, b] = m['max']; labC[a, b] = LABELS[l]; pkC[a, b] = q
print("C done %.1fs" % (time.time() - t0), flush=True)
OUT.update(C_ton=ton_grid, C_Gbar=Gbar_grid, C_max=mxC, C_lab=labC, C_p=pkC)

# ---------- D. Biến thể T2D: lưỡi 1:1 dọc Tin tại vài mức Gmax ----------
variants = ["ref", "t2d_secretion", "t2d_resistance", "t2d_both"]
TinD = np.arange(60, 301, 5.0); GmD = np.array([0.3, 0.6, 1.0])
labD = np.zeros((len(variants), len(GmD), len(TinD)), dtype=int); pD = labD.copy(); mxD = np.zeros(labD.shape)
t0 = time.time()
for v, name in enumerate(variants):
    pp = gm.params_variant(name)
    for a, g in enumerate(GmD):
        for b, Tin in enumerate(TinD):
            Ttr = max(4000.0, 25 * Tin); Tm = max(1440.0, 10 * Tin)
            t, G, I = gm.run(pp, 5, 20, T=Ttr + Tm, dt=0.1, gmax=gm.gin_from_conc_rate(g), Tin=Tin, ton=Tin / 2, store_dt=0.5)
            l, q = gm.locking_classification(t, G, Tin, Ttr, n_cycles=8); m = gm.oscillation_metrics(t, G, Ttr)
            labD[v, a, b] = LABELS[l]; pD[v, a, b] = q; mxD[v, a, b] = m['max']
print("D done %.1fs" % (time.time() - t0), flush=True)
OUT.update(D_variants=np.array(variants), D_Tin=TinD, D_Gmax=GmD, D_lab=labD, D_p=pD, D_max=mxD)

np.savez("scan_cache.npz", **OUT)
print("ALL DONE %.1fs" % (time.time() - t_all), flush=True)
