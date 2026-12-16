"""cgm_model.py — chạy mô hình hai độ trễ (tham số Ruschel–Huard) trên dữ liệu CGMacros.

* hiệu chỉnh cá nhân từ glucose đói (FG, mg/dL) và insulin đói (FI, mU/L) đo ở phòng xét nghiệm:
    Sơ đồ A: thay R_m (tiết insulin) và k_4 (nhạy insulin ở mô), giữ gan như nguồn.
    Sơ đồ B: thay R_m và k_5 (ngưỡng ức chế gan), giữ mô như nguồn.
  Cả hai đặt cân bằng nhịn ăn (G_in = 0) đúng bằng (FG, FI).
* dự báo dao động nhịn ăn: hoành độ phổ tại (τI, τG) = (5, 20), đường Hopf, chu kỳ & biên độ mô phỏng.
* mô phỏng theo bữa ăn thật: G_in(t) = Σ f·carbs·1000·(t-t_j)/tp²·exp(-(t-t_j)/tp).
"""
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(HERE)
_sys.path[:0] = [HERE, ROOT, _os.path.join(ROOT, "co_ban"), _os.path.join(ROOT, "cgm"), _os.path.join(ROOT, "sh")]

import sys, math
import numpy as np
from numba import njit
from scipy.optimize import brentq, minimize
import gi_model as gm
from gi_model import PIDX, f1, f2, f3, f4, f5, _hill

TAU_I, TAU_G = 5.0, 20.0


def calibrate(FG, FI, scheme="A"):
    """Trả về (params, info). FG mg/dL, FI mU/L."""
    p = gm.params_reference().copy()
    G = 100.0 * FG; I = 3.0 * FI
    d = p[PIDX["d"]]
    # tiết insulin: d I = Rm' * hill1(G)
    h1 = _hill(G, p[PIDX["Vg"]] * p[PIDX["k1"]], p[PIDX["h1"]])
    p[PIDX["Rm"]] = d * I / h1
    if scheme == "A":
        f4t = (f5(I, p) - f2(G, p)) / f3(G, p)
        U0, Um = p[PIDX["U0"]], p[PIDX["Um"]]
        if not (U0 < f4t < Um):
            return None, dict(ok=False, reason="f4 ngoài (U0,Um)", f4t=f4t)
        q = (f4t - U0) / (Um - U0)
        c = 1 / p[PIDX["Vi"]] + 1 / (p[PIDX["E"]] * p[PIDX["ti"]])
        x = (c * I) ** p[PIDX["h4"]]
        p[PIDX["k4"]] = (x * (1 - q) / q) ** (1 / p[PIDX["h4"]])
    else:
        f5t = f2(G, p) + f3(G, p) * f4(I, p)
        Rg = p[PIDX["Rg"]]
        if not (0 < f5t < Rg):
            return None, dict(ok=False, reason="f5 ngoài (0,Rg)", f5t=f5t)
        p[PIDX["k5"]] = I / (p[PIDX["Vp"]] * (Rg / f5t - 1) ** (1 / p[PIDX["h5"]]))
    Gs, Is = gm.equilibrium(0.0, p)
    return p, dict(ok=True, Rm=p[PIDX["Rm"]], k4=p[PIDX["k4"]], k5=p[PIDX["k5"]], G_check=Gs / 100, I_check=Is / 3)


def predict_oscillation(p, tI=TAU_I, tG=TAU_G, simulate=True):
    Gs, Is = gm.equilibrium(0.0, p)
    L = gm.linearization(Gs, Is, p)
    sa, roots = gm.spectral_abscissa(L, tI, tG)
    root = roots[0] if roots is not None and len(roots) else None
    hc = gm.hopf_curve(L, [tI], tauG_max=400.0)
    tG_crit = min([h["tauG"] for h in hc if h["n"] == 0], default=np.nan)
    out = dict(sa=sa, b_over_a12=-L["b12"] / L["a12"], R0=(L["a12"] - L["b12"]) * L["b21"] / (L["a11"] * L["a22"]),
               tauG_crit=tG_crit, lin_period=(2 * np.pi / abs(root.imag)) if root is not None and abs(root.imag) > 1e-6 else np.nan,
               osc=bool(sa > 0), period=np.nan, amp=0.0)
    if simulate:
        t, G, I = gm.run(p, tI, tG, T=4320, dt=0.1, G0=1.05 * Gs, I0=Is, store_dt=0.5)
        m = gm.oscillation_metrics(t, G, 2880)
        out["amp"] = float(m["amp"]); out["period"] = float(m["period"]) if m["amp"] > 1 else np.nan
    return out


# ---------------------------------------------------------------- mô phỏng với đầu vào chuỗi thời gian
@njit(cache=True)
def simulate_series(p, tI, tG, dt, gin, G0, I0):
    """gin: mảng tốc độ đưa glucose (mg/phút) tại mỗi bước dt. Trả về G (mg) tại mỗi bước."""
    N = len(gin)
    nI = int(round(tI / dt)); nG = int(round(tG / dt)); off = max(nI, nG, 1)
    G = np.empty(N + off + 1); I = np.empty(N + off + 1)
    for j in range(off + 1):
        G[j] = G0; I[j] = I0
    for i in range(off, off + N):
        g_in = gin[i - off]
        Gd = G[i - nI]; Id = I[i - nG]
        Gd1 = G[i - nI + 1] if nI > 0 else 0.0
        Id1 = I[i - nG + 1] if nG > 0 else 0.0
        Gi = G[i]; Ii = I[i]
        a1, b1 = gm.rhs(Gi, Ii, Gd if nI > 0 else Gi, Id if nG > 0 else Ii, g_in, p)
        Gp = Gi + dt * a1; Ip = Ii + dt * b1
        a2, b2 = gm.rhs(Gp, Ip, Gd1 if nI > 0 else Gp, Id1 if nG > 0 else Ip, g_in, p)
        Gn = Gi + 0.5 * dt * (a1 + a2); In = Ii + 0.5 * dt * (b1 + b2)
        G[i + 1] = Gn if Gn > 0 else 0.0; I[i + 1] = In if In > 0 else 0.0
    return G[off:off + N]


def meal_input(t_grid, meal_t, carbs, f, tp):
    """t_grid, meal_t (phút); carbs (g). Trả về mg/phút."""
    gin = np.zeros_like(t_grid)
    for tm_, c in zip(meal_t, carbs):
        s = t_grid - tm_
        m = s >= 0
        gin[m] += f * c * 1000.0 * s[m] / tp ** 2 * np.exp(-s[m] / tp)
    return gin


def simulate_meals(p, t_grid, meal_t, carbs, f, tp, G0_conc, dt=1.0, tI=TAU_I, tG=TAU_G):
    gin = meal_input(t_grid, meal_t, carbs, f, tp)
    G0 = 100.0 * G0_conc
    I0 = gm.f1(G0, p) / p[PIDX["d"]]
    G = simulate_series(p, tI, tG, dt, gin, G0, I0)
    return G / 100.0


def fit_absorption(p, t_grid, cgm, meal_t, carbs, train_mask, x0=(0.6, 45.0)):
    """Khớp (f, tp) bằng Nelder–Mead trên RMSE ở các điểm train_mask có số liệu."""
    ok = train_mask & np.isfinite(cgm)
    def loss(z):
        f, tp = z
        if not (0.02 <= f <= 2.0 and 8.0 <= tp <= 150.0): return 1e6
        sim = simulate_meals(p, t_grid, meal_t, carbs, f, tp, cgm[np.isfinite(cgm)][0])
        return float(np.sqrt(np.mean((sim[ok] - cgm[ok]) ** 2)))
    best = None
    for s in [x0, (0.3, 30.0), (1.0, 70.0)]:
        r = minimize(loss, s, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-3, maxiter=300))
        if best is None or r.fun < best.fun: best = r
    return best.x, best.fun


def fit_absorption_offset(p, t_grid, cgm, meal_t, carbs, train_mask, x0=(0.6, 45.0)):
    """Khớp (f, tp) với độ lệch cảm biến c (CGM = C_G + c) được tối ưu dạng đóng trên tập huấn luyện."""
    ok = train_mask & np.isfinite(cgm)
    G0 = cgm[np.isfinite(cgm)][0]
    def sim_c(z):
        f, tp = z
        sim = simulate_meals(p, t_grid, meal_t, carbs, f, tp, G0)
        c = float(np.mean(cgm[ok] - sim[ok]))
        return sim, c
    def loss(z):
        f, tp = z
        if not (0.02 <= f <= 2.0 and 8.0 <= tp <= 180.0): return 1e6
        sim, c = sim_c(z)
        return float(np.sqrt(np.mean((sim[ok] + c - cgm[ok]) ** 2)))
    best = None
    for s in [x0, (0.3, 30.0), (1.0, 80.0)]:
        r = minimize(loss, s, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-3, maxiter=300))
        if best is None or r.fun < best.fun: best = r
    sim, c = sim_c(best.x)
    return best.x, c, best.fun, sim
