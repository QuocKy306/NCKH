"""Mô hình thích nghi cho bài toán ShanghaiT2DM và đánh giá đặt trước.

Mô hình gốc (M0):   G' = Gin - f2(G) - f3(G) f4(I) + f5(I(t-τG));  I' = f1(G(t-τI)) - dI + φ Ra
Mô hình thích nghi (M1): thay f4(I) bằng f4(X) với ngăn tác dụng insulin X' = (I - X)/τX  (τX = 40 phút, y văn)
                         và đầu ra CGM là glucose dịch kẽ S' = (G - S)/τS  (τS = 10 phút, y văn).
Hai mô hình có cùng cân bằng, cùng tham số khớp (f, tp, log10 φ, c) → so sánh công bằng.

Đánh giá:
  (a) mô phỏng mở cả nửa sau (như trước);
  (b) dự báo 30/60/120 phút từ mỗi mốc CGM trong nửa sau: mô hình + hiệu chỉnh phần dư AR theo bước h (ρ_h học trên nửa đầu);
      đối thủ: giữ nguyên giá trị (persistence) và ARX tuyến tính thuần dữ liệu cùng thông tin bữa ăn/insulin quá khứ và tương lai.
"""
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(HERE)
_sys.path[:0] = [HERE, ROOT, _os.path.join(ROOT, "co_ban"), _os.path.join(ROOT, "cgm"), _os.path.join(ROOT, "sh")]

import sys, pickle, time
import numpy as np, pandas as pd
from numba import njit
from scipy.optimize import minimize
import sh_model as M, sh_data as sd, gi_model as gm
from gi_model import f1, f2, f3, f4, f5

TAU_X, TAU_S = float(sys.argv[1]) if len(sys.argv) > 1 else 40.0, 10.0
TAG = sys.argv[2] if len(sys.argv) > 2 else "main"
H = [30, 60, 120]


@njit(cache=True)
def simulate_adapt(p, tI, tG, dt, gin, ins, phi, G0, I0, tauX, tauS):
    N = len(gin); nI = int(round(tI / dt)); nG = int(round(tG / dt)); off = max(nI, nG, 1)
    G = np.empty(N + off + 1); I = np.empty(N + off + 1)
    for j in range(off + 1):
        G[j] = G0; I[j] = I0
    X = I0; S = G0 / 100.0
    out = np.empty(N)
    for i in range(off, off + N):
        k = i - off
        Gi = G[i]; Ii = I[i]
        dG1 = gin[k] - f2(Gi, p) - f3(Gi, p) * f4(X, p) + f5(I[i - nG], p)
        dI1 = f1(G[i - nI], p) - p[19] * Ii + phi * ins[k]
        dX1 = (Ii - X) / tauX; dS1 = (Gi / 100.0 - S) / tauS
        Gp = Gi + dt * dG1; Ip = Ii + dt * dI1; Xp = X + dt * dX1; Sp = S + dt * dS1
        dG2 = gin[k] - f2(Gp, p) - f3(Gp, p) * f4(Xp, p) + f5(I[i - nG + 1], p)
        dI2 = f1(G[i - nI + 1], p) - p[19] * Ip + phi * ins[k]
        dX2 = (Ip - Xp) / tauX; dS2 = (Gp / 100.0 - Sp) / tauS
        Gn = Gi + 0.5 * dt * (dG1 + dG2); In = Ii + 0.5 * dt * (dI1 + dI2)
        G[i + 1] = Gn if Gn > 0 else 0.0; I[i + 1] = In if In > 0 else 0.0
        X = X + 0.5 * dt * (dX1 + dX2); S = S + 0.5 * dt * (dS1 + dS2)
        out[k] = S
    return out


def sim(model, p, meals, ins, f, tp, phi, G0c, N):
    gin = M.meal_input(N, meals, f, tp); G0 = 100.0 * G0c; I0 = f1(G0, p) / p[gm.PIDX["d"]]
    if model == "M0":
        Gc, _ = M.simulate_ext(p, M.TAU_I, M.TAU_G, 1.0, gin, ins, phi, G0, I0); return Gc
    return simulate_adapt(p, M.TAU_I, M.TAU_G, 1.0, gin, ins, phi, G0, I0, TAU_X, TAU_S)


def fit(model, p, meals, ins, idx, y, train, N):
    def pred(z): return sim(model, p, meals, ins, z[0], z[1], 10.0 ** z[2], y[0], N)[idx]
    def loss(z):
        if not (0.02 <= z[0] <= 2.0 and 10 <= z[1] <= 180 and -4.0 <= z[2] <= 0.5): return 1e6
        yy = pred(z)
        if not np.all(np.isfinite(yy)): return 1e6
        c = np.mean(y[train] - yy[train]); return float(np.sqrt(np.mean((yy[train] + c - y[train]) ** 2)))
    best = min((minimize(loss, s0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-3, maxiter=400))
                for s0 in [(0.5, 50, -1.5), (0.4, 40, -2.5), (0.8, 70, -0.7), (0.3, 30, -3.5)]), key=lambda r: r.fun)
    yy = pred(best.x); c = float(np.mean(y[train] - yy[train]))
    return yy + c, dict(f=best.x[0], tp=best.x[1], phi=10 ** best.x[2], c=c, rmse_tr=best.fun)


def pairs(idx, mask_origin, h, lo, hi):
    """Cặp (k, j) với idx[j] ≈ idx[k] + h (±2 phút), mốc k thỏa mask_origin và đích j trong (lo, hi]."""
    pos = {int(t): i for i, t in enumerate(idx)}
    out = []
    for k in np.where(mask_origin)[0]:
        for dlt in (0, -1, 1, -2, 2):
            j = pos.get(int(idx[k]) + h + dlt)
            if j is not None and lo < idx[j] <= hi: out.append((k, j)); break
    return np.array(out, dtype=int).reshape(-1, 2)


def delivered(s, N):
    """Liều insulin giao (IU/phút) theo thời gian: bolus + nền + tiêm dưới da (không tích chập)."""
    u = np.zeros(N)
    for t, iu in s["bolus"]:
        i = int(round(t))
        if 0 <= i < N: u[i] += iu
    bas = sorted(s["basal"])
    for j, (t, r) in enumerate(bas):
        a = max(int(round(t)), 0); b = int(round(bas[j + 1][0])) if j + 1 < len(bas) else N
        if a < N: u[a:min(b, N)] += r / 60.0
    for t, comps in s["sc"]:
        i = int(round(t))
        if 0 <= i < N: u[i] += sum(v for _, v in comps)
    return u


def arx_features(s, idx, y, k, h, carbs_min, u_cum, tod0):
    t0 = int(idx[k]); N = len(u_cum) - 1
    def ywin(dt):
        j = np.searchsorted(idx, t0 - dt); j = min(max(j, 0), k); return y[j]
    def csum(a, b):  # carb trong (a, b]
        a = max(a, 0); b = min(b, N); return carbs_min[a + 1:b + 1].sum() if b > a else 0.0
    def usum(a, b):
        a = max(a, 0); b = min(b, N); return u_cum[b] - u_cum[a] if b > a else 0.0
    tod = 2 * np.pi * ((tod0 + t0) % 1440) / 1440
    return [y[k], y[k] - ywin(15), y[k] - ywin(60), csum(t0 - 60, t0), csum(t0 - 180, t0 - 60), csum(t0, t0 + h),
            usum(t0 - 120, t0), usum(t0 - 360, t0 - 120), usum(t0, t0 + h), np.sin(tod), np.cos(tod)]


def ridge_fit(Xtr, ytr, alpha=1.0):
    mu, sdv = Xtr.mean(0), Xtr.std(0) + 1e-9; Z = (Xtr - mu) / sdv
    A = Z.T @ Z + alpha * np.eye(Z.shape[1]); w = np.linalg.solve(A, Z.T @ (ytr - ytr.mean()))
    return lambda X: ((X - mu) / sdv) @ w + ytr.mean()


D = pickle.load(open((HERE + "/sessions.pkl"), "rb")); S = sd.load_summary().set_index("session")
rows = []; t_start = time.time(); keep = {}
for sid, s in D.items():
    if not s["pump"]: continue
    N = s["N"]; idx = s["cgm_idx"]; y = s["cgm"]
    ins = M.insulin_input(np.arange(N), s["bolus"], s["basal"], s["sc"])
    train = (idx > 360) & (idx <= N / 2); test = idx > N / 2
    p, _ = M.calibrate(S.loc[sid], "REF")
    rec = dict(session=sid)
    preds = {}
    for model in ["M0", "M1"]:
        pr, info = fit(model, p, s["meals"], ins, idx, y, train, N); preds[model] = pr
        rec.update({f"{k}_{model}": v for k, v in info.items()})
        rec[f"ol_{model}"] = float(np.sqrt(np.mean((pr[test] - y[test]) ** 2)))
    rec["ol_const"] = float(np.sqrt(np.mean((y[train].mean() - y[test]) ** 2)))
    carbs_min = np.zeros(N + 1)
    for t, c in s["meals"]:
        i = int(round(t))
        if 0 <= i < N: carbs_min[i + 1 if i + 1 <= N else N] += c
    u_cum = np.concatenate([[0.0], np.cumsum(delivered(s, N))])
    for h in H:
        tr_pairs = pairs(idx, train, h, 360, N / 2); te_pairs = pairs(idx, test, h, N / 2, N)
        if len(tr_pairs) < 30 or len(te_pairs) < 10: continue
        yt = y[te_pairs[:, 1]]
        rec[f"n_h{h}"] = len(te_pairs)
        rec[f"pers_h{h}"] = float(np.sqrt(np.mean((y[te_pairs[:, 0]] - yt) ** 2)))
        for model in ["M0", "M1"]:
            e = y - preds[model]
            et, eh = e[tr_pairs[:, 0]], e[tr_pairs[:, 1]]
            rho = float(np.sum(et * eh) / np.sum(et * et))
            fc = preds[model][te_pairs[:, 1]] + rho * e[te_pairs[:, 0]]
            rec[f"{model}_h{h}"] = float(np.sqrt(np.mean((fc - yt) ** 2))); rec[f"rho_{model}_h{h}"] = rho
        Xtr = np.array([arx_features(s, idx, y, k, h, carbs_min, u_cum, s["tod0"]) for k in tr_pairs[:, 0]])
        Xte = np.array([arx_features(s, idx, y, k, h, carbs_min, u_cum, s["tod0"]) for k in te_pairs[:, 0]])
        dytr = y[tr_pairs[:, 1]] - y[tr_pairs[:, 0]]
        f_arx = ridge_fit(Xtr, dytr)
        fc = y[te_pairs[:, 0]] + f_arx(Xte)
        rec[f"arx_h{h}"] = float(np.sqrt(np.mean((fc - yt) ** 2)))
        for model in ["M0", "M1"]:
            dMtr = preds[model][tr_pairs[:, 1]] - preds[model][tr_pairs[:, 0]]
            dMte = preds[model][te_pairs[:, 1]] - preds[model][te_pairs[:, 0]]
            beta = float(np.sum(dMtr * dytr) / max(np.sum(dMtr * dMtr), 1e-9))
            rec[f"{model}d_h{h}"] = float(np.sqrt(np.mean((y[te_pairs[:, 0]] + beta * dMte - yt) ** 2))); rec[f"beta_{model}_h{h}"] = beta
            f2_ = ridge_fit(np.column_stack([Xtr, dMtr]), dytr)
            fc2 = y[te_pairs[:, 0]] + f2_(np.column_stack([Xte, dMte]))
            rec[f"arx{model}_h{h}"] = float(np.sqrt(np.mean((fc2 - yt) ** 2)))
    if sid == "2027_0_20210521": keep = dict(idx=idx.tolist(), y=y.tolist(), M0=preds["M0"].tolist(), M1=preds["M1"].tolist(), N=N)
    rows.append(rec)
    print(sid, f"{time.time() - t_start:.0f}s", {k: round(v, 1) for k, v in rec.items() if k.startswith(("ol_", "pers_h", "M1_h", "arx_h"))}, flush=True)
pd.DataFrame(rows).to_csv(f"{HERE}/adapt_{TAG}_tauX{int(TAU_X)}.csv", index=False)
if keep: pickle.dump(keep, open(f"{HERE}/adapt_example_{TAG}.pkl", "wb"))
print("done", flush=True)
