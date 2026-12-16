"""
gi_model.py — Mô hình glucose–insulin hai độ trễ (Li–Kuang–Mason 2006 / Huard 2015 /
Ruschel–Huard 2023, 2025) với hàm Hill, truyền glucose hằng hoặc bật–tắt.

Quy ước đơn vị (theo Ruschel–Huard, Methods):
    G  : lượng glucose trong khoang (mg)   -> nồng độ C_G = G/(10*Vg)  [mg/dL]
    I  : lượng insulin huyết tương (mU)    -> nồng độ C_I = I/Vp       [mU/L]
    t  : phút
    G_in : mg/phút trong phương trình lượng. Tốc độ "theo nồng độ" g (mg/dL/phút) trên
          các hình của nguồn quy đổi: G_in = g * 10 * Vg = 100 g  (với Vg = 10 L).

Thành phần:
    * tham số & biến thể mô hình (tham chiếu / đồ án / T2D)
    * f1..f5 và đạo hàm giải tích
    * cân bằng duy nhất (Định lý 3.2), hệ số tuyến tính hoá a11, a12, a22, b12, b21
    * phương trình đặc trưng đầy đủ  Δ(λ) = (λ+a11)(λ+a22) + P e^{-λτI} + Q e^{-λ(τI+τG)}
    * đường Hopf (ứng viên thuần ảo) trong mặt phẳng (τI, τG) + chiều cắt ngang
    * hoành độ phổ (max Re λ) bằng Newton nhiều điểm xuất phát
    * tích phân DDE RK4 bước cố định + nội suy Hermite (numba), đầu vào hằng + bật–tắt
    * đo chu kỳ, biên độ, phân loại khoá tần số (stroboscope)
"""
from __future__ import annotations
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(HERE)
_sys.path[:0] = [HERE, ROOT, _os.path.join(ROOT, "co_ban"), _os.path.join(ROOT, "cgm"), _os.path.join(ROOT, "sh")]


import math
import numpy as np
from numba import njit
from scipy.optimize import brentq
from scipy.signal import find_peaks

# ----------------------------------------------------------------------------
# 1. Tham số
# ----------------------------------------------------------------------------
PNAMES = ["Rm", "Vg", "k1", "h1", "Ub", "k2", "h2", "C3", "U0", "Um", "k4", "h4",
          "Vi", "E", "ti", "Rg", "Vp", "k5", "h5", "d", "volflag"]
PIDX = {n: i for i, n in enumerate(PNAMES)}


def params_reference() -> np.ndarray:
    """Bộ tham số nguồn Ruschel–Huard (2023 arXiv / 2025 ANZIAM)."""
    p = dict(Rm=210.0, Vg=10.0, k1=6000.0, h1=2.0, Ub=72.0, k2=103.5, h2=1.8,
             C3=1000.0, U0=40.0, Um=940.0, k4=80.0, h4=1.5, Vi=11.0, E=0.2, ti=100.0,
             Rg=180.0, Vp=3.0, k5=26.7, h5=8.54, d=0.06, volflag=1.0)
    return np.array([p[n] for n in PNAMES], dtype=np.float64)


def params_variant(name: str) -> np.ndarray:
    """Các biến thể dùng cho phân tích độ nhạy / bệnh lý."""
    p = params_reference()
    if name == "ref":
        pass
    elif name == "h5_5.4":            # đồ án: h5 = 5.4 thay vì 8.54
        p[PIDX["h5"]] = 5.4
    elif name == "f4_novol":          # đồ án: f4 không có hệ số thể tích, k4 = 80
        p[PIDX["volflag"]] = 0.0
    elif name == "project":           # đồ án "nguyên văn": k4 = 26.7, k5 = 80, h5 = 5.4, không hệ số thể tích
        p[PIDX["volflag"]] = 0.0
        p[PIDX["k4"]] = 26.7
        p[PIDX["k5"]] = 80.0
        p[PIDX["h5"]] = 5.4
    elif name == "t2d_secretion":     # giảm tiết insulin: Rm x 0.5
        p[PIDX["Rm"]] *= 0.5
    elif name == "t2d_resistance":    # kháng insulin: k4 x 2 (cần gấp đôi insulin cho cùng hiệu quả)
        p[PIDX["k4"]] *= 2.0
    elif name == "t2d_both":
        p[PIDX["Rm"]] *= 0.6
        p[PIDX["k4"]] *= 1.6
    else:
        raise ValueError(name)
    return p


VG = 10.0
def conc_G(G):  return G / (10.0 * VG)    # mg -> mg/dL
def conc_I(I, Vp=3.0): return I / Vp      # mU -> mU/L
def gin_from_conc_rate(g, Vg=10.0): return g * 10.0 * Vg   # mg/dL/min -> mg/min

# ----------------------------------------------------------------------------
# 2. Hàm phi tuyến (numba) và đạo hàm
# ----------------------------------------------------------------------------
@njit(cache=True, fastmath=False)
def _hill(x, K, h):
    if x <= 0.0:
        return 0.0
    xh = x ** h
    return xh / (xh + K ** h)


@njit(cache=True, fastmath=False)
def _dhill(x, K, h):
    if x <= 0.0:
        return 0.0
    xh = x ** h
    Kh = K ** h
    return h * Kh * x ** (h - 1.0) / (xh + Kh) ** 2


@njit(cache=True)
def f1(G, p):  return p[0] * _hill(G, p[1] * p[2], p[3])
@njit(cache=True)
def f2(G, p):  return p[4] * _hill(G, p[1] * p[5], p[6])
@njit(cache=True)
def f3(G, p):  return G / (p[7] * p[1])
@njit(cache=True)
def _cvol(p):  return (1.0 / p[12] + 1.0 / (p[13] * p[14])) if p[20] > 0.5 else 1.0
@njit(cache=True)
def f4(I, p):
    c = _cvol(p)
    return p[8] + (p[9] - p[8]) * _hill(c * I, p[10], p[11])
@njit(cache=True)
def f5(I, p):  return p[15] * (1.0 - _hill(I, p[16] * p[17], p[18]))

@njit(cache=True)
def df1(G, p): return p[0] * _dhill(G, p[1] * p[2], p[3])
@njit(cache=True)
def df2(G, p): return p[4] * _dhill(G, p[1] * p[5], p[6])
@njit(cache=True)
def df3(G, p): return 1.0 / (p[7] * p[1])
@njit(cache=True)
def df4(I, p):
    c = _cvol(p)
    return (p[9] - p[8]) * c * _dhill(c * I, p[10], p[11])
@njit(cache=True)
def df5(I, p): return -p[15] * _dhill(I, p[16] * p[17], p[18])


@njit(cache=True)
def rhs(G, I, Gd, Id, gin, p):
    """Vế phải: Gd = G(t-τI), Id = I(t-τG)."""
    dG = gin - f2(G, p) - f3(G, p) * f4(I, p) + f5(Id, p)
    dI = f1(Gd, p) - p[19] * I
    return dG, dI

# ----------------------------------------------------------------------------
# 3. Cân bằng và tuyến tính hoá
# ----------------------------------------------------------------------------
def H_of_G(G, gin, p):
    """Hàm H(G) = G_in - f2 - f3 f4(I*(G)) + f5(I*(G)), I*(G) = f1(G)/d (pt (3.12))."""
    Istar = f1(G, p) / p[19]
    return gin - f2(G, p) - f3(G, p) * f4(Istar, p) + f5(Istar, p)


def equilibrium(gin, p):
    """Cân bằng dương duy nhất (Định lý 3.2) bằng brentq trên H(G) giảm nghiêm ngặt."""
    Gs = brentq(H_of_G, 1e-9, 1e7, args=(gin, p), xtol=1e-12, rtol=1e-14, maxiter=500)
    Is = f1(Gs, p) / p[19]
    return Gs, Is


def linearization(Gs, Is, p):
    """Hệ số (3.14)–(3.15): a11, a12, a22, b12, b21 và P, Q, α0, α1."""
    a11 = df2(Gs, p) + df3(Gs, p) * f4(Is, p)
    a12 = f3(Gs, p) * df4(Is, p)
    a22 = p[19]
    b12 = df5(Is, p)
    b21 = df1(Gs, p)
    P = a12 * b21
    Q = -b12 * b21
    return dict(a11=a11, a12=a12, a22=a22, b12=b12, b21=b21, P=P, Q=Q,
                alpha0=a11 * a22, alpha1=a11 + a22)

# ----------------------------------------------------------------------------
# 4. Phương trình đặc trưng, đường Hopf, hoành độ phổ
# ----------------------------------------------------------------------------
def char_fn(lam, L, tauI, tauG):
    tau = tauI + tauG
    return (lam + L["a11"]) * (lam + L["a22"]) + L["P"] * np.exp(-lam * tauI) + L["Q"] * np.exp(-lam * tau)


def dchar_fn(lam, L, tauI, tauG):
    tau = tauI + tauG
    return 2 * lam + L["alpha1"] - L["P"] * tauI * np.exp(-lam * tauI) - L["Q"] * tau * np.exp(-lam * tau)


def hopf_curve(L, tauI_grid, tauG_max=80.0, omega_max=1.0, n_omega=4000):
    """Với mỗi τI, giải g(ω)=A²+B²-Q²=0 (pt (3.17)-(3.18)) rồi suy ra τG.
    Trả về danh sách dict {tauI, tauG, omega, period, dir} cho mọi nhánh với 0<=τG<=τG_max.
    dir = dấu của Re(dλ/dτG) tại điểm cắt (>0: mất ổn định khi τG tăng)."""
    out = []
    a0, a1, P, Q = L["alpha0"], L["alpha1"], L["P"], L["Q"]
    w = np.linspace(1e-4, omega_max, n_omega)
    for tI in tauI_grid:
        A = a0 - w ** 2 + P * np.cos(w * tI)
        B = a1 * w - P * np.sin(w * tI)
        g = A ** 2 + B ** 2 - Q ** 2
        s = np.sign(g)
        idx = np.where(s[:-1] * s[1:] < 0)[0]
        for k in idx:
            gfun = lambda om: (a0 - om ** 2 + P * math.cos(om * tI)) ** 2 + (a1 * om - P * math.sin(om * tI)) ** 2 - Q ** 2
            try:
                om = brentq(gfun, w[k], w[k + 1], xtol=1e-13)
            except ValueError:
                continue
            Ak = a0 - om ** 2 + P * math.cos(om * tI)
            Bk = a1 * om - P * math.sin(om * tI)
            theta = math.atan2(Bk, -Ak) % (2 * math.pi)
            n0 = int(math.ceil((om * tI - theta) / (2 * math.pi)))
            n0 = max(n0, 0)
            for n in range(n0, n0 + 6):
                tau = (theta + 2 * math.pi * n) / om
                tG = tau - tI
                if tG < -1e-9:
                    continue
                if tG > tauG_max:
                    break
                lam = 1j * om
                dl = Q * lam * np.exp(-lam * tau) / dchar_fn(lam, L, tI, tG)
                out.append(dict(tauI=float(tI), tauG=float(max(tG, 0.0)), omega=om,
                                period=2 * math.pi / om, dir=float(np.sign(dl.real)), n=n))
    return out


def spectral_abscissa(L, tauI, tauG, n_sigma=5, n_omega=60, omega_max=0.8, iters=60):
    """max Re λ của Δ(λ)=0 bằng Newton véc-tơ hoá từ lưới điểm xuất phát."""
    sig = np.linspace(-0.25, 0.05, n_sigma)
    om = np.linspace(0.0, omega_max, n_omega)
    S, O = np.meshgrid(sig, om)
    lam = (S + 1j * O).ravel()
    with np.errstate(all="ignore"):
        for _ in range(iters):
            f = char_fn(lam, L, tauI, tauG)
            df = dchar_fn(lam, L, tauI, tauG)
            step = f / df
            step = np.where(np.isfinite(step), step, 0.0)
            big = np.abs(step) > 0.5
            step = np.where(big, 0.5 * step / np.where(big, np.abs(step), 1.0), step)
            lam = lam - step
    f = np.abs(char_fn(lam, L, tauI, tauG))
    ok = (f < 1e-9) & np.isfinite(lam)
    if not ok.any():
        return np.nan, None
    roots = lam[ok]
    # gom nghiệm trùng
    roots = roots[np.argsort(-roots.real)]
    uniq = []
    for r in roots:
        if all(abs(r - u) > 1e-6 for u in uniq):
            uniq.append(r)
    uniq = np.array(uniq)
    return uniq.real.max(), uniq

# ----------------------------------------------------------------------------
# 5. Tích phân DDE: RK4 bước cố định + nội suy Hermite bậc ba cho giá trị trễ
# ----------------------------------------------------------------------------
@njit(cache=True)
def _sig(z):
    if z > 40.0:
        return 1.0
    if z < -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


@njit(cache=True)
def s_onoff(t, Tin, ton, ksig):
    """Hàm điều chế bật–tắt (2.6), bật trên (nTin, nTin+ton) khi k lớn."""
    y1 = math.sin(2.0 * math.pi * t / Tin)
    y2 = math.sin(2.0 * math.pi * (t - ton) / Tin - math.pi)
    return _sig(ksig * y1) * _sig(ksig * y2)


@njit(cache=True)
def gin_fn(t, gin_const, gmax, Tin, ton, sigma, ksig):
    g = gin_const
    if gmax > 0.0:
        g += gmax * s_onoff(t - sigma, Tin, ton, ksig)
    return g


@njit(cache=True)
def _herm_mid(x0, x1, d0, d1, dt):
    return 0.5 * (x0 + x1) + 0.125 * dt * (d0 - d1)


@njit(cache=True)
def simulate(p, tauI, tauG, dt, T, G0, I0,
             gin_const, gmax, Tin, ton, sigma, ksig, store_every):
    """Tích phân hệ (2.1)–(2.2) với lịch sử hằng (G0, I0) trên [-r, 0].
    Trả về t, G, I lấy mẫu mỗi store_every bước."""
    nI = int(round(tauI / dt))
    nG = int(round(tauG / dt))
    nmax = max(nI, nG, 1)
    N = int(round(T / dt))
    M = N + nmax + 1
    G = np.empty(M); I = np.empty(M); dG = np.zeros(M); dI = np.zeros(M)
    for j in range(nmax + 1):
        G[j] = G0; I[j] = I0
    # đạo hàm phải tại t = 0
    g0 = gin_fn(0.0, gin_const, gmax, Tin, ton, sigma, ksig)
    dG[nmax], dI[nmax] = rhs(G0, I0, G0, I0, g0, p)
    nout = N // store_every + 1
    tout = np.empty(nout); Gout = np.empty(nout); Iout = np.empty(nout)
    tout[0] = 0.0; Gout[0] = G0; Iout[0] = I0
    k = 1
    for i in range(nmax, nmax + N):
        t = (i - nmax) * dt
        # ---- giá trị trễ ở t, t+dt/2, t+dt
        if nI >= 1:
            Gd0 = G[i - nI]
            Gdh = _herm_mid(G[i - nI], G[i - nI + 1], dG[i - nI], dG[i - nI + 1], dt)
            Gd1 = G[i - nI + 1]
        if nG >= 1:
            Id0 = I[i - nG]
            Idh = _herm_mid(I[i - nG], I[i - nG + 1], dI[i - nG], dI[i - nG + 1], dt)
            Id1 = I[i - nG + 1]
        gA = gin_fn(t, gin_const, gmax, Tin, ton, sigma, ksig)
        gB = gin_fn(t + 0.5 * dt, gin_const, gmax, Tin, ton, sigma, ksig)
        gC = gin_fn(t + dt, gin_const, gmax, Tin, ton, sigma, ksig)
        Gi = G[i]; Ii = I[i]
        # k1
        if nI == 0: Gd0 = Gi
        if nG == 0: Id0 = Ii
        k1G, k1I = rhs(Gi, Ii, Gd0, Id0, gA, p)
        # k2
        G2 = Gi + 0.5 * dt * k1G; I2 = Ii + 0.5 * dt * k1I
        if nI == 0: Gdh = G2
        if nG == 0: Idh = I2
        k2G, k2I = rhs(G2, I2, Gdh, Idh, gB, p)
        # k3
        G3 = Gi + 0.5 * dt * k2G; I3 = Ii + 0.5 * dt * k2I
        if nI == 0: Gdh = G3
        if nG == 0: Idh = I3
        k3G, k3I = rhs(G3, I3, Gdh, Idh, gB, p)
        # k4
        G4 = Gi + dt * k3G; I4 = Ii + dt * k3I
        if nI == 0: Gd1 = G4
        if nG == 0: Id1 = I4
        k4G, k4I = rhs(G4, I4, Gd1, Id1, gC, p)
        Gn = Gi + dt / 6.0 * (k1G + 2 * k2G + 2 * k3G + k4G)
        In = Ii + dt / 6.0 * (k1I + 2 * k2I + 2 * k3I + k4I)
        if Gn < 0.0: Gn = 0.0
        if In < 0.0: In = 0.0
        G[i + 1] = Gn; I[i + 1] = In
        if nI == 0: Gd1 = Gn
        if nG == 0: Id1 = In
        dG[i + 1], dI[i + 1] = rhs(Gn, In, Gd1, Id1, gC, p)
        if ((i + 1 - nmax) % store_every) == 0 and k < nout:
            tout[k] = t + dt; Gout[k] = Gn; Iout[k] = In; k += 1
    return tout[:k], Gout[:k], Iout[:k]


def run(p, tauI, tauG, T, dt=0.05, G0=9000.0, I0=60.0, gin_const=0.0,
        gmax=0.0, Tin=180.0, ton=90.0, sigma=0.0, ksig=100.0, store_dt=0.5):
    """Bao bọc tiện dụng. gin_const, gmax theo mg/phút (hệ lượng)."""
    se = max(1, int(round(store_dt / dt)))
    t, G, I = simulate(p, tauI, tauG, dt, T, G0, I0, gin_const, gmax, Tin, ton, sigma, ksig, se)
    return t, G, I

# ----------------------------------------------------------------------------
# 6. Đo đạc
# ----------------------------------------------------------------------------
def oscillation_metrics(t, G, t_start, min_prom=0.5):
    """Chu kỳ (phút), max/min (mg/dL), biên độ trên cửa sổ t >= t_start. G ở mg (lượng)."""
    m = t >= t_start
    tt, cg = t[m], conc_G(G[m])
    pk, _ = find_peaks(cg, prominence=min_prom)
    res = dict(max=cg.max(), min=cg.min(), amp=cg.max() - cg.min(), period=np.nan, npeaks=len(pk))
    if len(pk) >= 3:
        res["period"] = float(np.mean(np.diff(tt[pk])))
    return res


def locking_classification(t, G, Tin, t_start, n_cycles=8, tol=0.5, prom=0.5):
    """Phân loại đáp ứng bằng bản đồ stroboscope: lấy mẫu C_G tại t_start + k Tin.
    Trả về (label, p) với label ∈ {'locked','period2','quasi','damped'}; p = số đỉnh / chu kỳ truyền."""
    cg = conc_G(G)
    samples = np.array([np.interp(t_start + k * Tin, t, cg) for k in range(n_cycles)])
    m = t >= t_start
    tt, cgw = t[m], cg[m]
    amp = cgw.max() - cgw.min()
    if amp < 2 * tol:
        return "damped", 0
    spread = samples.max() - samples.min()
    pk, _ = find_peaks(cgw, prominence=prom)
    span = tt[-1] - tt[0]
    p = int(round(len(pk) * Tin / span)) if span > 0 else 0
    if spread < tol:
        return "locked", max(p, 1)
    ev, od = samples[0::2], samples[1::2]
    if (ev.max() - ev.min() < tol) and (od.max() - od.min() < tol):
        return "period2", max(p, 1)
    return "quasi", p
