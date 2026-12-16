"""
gi_control.py — Mô hình glucose–insulin hai độ trễ có điều khiển insulin phản hồi với trễ đo τm.

    G' = Gin(t) - f2(G) - f3(G) f4(I) + f5(I(t-τG))
    I' = f1(G(t-τI)) - d I + u(t),       u(t) = κ(G(t-τm))   (bộ P bão hoà, logistic)

Đơn vị: G mg, I mU, t phút; C_G = G/100 mg/dL, C_I = I/3 mU/L (Vg=10, Vp=3).
Độ lợi báo cáo k̂ (mU/phút trên mg/dL) = 100·k, với k = κ'(G*) theo đơn vị mU/phút/mg.
"""
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(HERE)
_sys.path[:0] = [HERE, ROOT, _os.path.join(ROOT, "co_ban"), _os.path.join(ROOT, "cgm"), _os.path.join(ROOT, "sh")]

import math
import numpy as np
from numba import njit
from scipy.optimize import brentq
import sys
import gi_model as gm
from gi_model import f1, f2, f3, f4, f5, df1, df2, df3, df4, df5, PIDX

# ---------------------------------------------------------------- tham số bệnh nhân
def patient(rm=0.2, k4f=2.0):
    p = gm.params_reference()
    p[PIDX["Rm"]] *= rm
    p[PIDX["k4"]] *= k4f
    return p

# ---------------------------------------------------------------- bộ điều khiển logistic
def controller_params(Cr, ur, umax, khat):
    """κ(C) = umax / (1 + exp(-β (C - Cc))), C = G/100 (mg/dL).
    Thoả κ(Cr) = ur, κ'(Cr) = khat (mU/phút per mg/dL)."""
    s = ur / umax
    assert 0 < s < 1, "cần 0 < u_r < u_max"
    beta = khat / (umax * s * (1 - s)) if khat > 0 else 0.0
    Cc = Cr - math.log(s / (1 - s)) / beta if beta > 0 else 0.0
    return np.array([umax, beta, Cc, ur], dtype=np.float64)


@njit(cache=True)
def kappa(G, c):
    umax, beta, Cc, ur = c[0], c[1], c[2], c[3]
    if beta <= 0.0:
        return ur
    z = beta * (G / 100.0 - Cc)
    if z > 40: return umax
    if z < -40: return 0.0
    return umax / (1.0 + math.exp(-z))


def dkappa_mg(G, c):
    """κ'(G) theo đơn vị mU/phút/mg."""
    umax, beta, Cc, ur = c
    if beta <= 0: return 0.0
    z = beta * (G / 100.0 - Cc)
    s = 1 / (1 + math.exp(-z))
    return umax * beta * s * (1 - s) / 100.0

# ---------------------------------------------------------------- đặt cân bằng
def place_equilibrium(Cr, gin, p):
    """Cho mục tiêu Cr (mg/dL) và tốc độ truyền gin (mg/dL/phút): I_r và u_r = d I_r - f1(G_r)."""
    Gr = 100.0 * Cr
    Gin = 100.0 * gin
    Phi = lambda I: Gin - f2(Gr, p) - f3(Gr, p) * f4(I, p) + f5(I, p)
    if Phi(0.0) <= 0 or Phi(1e7) >= 0:
        raise ValueError("mục tiêu không khả thi")
    Ir = brentq(Phi, 0.0, 1e7, xtol=1e-12)
    ur = p[PIDX["d"]] * Ir - f1(Gr, p)
    return Gr, Ir, ur


def equilibrium_closed(gin, p, c):
    """Cân bằng duy nhất của hệ có điều khiển (Định lý cân bằng): H_κ(G)=0."""
    d = p[PIDX["d"]]
    Gin = 100.0 * gin
    def H(G):
        I = (f1(G, p) + kappa(G, c)) / d
        return Gin - f2(G, p) - f3(G, p) * f4(I, p) + f5(I, p)
    G = brentq(H, 1e-9, 1e7, xtol=1e-10)
    return G, (f1(G, p) + kappa(G, c)) / d


def coeffs(G, I, p):
    return dict(a11=df2(G, p) + df3(G, p) * f4(I, p), a12=f3(G, p) * df4(I, p), a22=p[PIDX["d"]],
                b=-df5(I, p), b21=df1(G, p))


def loop_gain(C, k):
    """R_k = (a12 + b)(b21 + k)/(a11 a22) = |F'(G*)| = L(0)."""
    return (C["a12"] + C["b"]) * (C["b21"] + k) / (C["a11"] * C["a22"])

# ---------------------------------------------------------------- phương trình đặc trưng
def Bf(lam, C, tG):  return C["a12"] + C["b"] * np.exp(-lam * tG)
def Af(lam, C, tI, tG): return (lam + C["a11"]) * (lam + C["a22"]) + Bf(lam, C, tG) * C["b21"] * np.exp(-lam * tI)
def Delta(lam, C, k, tI, tG, tm): return Af(lam, C, tI, tG) + k * Bf(lam, C, tG) * np.exp(-lam * tm)


def dDelta(lam, C, k, tI, tG, tm):
    B = Bf(lam, C, tG); dB = -tG * C["b"] * np.exp(-lam * tG)
    Ct = C["b21"] * np.exp(-lam * tI) + k * np.exp(-lam * tm)
    dCt = -tI * C["b21"] * np.exp(-lam * tI) - tm * k * np.exp(-lam * tm)
    return 2 * lam + C["a11"] + C["a22"] + dB * Ct + B * dCt


def spectral_abscissa(C, k, tI, tG, tm, sig=(-0.3, 0.1), om=(0.0, 1.2), ns=7, no=90, it=80):
    S, O = np.meshgrid(np.linspace(*sig, ns), np.linspace(*om, no))
    lam = (S + 1j * O).ravel()
    with np.errstate(all="ignore"):
        for _ in range(it):
            st = Delta(lam, C, k, tI, tG, tm) / dDelta(lam, C, k, tI, tG, tm)
            st = np.where(np.isfinite(st), st, 0)
            big = np.abs(st) > 0.3
            st = np.where(big, 0.3 * st / np.where(big, np.abs(st), 1), st)
            lam = lam - st
        ok = np.abs(Delta(lam, C, k, tI, tG, tm)) < 1e-10
    if not ok.any(): return np.nan, None
    r = lam[ok]
    return r.real.max(), r[np.argmax(r.real)]


def d_curves(C, tI, tG, omega, nmax=6):
    """Đường cắt ổn định trong mặt phẳng (k, τm): k = |A|/|B|, τm = (θ + 2πn)/ω,
    θ = (-arg(-A/B)) mod 2π. Trả về K(ω), list τm_n(ω)."""
    lam = 1j * omega
    A = Af(lam, C, tI, tG); B = Bf(lam, C, tG)
    K = np.abs(A) / np.abs(B)
    theta = np.mod(-np.angle(-A / B), 2 * np.pi)
    taus = [(theta + 2 * np.pi * n) / omega for n in range(nmax)]
    return K, theta, taus


def crossing_sign(C, k, tI, tG, tm, omega):
    """dấu Re(dλ/dk) tại λ = iω (công thức: dλ/dk = -B e^{-λτm}/Δ_λ)."""
    lam = 1j * omega
    v = -Bf(lam, C, tG) * np.exp(-lam * tm) / dDelta(lam, C, k, tI, tG, tm)
    return np.sign(v.real), v

# ---------------------------------------------------------------- dãy chặn an toàn (Định lý chặn lặp)
def bound_iteration(p, c, gin_min, gin_max, n=60):
    d = p[PIDX["d"]]
    def g(G): return (f1(G, p) + kappa(G, c)) / d
    def h(I, gin):
        Gin = 100.0 * gin
        return brentq(lambda G: Gin - f2(G, p) - f3(G, p) * f4(I, p) + f5(I, p), 1e-12, 1e8, xtol=1e-9)
    Gp = [h(0.0, gin_max)]; Gm = []
    for j in range(n):
        Gm.append(h(g(Gp[-1]), gin_min))
        Gp.append(h(g(Gm[-1]), gin_max))
    return np.array(Gm), np.array(Gp[:-1])

# ---------------------------------------------------------------- tích phân DDE ba độ trễ
@njit(cache=True)
def _rhs(G, I, GdI, IdG, Gdm, gin, p, c):
    dG = gin - f2(G, p) - f3(G, p) * f4(I, p) + f5(IdG, p)
    dI = f1(GdI, p) - p[19] * I + kappa(Gdm, c)
    return dG, dI


@njit(cache=True)
def _interp(arr, darr, j, dt, frac):
    # Hermite bậc 3 giữa j và j+1, frac ∈ [0,1]
    x0 = arr[j]; x1 = arr[j + 1]; d0 = darr[j]; d1 = darr[j + 1]
    s = frac
    h00 = 2 * s**3 - 3 * s**2 + 1; h10 = s**3 - 2 * s**2 + s; h01 = -2 * s**3 + 3 * s**2; h11 = s**3 - s**2
    return h00 * x0 + h10 * dt * d0 + h01 * x1 + h11 * dt * d1


@njit(cache=True)
def simulate_cl(p, c, tI, tG, tm, dt, T, G0, I0, gin_t, gin_v, store_every):
    """gin_t, gin_v: đầu vào hằng từng khúc (mg/phút) — gin(t) = gin_v[j] khi gin_t[j] <= t < gin_t[j+1]."""
    nI = int(round(tI / dt)); nG = int(round(tG / dt)); nm = int(round(tm / dt))
    off = max(nI, nG, nm, 1)
    N = int(round(T / dt)); M = N + off + 2
    G = np.empty(M); I = np.empty(M); dG = np.zeros(M); dI = np.zeros(M)
    for j in range(off + 1):
        G[j] = G0; I[j] = I0
    nout = N // store_every + 1
    to = np.empty(nout); Go = np.empty(nout); Io = np.empty(nout); Uo = np.empty(nout)
    def ginf(t):
        v = gin_v[0]
        for q in range(len(gin_t)):
            if t >= gin_t[q]: v = gin_v[q]
        return v
    g0 = ginf(0.0)
    dG[off], dI[off] = _rhs(G0, I0, G0, I0, G0, g0, p, c)
    to[0] = 0.0; Go[0] = G0; Io[0] = I0; Uo[0] = kappa(G0, c)
    k = 1
    for i in range(off, off + N):
        t = (i - off) * dt
        gA = ginf(t); gB = ginf(t + 0.5 * dt); gC = ginf(t + dt)
        Gi = G[i]; Ii = I[i]
        # giá trị trễ (nếu độ trễ = 0 thì dùng giai đoạn RK hiện tại)
        GdI0 = G[i - nI]; IdG0 = I[i - nG]; Gdm0 = G[i - nm]
        GdIh = _interp(G, dG, i - nI, dt, 0.5) if nI > 0 else 0.0
        IdGh = _interp(I, dI, i - nG, dt, 0.5) if nG > 0 else 0.0
        Gdmh = _interp(G, dG, i - nm, dt, 0.5) if nm > 0 else 0.0
        GdI1 = G[i - nI + 1] if nI > 0 else 0.0
        IdG1 = I[i - nG + 1] if nG > 0 else 0.0
        Gdm1 = G[i - nm + 1] if nm > 0 else 0.0
        # k1
        a = GdI0 if nI > 0 else Gi; b_ = IdG0 if nG > 0 else Ii; cc = Gdm0 if nm > 0 else Gi
        k1G, k1I = _rhs(Gi, Ii, a, b_, cc, gA, p, c)
        G2 = Gi + 0.5 * dt * k1G; I2 = Ii + 0.5 * dt * k1I
        a = GdIh if nI > 0 else G2; b_ = IdGh if nG > 0 else I2; cc = Gdmh if nm > 0 else G2
        k2G, k2I = _rhs(G2, I2, a, b_, cc, gB, p, c)
        G3 = Gi + 0.5 * dt * k2G; I3 = Ii + 0.5 * dt * k2I
        a = GdIh if nI > 0 else G3; b_ = IdGh if nG > 0 else I3; cc = Gdmh if nm > 0 else G3
        k3G, k3I = _rhs(G3, I3, a, b_, cc, gB, p, c)
        G4 = Gi + dt * k3G; I4 = Ii + dt * k3I
        a = GdI1 if nI > 0 else G4; b_ = IdG1 if nG > 0 else I4; cc = Gdm1 if nm > 0 else G4
        k4G, k4I = _rhs(G4, I4, a, b_, cc, gC, p, c)
        Gn = Gi + dt / 6 * (k1G + 2 * k2G + 2 * k3G + k4G)
        In = Ii + dt / 6 * (k1I + 2 * k2I + 2 * k3I + k4I)
        G[i + 1] = Gn; I[i + 1] = In
        a = GdI1 if nI > 0 else Gn; b_ = IdG1 if nG > 0 else In; cc = Gdm1 if nm > 0 else Gn
        dG[i + 1], dI[i + 1] = _rhs(Gn, In, a, b_, cc, gC, p, c)
        if ((i + 1 - off) % store_every) == 0 and k < nout:
            to[k] = t + dt; Go[k] = Gn; Io[k] = In; Uo[k] = kappa(cc, c); k += 1
    return to[:k], Go[:k], Io[:k], Uo[:k]


def run_cl(p, c, tI, tG, tm, T, gin_profile, G0=None, I0=None, dt=0.05, store_dt=0.5):
    """gin_profile: list[(t_start, gin mg/dL/phút)]."""
    gt = np.array([x[0] for x in gin_profile], dtype=np.float64)
    gv = np.array([100.0 * x[1] for x in gin_profile], dtype=np.float64)
    if G0 is None: G0 = 100.0 * 200.0
    if I0 is None: I0 = 3.0 * 25.0
    se = max(1, int(round(store_dt / dt)))
    return simulate_cl(p, c, tI, tG, tm, dt, T, G0, I0, gt, gv, se)


# ---------------------------------------------------------------- PI có bão hoà [0, umax]
@njit(cache=True)
def _rhs_pi(G, I, z, GdI, IdG, Gdm, gin, p, Gr, ur, kp, ki, umax):
    u = ur + kp * (Gdm - Gr) + ki * z
    if u < 0.0: u = 0.0
    if u > umax: u = umax
    dG = gin - f2(G, p) - f3(G, p) * f4(I, p) + f5(IdG, p)
    dI = f1(GdI, p) - p[19] * I + u
    dz = Gdm - Gr
    return dG, dI, dz, u


@njit(cache=True)
def simulate_pi(p, Gr, ur, kp, ki, umax, tI, tG, tm, dt, T, G0, I0, gin_t, gin_v, store_every):
    """PI: u = sat(u_r + kp (G(t-τm)-Gr) + ki z), z' = G(t-τm) - Gr. Độ trễ > 0 (dùng giá trị lưới, Euler-Heun cho đơn giản)."""
    nI = int(round(tI / dt)); nG = int(round(tG / dt)); nm = int(round(tm / dt))
    off = max(nI, nG, nm, 1); N = int(round(T / dt)); M = N + off + 2
    G = np.empty(M); I = np.empty(M); z = 0.0
    for j in range(off + 1):
        G[j] = G0; I[j] = I0
    nout = N // store_every + 1
    to = np.empty(nout); Go = np.empty(nout); Io = np.empty(nout); Uo = np.empty(nout)
    to[0] = 0.0; Go[0] = G0; Io[0] = I0; Uo[0] = ur
    k = 1
    for i in range(off, off + N):
        t = (i - off) * dt
        gA = gin_v[0]
        for q in range(len(gin_t)):
            if t >= gin_t[q]: gA = gin_v[q]
        a1, b1, c1, u = _rhs_pi(G[i], I[i], z, G[i - nI], I[i - nG], G[i - nm], gA, p, Gr, ur, kp, ki, umax)
        Gp = G[i] + dt * a1; Ip = I[i] + dt * b1; zp = z + dt * c1
        a2, b2, c2, u2 = _rhs_pi(Gp, Ip, zp, G[i - nI + 1], I[i - nG + 1], G[i - nm + 1], gA, p, Gr, ur, kp, ki, umax)
        G[i + 1] = G[i] + 0.5 * dt * (a1 + a2); I[i + 1] = I[i] + 0.5 * dt * (b1 + b2); z = z + 0.5 * dt * (c1 + c2)
        if ((i + 1 - off) % store_every) == 0 and k < nout:
            to[k] = t + dt; Go[k] = G[i + 1]; Io[k] = I[i + 1]; Uo[k] = u2; k += 1
    return to[:k], Go[:k], Io[:k], Uo[:k]


def Delta_PI(lam, C, kp, ki, tI, tG, tm):
    return lam * Delta(lam, C, kp, tI, tG, tm) + ki * Bf(lam, C, tG) * np.exp(-lam * tm)


def dDelta_PI(lam, C, kp, ki, tI, tG, tm):
    B = Bf(lam, C, tG); dB = -tG * C["b"] * np.exp(-lam * tG)
    return Delta(lam, C, kp, tI, tG, tm) + lam * dDelta(lam, C, kp, tI, tG, tm) + ki * (dB - tm * B) * np.exp(-lam * tm)


def spectral_abscissa_pi(C, kp, ki, tI, tG, tm, ns=7, no=90, it=100):
    S, O = np.meshgrid(np.linspace(-0.3, 0.1, ns), np.linspace(0.0, 1.2, no))
    lam = (S + 1j * O).ravel()
    with np.errstate(all="ignore"):
        for _ in range(it):
            st = Delta_PI(lam, C, kp, ki, tI, tG, tm) / dDelta_PI(lam, C, kp, ki, tI, tG, tm)
            st = np.where(np.isfinite(st), st, 0); big = np.abs(st) > 0.3
            st = np.where(big, 0.3 * st / np.where(big, np.abs(st), 1), st); lam = lam - st
        ok = np.abs(Delta_PI(lam, C, kp, ki, tI, tG, tm)) < 1e-12
    r = lam[ok]
    return (r.real.max(), r[np.argmax(r.real)]) if len(r) else (np.nan, None)
