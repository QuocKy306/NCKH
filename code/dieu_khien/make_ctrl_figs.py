import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(HERE)
_sys.path[:0] = [HERE, ROOT, _os.path.join(ROOT, "co_ban"), _os.path.join(ROOT, "cgm"), _os.path.join(ROOT, "sh")]

import json, os, sys, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import gi_control as gc, gi_model as gm

FIG = "figs"; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "bold",
                     "legend.fontsize": 8.5, "savefig.dpi": 220, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25})
CB, CP, CO, CR, CK, CGR = "#1f5fa8", "#7b3fa0", "#e07b00", "#c0392b", "#111111", "#7f7f7f"
R = {}

p = gc.patient(0.2, 2.0); gin = 2.0; tI, tG = 5.0, 20.0
Gu, Iu = gm.equilibrium(100 * gin, p)
Gr, Ir, ur = gc.place_equilibrium(140.0, gin, p)
C = gc.coeffs(Gr, Ir, p)
TH = json.load(open("thresholds.json"))
R["scenario"] = dict(G_uncontrolled=Gu / 100, CI_uncontrolled=Iu / 3, Gr=140.0, CI_r=Ir / 3, u_r=ur, u_r_Uh=ur * 0.06,
                     **{k: float(v) for k, v in C.items()})
R["R0"] = gc.loop_gain(C, 0.0)
R.update(TH)


def save(fig, name):
    if fig._suptitle is not None:
        fig._suptitle.set_text("")
    fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight"); fig.savefig(f"{FIG}/{name}.png", bbox_inches="tight"); plt.close(fig)
    print("saved", name, flush=True)


# ------------------------------------------------------------------ D-curves & k_c(τm)
w = np.linspace(1e-4, 2.0, 200001)
lam = 1j * w
A = gc.Af(lam, C, tI, tG); B = gc.Bf(lam, C, tG)
K = np.abs(A) / np.abs(B)
vth = np.unwrap(-np.angle(-A / B))           # pha liên tục ϑ(ω)
n0 = int(math.ceil(-vth[0] / (2 * np.pi) + 1e-9))
branches = [(vth + 2 * np.pi * n) / w for n in range(n0, n0 + 8)]


def kc(tm):
    best, wb = np.inf, None
    for tn in branches:
        s = np.sign(tn - tm); idx = np.where(s[:-1] * s[1:] < 0)[0]
        for j in idx:
            f = (tm - tn[j]) / (tn[j + 1] - tn[j]); kk = K[j] + f * (K[j + 1] - K[j]); ww = w[j] + f * (w[j + 1] - w[j])
            if kk < best: best, wb = kk, ww
    return best, wb


tms = [2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0]
R["kc_table"] = {}
for tm in tms:
    k, ww = kc(tm)
    sgn_k = float(gc.crossing_sign(C, k, tI, tG, tm, ww)[0])
    R["kc_table"][str(tm)] = dict(khat_c=100 * k, omega=ww, period=2 * np.pi / ww, sign_dk=sgn_k)
argA = np.unwrap(np.angle(A)); argB = np.unwrap(np.angle(B))
R["tau_bar_numeric"] = float(np.max(np.gradient(argB - argA, w)))
R["tau_bar_bound"] = tG * C["b"] / (C["a12"] - C["b"])
R["kstar_numeric"] = float(100 * K.min())


# ------------------------------------------------------------------ Hình C2: biểu đồ ổn định
def fig_chart():
    tmg = np.linspace(0.5, 60, 60); khg = np.logspace(-2.3, 1.0, 60)
    SA = np.zeros((len(khg), len(tmg)))
    for a, kh in enumerate(khg):
        for b, tm in enumerate(tmg):
            SA[a, b] = gc.spectral_abscissa(C, kh / 100, tI, tG, tm)[0]
    np.save("SA_chart.npy", SA)
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw=dict(width_ratios=[1.25, 1]))
    norm = TwoSlopeNorm(vmin=-0.04, vcenter=0.0, vmax=0.04)
    im = ax[0].pcolormesh(tmg, khg, SA, cmap="RdBu_r", norm=norm, shading="auto")
    fig.colorbar(im, ax=ax[0], pad=0.02).set_label("hoành độ phổ max Re λ (1/phút)")
    for i, tn in enumerate(branches[:4]):
        m = (tn > 0.3) & (tn < 62) & (100 * K < 12)
        ax[0].plot(tn[m], 100 * K[m], color=CK, lw=1.8 if i == 0 else 1.0, ls="-" if i == 0 else "--",
                   label="đường cắt ổn định $\\Gamma_n$" if i == 0 else None)
    for val, lab, col, ls in [(TH["kg_umax50"], "$\\hat k_g$: hút toàn cục, mọi độ trễ", "#2a9d8f", "-"),
                              (TH["kR"], "$\\hat k_R$: $R_k=1$ (ổn định mọi độ trễ)", CO, "-."),
                              (TH["kstar"], "$\\hat k_*$: bền vững theo $\\tau_m$", CP, ":")]:
        ax[0].axhline(val, color=col, ls=ls, lw=1.6, label=lab)
    tsx = [5, 10, 20, 30]
    ax[0].plot(tsx, [TH[f"ks_umax50_tm{t}"] for t in tsx], "o", mfc="white", mec=CK, ms=6, label="biên thực hành (không có chu trình lớn), $u_{\\max}$=50")
    ax[0].set(xscale="linear", yscale="log", xlabel="trễ đo $\\tau_m$ (phút)", ylabel="độ lợi $\\hat k$ (mU/phút trên mg/dL)",
              title="(a) Miền ổn định trong mặt phẳng ($\\tau_m$, $\\hat k$)", xlim=(0.5, 60), ylim=(khg[0], khg[-1]))
    ax[0].legend(loc="upper right", fontsize=7.6, framealpha=0.95); ax[0].grid(False)
    ax[0].text(3, 0.008, "ổn định", fontsize=10); ax[0].text(35, 3.0, "mất ổn định", fontsize=10, color="white")
    # (b) tốc độ hội tụ
    kk = np.logspace(-2.3, 0.7, 140)
    for tm, col in zip([5, 10, 20, 40], [CB, CP, CO, CR]):
        rate = np.array([-gc.spectral_abscissa(C, x / 100, tI, tG, tm)[0] for x in kk])
        ax[1].plot(kk, rate, color=col, lw=1.8, label=f"$\\tau_m$ = {tm} phút")
        j = np.nanargmax(rate); ax[1].plot(kk[j], rate[j], "*", color=col, ms=11, mec=CK)
        R.setdefault("optimal_gain", {})[str(tm)] = dict(khat=float(kk[j]), rate=float(rate[j]), time_const_min=float(1 / rate[j]))
    ax[1].axhline(0, color=CK, lw=0.8)
    ax[1].set(xscale="log", xlabel="$\\hat k$", ylabel="tốc độ hội tụ $-\\max\\mathrm{Re}\\,\\lambda$ (1/phút)",
              title="(b) Độ lợi tối ưu cho tốc độ hội tụ (sao)")
    ax[1].legend(loc="lower left")
    fig.suptitle("Hình 2. Ổn định tuyến tính của hệ kín theo độ lợi và trễ đo (bệnh nhân ĐTĐ type 2 nặng, mục tiêu 140 mg/dL)", y=1.02)
    fig.tight_layout(); save(fig, "figC2_stability_chart")


# ------------------------------------------------------------------ Hình C3: chuỗi thời gian
def fig_series():
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 6.4), sharex="col")
    T = 3 * 24 * 60; prof = [(0.0, gin)]
    cases = [("Không điều khiển ($u\\equiv 0$)", None, 10.0, CGR, "-"),
             ("Chỉ insulin nền $u\\equiv u_r$", 0.0, 10.0, CK, ":"),
             ("P: $\\hat k$=0.3, $\\tau_m$=10 (ổn định)", 0.3, 10.0, CB, "-"),
             ("P: $\\hat k$=2.0, $\\tau_m$=10 (mất ổn định)", 2.0, 10.0, CR, "-")]
    for lab, kh, tm, col, ls in cases:
        if kh is None:
            c = np.array([1e-9 + 1e-12, 0.0, 0.0, 1e-12])   # umax≈0: không insulin ngoại sinh
            c = np.array([1e-12, 0.0, 0.0, 0.0])
        else:
            c = gc.controller_params(140.0, ur, 50.0, kh)
        t, G, I, U = gc.run_cl(p, c, tI, tG, tm, T=T, gin_profile=prof, G0=100 * 250.0, I0=3 * 30.0, dt=0.05, store_dt=1.0)
        ax[0, 0].plot(t / 60, G / 100, color=col, ls=ls, lw=1.6, label=lab)
        ax[1, 0].plot(t / 60, U * 0.06, color=col, ls=ls, lw=1.4)
    ax[0, 0].axhline(140, color=CO, lw=0.9, ls="--"); ax[0, 0].axhspan(70, 180, color="#2a9d8f", alpha=0.07)
    ax[0, 0].set(ylabel="$C_G$ (mg/dL)", title="(a) Glucose, $G_{in}$ = 2 mg/dL/phút, $\\hat k$ khác nhau", ylim=(60, 290)); ax[0, 0].legend(fontsize=7.6, loc="upper right")
    ax[1, 0].set(xlabel="t (giờ)", ylabel="$u$ (U/giờ)", title="(c) Tốc độ truyền insulin")
    for tm, col in [(10.0, CB), (20.0, CO), (60.0, CR)]:
        c = gc.controller_params(140.0, ur, 50.0, 0.5)
        t, G, I, U = gc.run_cl(p, c, tI, tG, tm, T=T, gin_profile=prof, G0=100 * 160.0, I0=3 * 50.0, dt=0.05, store_dt=1.0)
        kcv = kc(tm)[0] * 100
        ax[0, 1].plot(t / 60, G / 100, color=col, lw=1.5, label=f"$\\tau_m$={int(tm)} ($\\hat k_c$={kcv:.2f})")
        ax[1, 1].plot(t / 60, U * 0.06, color=col, lw=1.3)
    ax[0, 1].axhline(140, color=CO, lw=0.9, ls="--")
    ax[0, 1].set(title="(b) Cùng $\\hat k$=0.5, trễ đo tăng dần", ylabel="$C_G$ (mg/dL)"); ax[0, 1].legend(fontsize=7.8, loc="upper right")
    ax[1, 1].set(xlabel="t (giờ)", ylabel="$u$ (U/giờ)", title="(d) Tốc độ truyền insulin")
    fig.suptitle("Hình 3. Mô phỏng hệ kín: điều khiển đưa glucose từ 244 về 140 mg/dL; độ lợi hoặc trễ đo quá lớn sinh dao động do bộ điều khiển", y=1.01)
    fig.tight_layout(); save(fig, "figC3_timeseries")


# ------------------------------------------------------------------ Hình C4: Nyquist
def fig_nyquist():
    ww = np.concatenate([np.linspace(1e-5, 0.02, 4000), np.linspace(0.02, 3.0, 40000)])
    lam = 1j * ww
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for kh, tm, col, lab in [(0.03, 10, "#2a9d8f", "$\\hat k$=0.03 ($R_k$<1)"), (0.3, 10, CB, "$\\hat k$=0.3, $\\tau_m$=10"),
                             (2.0, 10, CR, "$\\hat k$=2.0, $\\tau_m$=10")]:
        Bv = gc.Bf(lam, C, tG); Cv = C["b21"] * np.exp(-lam * tI) + kh / 100 * np.exp(-lam * tm)
        L = Bv * Cv / ((lam + C["a11"]) * (lam + C["a22"]))
        for a in ax:
            a.plot(L.real, L.imag, color=col, lw=1.6, label=f"{lab}, $L(0)$={L[0].real:.2f}")
    th = np.linspace(0, 2 * np.pi, 400)
    for a, lim in zip(ax, [(-12, 12), (-2.2, 1.2)]):
        a.plot(np.cos(th), np.sin(th), color=CGR, lw=0.8, ls="--")
        a.plot(-1, 0, "x", color=CK, ms=10, mew=2); a.set_aspect("equal")
        a.set(xlim=lim, ylim=(lim[0] * 0.8 if lim[0] < -5 else -1.8, abs(lim[0]) * 0.8 if lim[0] < -5 else 1.8),
              xlabel="Re $L(i\\omega)$", ylabel="Im $L(i\\omega)$")
    ax[0].set_title("(a) Biểu đồ Nyquist của độ lợi vòng $L(i\\omega)$"); ax[0].legend(fontsize=7.6, loc="lower left")
    ax[1].set_title("(b) Phóng to quanh $-1$ (dấu ×) và đường tròn đơn vị")
    fig.suptitle("Hình 4. Tiêu chuẩn Nyquist: hệ kín ổn định khi đường cong không bao điểm $-1$", y=1.02)
    fig.tight_layout(); save(fig, "figC4_nyquist")


# ------------------------------------------------------------------ Hình C5: điểm làm việc, an toàn tĩnh, P và PI
def fig_disturbance():
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 7.6))
    gins = np.linspace(0.0, 2.0, 41)
    gains = [(0.05, "#2a9d8f"), (0.1, CO), (0.3, CB), (0.5, CR)]
    op = {}
    for kh, col in gains:
        c = gc.controller_params(140.0, ur, 50.0, kh)
        sa, Gs, ratio = [], [], []
        for g in gins:
            G, I = gc.equilibrium_closed(g, p, c); Cg = gc.coeffs(G, I, p)
            sa.append(gc.spectral_abscissa(Cg, gc.dkappa_mg(G, c), tI, tG, 10.0)[0]); Gs.append(G / 100); ratio.append(Cg["b"] / Cg["a12"])
        sa = np.array(sa); ratio = np.array(ratio)
        ax[0, 0].plot(gins, sa, color=col, lw=1.8, label=f"$\\hat k$={kh}")
        ax[0, 1].plot(gins, Gs, color=col, lw=1.8, label=f"$\\hat k$={kh}")
        unst = gins[sa > 0]
        op[str(kh)] = dict(unstable_below=float(unst.max()) if len(unst) else None, G_at_0=float(Gs[0]),
                           ratio_cross=float(np.interp(1.0, ratio[::-1], gins[::-1])) if ratio.max() > 1 else None)
    Gb = [gm.equilibrium(100 * g + ur, p)[0] for g in gins]  # không dùng
    c0 = gc.controller_params(140.0, ur, 50.0, 0.0)
    ax[0, 1].plot(gins, [gc.equilibrium_closed(g, p, c0)[0] / 100 for g in gins], color=CK, ls=":", lw=1.6, label="insulin nền cố định")
    ax[0, 0].axhline(0, color=CK, lw=0.9); ax[0, 0].axhspan(0, 0.03, color=CR, alpha=0.06)
    ax[0, 0].text(0.05, 0.022, "mất ổn định", color=CR, fontsize=9)
    ax[0, 0].set(xlabel="tốc độ nuôi dưỡng $g_{in}$ (mg/dL/phút)", ylabel="max Re λ (1/phút)", ylim=(-0.04, 0.03),
                 title="(a) Ổn định tại từng điểm làm việc, $\\tau_m$ = 10 phút")
    ax[0, 0].legend(fontsize=8, loc="lower left")
    ax[0, 1].axhline(70, color=CR, ls="--", lw=0.9); ax[0, 1].text(0.3, 73, "ngưỡng 70 mg/dL", color=CR, fontsize=8)
    ax[0, 1].axhline(140, color=CO, ls="--", lw=0.8)
    ax[0, 1].set(xlabel="$g_{in}$ (mg/dL/phút)", ylabel="$C_G^*$ (mg/dL)", title="(b) Glucose cân bằng của hệ kín (an toàn tĩnh)", ylim=(0, 160))
    ax[0, 1].legend(fontsize=8, loc="lower right")
    R["operating_points"] = op
    # (c) độ nhạy tĩnh
    kk = np.linspace(0, 1.0, 200)
    S = [1 / (C["a11"] * (1 + gc.loop_gain(C, x / 100))) for x in kk]
    ax[1, 0].plot(kk, S, color=CB, lw=2, label="lý thuyết $1/(a_{11}(1+R_k))$")
    sims = []
    for x in [0.0, 0.1, 0.3, 0.6, 1.0]:
        c = gc.controller_params(140.0, ur, 50.0, x)
        G1, _ = gc.equilibrium_closed(gin, p, c); G2, _ = gc.equilibrium_closed(gin - 0.01, p, c)
        sims.append((G1 - G2) / 100 / 0.01)
    ax[1, 0].plot([0.0, 0.1, 0.3, 0.6, 1.0], sims, "o", color=CR, mfc="white", label="sai phân hữu hạn của $C_G^*$")
    ax[1, 0].set(xlabel="$\\hat k$", ylabel="$dC_G^*/dg_{in}$ (phút)", title="(c) Độ nhạy tĩnh tại điểm thiết kế $g_{in}=2$")
    ax[1, 0].legend()
    R["sensitivity"] = dict(k0=float(S[0]), k03=float(1 / (C["a11"] * (1 + gc.loop_gain(C, 0.003)))), fd=[float(v) for v in sims])
    # (d) P so với PI khi nuôi dưỡng giảm 10%
    prof = [(0.0, gin), (12 * 60.0, 1.8)]; T = 48 * 60
    dist = {}
    for lab, kh, col, ls in [("insulin nền cố định", 0.0, CK, ":"), ("P, $\\hat k$=0.3", 0.3, CB, "-")]:
        c = gc.controller_params(140.0, ur, 50.0, kh)
        t, G, I, U = gc.run_cl(p, c, tI, tG, 10.0, T=T, gin_profile=prof, G0=Gr, I0=Ir, dt=0.05, store_dt=1.0)
        ax[1, 1].plot(t / 60, G / 100, color=col, ls=ls, lw=1.7, label=lab); dist[lab] = float(G[-1] / 100)
    t, G, I, U = gc.simulate_pi(p, Gr, ur, 0.3 / 100, 0.003 / 100, 50.0, tI, tG, 10.0, 0.05, T, Gr, Ir,
                                np.array([x[0] for x in prof]), np.array([100 * x[1] for x in prof]), 20)
    ax[1, 1].plot(t / 60, G / 100, color=CP, lw=1.7, label="PI, $\\hat k_p$=0.3, $\\hat k_i$=0.003"); dist["PI"] = float(G[-1] / 100)
    ax[1, 1].axhline(140, color=CO, ls="--", lw=0.8); ax[1, 1].axvline(12, color=CGR, lw=0.7)
    ax[1, 1].text(12.5, 128, "$g_{in}$: 2 → 1,8", fontsize=8)
    ax[1, 1].set(xlabel="t (giờ)", ylabel="$C_G$ (mg/dL)", title="(d) Nuôi dưỡng giảm 10%: P còn sai số tĩnh, PI xoá sai số")
    ax[1, 1].legend(fontsize=8, loc="lower left")
    R["disturbance"] = dist
    fig.suptitle("Hình 5. Điểm làm việc, an toàn tĩnh và loại nhiễu (trễ đo 10 phút, $u_{\\max}$ = 50 mU/phút)", y=1.01)
    fig.tight_layout(); save(fig, "figC5_disturbance")


# ------------------------------------------------------------------ Hình C6: dải an toàn & chu trình lớn
def fig_safety():
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    gmin = 1.8
    c = gc.controller_params(140.0, ur, 20.0, 0.02)
    Sm, Sp = gc.bound_iteration(p, c, gmin, gin, n=40)
    n = np.arange(len(Sm))
    ax[0].plot(n, Sp / 100, "v-", color=CR, ms=4, label="$G_n^+$ (chặn trên)")
    ax[0].plot(n, Sm / 100, "^-", color=CB, ms=4, label="$G_n^-$ (chặn dưới)")
    rng = np.random.default_rng(1)
    env_lo, env_hi = [], []
    for tau in [(5, 20, 10), (15, 50, 45), (20, 60, 90)]:
        sched = [(0.0, gin)] + [(float(j * 120), float(rng.uniform(gmin, gin))) for j in range(1, 120)]
        t, G, I, U = gc.run_cl(p, c, *tau, T=10 * 24 * 60, gin_profile=sched, G0=100 * 250.0, I0=60.0, dt=0.1, store_dt=1.0)
        wv = t > 4 * 24 * 60; env_lo.append(G[wv].min() / 100); env_hi.append(G[wv].max() / 100)
    ax[0].axhspan(min(env_lo), max(env_hi), color="#2a9d8f", alpha=0.25, label="dải mô phỏng (3 bộ độ trễ, lịch ngẫu nhiên)")
    ax[0].set(ylim=(0, 260)); ax[0].text(1.0, 240, "$G_0^+$ = %.0f (ngoài khung)" % (Sp[0] / 100), fontsize=8, color=CR); ax[0].set(xlabel="bước lặp n", ylabel="$C_G$ (mg/dL)", title=f"(a) Dải bảo đảm khi $g_{{in}}(t)\\in[{gmin},2]$, $\\hat k$=0.02")
    ax[0].legend(fontsize=7.8)
    R["safety"] = dict(band=[float(Sm[-1] / 100), float(Sp[-1] / 100)], sim=[float(min(env_lo)), float(max(env_hi))])
    # (b) chu trình lớn tại τm = 10
    kk = np.linspace(0.2, 1.6, 15)
    for umax, col in [(20.0, CB), (50.0, CR)]:
        a_small, a_big = [], []
        for x in kk:
            cc = gc.controller_params(140.0, ur, umax, x)
            res = []
            for G0, I0 in [(140.2, Ir / 3), (200.0, 30.0)]:
                t, G, I, U = gc.run_cl(p, cc, tI, tG, 10.0, T=8 * 24 * 60, gin_profile=[(0, gin)], G0=100 * G0, I0=3 * I0, dt=0.05, store_dt=0.5)
                wv = t >= 7 * 24 * 60; res.append((G[wv].max() - G[wv].min()) / 100)
            a_small.append(res[0]); a_big.append(res[1])
        ax[1].plot(kk, a_big, "o-", color=col, lw=1.5, label=f"xuất phát xa (200 mg/dL), $u_{{\\max}}$={int(umax)}")
        ax[1].plot(kk, a_small, "s--", color=col, mfc="white", lw=1.0, label=f"xuất phát gần cân bằng, $u_{{\\max}}$={int(umax)}")
    ax[1].axvline(kc(10.0)[0] * 100, color=CK, ls=":", lw=1.2); ax[1].text(kc(10.0)[0] * 100 + 0.02, 70, "$\\hat k_c(10)$", fontsize=9)
    ax[1].set(xlabel="$\\hat k$", ylabel="biên độ $C_G$ tiệm cận (mg/dL)", title="(b) Đa ổn định do bão hoà, $\\tau_m$ = 10 phút")
    ax[1].legend(fontsize=7.4, loc="upper left")
    fig.suptitle("Hình 6. An toàn toàn cục và giới hạn của ổn định địa phương", y=1.03)
    fig.tight_layout(); save(fig, "figC6_safety")


if __name__ == "__main__":
    import sys as _s
    which = _s.argv[1:] or ["chart", "series", "nyquist", "disturbance", "safety"]
    if os.path.exists("ctrl_results.json"): R.update({k: v for k, v in json.load(open("ctrl_results.json")).items() if k not in R})
    for w_ in which: globals()["fig_" + w_]()
    json.dump(R, open("ctrl_results.json", "w"), indent=1, default=float)
    print(json.dumps({k: R.get(k) for k in ["operating_points", "disturbance", "sensitivity"]}, indent=1, default=float))
