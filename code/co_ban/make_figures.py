"""make_figures.py — tạo toàn bộ hình minh hoạ số cho báo cáo.
Chạy: python3 scans.py (một lần, ~5 phút) rồi python3 make_figures.py
"""
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(HERE)
_sys.path[:0] = [HERE, ROOT, _os.path.join(ROOT, "co_ban"), _os.path.join(ROOT, "cgm"), _os.path.join(ROOT, "sh")]

import json, math, os, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm, TwoSlopeNorm
from matplotlib.patches import Rectangle
import gi_model as gm
from gi_model import conc_G, conc_I, gin_from_conc_rate as g2q

FIG = "figs"; os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.labelsize": 10, "legend.fontsize": 8.5, "figure.dpi": 110, "savefig.dpi": 220,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "mathtext.fontset": "dejavusans",
})
CG, CI, CH, CACC, CGREY = "#1f5fa8", "#7b3fa0", "#111111", "#e07b00", "#7f7f7f"
PHYS = dict(xy=(5, 20), width=10, height=30)   # miền sinh lý (τI 5–15, τG 20–50) theo nguồn
RESULTS = {}


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png", bbox_inches="tight")
    fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved", name, flush=True)


def phys_rect(ax):
    ax.add_patch(Rectangle(PHYS["xy"], PHYS["width"], PHYS["height"], fc="#cfe4f7", ec="none", alpha=0.6, zorder=0))


def primary_branch(hc):
    """Nhánh Hopf chính: τG nhỏ nhất tại mỗi τI (sắp theo τI)."""
    by = collections.defaultdict(list)
    for h in hc:
        if h["n"] == 0:
            by[round(h["tauI"], 6)].append(h)
    pts = []
    for tI in sorted(by):
        h = min(by[tI], key=lambda z: z["tauG"])
        pts.append((tI, h["tauG"], h["omega"], h["dir"]))
    return np.array(pts) if pts else np.zeros((0, 4))


p = gm.params_reference()
Gs, Is = gm.equilibrium(0.0, p)
L = gm.linearization(Gs, Is, p)
RESULTS["equilibrium_fasting"] = dict(G_mg=Gs, CG_mgdl=conc_G(Gs), I_mU=Is, CI_mUL=conc_I(Is))
RESULTS["linearization"] = {k: float(v) for k, v in L.items()}
RESULTS["delay_independent_condition"] = dict(P_plus_Q=L["P"] + L["Q"], alpha0=L["alpha0"], holds=bool(L["P"] + L["Q"] < L["alpha0"]))

# ============================================================================
# Hình 1 — các hàm phi tuyến
# ============================================================================
def fig01():
    pv = gm.params_variant("project")
    Gq = np.linspace(0, 30000, 600); Iq = np.linspace(0, 360, 600)
    fig, ax = plt.subplots(2, 2, figsize=(9, 6.2))
    ax = ax.ravel()
    ax[0].plot(conc_G(Gq), [gm.f1(g, p) for g in Gq], color=CG, lw=2)
    ax[0].set(title="(a) $f_1(G)$ — bài tiết insulin", xlabel="$C_G$ (mg/dL)", ylabel="mU/phút")
    ax[1].plot(conc_G(Gq), [gm.f2(g, p) for g in Gq], color=CG, lw=2)
    ax[1].set(title="(b) $f_2(G)$ — sử dụng glucose không phụ thuộc insulin", xlabel="$C_G$ (mg/dL)", ylabel="mg/phút")
    ax[2].plot(conc_I(Iq), [gm.f4(i, p) for i in Iq], color=CI, lw=2, label="tham chiếu (có hệ số thể tích, $k_4$=80)")
    ax[2].plot(conc_I(Iq), [gm.f4(i, pv) for i in Iq], color=CACC, lw=1.6, ls="--", label="đồ án ($k_4$=26.7, không hệ số thể tích)")
    ax[2].set(title="(c) $f_4(I)$ — sử dụng glucose phụ thuộc insulin", xlabel="$C_I$ (mU/L)", ylabel="mg/phút"); ax[2].legend(loc="center right")
    ax[3].plot(conc_I(Iq), [gm.f5(i, p) for i in Iq], color=CI, lw=2, label="tham chiếu ($k_5$=26.7, $h_5$=8.54)")
    ax[3].plot(conc_I(Iq), [gm.f5(i, pv) for i in Iq], color=CACC, lw=1.6, ls="--", label="đồ án ($k_5$=80, $h_5$=5.4)")
    ax[3].set(title="(d) $f_5(I)$ — sản xuất glucose từ gan", xlabel="$C_I$ (mU/L)", ylabel="mg/phút"); ax[3].legend(loc="upper right")
    for a, x, y in [(ax[0], conc_G(Gs), gm.f1(Gs, p)), (ax[1], conc_G(Gs), gm.f2(Gs, p)),
                    (ax[2], conc_I(Is), gm.f4(Is, p)), (ax[3], conc_I(Is), gm.f5(Is, p))]:
        a.plot(x, y, "o", color=CH, ms=5, zorder=5)
        a.annotate("cân bằng nhịn ăn", (x, y), xytext=(8, -14), textcoords="offset points", fontsize=8)
    fig.suptitle("Hình 1. Các hàm Hill của mô hình: tham chiếu Ruschel–Huard (liền) và biến thể đồ án (đứt)", y=1.0)
    fig.tight_layout(); save(fig, "fig01_ham_phi_tuyen")


# ============================================================================
# Hình 2 — cân bằng
# ============================================================================
def fig02():
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    Gq = np.linspace(1, 30000, 800)
    for g, c in zip([0, 0.5, 1.0, 1.5], plt.cm.viridis(np.linspace(0.1, 0.85, 4))):
        H = [gm.H_of_G(x, g2q(g), p) for x in Gq]
        ax[0].plot(conc_G(Gq), H, color=c, lw=1.8, label=f"$g_{{in}}$ = {g} mg/dL/phút")
        Gr, Ir = gm.equilibrium(g2q(g), p)
        ax[0].plot(conc_G(Gr), 0, "o", color=c, ms=6, zorder=5)
    ax[0].axhline(0, color=CH, lw=0.8)
    ax[0].set(title="(a) $H(G)$ giảm nghiêm ngặt → cân bằng duy nhất", xlabel="$C_G$ (mg/dL)", ylabel="$H$ (mg/phút)", xlim=(0, 300), ylim=(-150, 250))
    ax[0].legend(loc="upper right")
    gins = np.linspace(0, 2.0, 81)
    eq = np.array([gm.equilibrium(g2q(g), p) for g in gins])
    ax[1].plot(gins, conc_G(eq[:, 0]), color=CG, lw=2)
    ax[1].set(title="(b) Glucose cân bằng $C_G^*$", xlabel="$g_{in}$ (mg/dL/phút)", ylabel="mg/dL")
    ax[2].plot(gins, conc_I(eq[:, 1]), color=CI, lw=2)
    ax[2].set(title="(c) Insulin cân bằng $C_I^*$", xlabel="$g_{in}$ (mg/dL/phút)", ylabel="mU/L")
    for a in ax[1:]:
        a.axvline(0, color=CGREY, lw=0.6)
    RESULTS["equilibrium_vs_gin"] = {str(round(g, 2)): dict(CG=float(conc_G(x)), CI=float(conc_I(y))) for g, (x, y) in zip(gins[::10], eq[::10])}
    fig.suptitle("Hình 2. Cân bằng dương duy nhất với đầu vào hằng (Định lý 3.2) và sự phụ thuộc vào tốc độ truyền", y=1.03)
    fig.tight_layout(); save(fig, "fig02_can_bang")


# ============================================================================
# Hình 3 — đường Hopf + hoành độ phổ
# ============================================================================
def fig03():
    hc = gm.hopf_curve(L, np.linspace(0, 20, 401), tauG_max=60)
    pb = primary_branch(hc)
    RESULTS["hopf_primary_branch"] = dict(tauI=pb[:, 0].tolist(), tauG=pb[:, 1].tolist(), period_min=(2 * np.pi / pb[:, 2]).tolist())
    RESULTS["hopf_intercepts"] = dict(tauG_at_tauI0=float(pb[0, 1]), tauG_at_tauI5=float(np.interp(5, pb[:, 0], pb[:, 1])),
                                      tauI_at_tauG0=float(pb[-1, 0]), sum_at_tauI0=float(pb[0, 1]), sum_at_tauI5=float(5 + np.interp(5, pb[:, 0], pb[:, 1])))
    tIg = np.linspace(0, 20, 51); tGg = np.linspace(0, 60, 76)
    SA = np.zeros((len(tGg), len(tIg)))
    for a, tG in enumerate(tGg):
        for b, tI in enumerate(tIg):
            SA[a, b] = gm.spectral_abscissa(L, tI, tG)[0]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw=dict(width_ratios=[1.25, 1]))
    vmax = np.nanmax(np.abs(SA))
    norm = TwoSlopeNorm(vmin=-0.02, vcenter=0, vmax=min(vmax, 0.02))
    im = ax[0].pcolormesh(tIg, tGg, SA, cmap="RdBu_r", norm=norm, shading="auto")
    cb = fig.colorbar(im, ax=ax[0], pad=0.02); cb.set_label("max Re λ (1/phút)")
    ax[0].contour(tIg, tGg, SA, levels=[0], colors="white", linewidths=0.8, linestyles=":")
    ax[0].add_patch(Rectangle((5, 20), 10, 30, fc="none", ec="#2b5d8c", lw=1.3, ls="--", zorder=4))
    # các nhánh khác (n>=1)
    other = [h for h in hc if h["n"] >= 1 and h["tauG"] <= 60]
    if other:
        ax[0].plot([h["tauI"] for h in other], [h["tauG"] for h in other], ".", color=CGREY, ms=2, label="nghiệm thuần ảo bậc cao hơn ($n\\geq 1$)")
    ax[0].plot(pb[:, 0], pb[:, 1], color=CH, lw=2.4, label="đường Hopf $\\mathbf{H}$ (giải (3.17)–(3.18))")
    xx = np.linspace(0, 24.7, 10)
    ax[0].plot(xx, 24.7 - xx, "--", color=CACC, lw=1.4, label="$\\tau_I+\\tau_G$ = 24.7 (khẳng định của đồ án)")
    ax[0].plot(5, 20, "*", color="#ffd400", mec=CH, ms=14, label="(5, 20): cấu hình nguồn")
    ax[0].text(13.5, 44, "miền sinh lý", fontsize=8, color="#2b5d8c")
    ax[0].text(2, 4, "cân bằng ổn định\n(dao động tắt dần)", fontsize=8.5)
    ax[0].text(9, 30, "cân bằng mất ổn định\n→ dao động ultradian", fontsize=8.5, color="white")
    ax[0].set(title="(a) Mặt phẳng độ trễ: hoành độ phổ và đường Hopf", xlabel="$\\tau_I$ (phút)", ylabel="$\\tau_G$ (phút)", xlim=(0, 20), ylim=(0, 60))
    ax[0].legend(loc="upper right", framealpha=0.95)
    ax[0].grid(False)
    ax[1].plot(pb[:, 0], pb[:, 0] + pb[:, 1], color=CH, lw=2, label="$\\tau_I+\\tau_G$ trên $\\mathbf{H}$")
    ax[1].axhline(24.7, color=CACC, ls="--", lw=1.2, label="24.7 (đồ án)")
    ax[1].set(xlabel="$\\tau_I$ (phút)", ylabel="tổng độ trễ tới hạn (phút)", title="(b) Tổng độ trễ tới hạn không phải hằng số")
    ax2 = ax[1].twinx(); ax2.plot(pb[:, 0], 2 * np.pi / pb[:, 2], color=CI, lw=1.6, ls="-.", label="chu kỳ Hopf $2\\pi/\\omega$")
    ax2.set_ylabel("chu kỳ Hopf (phút)", color=CI); ax2.grid(False); ax2.spines["right"].set_visible(True)
    h1, l1 = ax[1].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, loc="lower left")
    fig.suptitle("Hình 3. Ổn định địa phương của cân bằng nhịn ăn ($G_{in}=0$): đường Hopf tính từ phương trình đặc trưng đầy đủ (3.16)", y=1.02)
    fig.tight_layout(); save(fig, "fig03_duong_hopf")


# ============================================================================
# Hình 4 — chuỗi thời gian nhịn ăn
# ============================================================================
def fig04():
    t, G, I = gm.run(p, 5, 20, T=4320, dt=0.05, store_dt=0.25)
    m = gm.oscillation_metrics(t, G, 2880); RESULTS["fasting_5_20"] = {k: float(v) for k, v in m.items()}
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw=dict(width_ratios=[1.6, 1, 1.1]))
    w = (t >= 2880) & (t <= 2880 + 600)
    th = (t[w] - 2880) / 60
    ax[0].plot(th, conc_G(G[w]), color=CG, lw=2, label="glucose $C_G$")
    axb = ax[0].twinx(); axb.plot(th, conc_I(I[w]), color=CI, lw=2, label="insulin $C_I$"); axb.set_ylabel("$C_I$ (mU/L)", color=CI); axb.grid(False); axb.spines["right"].set_visible(True)
    from scipy.signal import find_peaks
    pk, _ = find_peaks(conc_G(G[w]), prominence=1)
    if len(pk) >= 2:
        x0, x1 = th[pk[0]], th[pk[1]]; y = conc_G(G[w])[pk[0]] + 4
        ax[0].annotate("", (x0, y), (x1, y), arrowprops=dict(arrowstyle="<->", color=CH))
        ax[0].text((x0 + x1) / 2, y + 2.2, f"$T_0$ = {m['period']:.1f} phút ({m['period']/60:.2f} h)", ha="center", fontsize=9)
    ax[0].set(title="(a) Dao động tự duy trì tại $(\\tau_I,\\tau_G)=(5,20)$, $G_{in}=0$", xlabel="t (giờ, sau 48 h quá độ)", ylabel="$C_G$ (mg/dL)", ylim=(60, 110))
    hA, lA = ax[0].get_legend_handles_labels(); hB, lB = axb.get_legend_handles_labels(); ax[0].legend(hA + hB, lA + lB, loc="upper right")
    w2 = t >= 4320 - 3 * m["period"]
    ax[1].plot(conc_G(G[w2]), conc_I(I[w2]), color=CG, lw=1.8)
    ax[1].plot(conc_G(Gs), conc_I(Is), "*", color="#ffd400", mec=CH, ms=13, label="cân bằng (85.7, 23.3)")
    ax[1].set(title="(b) Chu trình giới hạn", xlabel="$C_G$ (mg/dL)", ylabel="$C_I$ (mU/L)"); ax[1].legend(loc="upper left")
    t2, G2, I2 = gm.run(p, 5, 10, T=720, dt=0.05, store_dt=0.25)
    sa_u = gm.spectral_abscissa(L, 5, 20)[0]; sa_s = gm.spectral_abscissa(L, 5, 10)[0]
    RESULTS["spectral_abscissa"] = {"(5,20)": float(sa_u), "(5,10)": float(sa_s)}
    t3, G3, I3 = gm.run(p, 5, 20, T=720, dt=0.05, store_dt=0.25)
    ax[2].plot(t2 / 60, conc_G(G2), color=CGREY, lw=1.8, label=f"(5, 10): max Re λ = {sa_s:+.4f} → tắt dần")
    ax[2].plot(t3 / 60, conc_G(G3), color=CG, lw=1.8, label=f"(5, 20): max Re λ = {sa_u:+.4f} → tự duy trì")
    ax[2].axhline(conc_G(Gs), color=CH, lw=0.8, ls=":")
    ax[2].set(title="(c) Hai phía đường Hopf, cùng lịch sử", xlabel="t (giờ)", ylabel="$C_G$ (mg/dL)"); ax[2].legend(loc="upper right")
    fig.suptitle("Hình 4. Tái lập dao động nhịn ăn của nguồn: chu kỳ 132 phút ≈ 2.2 h, $C_G\\in[73, 95]$ mg/dL", y=1.03)
    fig.tight_layout(); save(fig, "fig04_dao_dong_nhin_an")


# ============================================================================
# Hình 5 — đường Hopf theo Gin hằng
# ============================================================================
def fig05():
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    sets = [np.arange(0, 0.51, 0.1), np.arange(0.6, 1.61, 0.2)]
    titles = ["(a) $g_{in}$ = 0 → 0.5 mg/dL/phút: $\\mathbf{H}$ hạ xuống",
              "(b) $g_{in}$ = 0.6 → 1.6: $\\mathbf{H}$ dâng lên, quét qua miền sinh lý"]
    hop = {}
    for a, gs in enumerate(sets):
        cols = plt.cm.plasma(np.linspace(0.05, 0.85, len(gs)))
        for g, c in zip(gs, cols):
            Gr, Ir = gm.equilibrium(g2q(g), p); Lr = gm.linearization(Gr, Ir, p)
            pb = primary_branch(gm.hopf_curve(Lr, np.linspace(0, 30, 301), tauG_max=70))
            if len(pb):
                ax[a].plot(pb[:, 0], pb[:, 1], color=c, lw=1.8, label=f"{g:.1f}")
                hop[round(float(g), 2)] = dict(tauI_start=float(pb[0, 0]), tauG_at_tauI0=float(pb[0, 1]) if pb[0, 0] < 0.2 else np.nan, tauG_at_tauI5=float(np.interp(5, pb[:, 0], pb[:, 1], left=np.nan, right=np.nan)))
        phys_rect(ax[a]); ax[a].plot(5, 20, "*", color="#ffd400", mec=CH, ms=12)
        ax[a].set(title=titles[a], xlabel="$\\tau_I$ (phút)", ylabel="$\\tau_G$ (phút)", xlim=(0, 20), ylim=(0, 60))
        ax[a].legend(title="$g_{in}$ (mg/dL/phút)", loc="upper right", ncol=2)
    RESULTS["hopf_vs_gin"] = hop
    fig.suptitle("Hình 5. Dịch chuyển của đường Hopf khi tăng tốc độ truyền glucose hằng (tính giải tích từ (3.16))", y=1.02)
    fig.tight_layout(); save(fig, "fig05_hopf_theo_gin")


# ============================================================================
# Hình 6 — độ nhạy với sai khác phiên bản mô hình
# ============================================================================
def fig06():
    names = [("ref", "Tham chiếu Ruschel–Huard"), ("h5_5.4", "$h_5$ = 5.4 (đồ án)"),
             ("f4_novol", "$f_4$ không hệ số thể tích"), ("project", "Đồ án nguyên văn\n($k_4$=26.7, $k_5$=80, $h_5$=5.4)")]
    cols = [CH, CACC, CG, "#c0392b"]
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw=dict(width_ratios=[1, 1.25]))
    rows = []
    for (n, lab), c in zip(names, cols):
        pp = gm.params_variant(n); Gr, Ir = gm.equilibrium(0.0, pp); Lr = gm.linearization(Gr, Ir, pp)
        pb = primary_branch(gm.hopf_curve(Lr, np.linspace(0, 40, 401), tauG_max=120))
        t, G, I = gm.run(pp, 5, 20, T=4320, dt=0.1, store_dt=0.5); m = gm.oscillation_metrics(t, G, 2880)
        osc = m["amp"] > 1.0
        if len(pb):
            ax[0].plot(pb[:, 0], pb[:, 1], color=c, lw=2, label=lab.replace("\n", " "))
            tG5 = float(np.interp(5, pb[:, 0], pb[:, 1], right=np.nan)); tG0 = float(pb[0, 1])
        else:
            tG5 = tG0 = np.nan
        rows.append(dict(name=n, label=lab, CG=conc_G(Gr), CI=conc_I(Ir), tauG0=tG0, tauG5=tG5,
                         period=m["period"] if osc else np.nan, amp=m["amp"] if osc else 0.0, osc=osc, PQ=Lr["P"] + Lr["Q"], a0=Lr["alpha0"]))
    phys_rect(ax[0]); ax[0].plot(5, 20, "*", color="#ffd400", mec=CH, ms=12)
    ax[0].set(title="(a) Đường Hopf nhịn ăn theo từng phiên bản hàm/tham số", xlabel="$\\tau_I$ (phút)", ylabel="$\\tau_G$ (phút)", xlim=(0, 30), ylim=(0, 90))
    ax[0].legend(loc="upper right")
    ax[1].axis("off")
    def fmt(v, d=1):
        return "—" if (v is None or (isinstance(v, float) and not np.isfinite(v))) else f"{v:.{d}f}"
    col_labels = ["$C_G^*$\n(mg/dL)", "$C_I^*$\n(mU/L)", "$\\tau_G$ tới hạn\n($\\tau_I$=0)", "$\\tau_G$ tới hạn\n($\\tau_I$=5)", "chu kỳ tại\n(5,20) (phút)", "biên độ $C_G$\ntại (5,20)"]
    cell = []
    for r in rows:
        cell.append([fmt(r["CG"]), fmt(r["CI"]), fmt(r["tauG0"]), fmt(r["tauG5"]), fmt(r["period"]) if r["osc"] else "không", fmt(r["amp"]) if r["osc"] else "0"])
    tb = ax[1].table(cellText=cell, rowLabels=[r["label"].replace("\n", " ") for r in rows], colLabels=col_labels, loc="center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1.0, 1.9)
    for (i, j), c in tb.get_celld().items():
        if i == 0: c.set_text_props(weight="bold"); c.set_facecolor("#eef2f7")
        if j == -1: c.set_text_props(weight="bold", color=cols[i - 1] if i >= 1 else CH)
    ax[1].set_title("(b) Chỉ số định lượng theo phiên bản (— = không có nghiệm thuần ảo với $\\tau_G\\leq$120)")
    RESULTS["sensitivity_variants"] = [{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items() if k != "label"} for r in rows]
    fig.suptitle("Hình 6. Các sai khác chưa giải quyết của đồ án (Bảng 2.2) làm thay đổi ngưỡng ổn định bao nhiêu?", y=1.02)
    fig.tight_layout(); save(fig, "fig06_do_nhay_phien_ban")


# ============================================================================
# Hình 7 — truyền bật–tắt (tái lập Hình 2.1 b–e)
# ============================================================================
def fig07():
    protos = [
        ("(b) Nhịn ăn, $G_{in}=0$: tuần hoàn", dict()),
        ("(c) Truyền hằng 1.35 mg/dL/phút: tắt dần", dict(gin_const=g2q(1.35))),
        ("(d) Bật–tắt: $G_{max}$=1.35, $T_{in}$=60, $t_{on}$=30 phút: chuẩn tuần hoàn", dict(gmax=g2q(1.35), Tin=60.0, ton=30.0)),
        ("(e) Bật–tắt: $G_{max}$=24.3, $T_{in}$=180, $t_{on}$=5 phút: khoá 1:1", dict(gmax=g2q(24.3), Tin=180.0, ton=5.0)),
    ]
    fig, axs = plt.subplots(2, 2, figsize=(12, 6.4)); axs = axs.ravel()
    out = {}
    for ax, (title, kw) in zip(axs, protos):
        T = 4320; t, G, I = gm.run(p, 5, 20, T=T, dt=0.05, store_dt=0.25, **kw)
        tstart = 0.0 if "gin_const" in kw else T - 600          # (c): xem quá độ từ t=0 như hình nguồn
        w = (t >= tstart) & (t <= tstart + 600); th = (t[w] - tstart) / 60
        if "gmax" in kw:
            s = np.array([gm.s_onoff(x, kw["Tin"], kw["ton"], 100.0) for x in t[w]])
            on = s > 0.5
            # tô nền các khoảng bật
            idx = np.where(np.diff(on.astype(int)) != 0)[0]
            edges = np.concatenate([[0], idx + 1, [len(on)]])
            for i0, i1 in zip(edges[:-1], edges[1:]):
                if on[i0]:
                    ax.axvspan(th[i0], th[min(i1, len(th) - 1)], color="#cfe4f7", alpha=0.7, lw=0)
        elif "gin_const" in kw:
            ax.axvspan(th[0], th[-1], color="#cfe4f7", alpha=0.7, lw=0)
        ax.plot(th, conc_G(G[w]), color=CG, lw=1.8)
        ab = ax.twinx(); ab.plot(th, conc_I(I[w]), color=CI, lw=1.6); ab.set_ylabel("$C_I$ (mU/L)", color=CI); ab.grid(False); ab.spines["right"].set_visible(True)
        ax.set(title=title, xlabel="t (giờ)" + (" — từ lịch sử hằng (90 mg/dL, 20 mU/L)" if "gin_const" in kw else " — sau 62 h quá độ"), ylabel="$C_G$ (mg/dL)", xlim=(0, 10))
        mm = gm.oscillation_metrics(t, G, T - 2000)
        lab = gm.locking_classification(t, G, kw.get("Tin", 132.35), T - 2000)[0] if "gmax" in kw else ("damped" if mm["amp"] < 1 else "periodic")
        out[title[:3]] = dict(max=float(mm["max"]), min=float(mm["min"]), period=float(mm["period"]), label=lab)
        ax.text(0.02, 0.04, f"max {mm['max']:.0f} / min {mm['min']:.0f} mg/dL", transform=ax.transAxes, fontsize=8, bbox=dict(fc="white", ec="none", alpha=0.8))
    RESULTS["onoff_protocols"] = out
    fig.suptitle("Hình 7. Đáp ứng với các giao thức truyền glucose (nền xanh = pha bật). Mô phỏng của nhóm, $(\\tau_I,\\tau_G)=(5,20)$", y=1.02)
    fig.tight_layout(); save(fig, "fig07_giao_thuc_bat_tat")


# ============================================================================
# Hình 8, 9, 10, 11c — từ scan_cache.npz
# ============================================================================
LAB_COLORS = {0: "#ffffff", 1: "#2a9d8f", 2: "#e9c46a", 3: "#8d99ae"}
LAB_NAMES = {0: "tắt dần", 1: "khoá (tuần hoàn, chu kỳ $T_{in}$)", 2: "chu kỳ đôi", 3: "chuẩn tuần hoàn / không khoá"}


def class_cmap(lab, pk):
    """mã màu: khoá p=1,2,3 các sắc xanh; chu kỳ đôi vàng; quasi xám."""
    Z = np.zeros(lab.shape)
    Z[(lab == 1) & (pk == 1)] = 1; Z[(lab == 1) & (pk == 2)] = 2; Z[(lab == 1) & (pk >= 3)] = 3
    Z[lab == 2] = 4; Z[lab == 3] = 5; Z[lab == 0] = 0
    cmap = ListedColormap(["#ffffff", "#1b7f5c", "#4fb286", "#a8dcc0", "#e9c46a", "#b9c0cc"])
    norm = BoundaryNorm(np.arange(-0.5, 6.5, 1), cmap.N)
    labels = ["tắt dần", "khoá 1:1 (1 đỉnh / $T_{in}$)", "khoá 2:1 (2 đỉnh / $T_{in}$)", "khoá ≥3:1", "chu kỳ đôi", "chuẩn tuần hoàn (torus)"]
    return Z, cmap, norm, labels


def fig08(D):
    Tin, Gm, mx, lab, pk = D["B_Tin"], D["B_Gmax"], D["B_max"], D["B_lab"], D["B_p"]
    T0 = RESULTS["fasting_5_20"]["period"]
    fig, ax = plt.subplots(2, 1, figsize=(12, 7.6), sharex=True)
    im = ax[0].pcolormesh(Tin, Gm, mx, cmap="Blues_r", shading="auto", vmin=95, vmax=140)
    cb = fig.colorbar(im, ax=ax[0], pad=0.01); cb.set_label("max $C_G$ (mg/dL)")
    Z, cmap, norm, labels = class_cmap(lab, pk)
    ax[0].contour(Tin, Gm, (lab == 1).astype(float), levels=[0.5], colors="#e63946", linewidths=1.2)
    ax[0].plot(60, 1.35, "s", mfc="none", mec="#2ecc40", mew=2, ms=10, label="Hình 7(d): (60, 1.35)")
    ax[0].legend(loc="upper right")
    ax[0].set(title="(a) Glucose cực đại theo chu kỳ và cường độ truyền (viền đỏ = ranh giới miền khoá tần số)", ylabel="$G_{max}$ (mg/dL/phút)")
    im2 = ax[1].pcolormesh(Tin, Gm, Z, cmap=cmap, norm=norm, shading="auto")
    cb2 = fig.colorbar(im2, ax=ax[1], pad=0.01, ticks=range(6)); cb2.ax.set_yticklabels(labels, fontsize=8)
    for k in (1, 2, 3):
        for a in ax:
            a.axvline(k * T0, color=CH, ls=":", lw=0.9)
        ax[1].text(k * T0 + 3, 1.42, f"{k}$T_0$", fontsize=9)
    ax[1].set(title="(b) Phân loại đáp ứng bằng bản đồ stroboscope (lấy mẫu mỗi $T_{in}$ sau quá độ)", xlabel="$T_{in}$ (phút)", ylabel="$G_{max}$ (mg/dL/phút)")
    for a in ax:
        a.grid(False)
    # chiều rộng lưỡi 1:1 tại vài mức
    widths = {}
    for g in (0.3, 0.6, 1.0):
        i = int(np.argmin(np.abs(Gm - g))); row = (lab[i] == 1) & (pk[i] == 1)
        if row.any():
            widths[str(g)] = dict(Tin_min=float(Tin[row].min()), Tin_max=float(Tin[row].max()))
    RESULTS["tongue_1to1_width_ref"] = widths
    fig.suptitle("Hình 8. Bản đồ đồng bộ hoá (lưỡi Arnold) với $t_{on}=T_{in}/2$, $(\\tau_I,\\tau_G)=(5,20)$ — mô phỏng của nhóm, lưới 43×30", y=1.01)
    fig.tight_layout(); save(fig, "fig08_ban_do_dong_bo")


def fig09(D):
    ton, Gb, mx, lab, pk = D["C_ton"], D["C_Gbar"], D["C_max"], D["C_lab"], D["C_p"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    im = ax[0].pcolormesh(ton, Gb, mx, cmap="RdBu_r", shading="auto", vmin=100, vmax=220)
    cb = fig.colorbar(im, ax=ax[0], pad=0.02); cb.set_label("max $C_G$ (mg/dL)")
    ax[0].contour(ton, Gb, (lab == 1).astype(float), levels=[0.5], colors=CI, linewidths=1.6)
    ax[0].plot(5, 24.3 * 5 / 180, "D", mfc="none", mec="#ffd400", mew=2, ms=10, label="Hình 7(e): $t_{on}$=5, $\\bar G$=0.675")
    ax[0].legend(loc="lower right"); ax[0].grid(False)
    ax[0].set(title="(a) Cùng liều trung bình $\\bar G$, xung ngắn cho đỉnh glucose cao hơn", xlabel="$t_{on}$ (phút)", ylabel="$\\bar G = G_{max}t_{on}/T_{in}$ (mg/dL/phút)")
    Z, cmap, norm, labels = class_cmap(lab, pk)
    im2 = ax[1].pcolormesh(ton, Gb, Z, cmap=cmap, norm=norm, shading="auto"); ax[1].grid(False)
    cb2 = fig.colorbar(im2, ax=ax[1], pad=0.02, ticks=range(6)); cb2.ax.set_yticklabels(labels, fontsize=8)
    ax[1].set(title="(b) Phân loại đáp ứng (viền tím ở (a) = ranh giới khoá)", xlabel="$t_{on}$ (phút)", ylabel="$\\bar G$ (mg/dL/phút)")
    # ví dụ trong Discussion của nguồn
    ex = {}
    for (gmx, tn) in [(2.4, 30), (1.2, 60)]:
        t, G, I = gm.run(p, 5, 20, T=7200, dt=0.1, gmax=g2q(gmx), Tin=180.0, ton=float(tn), store_dt=0.5)
        ex[f"Gmax={gmx},ton={tn}"] = float(gm.oscillation_metrics(t, G, 5400)["max"])
    RESULTS["same_dose_example_Tin180"] = ex
    fig.suptitle("Hình 9. $T_{in}$ = 180 phút cố định: ảnh hưởng của độ dài xung với liều trung bình như nhau", y=1.03)
    fig.tight_layout(); save(fig, "fig09_Tin180_do_dai_xung")


def fig10(D):
    tI, tG, per, mx, mn, amp = D["A_tI"], D["A_tG"], D["A_period"], D["A_max"], D["A_min"], D["A_amp"]
    mask = amp < 1.0
    pb = np.array(RESULTS["hopf_primary_branch"]["tauI"]), np.array(RESULTS["hopf_primary_branch"]["tauG"])
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.3))
    for a, (Z, ttl, cm, unit, lev) in zip(ax, [(per / 60, "(a) chu kỳ (giờ)", "viridis", "giờ", np.arange(2.0, 4.6, 0.5)),
                                              (mx, "(b) glucose cực đại (mg/dL)", "YlOrRd", "mg/dL", np.arange(90, 111, 5)),
                                              (mn, "(c) glucose cực tiểu (mg/dL)", "YlGnBu_r", "mg/dL", np.arange(30, 81, 10))]):
        Zm = np.ma.array(Z, mask=mask)
        im = a.pcolormesh(tI, tG, Zm, cmap=cm, shading="auto"); fig.colorbar(im, ax=a, pad=0.02).set_label(unit)
        cs = a.contour(tI, tG, Zm, levels=lev, colors="white", linewidths=0.9); a.clabel(cs, fmt="%.1f" if "giờ" in unit else "%.0f", fontsize=8)
        a.plot(pb[0], pb[1], color=CH, lw=2); a.add_patch(Rectangle((5, 20), 10, 30, fc="none", ec="#2b5d8c", lw=1.2, ls="--"))
        a.plot(5, 20, "*", color="#ffd400", mec=CH, ms=12)
        a.text(1, 3, "ổn định", fontsize=9); a.set(title=ttl, xlabel="$\\tau_I$ (phút)", ylabel="$\\tau_G$ (phút)"); a.grid(False)
    RESULTS["delay_plane_period_range_phys_h"] = dict(min=float(np.nanmin(per[(tG >= 20) & (tG <= 50)][:, (tI >= 5) & (tI <= 15)]) / 60),
                                                      max=float(np.nanmax(per[(tG >= 20) & (tG <= 50)][:, (tI >= 5) & (tI <= 15)]) / 60))
    fig.suptitle("Hình 10. Dao động nhịn ăn trong mặt phẳng độ trễ (mô phỏng lưới 21×31, vùng trắng = cân bằng ổn định); đường đen = Hopf giải tích", y=1.03)
    fig.tight_layout(); save(fig, "fig10_mat_phang_do_tre")


def fig11(D):
    names = [("ref", "Khoẻ mạnh (tham chiếu)", CH), ("t2d_secretion", "Giảm tiết insulin ($R_m$×0.5)", CACC),
             ("t2d_resistance", "Kháng insulin ($k_4$×2)", "#c0392b"), ("t2d_both", "Kết hợp ($R_m$×0.6, $k_4$×1.6)", CI)]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4), gridspec_kw=dict(width_ratios=[1, 1.2, 1.1]))
    rows = []
    for n, lab, c in names:
        pp = gm.params_variant(n); Gr, Ir = gm.equilibrium(0.0, pp); Lr = gm.linearization(Gr, Ir, pp)
        pb = primary_branch(gm.hopf_curve(Lr, np.linspace(0, 40, 401), tauG_max=120))
        if len(pb):
            ax[0].plot(pb[:, 0], pb[:, 1], color=c, lw=2, label=lab)
        t, G, I = gm.run(pp, 5, 20, T=4320, dt=0.05, store_dt=0.25); w = t >= 3720
        ax[1].plot((t[w] - 3720) / 60, conc_G(G[w]), color=c, lw=1.7, label=lab)
        m = gm.oscillation_metrics(t, G, 2880)
        rows.append(dict(name=n, CG=float(conc_G(Gr)), CI=float(conc_I(Ir)), tauG5=float(np.interp(5, pb[:, 0], pb[:, 1], right=np.nan)) if len(pb) else np.nan,
                         period=float(m["period"]), amp=float(m["amp"]), max=float(m["max"]), min=float(m["min"])))
    phys_rect(ax[0]); ax[0].plot(5, 20, "*", color="#ffd400", mec=CH, ms=12)
    ax[0].set(title="(a) Đường Hopf dịch chuyển theo bệnh lý", xlabel="$\\tau_I$ (phút)", ylabel="$\\tau_G$ (phút)", xlim=(0, 30), ylim=(0, 90)); ax[0].legend(loc="upper right", fontsize=8)
    ax[1].set(title="(b) Nhịn ăn tại (5, 20)", xlabel="t (giờ)", ylabel="$C_G$ (mg/dL)", ylim=(60, 125)); ax[1].legend(loc="lower center", fontsize=7.5, ncol=2)
    # (c) lưỡi 1:1 theo Tin
    vs, TinD, GmD, labD, pD = list(D["D_variants"]), D["D_Tin"], D["D_Gmax"], D["D_lab"], D["D_p"]
    short = {"ref": "Khoẻ", "t2d_secretion": "Giảm tiết", "t2d_resistance": "Kháng ins.", "t2d_both": "Kết hợp"}
    y = 0; yt, yl = [], []
    width_tab = {}
    for vi, (n, lab, c) in enumerate(names):
        k = vs.index(n)
        no_osc = not (rows[vi]["amp"] > 1.0)
        for gi, g in enumerate(GmD):
            row = labD[k, gi]; pk = pD[k, gi]
            locked1 = (row == 1) & (pk == 1); locked2 = (row == 1) & (pk == 2)
            for arr, alpha in [(locked2, 0.35), (locked1, 1.0)]:
                idx = np.where(arr)[0]
                if len(idx):
                    splits = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
                    for sp in splits:
                        ax[2].barh(y, TinD[sp[-1]] - TinD[sp[0]] + 5, left=TinD[sp[0]] - 2.5, height=0.7, color=c, alpha=alpha, lw=0,
                                   hatch="///" if no_osc else None, edgecolor="white")
            width_tab[f"{n}@Gmax={g}"] = float(np.sum(locked1) * 5.0)
            yt.append(y); yl.append(f"{short[n]} · $G_{{max}}$={g}"); y += 1
        y += 0.6
    ax[2].set_yticks(yt); ax[2].set_yticklabels(yl, fontsize=8); ax[2].invert_yaxis()
    ax[2].text(0.5, -0.3, "gạch chéo: không có dao động nội sinh → đáp ứng cưỡng bức luôn tuần hoàn theo $T_{in}$ (không phải khoá tần số)", transform=ax[2].transAxes,
               ha="center", va="top", fontsize=7.5)
    T0 = RESULTS["fasting_5_20"]["period"]
    ax[2].axvline(T0, color=CH, ls=":", lw=0.9); ax[2].axvline(2 * T0, color=CH, ls=":", lw=0.9)
    ax[2].set(title="(c) Miền khoá 1:1 (đậm) và 2:1 (nhạt) dọc $T_{in}$", xlabel="$T_{in}$ (phút)", xlim=(60, 300))
    RESULTS["t2d_variants"] = rows; RESULTS["tongue_1to1_width_min"] = width_tab
    fig.suptitle("Hình 11. Giả thuyết chẩn đoán: thay đổi tham số theo hướng đái tháo đường type 2 làm dịch chuyển ngưỡng Hopf và miền khoá tần số", y=1.03)
    fig.tight_layout(); save(fig, "fig11_bien_the_T2D")


if __name__ == "__main__":
    import sys
    fig01(); fig02(); fig03(); fig04(); fig05(); fig06(); fig07()
    if os.path.exists("scan_cache.npz"):
        D = np.load("scan_cache.npz", allow_pickle=True)
        fig10(D); fig08(D); fig09(D); fig11(D)
    else:
        print("scan_cache.npz chưa có — bỏ qua Hình 8–11")
    def conv(o):
        if isinstance(o, (np.floating, np.integer)): return o.item()
        if isinstance(o, np.bool_): return bool(o)
        if isinstance(o, np.ndarray): return o.tolist()
        return str(o)
    json.dump(RESULTS, open("results_summary.json", "w"), indent=2, ensure_ascii=False, default=conv)
    print("results_summary.json written")
