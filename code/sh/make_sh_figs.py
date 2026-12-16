"""Hình khoa học cho báo cáo kiểm định trên ShanghaiT2DM (chuẩn tạp chí: Okabe–Ito, dải đường huyết theo đồng thuận quốc tế,
chú thích n, trung vị [IQR], kiểm định thống kê)."""
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(HERE)
_sys.path[:0] = [HERE, ROOT, _os.path.join(ROOT, "co_ban"), _os.path.join(ROOT, "cgm"), _os.path.join(ROOT, "sh")]

import sys, json, pickle, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D
from scipy import stats
import sh_data as sd, sh_model as M

os.makedirs("figs", exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold",
                     "axes.labelsize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "savefig.dpi": 300,
                     "lines.linewidth": 1.2, "pdf.fonttype": 42})
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442", blue="#0072B2", red="#D55E00", purple="#CC79A7", grey="#8C8C8C")
# dải đường huyết theo đồng thuận quốc tế về TIR (Battelino 2019)
RANGES = [(0, 54, "#7A0019"), (54, 70, "#E0453A"), (70, 180, "#2E9E5B"), (180, 250, "#F2C641"), (250, 600, "#E8822A")]
OUT = {}


def panel(ax, letter, x=-0.12, y=1.04):
    t = ax.get_title()
    if t:
        ax.set_title(""); ax.set_title(f"{letter}   {t}" if "\n" not in t else f"{letter}   " + t.replace("\n", "\n      "), loc="left", fontweight="bold")
    else:
        ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    fig.savefig(f"figs/{name}.pdf", bbox_inches="tight"); fig.savefig(f"figs/{name}.png", bbox_inches="tight"); plt.close(fig); print("saved", name)


def med_iqr(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return f"{np.median(x):.1f} [{np.percentile(x, 25):.1f}–{np.percentile(x, 75):.1f}]"


S = sd.load_summary()
V = pd.read_csv("validation_main_T100.csv"); A = pd.read_csv("validation_anchored_noleak.csv"); T = pd.read_csv("titration.csv")
TR = json.load(open("traces.json"))
J = V.merge(A, on="session", suffixes=("", "_a")).merge(T[["session", "dTDD"]], on="session")

# ------------------------------------------------------------------ hiệu chỉnh: bảng tham số
S["h_ins"] = [M.solve_h(a, b, r) for a, b, r in zip(S.FG, S.PG2, S.PI2 / S.FI)]
S["h_cp"] = [M.solve_h(a, b, r) for a, b, r in zip(S.FG, S.PG2, S.PCP2 / S.FCP)]
cal = []
for _, r in S.iterrows():
    p, info = M.calibrate(r, "INS2")
    if p is not None:
        cal.append(dict(session=r.session, Rm=info["Rm"], k4=info["k4"], h=info["h1"], hba1c=r.HbA1c, FG=r.FG, PG2=r.PG2, FI=r.FI, PI2=r.PI2, tx=r.insulin_tx, fcp=r.FCP))
C = pd.DataFrame(cal)


# ------------------------------------------------------------------ Hình 1: sơ đồ chọn mẫu
def fig_flow():
    n_all = len(S); n_pat = S.session.str.slice(0, 4).nunique()
    n4 = S.dropna(subset=["FG", "PG2", "FI", "PI2"]).shape[0]; n_hins = int(S.h_ins.notna().sum())
    n_cp = S.dropna(subset=["FCP", "PCP2", "FG", "PG2"]).shape[0]; n_hcp = int(S.h_cp.notna().sum())
    n_ins2 = len(C)
    n_pump = len(V)
    nv = {k: int(V[f"rmse_{k}_noins"].notna().sum()) for k in ["REF", "INS1", "INS2", "CP2"]}
    fig, ax = plt.subplots(figsize=(7.1, 4.3)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 62)
    def box(x, y, w, h, txt, fc="#F4F6F8", ec="#33415C"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.6)
    def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#33415C"))
    box(33, 53, 34, 7, f"ShanghaiT2DM (Zhao và cộng sự, 2023)\n{n_pat} người bệnh ĐTĐ type 2 nội trú, {n_all} lượt CGM", fc="#E8EEF7")
    arr(50, 53, 22, 46); arr(50, 53, 78, 46)
    box(2, 37, 40, 8.5, f"Nhánh A — Hiệu chỉnh mô hình\nglucose + insulin đói và 2 giờ: {n4} lượt\nđộ dốc tiết khả thi: {n_hins} lượt", fc="#EAF6EF", ec=OI["green"])
    box(58, 37, 40, 8.5, f"Nhánh B — Kiểm định ngoài mẫu\nlượt có bơm insulin (CSII): {n_pump}\nnửa đầu: khớp · nửa sau: đánh giá", fc="#FDF2E6", ec=OI["orange"])
    arr(22, 37, 22, 30.5); arr(78, 37, 78, 30.5)
    box(2, 18, 40, 12, f"Hiệu chỉnh đầy đủ (INS2): {n_ins2} lượt\n(loại khi cân bằng mô ngoài miền hàm)\n\nKiểm tra độc lập bằng C-peptide:\n{n_cp} lượt có cặp C-peptide, {n_hcp} khả thi", fc="#EAF6EF", ec=OI["green"])
    box(58, 18, 40, 12, f"Số lượt đánh giá theo cách hiệu chỉnh\nREF (tham số gốc): {nv['REF']}\nINS1 (chỉ lúc đói): {nv['INS1']}\nINS2 (đói + 2 giờ, insulin): {nv['INS2']}\nCP2 (đói + 2 giờ, C-peptide): {nv['CP2']}", fc="#FDF2E6", ec=OI["orange"])
    box(58, 3, 40, 10.5, "So sánh: hằng số · hồ sơ theo giờ trong ngày ·\nmô hình không/có insulin ngoại sinh (φ khớp) ·\ninsulin neo lâm sàng (hệ số nhạy = 1500/TDD)", fc="#FFFFFF", ec=OI["orange"])
    arr(78, 18, 78, 13.5)
    box(2, 3, 40, 10.5, "Đầu ra: đường cong tiết insulin, độ dốc,\nđộ nhạy mô; liên hệ với HbA1c, C-peptide\nvà trạng thái điều trị insulin", fc="#FFFFFF", ec=OI["green"])
    arr(22, 18, 22, 13.5)
    OUT["flow"] = dict(n_pat=n_pat, n_sessions=n_all, n4=n4, n_hins=n_hins, n_ins2=n_ins2, n_cp=n_cp, n_hcp=n_hcp, n_pump=n_pump, **nv)
    save(fig, "figS1_flow")


# ------------------------------------------------------------------ Hình 2: hiệu chỉnh tiết insulin
def fig_calibration():
    fig = plt.figure(figsize=(7.1, 6.6)); gs = fig.add_gridspec(2, 3, width_ratios=[1.3, 1, 1], hspace=0.55, wspace=0.62)
    ax = fig.add_subplot(gs[:, 0])
    cm = plt.get_cmap("viridis"); norm = matplotlib.colors.Normalize(6, 12)
    K = M.K_SECR
    C["S200"] = [r.FI * (200 ** r.h / (200 ** r.h + K ** r.h)) / (r.FG ** r.h / (r.FG ** r.h + K ** r.h)) for _, r in C.iterrows()]
    for _, r in C.iterrows():
        Gq = np.linspace(0.85 * r.FG, 1.15 * r.PG2, 80); h = r.h
        Iq = r.FI * (Gq ** h / (Gq ** h + K ** h)) / (r.FG ** h / (r.FG ** h + K ** h))
        col = cm(norm(r.hba1c)) if np.isfinite(r.hba1c) else "grey"
        ax.plot(Gq, Iq, color=col, lw=0.8, alpha=0.8)
        ax.plot(r.FG, r.FI, "o", ms=3.2, color=col, mec="k", mew=0.3, zorder=3); ax.plot(r.PG2, r.PI2, "^", ms=3.8, color=col, mec="k", mew=0.3, zorder=3)
    pref = M.calibrate(S.iloc[0], "REF")[0]; Gq = np.linspace(60, 420, 200)
    Iref = np.array([M.f1(100 * g, pref) / pref[M.PIDX["d"]] / 3 for g in Gq])
    ax.plot(Gq, Iref, "--", color="k", lw=1.6, label="tham số gốc (h₁ = 2)")
    ax.set(yscale="log", xlabel="glucose huyết tương (mg/dL)", ylabel="insulin huyết tương (µU/mL)", xlim=(60, 420), ylim=(1.5, 400))
    ax.set_title("Đường cong tiết\ninsulin cá nhân (n = %d)" % len(C))
    ax.plot([], [], "o", color="grey", mec="k", mew=0.3, label="lúc đói"); ax.plot([], [], "^", color="grey", mec="k", mew=0.3, label="2 giờ sau ăn")
    ax.legend(loc="lower right", frameon=False)
    cax = ax.inset_axes([0.06, 0.93, 0.42, 0.025]); cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cm), cax=cax, orientation="horizontal")
    cb.set_label("HbA1c (%)", fontsize=7, labelpad=1); cb.ax.tick_params(labelsize=6.5)
    panel(ax, "A", -0.2)
    # B
    ax = fig.add_subplot(gs[0, 1]); both = S.dropna(subset=["h_ins", "h_cp"])
    txt = []
    for tx, mk, col, lab in [(False, "o", OI["blue"], "không dùng insulin"), (True, "s", OI["red"], "đang dùng insulin")]:
        q = both[both.insulin_tx == tx]; rho, p = stats.spearmanr(q.h_ins, q.h_cp)
        ax.scatter(q.h_cp, q.h_ins, s=16, marker=mk, color=col, edgecolor="k", lw=0.3, alpha=0.85, label=lab)
        txt.append(f"{'○' if not tx else '□'} ρ = {rho:.2f}, p = {p:.3f}, n = {len(q)}")
        OUT[f"hcmp_{int(tx)}"] = dict(rho=rho, p=p, n=len(q), ratio=float((q.h_ins / q.h_cp).median()))
    lim = [0, 9]; ax.plot(lim, lim, color="k", lw=0.8, ls=":")
    ax.set(xlim=lim, ylim=lim, xlabel="độ dốc tiết từ C-peptide", ylabel="độ dốc tiết từ insulin")
    ax.set_title("Kiểm tra độc lập\nbằng C-peptide")
    ax.legend(loc="upper left", frameon=False, fontsize=6.5, handletextpad=0.2)
    ax.text(0.04, 0.80, "\n".join(txt), transform=ax.transAxes, ha="left", va="top", fontsize=6.2)
    panel(ax, "B", -0.3)
    # C
    ax = fig.add_subplot(gs[0, 2])
    data = [both[both.insulin_tx == tx].eval("h_ins / h_cp").values for tx in (False, True)]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color="k"))
    for patch, col in zip(bp["boxes"], [OI["blue"], OI["red"]]): patch.set(facecolor=col, alpha=0.35)
    for i, d in enumerate(data): ax.scatter(np.full(len(d), i + 1) + np.random.default_rng(i).uniform(-0.12, 0.12, len(d)), d, s=8, color="k", alpha=0.6, zorder=3)
    U, pu = stats.mannwhitneyu(*data); OUT["ratio_mwu_p"] = float(pu)
    ax.axhline(1, color="k", lw=0.8, ls=":"); ax.set_xticks([1, 2]); ax.set_xticklabels(["không\ninsulin", "đang\ndùng insulin"])
    ax.set(yscale="log", ylabel="tỷ số độ dốc insulin / C-peptide", ylim=(0.02, 400))
    ax.set_title("Insulin ngoại sinh\nlẫn vào mẫu máu")
    ax.text(0.5, 0.97, f"trung vị {np.median(data[0]):.2f} vs {np.median(data[1]):.2f}\nMann–Whitney p = {pu:.2f}", transform=ax.transAxes, ha="center", va="top", fontsize=6.4)
    panel(ax, "C", -0.3)
    # D: đáp ứng tiết tại 200 mg/dL vs HbA1c
    ax = fig.add_subplot(gs[1, 1]); q = C.dropna(subset=["hba1c"]); rho, p = stats.spearmanr(q.S200, q.hba1c)
    ax.scatter(q.hba1c, q.S200, s=16, color=OI["green"], edgecolor="k", lw=0.3)
    ax.set(yscale="log", xlabel="HbA1c (%)", ylabel="insulin dự báo tại glucose 200\n(µU/mL)", ylim=(3, 3000))
    nout = int((q.S200 > 3000).sum())
    if nout: ax.text(0.03, 0.03, f"{nout} điểm > 3000 không hiển thị", transform=ax.transAxes, fontsize=6)
    ax.set_title("Đáp ứng tiết insulin")
    ax.text(0.97, 0.96, f"ρ = {rho:.2f}, p = {p:.3f}\nn = {len(q)}", transform=ax.transAxes, ha="right", va="top", fontsize=6.6)
    OUT["S200_hba1c"] = dict(rho=rho, p=p, n=len(q)); r2, p2 = stats.spearmanr(q.Rm, q.hba1c); OUT["Rm_hba1c"] = dict(rho=r2, p=p2)
    panel(ax, "D", -0.3)
    # E
    ax = fig.add_subplot(gs[1, 2]); q = C.dropna(subset=["fcp"]); rho, p = stats.spearmanr(q.k4, q.fcp)
    ax.scatter(q.fcp, q.k4, s=16, color=OI["purple"], edgecolor="k", lw=0.3)
    ax.set(xscale="log", yscale="log", xlabel="C-peptide đói (nmol/L)", ylabel="$k_4$ (mU/L), cao = kháng hơn")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title("Kháng insulin ở mô")
    ax.text(0.03, 0.96, f"ρ = {rho:.2f}, p = {p:.3f}\nn = {len(q)}", transform=ax.transAxes, ha="left", va="top", fontsize=6.6)
    OUT["k4_fcp"] = dict(rho=rho, p=p, n=len(q)); panel(ax, "E", -0.3)
    save(fig, "figS2_calibration")


# ------------------------------------------------------------------ Hình 3: một người bệnh
def fig_example(sid="2027_0_20210521"):
    idx = np.array(TR[f"{sid}|idx"]); y = np.array(TR[f"{sid}|cgm"]); N = TR[f"{sid}|N"]; t0 = pd.Timestamp(TR[f"{sid}|t0"])
    d = idx / 1440.0; half = N / 2 / 1440
    fig, ax = plt.subplots(3, 1, figsize=(7.1, 5.4), sharex=True, gridspec_kw=dict(height_ratios=[2.4, 1, 0.8], hspace=0.12))
    for lo, hi, col in RANGES: ax[0].axhspan(lo, hi, color=col, alpha=0.08, lw=0)
    ax[0].axvspan(half, d.max(), color="#000000", alpha=0.04, lw=0)
    ax[0].plot(d, y, ".", ms=2.2, color="k", label="CGM (FreeStyle Libre, 15 phút)")
    p1 = np.array(TR[f"{sid}|INS2_noins"]); ax[0].plot(d, p1, color=OI["blue"], lw=1.0, label="mô hình hiệu chỉnh INS2")
    test = idx > N / 2
    ax[0].plot(d[test], TR[f"{sid}|test_diurnal"], color=OI["orange"], lw=1.0, ls="--", label="cơ sở theo giờ trong ngày")
    ax[0].axvline(half, color="k", lw=0.8)
    ax[0].text(half * 0.5, 385, "nửa đầu: khớp tham số", ha="center", fontsize=7.5); ax[0].text(half + (d.max() - half) / 2, 385, "nửa sau: kiểm định ngoài mẫu", ha="center", fontsize=7.5)
    rv = J.set_index("session").loc[sid]
    ax[0].set(ylabel="glucose (mg/dL)", ylim=(40, 410), title=f"Lượt {sid.split('_')[0]}: ĐTĐ type 2 nội trú, bơm insulin liên tục, {N / 1440:.1f} ngày")
    ax[0].legend(loc="upper right", bbox_to_anchor=(1, 0.93), frameon=True, framealpha=0.9, ncol=3, fontsize=6.8)
    ax[0].text(0.01, 0.04, f"Ngoài mẫu: RMSE mô hình {rv.rmse_INS2_noins:.1f}, cơ sở theo giờ {rv.rmse_diurnal:.1f} mg/dL", transform=ax[0].transAxes, fontsize=7)
    # insulin
    bas = sorted(TR[f"{sid}|basal"]); bol = TR[f"{sid}|bolus"]; sc = TR[f"{sid}|sc"]
    if bas:
        tt = [b[0] / 1440 for b in bas] + [N / 1440]; rr = [b[1] for b in bas] + [bas[-1][1]]
        ax[1].step(tt, rr, where="post", color=OI["blue"], lw=1.1, label="nền (IU/giờ)")
    ax1b = ax[1].twinx(); ax1b.spines["right"].set_visible(True)
    if bol: ax1b.vlines([b[0] / 1440 for b in bol], 0, [b[1] for b in bol], color=OI["red"], lw=1.0); ax1b.plot([b[0] / 1440 for b in bol], [b[1] for b in bol], "v", color=OI["red"], ms=3, label="bolus (IU)")
    if sc: ax1b.plot([s[0] / 1440 for s in sc], [s[1] for s in sc], "D", color=OI["purple"], ms=3, label="tiêm dưới da (IU)")
    ax[1].set_ylabel("nền (IU/giờ)", color=OI["blue"]); ax1b.set_ylabel("bolus (IU)", color=OI["red"]); ax[1].set_ylim(0, None); ax1b.set_ylim(0, None)
    h1, l1 = ax[1].get_legend_handles_labels(); h2, l2 = ax1b.get_legend_handles_labels(); ax[1].legend(h1 + h2, l1 + l2, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False, fontsize=6.8, borderaxespad=0.1)
    ax[1].axvline(half, color="k", lw=0.8)
    meals = TR[f"{sid}|meals"]
    ax[2].bar([m[0] / 1440 for m in meals], [m[1] for m in meals], width=0.05, color=OI["green"])
    ax[2].set(ylabel="carb (g)", xlabel=f"ngày kể từ {t0:%d/%m/%Y %H:%M}"); ax[2].axvline(half, color="k", lw=0.8)
    for a, L in zip(ax, "ABC"): panel(a, L, -0.08, 0.98)
    save(fig, "figS3_example")


# ------------------------------------------------------------------ Hình 4: độ chính xác ngoài mẫu + lưới Clarke
def clarke_zone(ref, pred):
    ref = np.asarray(ref); pred = np.asarray(pred); z = np.full(len(ref), "B", dtype=object)
    A_ = (np.abs(pred - ref) <= 0.2 * ref) | ((ref < 70) & (pred < 70))
    E_ = ((ref <= 70) & (pred >= 180)) | ((ref >= 180) & (pred <= 70))
    C_ = ((ref >= 70) & (ref <= 290) & (pred >= ref + 110)) | ((ref >= 130) & (ref <= 180) & (pred <= 7 / 5 * ref - 182))
    D_ = ((ref >= 240) & (pred >= 70) & (pred <= 180)) | ((ref <= 175 / 3) & (pred <= 180) & (pred >= 70)) | ((ref >= 175 / 3) & (ref <= 70) & (pred >= 6 / 5 * ref))
    z[D_] = "D"; z[C_] = "C"; z[E_] = "E"; z[A_] = "A"
    return z


def draw_clarke(ax):
    k = dict(color="k", lw=0.7)
    ax.plot([0, 400], [0, 400], color="k", lw=0.5, ls=":")
    ax.plot([0, 175 / 3], [70, 70], **k); ax.plot([175 / 3, 400 / 1.2], [70, 400], **k); ax.plot([70, 70], [84, 400], **k)
    ax.plot([0, 70], [180, 180], **k); ax.plot([70, 290], [180, 400], **k); ax.plot([70, 70], [0, 56], **k)
    ax.plot([70, 400], [56, 320], **k); ax.plot([180, 180], [0, 70], **k); ax.plot([180, 400], [70, 70], **k)
    ax.plot([240, 240], [70, 180], **k); ax.plot([240, 400], [180, 180], **k); ax.plot([130, 180], [0, 70], **k)
    for txt, x, y in [("A", 30, 15), ("B", 370, 260), ("B", 280, 370), ("C", 160, 370), ("C", 160, 15), ("D", 30, 140), ("D", 370, 120), ("E", 30, 370), ("E", 370, 15)]:
        ax.text(x, y, txt, fontsize=10, fontweight="bold", color="#555555", ha="center", va="center")
    ax.set(xlim=(0, 400), ylim=(0, 400), aspect="equal")


def fig_accuracy():
    fig = plt.figure(figsize=(7.1, 7.0)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.1], hspace=0.55, wspace=0.55)
    keys = [("const", "hằng số"), ("diurnal", "theo giờ\ntrong ngày"), ("REF_noins", "mô hình,\nkhông insulin"), ("REF_ins", "mô hình,\nφ khớp"), ("anch_REF", "mô hình,\ninsulin neo LS")]
    ax = fig.add_subplot(gs[0, :2])
    cols = [OI["grey"], OI["orange"], OI["blue"], OI["sky"], OI["green"]]
    Jr = J.dropna(subset=["rmse_anch_REF"])
    vals = [Jr[f"rmse_{k}"].values for k, _ in keys]
    for i in range(len(Jr)): ax.plot(range(1, 6), [v[i] for v in vals], color="#C8C8C8", lw=0.5, zorder=1)
    bp = ax.boxplot(vals, widths=0.45, patch_artist=True, showfliers=False, medianprops=dict(color="k", lw=1.3), zorder=2)
    for patch, c in zip(bp["boxes"], cols): patch.set(facecolor=c, alpha=0.55)
    ax.set_xticks(range(1, 6)); ax.set_xticklabels([l for _, l in keys], fontsize=7)
    ax.set(ylabel="RMSE ngoài mẫu (mg/dL)", ylim=(15, 125))
    ax.set_title(f"Sai số dự báo ngoài mẫu (n = {len(Jr)} lượt)")
    tests = []
    for k, _ in keys[2:]:
        d = Jr[f"rmse_{k}"] - Jr.rmse_diurnal; tests.append((k, float(stats.wilcoxon(d).pvalue), int((d < 0).sum())))
    d = Jr.rmse_anch_REF - Jr.rmse_REF_noins; p_an = stats.wilcoxon(d).pvalue
    ax.plot([3, 3, 5, 5], [112, 115, 115, 112], color="k", lw=0.7)
    ax.text(4, 117, f"{int((d < 0).sum())}/{len(d)} lượt tốt hơn · Wilcoxon p = {p_an:.4f}", ha="center", fontsize=6.6)
    for i, v in enumerate(vals): ax.text(i + 1, 18, f"{np.median(v):.1f}", ha="center", fontsize=6.6, color="#333333")
    OUT["acc"] = {k: dict(med=float(np.median(Jr[f"rmse_{k}"])), iqr=med_iqr(Jr[f"rmse_{k}"]), mard=float(np.median(Jr[f"mard_{k}"])), r=float(np.nanmedian(Jr[f"r_{k}"])) if f"r_{k}" in Jr else None) for k, _ in keys}
    OUT["acc_tests_vs_diurnal"] = tests; OUT["anch_vs_noins"] = dict(p=float(p_an), better=int((d < 0).sum()), n=len(d))
    panel(ax, "A")
    # B: vùng Clarke (cột ngang)
    ax = fig.add_subplot(gs[0, 2]); zones = "ABCDE"; zcol = ["#2E9E5B", "#A6D96A", "#F2C641", "#E8822A", "#B2182B"]
    obs_all = np.concatenate([np.array(TR[f"{s}|test_obs"]) for s in Jr.session])
    ks = ["const", "diurnal", "REF_noins", "REF_ins"]; labs = ["hằng số", "theo giờ", "mô hình", "mô hình, φ khớp"]
    zfrac = {}
    for k in ks:
        pr = np.concatenate([np.array(TR[f"{s}|test_{k}"]) for s in Jr.session]); z = clarke_zone(obs_all, pr)
        zfrac[k] = {zz: float(np.mean(z == zz) * 100) for zz in zones}
    left = np.zeros(len(ks))
    for zi, zz in enumerate(zones):
        w = [zfrac[k][zz] for k in ks]; ax.barh(range(len(ks)), w, left=left, color=zcol[zi], label=zz, height=0.62); left += w
    for i, k in enumerate(ks): ax.text(zfrac[k]["A"] / 2, i, f"{zfrac[k]['A']:.0f}", ha="center", va="center", fontsize=6.5, color="white")
    ax.set_yticks(range(len(ks))); ax.set_yticklabels(labs, fontsize=7); ax.invert_yaxis()
    ax.set(xlabel="% điểm kiểm tra", xlim=(0, 100))
    ax.set_title("Vùng lưới Clarke")
    ax.legend(title="vùng", loc="upper center", bbox_to_anchor=(0.45, -0.28), ncol=5, frameon=False, fontsize=6.5, title_fontsize=6.5, handlelength=1, columnspacing=0.8)
    OUT["clarke"] = zfrac; panel(ax, "B")
    # C, D
    colmap = {"A": "#2E9E5B", "B": "#7FBC41", "C": "#F2C641", "D": "#E8822A", "E": "#B2182B"}
    for j, (k, title) in enumerate([("diurnal", "Cơ sở theo giờ"), ("REF_noins", "Mô hình gốc")]):
        ax = fig.add_subplot(gs[1, j]); pr = np.concatenate([np.array(TR[f"{s}|test_{k}"]) for s in Jr.session])
        z = clarke_zone(obs_all, pr)
        ax.scatter(obs_all, pr, s=1.5, c=[colmap[q] for q in z], alpha=0.35, lw=0, rasterized=True); draw_clarke(ax)
        ax.set(xlabel="CGM tham chiếu (mg/dL)", ylabel="dự báo (mg/dL)")
        ax.set_title(title)
        ax.text(395, 25, f"A {np.mean(z == 'A') * 100:.0f}% · B {np.mean(z == 'B') * 100:.0f}%\nC {np.mean(z == 'C') * 100:.1f}% · D {np.mean(z == 'D') * 100:.1f}%", ha="right", fontsize=6.2, bbox=dict(fc="white", ec="none", alpha=0.9, pad=1))
        panel(ax, "CD"[j])
    # E: Bland–Altman TIR
    ax = fig.add_subplot(gs[1, 2])
    for k, col, lab in [("diurnal", OI["orange"], "theo giờ"), ("REF_noins", OI["blue"], "mô hình")]:
        m = (J[f"tir_{k}"] + J.tir_obs) / 2; dd = J[f"tir_{k}"] - J.tir_obs; b = dd.mean(); sdv = dd.std()
        ax.scatter(m, dd, s=12, color=col, edgecolor="k", lw=0.3, alpha=0.85, label=f"{lab}: {b:+.1f} (±{1.96 * sdv:.0f})")
        ax.axhline(b, color=col, lw=0.9); ax.axhline(b + 1.96 * sdv, color=col, lw=0.6, ls="--"); ax.axhline(b - 1.96 * sdv, color=col, lw=0.6, ls="--")
        OUT[f"ba_tir_{k}"] = dict(bias=float(b), loa=float(1.96 * sdv))
    ax.axhline(0, color="k", lw=0.6, ls=":")
    ax.set(xlabel="TIR trung bình (%)", ylabel="TIR dự báo − quan sát (điểm %)", ylim=(-75, 60))
    ax.set_title("Bland–Altman, TIR 70–180")
    ax.legend(title="lệch (giới hạn 95%)", loc="upper left", frameon=False, fontsize=6.2, title_fontsize=6.2)
    panel(ax, "E")
    save(fig, "figS4_accuracy")


# ------------------------------------------------------------------ Hình 5: nhánh insulin
def fig_insulin():
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 3.0), gridspec_kw=dict(wspace=0.62)); ax = axs[0]
    rows = []
    for sch, col in [("REF", OI["blue"]), ("INS1", OI["green"]), ("INS2", OI["purple"]), ("CP2", OI["orange"])]:
        q = J.dropna(subset=[f"phi_{sch}_ins", f"phi_anch_{sch}"])
        rows.append((sch, q[f"phi_{sch}_ins"].values, q[f"phi_anch_{sch}"].values, col))
    for i, (sch, fitv, anch, col) in enumerate(rows):
        x = i * 2.2
        ax.scatter(np.full(len(fitv), x) + np.random.default_rng(i).uniform(-0.25, 0.25, len(fitv)), fitv, s=9, color=col, alpha=0.7, edgecolor="none")
        ax.scatter(np.full(len(anch), x + 1) + np.random.default_rng(i + 9).uniform(-0.25, 0.25, len(anch)), anch, s=9, marker="D", facecolor="white", edgecolor=col)
        ax.plot([x - 0.35, x + 0.35], [np.median(fitv)] * 2, color="k", lw=1.4); ax.plot([x + 0.65, x + 1.35], [np.median(anch)] * 2, color="k", lw=1.4)
        OUT[f"phi_{sch}"] = dict(fit=float(np.median(fitv)), anch=float(np.median(anch)), ratio=float(np.median(anch) / max(np.median(fitv), 1e-9)))
    ax.set_xticks([i * 2.2 + 0.5 for i in range(4)]); ax.set_xticklabels([r[0] for r in rows])
    ax.axhline(1e-4, color="k", lw=0.6, ls=":"); ax.text(7.2, 1.4e-4, "biên dưới (≈ 0)", fontsize=6, ha="right")
    ax.set(yscale="log", ylabel="hệ số tác dụng insulin ngoại sinh φ", title="φ khớp (●) và φ neo\nlâm sàng (◇)")
    panel(ax, "A", -0.3)
    ax = axs[1]; q = J.dropna(subset=["isf_REF_ins"])
    clin = 1500 / q.TDD; modl = q.isf_REF_ins
    ax.scatter(clin, np.maximum(modl, 1e-3), s=14, color=OI["blue"], edgecolor="k", lw=0.3)
    ax.plot([1, 400], [1, 400], color="k", lw=0.7, ls=":"); ax.text(320, 250, "trùng khớp", rotation=40, fontsize=6.5, ha="right")
    ax.set(xscale="log", yscale="log", xlim=(10, 600), ylim=(1e-3, 600), xlabel="hệ số nhạy lâm sàng 1500/TDD\n(mg/dL mỗi IU)", ylabel="hệ số nhạy mô hình suy ra\n(mg/dL mỗi IU)", title="Hệ số nhạy insulin\n(mô hình REF, φ khớp)")
    OUT["isf"] = dict(clin=float(clin.median()), model=float(modl.median()))
    panel(ax, "B", -0.38)
    ax = axs[2]
    ax.scatter(J.dTDD, J.drift, s=14, color=OI["red"], edgecolor="k", lw=0.3); rho, p = stats.spearmanr(J.dTDD, J.drift)
    ax.axhline(0, color="k", lw=0.6, ls=":"); ax.axvline(0, color="k", lw=0.6, ls=":")
    ax.set(xlabel="thay đổi tổng liều insulin\nnửa sau − nửa đầu (IU/ngày)", ylabel="thay đổi glucose trung bình (mg/dL)", title="Chỉnh liều theo phản hồi")
    ax.text(0.97, 0.04, f"ρ = {rho:.2f}, p = {p:.2f}\nn = {len(J)}", transform=ax.transAxes, ha="right", fontsize=6.6)
    OUT["titration"] = dict(rho=float(rho), p=float(p), drift_med=float(J.drift.median()), dTDD_med=float(J.dTDD.median()))
    panel(ax, "C", -0.35)
    save(fig, "figS5_insulin")


if __name__ == "__main__":
    fig_flow(); fig_calibration(); fig_example(); fig_accuracy(); fig_insulin()
    json.dump(OUT, open("sh_results.json", "w"), indent=1, default=float, ensure_ascii=False)
    print(json.dumps(OUT, indent=1, default=float, ensure_ascii=False)[:4000])
