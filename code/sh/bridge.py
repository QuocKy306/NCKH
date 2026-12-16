"""Các phân tích cầu nối lý thuyết – dữ liệu cho chương 'Từ lý thuyết đến dữ liệu'.
(A) bản đồ ổn định: điều kiện P+Q<α0 (định lý ổn định không phụ thuộc trễ) và đường Hopf cho từng người đã hiệu chỉnh;
(B) bác sĩ như bộ điều khiển: độ lợi chỉnh liều theo ngày và tương quan ngây thơ liều–glucose;
(C) tốc độ hồi phục ban đêm: lý thuyết (−max Re λ) so với CGM, nhân rộng trên ShanghaiT2DM;
(D) hình so sánh theo chân trời dự báo từ thí nghiệm mô hình thích nghi."""
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(HERE)
_sys.path[:0] = [HERE, ROOT, _os.path.join(ROOT, "co_ban"), _os.path.join(ROOT, "cgm"), _os.path.join(ROOT, "sh")]
_os.makedirs(_os.path.join(HERE, "figs"), exist_ok=True)

import sys, json, pickle
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import gi_model as gm, sh_data as sd, sh_model as SM
import cgm_data as cd, cgm_model as CM

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.labelsize": 8.5,
                     "legend.fontsize": 7.2, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "pdf.fonttype": 42})
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", blue="#0072B2", red="#D55E00", purple="#CC79A7", grey="#8C8C8C")
OUT = {}
rng = np.random.default_rng(3)


def panel(ax, letter):
    t = ax.get_title(); ax.set_title(""); ax.set_title(f"{letter}   " + t.replace("\n", "\n      "), loc="left", fontweight="bold")


def save(fig, name):
    fig.savefig(f"{HERE}/figs/{name}.pdf", bbox_inches="tight"); fig.savefig(f"{HERE}/figs/{name}.png", bbox_inches="tight"); plt.close(fig); print("saved", name)


def lin_info(p):
    Gs, Is = gm.equilibrium(0.0, p); L = gm.linearization(Gs, Is, p)
    sa, _ = gm.spectral_abscissa(L, 5.0, 20.0)
    hc = gm.hopf_curve(L, list(np.arange(0, 21, 1.0)), tauG_max=400.0)
    pts = [(h["tauI"], h["tauG"]) for h in hc if h["n"] == 0]
    tg5 = min([tg for ti, tg in pts if abs(ti - 5) < 1e-9], default=np.nan)
    return dict(PQ=(L["P"] + L["Q"]) / L["alpha0"], Q=L["Q"] / L["alpha0"], sa=sa, rate=-sa, tg5=tg5, hopf=pts, CG=Gs / 100, CI=Is / 3)


# ------------------------------------------------------------------ (A) bản đồ ổn định
ref = lin_info(gm.params_reference())
rowsA = []
bio = cd.load_bio()
for _, r in bio.iterrows():
    p, info = CM.calibrate(r.FG, r.FI, "A")
    if p is None: continue
    rowsA.append(dict(data="CGMacros", pid=str(r.sid), group=r.group, **lin_info(p)))
S = sd.load_summary(); S["pid"] = S.session.str.slice(0, 4)
cal_sh = {}
for _, r in S.drop_duplicates("pid").iterrows():
    scheme = "CP2" if r.insulin_tx else "INS2"
    p, info = SM.calibrate(r, scheme)
    if p is None:
        p, info = SM.calibrate(r, "INS1"); scheme = "INS1"
    if p is None: continue
    cal_sh[r.session] = (p, scheme)
    rowsA.append(dict(data="ShanghaiT2DM", pid=r.pid, group=scheme, **lin_info(p)))
A = pd.DataFrame(rowsA)
for dname, q in A.groupby("data"):
    OUT[f"A_{dname}"] = dict(n=len(q), frac_thm=float((q.PQ < 1).mean()), n_thm=int((q.PQ < 1).sum()), frac_nohopf=float(q.tg5.isna().mean()),
                             n_hopf_phys=int(((q.tg5 <= 50) & q.tg5.notna()).sum()), frac_stable_520=float((q.sa < 0).mean()),
                             PQ_med=float(q.PQ.median()))
OUT["A_ref"] = dict(PQ=ref["PQ"], tg5=ref["tg5"])
print(json.dumps({k: v for k, v in OUT.items() if k.startswith("A_")}, indent=1, default=float))

fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.2), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.35))
a = ax[0]
for i, (dname, col) in enumerate([("CGMacros", OI["blue"]), ("ShanghaiT2DM", OI["red"])]):
    q = A[A.data == dname]
    a.scatter(q.PQ, i + rng.uniform(-0.18, 0.18, len(q)), s=14, color=col, edgecolor="k", lw=0.3, alpha=0.85)
    a.text(1.4e3, i + 0.32, f"{int((q.PQ < 1).sum())}/{len(q)} thỏa định lý", fontsize=6.8, ha="right", color=col)
a.scatter([ref["PQ"]], [2], marker="*", s=120, color="k", zorder=4); a.text(ref["PQ"] * 1.4, 2, f"tham số gốc\n(P+Q)/α₀ = {ref['PQ']:.1f}", fontsize=6.6, va="center")
a.axvline(1, color="k", lw=0.9, ls="--"); a.axvspan(1e-4, 1, color=OI["green"], alpha=0.08)
a.text(0.9, 2.45, "ổn định với\nmọi độ trễ", ha="right", fontsize=6.6, color=OI["green"])
a.set(xscale="log", xlim=(1e-3, 2e3), ylim=(-0.6, 2.8), xlabel="(P + Q) / α₀")
a.set_yticks([0, 1, 2]); a.set_yticklabels(["CGMacros", "ShanghaiT2DM", "bài báo gốc"])
a.set_title("Điều kiện của định lý\nổn định không phụ thuộc trễ"); panel(a, "A")
b = ax[1]
b.add_patch(plt.Rectangle((5, 20), 10, 30, fill=True, fc=OI["green"], alpha=0.08, ec=OI["green"], ls="--", lw=0.8))
b.text(15.2, 48, "miền\nsinh lý", fontsize=6.5, color=OI["green"], va="top")
nh = 0
for _, r in A.iterrows():
    if r.hopf:
        pts = sorted(r.hopf); b.scatter([x for x, _ in pts], [y for _, y in pts], s=3, color=(OI["blue"] if r.data == "CGMacros" else OI["red"]), alpha=0.6, lw=0); nh += 1
pts = sorted(ref["hopf"]); b.plot([x for x, _ in pts], [y for _, y in pts], color="k", lw=2, label="tham số gốc")
b.plot(5, 20, "*", color="k", ms=9)
b.scatter([], [], s=8, color=OI["blue"], label="CGMacros"); b.scatter([], [], s=8, color=OI["red"], label="ShanghaiT2DM")
b.set(xlim=(0, 20), ylim=(0, 120), xlabel="τ_I (phút)", ylabel="τ_G (phút)")
b.text(19.5, 112, f"chỉ {nh}/{len(A)} người có đường Hopf\nvới τ_G ≤ 400 phút", ha="right", va="top", fontsize=6.8)
b.legend(loc="center right", frameon=False); b.set_title("Đường Hopf của từng người\n(phía trên đường: dao động)"); panel(b, "B")
save(fig, "figB1_stability_map")
OUT["A_n_hopf"] = nh; OUT["A_n_total"] = len(A)

# ------------------------------------------------------------------ (C) tốc độ hồi phục ban đêm trên ShanghaiT2DM
Dses = pickle.load(open((HERE + "/sessions.pkl"), "rb"))
rowsC = []
for sid, s in Dses.items():
    if sid not in cal_sh: continue
    idx, y, tod0 = s["cgm_idx"], s["cgm"], s["tod0"]
    meal_t = np.array([m[0] for m in s["meals"]])
    phis = []
    for day in range(0, int(s["N"] / 1440) + 1):
        a0 = day * 1440 + ((23 * 60 - tod0) % 1440); b0 = a0 + 7 * 60       # 23:00–06:00
        if np.any((meal_t > a0 - 180) & (meal_t < b0)): continue
        m = (idx >= a0) & (idx <= b0)
        if m.sum() < 25: continue
        t, yy = idx[m].astype(float), y[m]
        r_ = yy - np.polyval(np.polyfit(t, yy, 2), t)
        ph = np.corrcoef(r_[:-1], r_[1:])[0, 1]
        if np.isfinite(ph) and ph > 0: phis.append(ph)
    if len(phis) < 2: continue
    p, scheme = cal_sh[sid]; li = lin_info(p)
    rowsC.append(dict(session=sid, nights=len(phis), obs=-np.log(np.median(phis)) / 15.0, model=li["rate"], scheme=scheme))
Cn = pd.DataFrame(rowsC)
rho, pv = stats.spearmanr(Cn.model, Cn.obs)
OUT["C_shanghai"] = dict(n=len(Cn), rho=rho, p=pv, nights=int(Cn.nights.sum()), model_med=float(Cn.model.median()), obs_med=float(Cn.obs.median()))
# CGMacros (tái dùng kết quả đã có)
Ncg = pd.read_csv((_os.path.join(ROOT, "cgm") + "/night_ultradian.csv")); Ccg = pd.read_csv((_os.path.join(ROOT, "cgm") + "/calibration.csv"))
ph = Ncg[Ncg.sensor == "dexcom"].groupby("sid").phi.median(); obs_cg = (-np.log(ph.clip(upper=0.999)) / 5.0).rename("obs")
jc = Ccg[(Ccg.scheme == "A") & Ccg.ok].set_index("sid").join(obs_cg, how="inner")
r2, p2 = stats.spearmanr(-jc.sa, jc.obs); OUT["C_cgmacros"] = dict(n=len(jc), rho=r2, p=p2)
print("C:", OUT["C_shanghai"], OUT["C_cgmacros"])
fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.0), gridspec_kw=dict(wspace=0.4))
for a, x, yv, col, ttl, n_, r_, p_ in [(ax[0], -jc.sa, jc.obs, OI["blue"], "CGMacros (Dexcom, 5 phút)", len(jc), r2, p2),
                                       (ax[1], Cn.model, Cn.obs, OI["red"], "ShanghaiT2DM (Libre, 15 phút)", len(Cn), rho, pv)]:
    a.scatter(x, yv, s=16, color=col, edgecolor="k", lw=0.3)
    a.set(xscale="log", yscale="log", xlabel="tốc độ hồi phục lý thuyết −max Re λ (1/phút)", ylabel="tốc độ hồi phục đo từ CGM ban đêm (1/phút)")
    for axis in (a.xaxis, a.yaxis):
        axis.set_major_locator(matplotlib.ticker.FixedLocator([0.002, 0.005, 0.01, 0.02, 0.05]))
        axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")); axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_title(ttl); a.text(0.04, 0.95, f"ρ = {r_:.2f}, p = {p_:.3f}\nn = {n_}", transform=a.transAxes, va="top", fontsize=7)
for a, L in zip(ax, "AB"): panel(a, L)
save(fig, "figB2_recovery")

# ------------------------------------------------------------------ (B) bác sĩ như bộ điều khiển: chỉnh liều theo ngày
sys.argv = ["x"]
def delivered(s, N):
    u = np.zeros(N)
    for t, iu in s["bolus"]:
        i = int(round(t))
        if 0 <= i < N: u[i] += iu
    bas = sorted(s["basal"])
    for j, (t, r_) in enumerate(bas):
        a0 = max(int(round(t)), 0); b0 = int(round(bas[j + 1][0])) if j + 1 < len(bas) else N
        if a0 < N: u[a0:min(b0, N)] += r_ / 60.0
    for t, comps in s["sc"]:
        i = int(round(t))
        if 0 <= i < N: u[i] += sum(v for _, v in comps)
    return u
rowsB = []
for sid, s in Dses.items():
    N = s["N"]; u = delivered(s, N)
    if u.sum() < 1: continue
    idx, y, tod0 = s["cgm_idx"], s["cgm"], s["tod0"]
    first = (6 * 60 - tod0) % 1440
    days = []
    for d0 in range(first, N - 1440 + 1, 1440):
        m = (idx >= d0) & (idx < d0 + 1440)
        if m.sum() < 0.8 * 96: continue
        days.append((d0, u[d0:d0 + 1440].sum(), y[m].mean()))
    if len(days) < 4: continue
    for (d0, U0, G0), (d1, U1, G1) in zip(days[:-1], days[1:]):
        if d1 - d0 != 1440: continue
        rowsB.append(dict(session=sid, G_prev=G0, dU=U1 - U0, dG=G1 - G0, U=U1))
B = pd.DataFrame(rowsB)
B["Gc"] = B.G_prev - B.groupby("session").G_prev.transform("mean")
B["dUc"] = B.dU - B.groupby("session").dU.transform("mean"); B["dGc"] = B.dG - B.groupby("session").dG.transform("mean")
def slope(df, x, yv): return float(np.sum(df[x] * df[yv]) / np.sum(df[x] ** 2))
def boot(x, yv, B_=2000):
    ses = B.session.unique(); vals = []
    for _ in range(B_):
        pick = rng.choice(ses, len(ses)); df = pd.concat([B[B.session == s_] for s_ in pick]); vals.append(slope(df, x, yv))
    return np.percentile(vals, [2.5, 97.5])
k_d = slope(B, "Gc", "dUc"); ci_k = boot("Gc", "dUc")
e_naive = slope(B, "dUc", "dGc"); ci_e = boot("dUc", "dGc")
OUT["B"] = dict(n_sessions=int(B.session.nunique()), n_daypairs=len(B), k_d=k_d, k_ci=list(ci_k), naive_effect=e_naive, naive_ci=list(ci_e),
                S_unstable=2.0 / k_d if k_d > 0 else np.nan)
print("B:", OUT["B"])
# phản hồi theo từng liều bolus (đã khử theo bữa)
rowsb = []
for sid, s_ in Dses.items():
    if len(s_["bolus"]) < 8: continue
    idx_, y_ = s_["cgm_idx"], s_["cgm"]
    for t, iu in s_["bolus"]:
        m = (idx_ >= t - 60) & (idx_ <= t)
        if m.sum() >= 2: rowsb.append(dict(session=sid, iu=iu, gpre=y_[m].mean(), meal=int(((s_["tod0"] + t) % 1440) // 60 // 6)))
Bb = pd.DataFrame(rowsb)
Bb["iu_r"] = Bb.iu - Bb.groupby(["session", "meal"]).iu.transform("mean"); Bb["g_r"] = Bb.gpre - Bb.groupby(["session", "meal"]).gpre.transform("mean")
kb = float(np.sum(Bb.g_r * Bb.iu_r) / np.sum(Bb.g_r ** 2))
ses = Bb.session.unique(); bs = []
for _ in range(2000):
    d_ = pd.concat([Bb[Bb.session == s2] for s2 in rng.choice(ses, len(ses))]); bs.append(np.sum(d_.g_r * d_.iu_r) / np.sum(d_.g_r ** 2))
ci_b = np.percentile(bs, [2.5, 97.5]); OUT["B_bolus"] = dict(gain=kb, ci=list(ci_b), n_bolus=len(Bb), n_sessions=int(Bb.session.nunique()), frac_zero_var=float((Bb.groupby("session").iu.std() == 0).mean()))
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.9), gridspec_kw=dict(wspace=0.55))
a = ax[0]; a.scatter(B.Gc, B.dUc, s=10, color=OI["purple"], edgecolor="k", lw=0.25, alpha=0.75)
xx = np.linspace(B.Gc.min(), B.Gc.max(), 10); a.plot(xx, k_d * xx, color="k", lw=1.2)
a.axhline(0, color="k", lw=0.5, ls=":"); a.axvline(0, color="k", lw=0.5, ls=":")
a.set(xlabel="glucose TB hôm trước, lệch\nso với TB của người đó (mg/dL)", ylabel="thay đổi tổng liều hôm sau\n(IU/ngày)")
a.set_title("Chỉnh liều theo ngày")
a.text(0.04, 0.97, f"độ lợi {k_d:+.3f}\n[{ci_k[0]:+.3f}; {ci_k[1]:+.3f}]\nIU/ngày mỗi mg/dL", transform=a.transAxes, va="top", fontsize=6.3)
panel(a, "A")
a = ax[1]; a.scatter(Bb.g_r, Bb.iu_r, s=8, color=OI["blue"], edgecolor="k", lw=0.2, alpha=0.6)
xx = np.linspace(Bb.g_r.min(), Bb.g_r.max(), 10); a.plot(xx, kb * xx, color="k", lw=1.2)
a.axhline(0, color="k", lw=0.5, ls=":"); a.axvline(0, color="k", lw=0.5, ls=":")
a.set(xlabel="glucose 60 phút trước tiêm,\nlệch theo bữa (mg/dL)", ylabel="liều bolus, lệch theo bữa (IU)")
a.set_title("Liều bolus theo glucose")
a.text(0.04, 0.97, f"độ lợi {kb:+.4f}\n[{ci_b[0]:+.4f}; {ci_b[1]:+.4f}]\nIU mỗi mg/dL", transform=a.transAxes, va="top", fontsize=6.3)
panel(a, "B")
a = ax[2]; a.scatter(B.dUc, B.dGc, s=10, color=OI["orange"], edgecolor="k", lw=0.25, alpha=0.75)
xx = np.linspace(B.dUc.min(), B.dUc.max(), 10); a.plot(xx, e_naive * xx, color="k", lw=1.2)
a.axhline(0, color="k", lw=0.5, ls=":"); a.axvline(0, color="k", lw=0.5, ls=":")
a.set(xlabel="thay đổi tổng liều (IU/ngày)", ylabel="thay đổi glucose TB\ncùng ngày (mg/dL)")
a.set_title("Tác dụng liều nhìn từ dữ liệu")
a.text(0.96, 0.97, f"{e_naive:+.2f} mg/dL\nmỗi IU/ngày\n[{ci_e[0]:+.2f}; {ci_e[1]:+.2f}]", transform=a.transAxes, va="top", ha="right", fontsize=6.3)
panel(a, "C")
save(fig, "figB3_titration")

# ------------------------------------------------------------------ (D) chân trời dự báo
R = pd.read_csv((HERE + "/adapt_main_tauX40.csv"))
H = [30, 60, 120]
meths = [("pers", "giữ nguyên giá trị", OI["grey"], "o"), ("arx", "ARX thuần dữ liệu", OI["orange"], "s"),
         ("M0", "mô hình gốc + phần dư", OI["blue"], "^"), ("M1", "mô hình thích nghi + phần dư", OI["sky"], "v"), ("arxM1", "ARX + đặc trưng mô hình", OI["green"], "D")]
def bci(v, B_=3000):
    v = v.dropna().values; m = [np.median(rng.choice(v, len(v))) for _ in range(B_)]; return np.median(v), np.percentile(m, 2.5), np.percentile(m, 97.5)
fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.1), gridspec_kw=dict(wspace=0.38, width_ratios=[1.25, 1]))
a = ax[0]; OUT["D"] = {}
for j, (m_, lab, col, mk) in enumerate(meths):
    vals = [bci(R[f"{m_}_h{h}"]) for h in H]; OUT["D"][m_] = [v[0] for v in vals]
    x = np.array(H) + (j - 2) * 3
    a.errorbar(x, [v[0] for v in vals], yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]], fmt=mk + "-", color=col, ms=4, lw=1, capsize=2, label=lab)
a.set(xticks=H, xlabel="chân trời dự báo (phút)", ylabel="RMSE trung vị ngoài mẫu (mg/dL)")
a.set_title("Dự báo ngắn hạn (n = 35 lượt)"); a.legend(frameon=False, loc="upper left", fontsize=6.6); panel(a, "A")
a = ax[1]
for j, (m_, lab, col) in enumerate([("arxM1", "ARX + mô hình thích nghi", OI["green"]), ("arxM0", "ARX + mô hình gốc", OI["blue"])]):
    vals = [bci(R[f"{m_}_h{h}"] - R[f"arx_h{h}"]) for h in H]
    ps = [stats.wilcoxon((R[f"{m_}_h{h}"] - R[f"arx_h{h}"]).dropna()).pvalue for h in H]
    OUT["D"][f"nested_{m_}"] = dict(diff=[v[0] for v in vals], p=ps)
    x = np.array(H) + (j - 0.5) * 6
    a.errorbar(x, [v[0] for v in vals], yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]], fmt="o", color=col, ms=4, capsize=2, label=lab)
a.axhline(0, color="k", lw=0.7, ls=":")
a.set(xticks=H, xlabel="chân trời dự báo (phút)", ylabel="ΔRMSE so với ARX (mg/dL)")
a.set_title("Thông tin riêng của mô hình toán"); a.legend(frameon=False, loc="lower left", fontsize=6.6); panel(a, "B")
save(fig, "figB4_horizon")
json.dump(OUT, open((HERE + "/bridge_results.json"), "w"), indent=1, default=float, ensure_ascii=False)
