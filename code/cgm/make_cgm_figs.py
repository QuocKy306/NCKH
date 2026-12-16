import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(HERE)
_sys.path[:0] = [HERE, ROOT, _os.path.join(ROOT, "co_ban"), _os.path.join(ROOT, "cgm"), _os.path.join(ROOT, "sh")]

import sys, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import cgm_data as cd, gi_model as gm

os.makedirs("figs", exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "legend.fontsize": 8, "savefig.dpi": 220, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25})
GC = {"Khỏe mạnh": "#2a9d8f", "Tiền ĐTĐ": "#e9a03b", "ĐTĐ type 2": "#c0392b"}
ORDER = ["Khỏe mạnh", "Tiền ĐTĐ", "ĐTĐ type 2"]
OUT = {}


def save(fig, name):
    fig.savefig(f"figs/{name}.pdf", bbox_inches="tight"); fig.savefig(f"figs/{name}.png", bbox_inches="tight"); plt.close(fig); print("saved", name)


bio = cd.load_bio()
P = pd.read_csv("participant_ultradian.csv"); N = pd.read_csv("night_ultradian.csv")
C = pd.read_csv("calibration.csv")
SP = json.load(open("spectra.json")); per = np.array(SP["periods"])
POW = json.load(open("power.json"))
V = pd.read_csv("meal_validation_offset.csv"); TR = json.load(open("meal_traces.json"))
p_ref = gm.params_reference(); Gs, Is = gm.equilibrium(0.0, p_ref)
t, G, I = gm.run(p_ref, 5, 20, T=4320, dt=0.05, store_dt=0.5); mref = gm.oscillation_metrics(t, G, 2880)


# ---------------------------------------------------------------- D1 tổng quan
def fig_overview():
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 3.9), gridspec_kw=dict(width_ratios=[1.7, 1]))
    picks = {"Khỏe mạnh": 21, "Tiền ĐTĐ": 9, "ĐTĐ type 2": 14}
    for k, (g, sid) in enumerate(picks.items()):
        df, meals = cd.load_subject(sid)
        t0 = df.Timestamp.min().normalize() + pd.Timedelta(days=3, hours=6)
        w = (df.Timestamp >= t0) & (df.Timestamp < t0 + pd.Timedelta(hours=48))
        hh = (df.Timestamp[w] - t0).dt.total_seconds() / 3600
        ax[0].plot(hh, df.dexcom[w], color=GC[g], lw=1.3, label=f"{g} (người {sid})")
        mm = meals[(meals.Timestamp >= t0) & (meals.Timestamp < t0 + pd.Timedelta(hours=48))]
        ax[0].plot((mm.Timestamp - t0).dt.total_seconds() / 3600, np.full(len(mm), 45 + 8 * k), "v", color=GC[g], ms=5)
        for tt, yy, st in cd.night_windows(df, meals):
            a = (st - t0).total_seconds() / 3600
            if 0 <= a <= 48: ax[0].axvspan(a, a + tt[-1] / 60, color=GC[g], alpha=0.06)
    ax[0].set(xlabel="giờ (từ 6h sáng ngày thứ 4)", ylabel="Dexcom (mg/dL)", title="(a) Hai ngày dữ liệu; tam giác = bữa ăn, nền = cửa sổ nhịn ăn đêm", ylim=(40, 300))
    ax[0].legend(loc="upper right")
    m = N.groupby(["sid", "sensor"])["mean"].median().unstack().join(bio.set_index("sid"))
    for s, mk in [("dexcom", "o"), ("libre", "s")]:
        for g in ORDER:
            q = m[m.group == g]; ax[1].plot(q.FG, q[s], mk, color=GC[g], mfc="white" if s == "libre" else GC[g], ms=5, alpha=0.85)
    lim = [60, 230]; ax[1].plot(lim, lim, color="k", lw=0.8)
    ax[1].plot([], [], "o", color="gray", label="Dexcom"); ax[1].plot([], [], "s", color="gray", mfc="white", label="Libre")
    OUT["sensor_bias"] = dict(dexcom=float((m.dexcom - m.FG).median()), libre=float((m.libre - m.FG).median()))
    ax[1].text(150, 70, f"Dexcom − xét nghiệm: {OUT['sensor_bias']['dexcom']:+.0f}\nLibre − xét nghiệm: {OUT['sensor_bias']['libre']:+.0f}", fontsize=8)
    ax[1].set(xlim=lim, ylim=lim, xlabel="glucose đói xét nghiệm (mg/dL)", ylabel="trung vị glucose đêm (mg/dL)", title="(b) Lệch hệ thống giữa hai cảm biến")
    ax[1].legend(loc="upper left")
    fig.tight_layout(); save(fig, "figD1_overview")


# ---------------------------------------------------------------- D2 phổ ban đêm
def fig_spectra():
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw=dict(width_ratios=[1.4, 1, 1]))
    Pd = P[P.sensor == "dexcom"]
    for g in ORDER:
        ex = [np.array(SP["spectra"][f"{s}_dexcom"]["spec"]) / np.array(SP["spectra"][f"{s}_dexcom"]["med"]) for s in Pd[Pd.group == g].sid]
        q95 = [np.array(SP["spectra"][f"{s}_dexcom"]["q95"]) / np.array(SP["spectra"][f"{s}_dexcom"]["med"]) for s in Pd[Pd.group == g].sid]
        ax[0].plot(per, np.mean(ex, axis=0), color=GC[g], lw=2, label=g)
        ax[0].plot(per, np.mean(q95, axis=0), color=GC[g], lw=0.9, ls=":")
    ax[0].axhline(1, color="k", lw=0.8)
    ax[0].axvline(mref["period"], color="#1f5fa8", lw=1.5, ls="--"); ax[0].text(mref["period"] + 3, 2.15, "mô hình gốc\n132 phút", fontsize=8, color="#1f5fa8")
    ax[0].set(xlabel="chu kỳ (phút)", ylabel="phổ / trung vị phổ nhiễu AR(1)", title="(a) Phổ đêm trung bình theo nhóm (Dexcom)", ylim=(0.5, 2.6))
    ax[0].plot([], [], color="gray", ls=":", label="ngưỡng 95% nhiễu"); ax[0].legend(loc="upper left")
    for s, mk, lab in [("dexcom", "-", "Dexcom (5 phút)"), ("libre", "--", "Libre (15 phút)")]:
        pv = np.sort(P[P.sensor == s].p.values); ax[1].plot(pv, np.arange(1, len(pv) + 1) / len(pv), mk, color="k", lw=1.6, label=lab)
    ax[1].plot([0, 1], [0, 1], color="gray", lw=0.8, label="phân phối khi không có dao động")
    ax[1].axvline(0.05, color="#c0392b", lw=0.8)
    ax[1].set(xlabel="p-value kiểm định gộp", ylabel="tỷ lệ tích lũy người", title="(b) p-value so với giả thuyết không", xlim=(0, 1), ylim=(0, 1))
    ax[1].legend(loc="lower right")
    for i, g in enumerate(ORDER):
        q = Pd[Pd.group == g]; x = i + np.random.default_rng(i).uniform(-0.15, 0.15, len(q))
        ax[2].scatter(x, q.period, s=22, color=GC[g], edgecolor="k", lw=0.4, zorder=3)
    ax[2].axhspan(132, 252, color="#1f5fa8", alpha=0.08); ax[2].axhline(mref["period"], color="#1f5fa8", ls="--", lw=1.2)
    ax[2].text(1.4, 200, "dải chu kỳ mô hình\n(miền độ trễ sinh lý)", fontsize=7.5, color="#1f5fa8", ha="center")
    ax[2].set_xticks(range(3)); ax[2].set_xticklabels(ORDER)
    ax[2].set(ylabel="chu kỳ đỉnh phổ (phút)", title="(c) Chu kỳ đỉnh từng người", ylim=(50, 250))
    k = int((Pd.p < 0.05).sum()); OUT["dexcom_sig"] = [k, len(Pd)]; OUT["binom_p"] = float(stats.binomtest(k, len(Pd), 0.05).pvalue)
    OUT["libre_sig"] = [int((P[P.sensor == "libre"].p < 0.05).sum()), int((P.sensor == "libre").sum())]
    OUT["edge_frac"] = float(np.mean(Pd.period >= 235))
    fig.tight_layout(); save(fig, "figD2_spectra")


# ---------------------------------------------------------------- D3 độ nhạy
def fig_power():
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    a = np.array(sorted(float(k) for k in POW)); pw = np.array([POW[str(int(x)) if str(int(x)) in POW else str(x)] for x in a])
    ax.plot(a, pw, "o-", color="k", lw=1.8, label="tỷ lệ phát hiện (cấy vào đêm thật)")
    ax.axhline(0.05, color="gray", lw=0.8, ls=":"); ax.axhline(0.8, color="gray", lw=0.8, ls="--")
    cb = C[(C.scheme == "B") & C.ok & (C.group == "Khỏe mạnh")].amp.median()
    for x, lab, col in [(mref["amp"], f"mô hình gốc: {mref['amp']:.0f} mg/dL", "#1f5fa8"), (cb, f"hiệu chỉnh B, người khỏe: {cb:.0f} mg/dL", "#c0392b")]:
        ax.axvline(x, color=col, lw=1.4, ls="--"); ax.text(x - 0.6, 0.08, lab, color=col, fontsize=8, rotation=90, va="bottom", ha="right")
    ax.set(xlabel="biên độ đỉnh–đáy cấy vào (mg/dL), chu kỳ 132 ± 15% phút", ylabel="xác suất p < 0,05", ylim=(0, 1.05), xlim=(-1, cb + 4),
           title="Độ nhạy của kiểm định gộp (12 người Dexcom, 3 lần lặp)")
    ax.legend(loc="upper left")
    OUT["power"] = {str(int(x)): float(y) for x, y in zip(a, pw)}; OUT["amp_ref"] = float(mref["amp"]); OUT["amp_B_healthy"] = float(cb)
    fig.tight_layout(); save(fig, "figD3_power")


# ---------------------------------------------------------------- D4 hiệu chỉnh
def fig_calibration():
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    Iq = np.linspace(0, 60, 400)
    ax[0].plot(Iq, [gm.f5(3 * x, p_ref) for x in Iq], color="k", lw=2, label="$f_5$ (gan), tham số gốc")
    ax[0].axvspan(20, 34, color="#1f5fa8", alpha=0.1); ax[0].text(20.5, 20, "vùng dốc của $f_5$", fontsize=8, color="#1f5fa8")
    ax[0].axvline(Is / 3, color="#1f5fa8", ls="--", lw=1); ax[0].text(Is / 3 + 0.5, 150, "cân bằng\nmô hình gốc", fontsize=7.5, color="#1f5fa8")
    for i, g in enumerate(ORDER):
        q = bio[bio.group == g]; ax[0].plot(q.FI, np.full(len(q), 185 + 7 * i), "|", color=GC[g], ms=10, mew=2, label=f"insulin đói: {g}")
    ax[0].set(xlabel="$C_I$ (mU/L)", ylabel="sản xuất glucose ở gan (mg/phút)", title="(a) Insulin đói thật nằm dưới vùng dốc", ylim=(0, 215))
    ax[0].legend(fontsize=7, loc="center right")
    Nd = N[N.sensor == "dexcom"].groupby("sid").agg(sd=("sd", "median"), phi=("phi", "median"))
    obs = (-np.log(Nd.phi.clip(upper=0.999)) / 5.0).rename("obs")
    for sch, mk, col in [("A", "o", "#2a9d8f"), ("B", "s", "#c0392b")]:
        c = C[(C.scheme == sch) & C.ok].set_index("sid").join(Nd)
        ax[1].scatter(c.amp + np.random.default_rng(3).uniform(0, 0.4, len(c)), 2 * np.sqrt(2) * c.sd, marker=mk, s=22, color=col, edgecolor="k", lw=0.3,
                      label=f"sơ đồ {sch}: dự báo dao động ở {100 * c.osc.mean():.0f}% người")
        j = c.join(obs, how="inner")
        rho, pv = stats.spearmanr(-j.sa, j.obs)
        ax[2].scatter(-j.sa, j.obs, marker=mk, s=22, color=col, edgecolor="k", lw=0.3, label=f"sơ đồ {sch}: ρ = {rho:+.2f} (p = {pv:.3f})")
        OUT[f"recovery_{sch}"] = dict(rho=float(rho), p=float(pv), model_med=float((-j.sa).median()), obs_med=float(j.obs.median()))
        OUT[f"osc_frac_{sch}"] = {g: float(c[c.group == g].osc.mean()) for g in ORDER}
    lim = [0, 45]; ax[1].plot(lim, lim, color="k", lw=0.8)
    ax[1].set(xlim=lim, ylim=(0, 45), xlabel="biên độ dao động đói mô hình dự báo (mg/dL)", ylabel="biên độ tương đương quan sát $2\\sqrt{2}$·SD (mg/dL)",
              title="(b) Dự báo dao động so với quan sát")
    ax[1].legend(fontsize=7.5, loc="upper right")
    ax[2].axline((0.0, 0.0), slope=1, color="k", lw=0.8)
    ax[2].set(xscale="log", yscale="log", xlabel="tốc độ hồi phục mô hình $-\\max\\mathrm{Re}\\,\\lambda$ (1/phút)", ylabel="tốc độ hồi phục quan sát $-\\ln\\varphi/5$ (1/phút)",
              title="(c) Tốc độ hồi phục: mô hình so với CGM")
    ax[2].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout(); save(fig, "figD4_calibration")


# ---------------------------------------------------------------- D5 bữa ăn
def fig_meals():
    fig = plt.figure(figsize=(13, 6.6)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])
    for k, sid in enumerate([21, 14]):
        a = fig.add_subplot(gs[k, :2]); tt = np.array(TR[f"{sid}_t"]); y = np.array(TR[f"{sid}_cgm"]); y[y < 0] = np.nan
        half = TR[f"{sid}_half"]; w = (tt > half) & (tt < half + 72)
        a.plot(tt[w] - half, y[w], color="k", lw=1.2, label="CGM (Dexcom)")
        for name, col, lab in [("A", "#2a9d8f", "mô hình, hiệu chỉnh A"), ("ref", "#1f5fa8", "mô hình, tham số gốc")]:
            if f"{sid}_{name}" in TR:
                a.plot(tt[w] - half, np.array(TR[f"{sid}_{name}"])[w], color=col, lw=1.4, label=lab)
        for mt_, c_ in TR[f"{sid}_meals"]:
            if half <= mt_ < half + 72: a.plot(mt_ - half, 55, "v", color="#e07b00", ms=4 + c_ / 15)
        g = bio.set_index("sid").loc[sid, "group"]; row = V.set_index("sid").loc[sid]
        a.set(ylabel="glucose (mg/dL)", title=f"({'ab'[k]}) Người {sid} ({g}), 72 giờ đầu của nửa kiểm tra: RMSE mô hình A {row.rmse_A:.1f}, hằng số {row.rmse_base:.1f}", ylim=(40, 300))
        if k == 1: a.set_xlabel("giờ")
        a.legend(loc="upper right", fontsize=7.5)
    a = fig.add_subplot(gs[0, 2])
    vals = [V.rmse_base, V.rmse_ref, V.rmse_A.dropna(), V.rmse_B.dropna()]
    a.boxplot(vals, tick_labels=["hằng số", "gốc", "A", "B"], widths=0.55, showfliers=False)
    for i, v in enumerate(vals): a.scatter(np.full(len(v), i + 1) + np.random.default_rng(i).uniform(-0.12, 0.12, len(v)), v, s=8, color="gray", alpha=0.7)
    a.set(ylabel="RMSE nửa kiểm tra (mg/dL)", title="(c) Sai số ngoài mẫu")
    a = fig.add_subplot(gs[1, 2])
    for i, g in enumerate(ORDER):
        q = V[V.group == g]
        a.scatter(np.full(len(q), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(q)), q.r_A, s=20, color=GC[g], edgecolor="k", lw=0.3)
    a.axhline(0, color="k", lw=0.8); a.set_xticks(range(3)); a.set_xticklabels(ORDER)
    a.set(ylabel="tương quan mô hình A – CGM", title="(d) Tương quan ngoài mẫu theo nhóm")
    for v in ["ref", "A", "B"]:
        d = (V[f"rmse_{v}"] - V.rmse_base).dropna()
        OUT[f"meal_{v}"] = dict(rmse_med=float(V[f"rmse_{v}"].median()), r_med=float(V[f"r_{v}"].median()), beats=int((d < 0).sum()), n=int(len(d)),
                                wilcoxon_p=float(stats.wilcoxon(d).pvalue), f_med=float(V[f"f_{v}"].median()), tp_med=float(V[f"tp_{v}"].median()),
                                c_med=float(V[f"c_{v}"].median()), mard_med=float(V[f"mard_{v}"].median()))
    OUT["meal_base"] = float(V.rmse_base.median())
    fig.tight_layout(); save(fig, "figD5_meals")


if __name__ == "__main__":
    fig_overview(); fig_spectra(); fig_power(); fig_calibration(); fig_meals()
    json.dump(OUT, open("cgm_results.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(OUT, indent=1, ensure_ascii=False))
