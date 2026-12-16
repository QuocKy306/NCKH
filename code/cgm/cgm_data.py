"""cgm_data.py — đọc CGMacros, tách cửa sổ nhịn ăn ban đêm, phân tích dao động ultradian.

Nguồn dữ liệu: CGMacros v1.0.0 (PhysioNet, CC BY-NC-SA 4.0), Gutierrez-Osuna, Kerr, Mortazavi, Das (2025),
doi:10.13026/3z8q-x658. Đặt 45 tệp CGMacros-0xx.csv và bio.csv vào thư mục DATA_DIR.
"""
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(HERE)
_sys.path[:0] = [HERE, ROOT, _os.path.join(ROOT, "co_ban"), _os.path.join(ROOT, "cgm"), _os.path.join(ROOT, "sh")]

import os, glob
import numpy as np
import pandas as pd
from scipy.signal import lombscargle

DATA_DIR = os.environ.get("CGMACROS_DIR", _os.path.join(ROOT, "..", "data", "CGMacros"))


def load_bio():
    bio = pd.read_csv(f"{DATA_DIR}/bio.csv")
    bio.columns = [c.strip() for c in bio.columns]
    bio = bio.rename(columns={"subject": "sid", "A1c PDL (Lab)": "A1c", "Fasting GLU - PDL (Lab)": "FG", "Insulin": "FI"})
    bio["group"] = np.where(bio.A1c < 5.7, "Khỏe mạnh", np.where(bio.A1c <= 6.4, "Tiền ĐTĐ", "ĐTĐ type 2"))
    bio["HOMA_IR"] = bio.FG * bio.FI / 405.0
    return bio[["sid", "Age", "Gender", "BMI", "A1c", "FG", "FI", "HOMA_IR", "group"]]


def load_subject(sid):
    df = pd.read_csv(f"{DATA_DIR}/CGMacros-{sid:03d}.csv", parse_dates=["Timestamp"])
    df = df.rename(columns={"Libre GL": "libre", "Dexcom GL": "dexcom", "Meal Type": "meal"})
    df.columns = [c.strip() for c in df.columns]
    meals = df[df.meal.notna()][["Timestamp", "meal", "Calories", "Carbs", "Protein", "Fat", "Fiber"]].copy()
    return df[["Timestamp", "libre", "dexcom"]], meals


def subjects():
    return sorted(int(os.path.basename(f)[9:12]) for f in glob.glob(f"{DATA_DIR}/CGMacros-0*.csv"))


def night_windows(df, meals, sensor="dexcom", fast_h=3.0, start_h=22, end_h=7, min_len_h=5.0, step_min=5, max_gap_frac=0.1):
    """Cửa sổ nhịn ăn ban đêm của ngày D:
         bắt đầu = max(D + start_h giờ, bữa cuối trong [D 12:00, D+1 03:00] + fast_h),
         kết thúc = min(D+1 + end_h giờ, bữa đầu tiên sau D+1 03:00).
    Giữ cửa sổ dài >= min_len_h giờ, thiếu dữ liệu <= max_gap_frac; lấy mẫu lại mỗi step_min phút."""
    s = df.set_index("Timestamp")[sensor]
    mt = pd.to_datetime(meals.Timestamp).sort_values()
    out = []
    for day in pd.to_datetime(df.Timestamp.dt.normalize().unique()):
        start = day + pd.Timedelta(hours=start_h)
        end = day + pd.Timedelta(days=1, hours=end_h)
        eve = mt[(mt >= day + pd.Timedelta(hours=12)) & (mt <= day + pd.Timedelta(days=1, hours=3))]
        if len(eve):
            start = max(start, eve.max() + pd.Timedelta(hours=fast_h))
        morn = mt[mt > day + pd.Timedelta(days=1, hours=3)]
        if len(morn):
            end = min(end, morn.min())
        if end - start < pd.Timedelta(hours=min_len_h):
            continue
        grid = pd.date_range(start.ceil(f"{step_min}min"), end, freq=f"{step_min}min")
        y = s.reindex(grid)
        if len(grid) < 10 or y.isna().mean() > max_gap_frac:
            continue
        y = y.interpolate(limit_direction="both")
        t = (grid - grid[0]).total_seconds().values / 60.0
        out.append((t, y.values.astype(float), grid[0]))
    return out


PERIODS = np.linspace(60.0, 240.0, 181)        # dải ultradian xét (phút)


def detrend(t, y, deg=2):
    c = np.polyfit(t, y, deg)
    return y - np.polyval(c, t)


def ls_power(t, y):
    w = 2 * np.pi / PERIODS
    yy = y - y.mean()
    p = lombscargle(t, yy, w, normalize=True)
    return p


def ar1_surrogate_pvalue(t, y, n_sur=400, rng=None):
    """Kiểm định: cực đại công suất Lomb–Scargle trong dải có lớn hơn nhiễu đỏ AR(1) cùng tự tương quan?"""
    rng = rng or np.random.default_rng(0)
    yd = detrend(t, y)
    p = ls_power(t, yd); pmax = p.max()
    x = yd - yd.mean()
    phi = np.corrcoef(x[:-1], x[1:])[0, 1]
    phi = min(max(phi, 0.0), 0.995)
    sig = x.std() * np.sqrt(1 - phi ** 2)
    n = len(x); cnt = 0
    for _ in range(n_sur):
        e = rng.normal(0, sig, n); z = np.empty(n); z[0] = rng.normal(0, x.std())
        for i in range(1, n): z[i] = phi * z[i - 1] + e[i]
        zd = detrend(t, z)
        if ls_power(t, zd).max() >= pmax: cnt += 1
    return (cnt + 1) / (n_sur + 1), phi, p


def analyse_window(t, y, rng=None, n_sur=400):
    yd = detrend(t, y)
    pval, phi, p = ar1_surrogate_pvalue(t, y, n_sur=n_sur, rng=rng)
    j = int(np.argmax(p))
    # biên độ: đỉnh–đáy của tín hiệu đã khử xu hướng, làm trơn 15 phút
    k = max(1, int(round(15 / (t[1] - t[0]))))
    sm = np.convolve(yd, np.ones(k) / k, mode="valid")
    return dict(period=PERIODS[j], power=p[j], pval=pval, phi=phi, amp=sm.max() - sm.min(), sd=yd.std(),
                mean=y.mean(), length_h=(t[-1] - t[0]) / 60.0, trend=np.polyfit(t, y, 1)[0] * 60)


from scipy.signal import lfilter


def ar1_batch(phi, sd, n, m, rng):
    """m chuỗi AR(1) dừng độ dài n, độ lệch chuẩn biên sd."""
    e = rng.normal(0, sd * np.sqrt(1 - phi ** 2), (m, n))
    e[:, 0] = rng.normal(0, sd, m)
    return lfilter([1.0], [1.0, -phi], e, axis=1)


def pooled_test(windows, n_sur=300, rng=None):
    """Kiểm định gộp cho một người: phổ Lomb–Scargle trung bình các đêm so với phổ trung bình của nhiễu AR(1)
    cùng tự tương quan và phương sai từng đêm. Trả về chu kỳ đỉnh, công suất, p-value, phổ và băng 95% của nhiễu."""
    rng = rng or np.random.default_rng(1)
    specs, sur = [], np.zeros((n_sur, len(PERIODS)))
    for t, y, _ in windows:
        yd = detrend(t, y); specs.append(ls_power(t, yd))
        x = yd - yd.mean(); phi = float(np.clip(np.corrcoef(x[:-1], x[1:])[0, 1], 0, 0.995))
        Z = ar1_batch(phi, x.std(), len(x), n_sur, rng)
        for i in range(n_sur):
            sur[i] += ls_power(t, detrend(t, Z[i]))
    S = np.mean(specs, axis=0); sur /= len(windows)
    j = int(np.argmax(S))
    # p-value cục bộ tại đỉnh và p-value toàn dải (max over band)
    p_global = (np.sum(sur.max(axis=1) >= S.max()) + 1) / (n_sur + 1)
    excess = S / np.median(sur, axis=0)
    return dict(period=PERIODS[j], power=S[j], p=p_global, spec=S, sur_med=np.median(sur, axis=0),
                sur_q95=np.quantile(sur, 0.95, axis=0), excess_peak_period=PERIODS[int(np.argmax(excess))], excess_max=excess.max())
