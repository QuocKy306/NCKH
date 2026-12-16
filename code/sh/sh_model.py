"""sh_model.py — mô hình hai độ trễ (tham số Ruschel–Huard) + ngăn hấp thu insulin dưới da, chạy trên ShanghaiT2DM.

Phương trình:  G' = Gin(t) - f2(G) - f3(G) f4(I) + f5(I(t-τG))
               I' = f1(G(t-τI)) - d I + φ · Ra_ins(t)
Ra_ins(t): tốc độ insulin ngoại sinh xuất hiện trong huyết tương (mU/phút) = tổng các liều tích chập với hạt nhân hấp thu
           hai ngăn  k_T(s) = s/T² · e^{-s/T}  (T = thời gian tới đỉnh), theo loại insulin.
Gin(t):    glucose từ bữa ăn = f · carbs(g)·1000 · k_tp(s).
"""
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(HERE)
_sys.path[:0] = [HERE, ROOT, _os.path.join(ROOT, "co_ban"), _os.path.join(ROOT, "cgm"), _os.path.join(ROOT, "sh")]

import re, math, sys
import numpy as np
from numba import njit
from scipy.optimize import brentq, minimize
import gi_model as gm
from gi_model import PIDX, f1, f2, f3, f4, f5, _hill

TAU_I, TAU_G = 5.0, 20.0
K_SECR = 600.0                        # Vg·k1 (mg/dL) của tham số gốc

# ------------------------------------------------------------------ carbohydrate từ nhật ký ăn
# g carbohydrate / 100 g thực phẩm (đã nấu), theo bảng thành phần thực phẩm chuẩn; luật từ khoá theo thứ tự ưu tiên
CARB_RULES = [
    (r"porridge|congee|rice in soup|gruel", 10), (r"rice noodle", 25), (r"fried rice", 30), (r"\brice\b", 28),
    (r"coarse grain steamed|steamed bread|mantou|steamed bun\b|plain bun", 47), (r"buckwheat bread|whole wheat bread|bread|toast", 50),
    (r"pork bun|vegetable bun|meat bun|bean curd roll|baozi|roll", 35), (r"coarse grain|mixed grain|multigrain", 25),
    (r"noodle|vermicelli|pasta", 25), (r"wonton|dumpling", 22), (r"cereal|oat|oatmeal", 66), (r"biscuit|cracker|cookie", 70),
    (r"cake|pastry|mooncake", 55), (r"sweet potato", 20), (r"potato", 17), (r"taro", 18), (r"yam", 12), (r"\bcorn\b", 19),
    (r"pumpkin", 6), (r"chestnut", 45), (r"lotus root", 15), (r"bean\b|red bean|mung bean", 20),
    (r"soybean milk|soy milk", 3), (r"yogurt|yoghurt", 12), (r"\bmilk\b", 5), (r"beer", 3.6), (r"juice", 10), (r"sugar|honey|candy", 90),
    (r"banana", 23), (r"grape", 17), (r"apple|pear", 13), (r"orange|tangerine|mandarin", 12), (r"peach|plum|apricot", 10),
    (r"grapefruit|pomelo", 9), (r"watermelon|melon", 8), (r"kiwi", 15), (r"dragon fruit|mango|pineapple|cherry|strawberry", 12),
    (r"peanut|walnut|nut|seed", 16), (r"tomato|cucumber|cabbage|lettuce|spinach|vegetable|celery|radish|gourd|eggplant|broccoli|cauliflower|"
                                       r"mushroom|bok choy|daisy|leek|onion|pepper|bean sprout|kelp|seaweed|carrot", 4),
]
DEFAULT_CARB = 3.0                       # món thịt/cá/trứng/đậu phụ và không nhận diện được


def meal_carbs(text):
    """Ước lượng carbohydrate (g) của một bữa từ dòng 'tên món  khối lượng g'. None nếu không có dữ liệu."""
    if not isinstance(text, str) or "not available" in text.lower():
        return None
    total, found = 0.0, False
    for line in re.split(r"[\n;]+", text):
        m = re.match(r"\s*(.*?)\s*(\d+\.?\d*)\s*(g|ml)\b", line.strip(), flags=re.I)
        if not m: continue
        name, w = m.group(1).lower(), float(m.group(2)); found = True
        dens = DEFAULT_CARB
        for pat, v in CARB_RULES:
            if re.search(pat, name): dens = v; break
        total += dens * w / 100.0
    return total if found else None


# ------------------------------------------------------------------ insulin ngoại sinh
T_REGULAR, T_RAPID, T_NPH, T_LONG = 100.0, 55.0, 300.0, None     # phút tới đỉnh; insulin nền dài: phân bố đều 24 h


def parse_sc(text):
    """Trả về list (thành phần, IU): thành phần ∈ {regular, rapid, nph, long}."""
    if not isinstance(text, str): return []
    out = []
    for part in re.split(r";", text):
        m = re.search(r"(.*?),?\s*(\d+\.?\d*)\s*IU", part, flags=re.I)
        if not m: continue
        name, iu = m.group(1).lower(), float(m.group(2))
        if re.search(r"glargine|detemir|degludec|basaglar|lantus|levemir|tresiba", name): out.append(("long", iu))
        elif re.search(r"70/30|30r|m30|mix|premix|50r|25", name):
            frac = 0.5 if re.search(r"50", name) else (0.25 if re.search(r"25", name) else 0.3)
            fast = "rapid" if re.search(r"aspart|lispro|humalog|novorapid|novomix", name) else "regular"
            out += [(fast, frac * iu), ("nph", (1 - frac) * iu)]
        elif re.search(r"aspart|lispro|glulisine|novorapid|humalog", name): out.append(("rapid", iu))
        elif re.search(r"novolin r|humulin r|regular|scilin r|gensulin r|\br\b", name): out.append(("regular", iu))
        elif re.search(r"nph|isophane|novolin n|humulin n", name): out.append(("nph", iu))
        else: out.append(("regular", iu))
    return out


def gamma_kernel(T, n):
    s = np.arange(n, dtype=float)
    return s / T ** 2 * np.exp(-s / T)


def insulin_input(t_min, events_bolus, basal_steps, sc_events, T_reg=T_REGULAR):
    """t_min: lưới phút (0..N-1). Trả về Ra_ins (mU/phút) trước khi nhân φ.
    events_bolus: [(t, IU)] bơm (Novolin R); basal_steps: [(t, IU/h)] bậc thang; sc_events: [(t, [(type, IU)])]."""
    N = len(t_min)
    u = {"regular": np.zeros(N), "rapid": np.zeros(N), "nph": np.zeros(N)}
    long_ra = np.zeros(N)
    for t, iu in events_bolus:
        i = int(round(t))
        if 0 <= i < N and np.isfinite(iu): u["regular"][i] += 1000.0 * iu
    if basal_steps:
        basal_steps = sorted(basal_steps)
        for j, (t, rate) in enumerate(basal_steps):
            a = max(int(round(t)), 0); b = int(round(basal_steps[j + 1][0])) if j + 1 < len(basal_steps) else N
            if np.isfinite(rate) and a < N: u["regular"][a:min(b, N)] += 1000.0 * rate / 60.0
    for t, comps in sc_events:
        i = int(round(t))
        if not (0 <= i < N): continue
        for typ, iu in comps:
            if typ == "long":
                long_ra[i:min(i + 1440, N)] += 1000.0 * iu / 1440.0
            else:
                u[typ][i] += 1000.0 * iu
    ra = long_ra.copy()
    for typ, T in [("regular", T_reg), ("rapid", T_RAPID), ("nph", T_NPH)]:
        if u[typ].any():
            ra += np.convolve(u[typ], gamma_kernel(T, min(N, int(10 * T))))[:N]
    return ra


def meal_input(N, meal_events, f, tp):
    g = np.zeros(N)
    for t, c in meal_events:
        i = int(round(t))
        if 0 <= i < N and c > 0: g[i] += f * c * 1000.0
    return np.convolve(g, gamma_kernel(tp, min(N, int(10 * tp))))[:N]


# ------------------------------------------------------------------ hiệu chỉnh
def _k4_from_balance(p, G, I):
    f4t = (f5(I, p) - f2(G, p)) / f3(G, p)
    U0, Um = p[PIDX["U0"]], p[PIDX["Um"]]
    if not (U0 < f4t < Um): return None
    q = (f4t - U0) / (Um - U0)
    c = 1 / p[PIDX["Vi"]] + 1 / (p[PIDX["E"]] * p[PIDX["ti"]])
    x = (c * I) ** p[PIDX["h4"]]
    return (x * (1 - q) / q) ** (1 / p[PIDX["h4"]])


def solve_h(G0, G2, r):
    if not (G2 > G0 and r > 1): return np.nan
    fn = lambda h: (G2 ** h / (G2 ** h + K_SECR ** h)) / (G0 ** h / (G0 ** h + K_SECR ** h)) - r
    try: return brentq(fn, 0.05, 40.0)
    except ValueError: return np.nan


def calibrate(row, scheme):
    """scheme: 'REF' | 'INS1' (đói) | 'INS2' (đói + 2 giờ, insulin) | 'CP2' (đói + 2 giờ, độ dốc từ C-peptide)."""
    p = gm.params_reference().copy()
    if scheme == "REF": return p, dict(h1=2.0)
    FG, FI = row.FG, row.FI
    if not (np.isfinite(FG) and np.isfinite(FI)): return None, None
    if scheme == "INS1": h = 2.0
    elif scheme == "INS2": h = solve_h(FG, row.PG2, row.PI2 / FI) if np.isfinite(row.PG2) and np.isfinite(row.PI2) else np.nan
    elif scheme == "CP2": h = solve_h(FG, row.PG2, row.PCP2 / row.FCP) if np.isfinite(row.PG2) and np.isfinite(row.PCP2) and np.isfinite(row.FCP) else np.nan
    if not np.isfinite(h): return None, None
    G, I = 100.0 * FG, 3.0 * FI
    p[PIDX["h1"]] = h
    p[PIDX["Rm"]] = p[PIDX["d"]] * I / _hill(G, p[PIDX["Vg"]] * p[PIDX["k1"]], h)
    k4 = _k4_from_balance(p, G, I)
    if k4 is None: return None, None
    p[PIDX["k4"]] = k4
    return p, dict(h1=h, Rm=p[PIDX["Rm"]], k4=k4)


# ------------------------------------------------------------------ mô phỏng
@njit(cache=True)
def simulate_ext(p, tI, tG, dt, gin, ins, phi, G0, I0):
    """gin (mg/phút), ins (mU/phút) trên lưới dt; Heun với giá trị trễ trên lưới."""
    N = len(gin)
    nI = int(round(tI / dt)); nG = int(round(tG / dt)); off = max(nI, nG, 1)
    G = np.empty(N + off + 1); I = np.empty(N + off + 1)
    for j in range(off + 1):
        G[j] = G0; I[j] = I0
    for i in range(off, off + N):
        k = i - off
        Gd = G[i - nI]; Id = I[i - nG]
        Gi = G[i]; Ii = I[i]
        a1, b1 = gm.rhs(Gi, Ii, Gd, Id, gin[k], p)
        b1 += phi * ins[k]
        Gp = Gi + dt * a1; Ip = Ii + dt * b1
        a2, b2 = gm.rhs(Gp, Ip, G[i - nI + 1], I[i - nG + 1], gin[k], p)
        b2 += phi * ins[k]
        Gn = Gi + 0.5 * dt * (a1 + a2); In = Ii + 0.5 * dt * (b1 + b2)
        G[i + 1] = Gn if Gn > 0 else 0.0
        I[i + 1] = In if In > 0 else 0.0
    return G[off:off + N] / 100.0, I[off:off + N] / 3.0


def run(p, meal_events, ins_ra, f, tp, phi, G0_conc, N):
    gin = meal_input(N, meal_events, f, tp)
    G0 = 100.0 * G0_conc
    Gs = G0; I0 = f1(Gs, p) / p[PIDX["d"]]
    return simulate_ext(p, TAU_I, TAU_G, 1.0, gin, ins_ra, phi, G0, I0)


def fit(p, meal_events, ins_ra, cgm_idx, cgm_val, train, N, G0, use_insulin=True):
    """Khớp f, tp (bữa ăn), log10 φ (tác dụng insulin ngoại sinh) và độ lệch cảm biến c (dạng đóng) trên tập huấn luyện."""
    tr = train
    def unpack(z):
        f, tp = z[0], z[1]; phi = 10.0 ** z[2] if use_insulin else 0.0
        return f, tp, phi
    def pred(z):
        f, tp, phi = unpack(z)
        Gc, _ = run(p, meal_events, ins_ra, f, tp, phi, G0, N)
        return Gc[cgm_idx]
    def loss(z):
        f, tp, phi = unpack(z)
        if not (0.02 <= f <= 2.0 and 10 <= tp <= 180): return 1e6
        if use_insulin and not (-4.0 <= z[2] <= 0.5): return 1e6
        y = pred(z)
        if not np.all(np.isfinite(y)): return 1e6
        c = np.mean(cgm_val[tr] - y[tr])
        return float(np.sqrt(np.mean((y[tr] + c - cgm_val[tr]) ** 2)))
    if use_insulin: starts = [(0.5, 50, -1.5), (0.4, 40, -2.5), (0.8, 70, -0.7), (0.3, 30, -3.5)]
    else: starts = [(0.5, 50), (0.3, 30), (1.0, 90)]
    best = None
    for s0 in starts:
        r = minimize(loss, s0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-3, maxiter=400))
        if best is None or r.fun < best.fun: best = r
    z = best.x; y = pred(z); c = float(np.mean(cgm_val[tr] - y[tr])); f, tp, phi = unpack(z)
    return dict(f=f, tp=tp, phi=phi, c=c, rmse_train=best.fun, pred=y + c)


def isf(p, phi, G_conc, T_reg=T_REGULAR, hours=6):
    """Hệ số nhạy insulin mô hình suy ra: mức giảm glucose lớn nhất (mg/dL) sau 1 IU insulin regular tiêm dưới da,
    xuất phát từ trạng thái ổn định quanh mức glucose G_conc (giữ bằng một đầu vào glucose hằng tương ứng)."""
    G = 100.0 * G_conc; I = f1(G, p) / p[PIDX["d"]]
    gin_c = -(-f2(G, p) - f3(G, p) * f4(I, p) + f5(I, p))
    if gin_c < 0: gin_c = 0.0
    N = int(hours * 60)
    gin = np.full(N, gin_c)
    ins = 1000.0 * gamma_kernel(T_reg, N)
    G1, _ = simulate_ext(p, TAU_I, TAU_G, 1.0, gin, ins, phi, G, I)
    G0, _ = simulate_ext(p, TAU_I, TAU_G, 1.0, gin, ins, 0.0, G, I)
    return float(np.max(G0 - G1))
