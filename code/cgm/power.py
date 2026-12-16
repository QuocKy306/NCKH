"""Độ nhạy của kiểm định gộp: cấy sóng sin (chu kỳ 132 phút ±15% mỗi đêm, pha ngẫu nhiên) biên độ A (đỉnh–đáy)
vào các đêm Dexcom thật của từng người, đo tỷ lệ phát hiện (p<0,05)."""
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(HERE)
_sys.path[:0] = [HERE, ROOT, _os.path.join(ROOT, "co_ban"), _os.path.join(ROOT, "cgm"), _os.path.join(ROOT, "sh")]

import sys, json
import numpy as np, pandas as pd, cgm_data as cd
rng = np.random.default_rng(7)
sids = cd.subjects()
pick = rng.choice(sids, 12, replace=False)
amps = [0, 4, 8, 12, 16, 21]
res = {a: [] for a in amps}
cache = {}
for sid in pick:
    df, meals = cd.load_subject(int(sid)); W = cd.night_windows(df, meals, sensor="dexcom")
    if len(W) >= 3: cache[int(sid)] = W
for a in amps:
    for sid, W in cache.items():
        for rep in range(3):
            W2 = []
            for t, y, st in W:
                T = 132.0 * rng.uniform(0.85, 1.15); ph = rng.uniform(0, 2 * np.pi)
                W2.append((t, y + 0.5 * a * np.sin(2 * np.pi * t / T + ph), st))
            pt = cd.pooled_test(W2, n_sur=150, rng=np.random.default_rng(rep))
            res[a].append(pt["p"] < 0.05)
    print(a, np.mean(res[a]), flush=True)
json.dump({str(a): float(np.mean(v)) for a, v in res.items()}, open("power.json", "w"))
