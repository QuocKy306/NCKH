"""sh_data.py — đọc ShanghaiT2DM (Zhao et al., Sci Data 2023), chuẩn hoá tên cột."""
import os as _os, sys as _sys
HERE = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(HERE)
_sys.path[:0] = [HERE, ROOT, _os.path.join(ROOT, "co_ban"), _os.path.join(ROOT, "cgm"), _os.path.join(ROOT, "sh")]

import os, glob, re
import numpy as np, pandas as pd

DATA_DIR = os.environ.get("SHANGHAI_DIR", _os.path.join(ROOT, "..", "data", "ShanghaiT2DM"))
PMOL_PER_MU = 6.0      # 1 µU/mL = 6,0 pmol/L (quy ước chuẩn hoá insulin)

def norm_col(c):
    c = c.strip()
    if c.startswith("CGM"): return "cgm"
    if c.startswith("CBG"): return "cbg"
    if c.startswith("Blood Ketone"): return "ketone"
    if c.startswith("CSII - bolus"): return "bolus"
    if c.startswith("CSII - basal") or c.startswith("胰岛素泵基础量"): return "basal"
    if c.startswith("Insulin dose - s.c."): return "sc"
    if c.startswith("Insulin dose - i.v."): return "iv"
    if c.startswith("Non-insulin"): return "oral"
    if c == "Dietary intake": return "diet"
    if c in ("饮食", "进食量"): return "diet_cn"
    if c == "Date": return "time"
    return c

def load_summary():
    S = pd.read_excel(f"{DATA_DIR}/Shanghai_T2DM_Summary.xlsx")
    S.columns = [c.strip() for c in S.columns]
    ren = {"Patient Number": "session", "Age (years)": "age", "BMI (kg/m2)": "bmi",
           "Duration of diabetes (years)": "duration", "Hypoglycemic Agents": "agents",
           "Fasting Plasma Glucose (mg/dl)": "FG", "2-hour Postprandial Plasma Glucose (mg/dl)": "PG2",
           "Fasting C-peptide (nmol/L)": "FCP", "2-hour Postprandial C-peptide (nmol/L)": "PCP2",
           "Fasting Insulin (pmol/L)": "FI_pmol", "2-hour Postprandial insulin (pmol/L)": "PI2_pmol",
           "HbA1c (mmol/mol)": "HbA1c_mmol", "Gender (Female=1, Male=2)": "sex"}
    S = S.rename(columns=ren)
    for c in ["FG", "PG2", "FCP", "PCP2", "FI_pmol", "PI2_pmol", "HbA1c_mmol", "age", "bmi", "duration"]:
        S[c] = pd.to_numeric(S[c], errors="coerce")
    S["FI"] = S.FI_pmol / PMOL_PER_MU; S["PI2"] = S.PI2_pmol / PMOL_PER_MU      # mU/L
    S["HbA1c"] = S.HbA1c_mmol / 10.929 + 2.15                                       # % (IFCC → NGSP)
    S["session"] = S.session.astype(str)
    S["insulin_tx"] = S.agents.astype(str).str.contains("insulin|Novolin|Humulin|aspart|glargine|degludec|detemir|lispro|glulisine", case=False)
    return S

def session_files():
    return {os.path.basename(f).rsplit(".", 1)[0]: f for f in sorted(glob.glob(f"{DATA_DIR}/patients-data/*"))}

def _num(x):
    if pd.isna(x): return np.nan
    if isinstance(x, (int, float, np.number)): return float(x)
    m = re.findall(r"[-+]?\d*\.?\d+", str(x))
    return float(m[0]) if m else np.nan

def load_session(path):
    D = pd.read_excel(path)
    D.columns = [norm_col(c) for c in D.columns]
    D["time"] = pd.to_datetime(D.time)
    D = D.sort_values("time").reset_index(drop=True)
    for c in ["cgm", "cbg", "bolus", "basal"]:
        if c in D: D[c] = D[c].map(_num)
        else: D[c] = np.nan
    return D
