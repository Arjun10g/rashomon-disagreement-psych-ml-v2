"""
Download and preprocess NHANES data for Rashomon analysis.
Creates data/nhanes_preprocessed.pkl

Usage:
    python download_nhanes.py
"""

import os
import io
import numpy as np
import pandas as pd
import requests

# ============================================================
# NHANES FILES
# ============================================================
BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles"
FILES = [
    "P_DEMO", "P_DPQ", "P_BMX", "P_BPXO", "P_GHB", "P_BIOPRO",
    "P_CBC", "P_TCHOL", "P_HDL", "P_HSCRP", "P_SLQ", "P_SMQ",
    "P_ALQ", "P_PAQ", "P_DIQ", "P_MCQ", "P_HUQ",
]

PHQ9_ITEMS = [f"DPQ0{i}0" for i in range(1, 10)]

FEATURE_NAMES = [
    "age", "female", "race_nh_black", "race_hispanic", "race_asian",
    "race_other", "education", "partnered", "poverty_ratio",
    "bmi", "waist_circ", "systolic_bp", "diastolic_bp",
    "hba1c", "total_cholesterol", "hdl_cholesterol", "hemoglobin",
    "albumin", "crp_log",
    "sleep_hours", "sleep_disorder", "smoking_former", "smoking_current",
    "alcohol_any", "vigorous_activity",
    "diabetes", "heart_disease", "stroke", "cancer", "general_health",
]


def download_file(filename):
    cache_path = f"data/{filename}.pkl"
    if os.path.exists(cache_path):
        print(f"  [cached] {filename}")
        return pd.read_pickle(cache_path)

    url = f"{BASE_URL}/{filename}.XPT"
    print(f"  [downloading] {filename}...")
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (research) Python/requests"})
    r = session.get(url, timeout=120)
    r.raise_for_status()
    df = pd.read_sas(io.BytesIO(r.content), format="xport")
    df.to_pickle(cache_path)
    return df


def main():
    os.makedirs("data", exist_ok=True)

    # Download and merge
    print("Downloading NHANES files...")
    dfs = []
    for fname in FILES:
        dfs.append(download_file(fname))

    merged = dfs[0]
    for df in dfs[1:]:
        merged = merged.merge(df, on="SEQN", how="outer", suffixes=("", "_dup"))
    merged = merged[[c for c in merged.columns if not c.endswith("_dup")]]
    print(f"Merged: {len(merged)} participants, {len(merged.columns)} columns")

    # PHQ-9
    for item in PHQ9_ITEMS:
        if item in merged.columns:
            merged[item] = merged[item].replace({7: np.nan, 9: np.nan})
    merged["phq9_total"] = merged[PHQ9_ITEMS].sum(axis=1, min_count=9)
    merged["depressed"] = (merged["phq9_total"] >= 10).astype(float)
    merged.loc[merged["phq9_total"].isna(), "depressed"] = np.nan

    # Filter adults with valid PHQ-9
    adults = merged[(merged["RIDAGEYR"] >= 18) & merged["depressed"].notna()].copy()
    print(f"Adults with valid PHQ-9: {len(adults)}")

    # Recode predictors
    df = adults
    coded = df.copy()

    coded["age"] = df["RIDAGEYR"]
    coded["female"] = df["RIAGENDR"].map({1: 0.0, 2: 1.0})

    for level, vals in [("race_nh_black", {4: 1.0}), ("race_hispanic", {1: 1.0, 2: 1.0}),
                         ("race_asian", {6: 1.0}), ("race_other", {7: 1.0})]:
        coded[level] = df["RIDRETH3"].map(vals).fillna(0.0)

    coded["education"] = df["DMDEDUC2"].copy()
    coded.loc[coded["education"].isin([7, 9]), "education"] = np.nan
    coded.loc[~coded["education"].isin([1, 2, 3, 4, 5]) & coded["education"].notna(), "education"] = np.nan

    s = df["DMDMARTZ"].copy()
    s[s.isin([77, 99])] = np.nan
    coded["partnered"] = np.nan
    coded.loc[s.isin([1, 6]), "partnered"] = 1.0
    coded.loc[s.isin([2, 3, 4, 5]), "partnered"] = 0.0

    coded["poverty_ratio"] = df["INDFMPIR"]
    coded["bmi"] = df["BMXBMI"]
    coded["waist_circ"] = df["BMXWAIST"]

    for target, cols in [("systolic_bp", ["BPXOSY1", "BPXOSY2", "BPXOSY3"]),
                          ("diastolic_bp", ["BPXODI1", "BPXODI2", "BPXODI3"])]:
        readings = pd.DataFrame()
        for col in cols:
            if col in df.columns:
                s = df[col].copy()
                s[s == 0] = np.nan
                readings[col] = s
        coded[target] = readings.mean(axis=1, skipna=True)

    coded["hba1c"] = df["LBXGH"]
    coded["total_cholesterol"] = df["LBXTC"]
    coded["hdl_cholesterol"] = df["LBDHDD"]
    coded["hemoglobin"] = df["LBXHGB"]
    coded["albumin"] = df["LBXSAL"]
    coded["crp_log"] = np.log1p(df["LBXHSCRP"].clip(lower=0))
    coded["sleep_hours"] = df["SLD012"]

    for col in ["sleep_disorder", "alcohol_any", "vigorous_activity",
                "diabetes", "heart_disease", "stroke", "cancer"]:
        src = {"sleep_disorder": "SLQ050", "alcohol_any": "ALQ111",
               "vigorous_activity": "PAQ650", "diabetes": "DIQ010",
               "heart_disease": "MCQ160C", "stroke": "MCQ160F", "cancer": "MCQ220"}[col]
        if src in df.columns:
            result = pd.Series(np.nan, index=df.index)
            result[df[src] == 1] = 1.0
            result[df[src] == 2] = 0.0
            coded[col] = result

    # Smoking
    smq020 = df["SMQ020"].copy()
    smq040 = df["SMQ040"].copy() if "SMQ040" in df.columns else pd.Series(np.nan, index=df.index)
    smq020[smq020.isin([7, 9])] = np.nan
    smq040[smq040.isin([7, 9])] = np.nan

    coded["smoking_former"] = np.nan
    coded.loc[smq020 == 2, "smoking_former"] = 0.0
    coded.loc[(smq020 == 1) & (smq040 == 3), "smoking_former"] = 1.0
    coded.loc[(smq020 == 1) & smq040.isin([1, 2]), "smoking_former"] = 0.0

    coded["smoking_current"] = np.nan
    coded.loc[smq020 == 2, "smoking_current"] = 0.0
    coded.loc[(smq020 == 1) & smq040.isin([1, 2]), "smoking_current"] = 1.0
    coded.loc[(smq020 == 1) & (smq040 == 3), "smoking_current"] = 0.0

    # General health
    coded["general_health"] = df["HUQ010"].copy()
    coded.loc[coded["general_health"].isin([7, 9]), "general_health"] = np.nan
    coded.loc[~coded["general_health"].isin([1, 2, 3, 4, 5]) & coded["general_health"].notna(), "general_health"] = np.nan

    # Complete-case filter
    cols = FEATURE_NAMES + ["depressed"]
    before = len(coded)
    filtered = coded.dropna(subset=cols).copy()
    after = len(filtered)
    print(f"Complete-case: {before} -> {after} ({100*after/before:.1f}%)")
    print(f"Depression prevalence: {filtered['depressed'].mean():.3f}")

    # Save
    out_path = "data/nhanes_preprocessed.pkl"
    filtered.to_pickle(out_path)
    print(f"\nSaved: {out_path}")
    print(f"  n={after}, p={len(FEATURE_NAMES)}")


if __name__ == "__main__":
    main()
