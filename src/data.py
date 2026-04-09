"""
NHANES data download, PHQ-9 scoring, predictor coding, and preprocessing.
"""

import os
import io
import numpy as np
import pandas as pd
import requests
import pickle

from config import (
    NHANES_CYCLES, NHANES_FILES, PHQ9_ITEMS, PHQ9_THRESHOLD,
    PREDICTOR_SPEC, FEATURE_NAMES, DATA_DIR, MASTER_SEED
)


# ============================================================
# DOWNLOAD
# ============================================================

def download_nhanes_file(base_url, filename, cache_dir=DATA_DIR):
    """Download a single NHANES XPT file, caching locally."""
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{filename}.pkl")

    if os.path.exists(cache_path):
        print(f"  [cached] {filename}")
        return pd.read_pickle(cache_path)

    url = f"{base_url}/{filename}.XPT"
    print(f"  [downloading] {url}")

    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (research; rashomon-psych) Python/requests"
    })
    response = session.get(url, timeout=60)
    response.raise_for_status()

    df = pd.read_sas(io.BytesIO(response.content), format="xport")
    df.to_pickle(cache_path)
    return df


def load_all_nhanes():
    """Download and merge all NHANES files across cycles."""
    all_dfs = []

    for cycle_name, base_url in NHANES_CYCLES.items():
        print(f"Loading NHANES {cycle_name}:")
        cycle_dfs = []
        for short_name, cycle_files in NHANES_FILES.items():
            if cycle_name in cycle_files:
                filename = cycle_files[cycle_name]
                df = download_nhanes_file(base_url, filename)
                cycle_dfs.append(df)

        # Merge all files on SEQN
        merged = cycle_dfs[0]
        for df in cycle_dfs[1:]:
            merged = merged.merge(df, on="SEQN", how="outer",
                                  suffixes=("", f"_dup"))
        # Drop duplicate columns
        merged = merged[[c for c in merged.columns if not c.endswith("_dup")]]
        print(f"  Merged: {len(merged)} participants, {len(merged.columns)} columns")
        all_dfs.append(merged)

    combined = pd.concat(all_dfs, ignore_index=True)
    print(f"Total combined: {len(combined)} participants")
    return combined


# ============================================================
# PHQ-9 SCORING
# ============================================================

def compute_phq9(df):
    """Compute PHQ-9 total score and binary depression indicator."""
    df = df.copy()

    # Recode 7 (refused) and 9 (don't know) to NaN
    for item in PHQ9_ITEMS:
        if item in df.columns:
            df[item] = df[item].replace({7: np.nan, 9: np.nan})

    # Sum items — NaN if any item is missing
    df["phq9_total"] = df[PHQ9_ITEMS].sum(axis=1, min_count=len(PHQ9_ITEMS))
    df["depressed"] = (df["phq9_total"] >= PHQ9_THRESHOLD).astype(float)
    df.loc[df["phq9_total"].isna(), "depressed"] = np.nan

    n_valid = df["phq9_total"].notna().sum()
    n_dep = (df["depressed"] == 1).sum()
    prev = n_dep / n_valid if n_valid > 0 else 0
    print(f"PHQ-9: {n_valid} valid scores, {n_dep} depressed ({100*prev:.1f}%)")

    return df


# ============================================================
# PREDICTOR RECODE FUNCTIONS
# ============================================================

def recode_female(series):
    """RIAGENDR: 1=Male→0, 2=Female→1."""
    return series.map({1: 0.0, 2: 1.0})


def recode_race(series, level):
    """RIDRETH3 → dummy. Reference = NH-White (3)."""
    mapping = {
        "nh_black":  {4: 1.0},
        "hispanic":  {1: 1.0, 2: 1.0},
        "asian":     {6: 1.0},
        "other":     {7: 1.0},
    }
    return series.map(mapping[level]).fillna(0.0)


def recode_education(series):
    """DMDEDUC2: 1-5 ordinal, 7/9→NaN."""
    s = series.copy()
    s[s.isin([7, 9])] = np.nan
    s[~s.isin([1, 2, 3, 4, 5]) & s.notna()] = np.nan
    return s


def recode_partnered(series):
    """DMDMARTZ: 1(married)=1, 6(living with)=1, else=0, 77/99→NaN."""
    s = series.copy()
    s[s.isin([77, 99])] = np.nan
    result = pd.Series(np.nan, index=s.index)
    result[s.isin([1, 6])] = 1.0
    result[s.isin([2, 3, 4, 5])] = 0.0
    return result


def recode_yes_no(series):
    """Standard NHANES yes/no: 1=Yes→1, 2=No→0, 7/9→NaN, other→NaN."""
    s = series.copy()
    result = pd.Series(np.nan, index=s.index)
    result[s == 1] = 1.0
    result[s == 2] = 0.0
    return result


def recode_smoking(df_cols, source_cols, level):
    """
    SMQ020 (ever smoked 100 cigs) + SMQ040 (current smoking status).
    SMQ020: 1=Yes, 2=No, 7/9→NaN
    SMQ040: 1=Every day, 2=Some days, 3=Not at all (former), 7/9→NaN
    """
    smq020 = df_cols[source_cols[0]].copy()
    smq040 = df_cols[source_cols[1]].copy() if source_cols[1] in df_cols.columns else pd.Series(np.nan, index=smq020.index)

    smq020[smq020.isin([7, 9])] = np.nan
    smq040[smq040.isin([7, 9])] = np.nan

    result = pd.Series(np.nan, index=smq020.index)

    # Never smokers
    never = smq020 == 2
    result[never] = 0.0

    if level == "former":
        # Former = ever smoked + not currently
        result[(smq020 == 1) & (smq040 == 3)] = 1.0
        result[(smq020 == 1) & smq040.isin([1, 2])] = 0.0
    elif level == "current":
        # Current = every day or some days
        result[(smq020 == 1) & smq040.isin([1, 2])] = 1.0
        result[(smq020 == 1) & (smq040 == 3)] = 0.0

    return result


def recode_general_health(series):
    """HUQ010: 1-5 ordinal (Excellent to Poor), 7/9→NaN."""
    s = series.copy()
    s[s.isin([7, 9])] = np.nan
    s[~s.isin([1, 2, 3, 4, 5]) & s.notna()] = np.nan
    return s


def log_transform(series):
    """log(1 + x) transform for right-skewed variables."""
    return np.log1p(series.clip(lower=0))


def mean_bp(df_cols, source_cols):
    """Average up to 3 BP readings, treating 0 as NaN (not measured)."""
    readings = pd.DataFrame()
    for col in source_cols:
        if col in df_cols.columns:
            s = df_cols[col].copy()
            s[s == 0] = np.nan
            readings[col] = s
    return readings.mean(axis=1, skipna=True)


# ============================================================
# PREDICTOR CODING PIPELINE
# ============================================================

def apply_predictor_coding(df):
    """Apply all predictor recoding transforms."""
    coded = df.copy()

    for feat_name, spec in PREDICTOR_SPEC.items():
        source = spec["source"]
        transform = spec["transform"]

        try:
            if transform is None:
                if isinstance(source, str) and source in df.columns:
                    coded[feat_name] = df[source]
                else:
                    coded[feat_name] = np.nan
                    print(f"  [WARNING] Column not found for {feat_name}: '{source}'")

            elif transform == "recode_female":
                if source in df.columns:
                    coded[feat_name] = recode_female(df[source])

            elif transform == "recode_race":
                if source in df.columns:
                    coded[feat_name] = recode_race(df[source], spec["level"])

            elif transform == "recode_education":
                if source in df.columns:
                    coded[feat_name] = recode_education(df[source])

            elif transform == "recode_partnered":
                if source in df.columns:
                    coded[feat_name] = recode_partnered(df[source])

            elif transform == "recode_yes_no":
                if source in df.columns:
                    coded[feat_name] = recode_yes_no(df[source])
                else:
                    coded[feat_name] = np.nan
                    print(f"  [WARNING] Column not found for {feat_name}: '{source}'")

            elif transform == "recode_smoking":
                coded[feat_name] = recode_smoking(df, source, spec["level"])

            elif transform == "recode_general_health":
                if source in df.columns:
                    coded[feat_name] = recode_general_health(df[source])

            elif transform == "log_transform":
                if source in df.columns:
                    coded[feat_name] = log_transform(df[source])

            elif transform == "mean_bp":
                coded[feat_name] = mean_bp(df, source)

            else:
                print(f"  [WARNING] Unknown transform '{transform}' for {feat_name}")

        except Exception as e:
            print(f"  [ERROR] {feat_name}: {e}")
            coded[feat_name] = np.nan

    return coded


def apply_complete_case(coded_df):
    """Filter to complete cases across all features + target."""
    cols = FEATURE_NAMES + ["depressed"]
    before_n = len(coded_df)

    # Report per-column missingness
    missing = coded_df[cols].isna().sum()
    missing = missing[missing > 0]

    filtered = coded_df.dropna(subset=cols).copy()
    after_n = len(filtered)

    print(f"Complete-case filtering: {before_n} -> {after_n} "
          f"({100*after_n/before_n:.1f}% retained)")

    if len(missing) > 0:
        print(f"\nPer-column missingness (before filtering):")
        for col, n_miss in missing.sort_values(ascending=False).items():
            print(f"  {col:25s}: {n_miss:6d} ({100*n_miss/before_n:5.1f}%)")

    # Sample comparison table
    comp = pd.DataFrame({
        "N": [before_n, after_n],
        "Age (mean)": [coded_df["age"].mean(), filtered["age"].mean()],
        "Female (%)": [100 * coded_df["female"].mean(), 100 * filtered["female"].mean()],
        "Depression prevalence (%)": [
            100 * coded_df["depressed"].mean(),
            100 * filtered["depressed"].mean(),
        ],
        "Education (mean)": [coded_df["education"].mean(), filtered["education"].mean()],
        "Poverty ratio (mean)": [coded_df["poverty_ratio"].mean(), filtered["poverty_ratio"].mean()],
    }, index=["Full sample", "Complete-case"])

    print(f"\nSample comparison:")
    print(comp.to_string())

    return filtered, comp


# ============================================================
# FULL PREPROCESSING
# ============================================================

def preprocess_nhanes(cache_path=None):
    """Full preprocessing pipeline: download → score → code → filter."""
    if cache_path and os.path.exists(cache_path):
        print(f"Loading cached preprocessed data from {cache_path}")
        data = pd.read_pickle(cache_path)
        X = data[FEATURE_NAMES]
        y = data["depressed"]
        return X, y, None, data

    # 1. Download and merge
    raw = load_all_nhanes()

    # 2. PHQ-9 scoring
    raw = compute_phq9(raw)

    # 3. Filter to adults with valid PHQ-9
    adults = raw[(raw["RIDAGEYR"] >= 18) & raw["depressed"].notna()].copy()
    print(f"Adults with valid PHQ-9: {len(adults)}")

    # 4. Apply predictor coding
    coded = apply_predictor_coding(adults)

    # 5. Sensitivity: drop quasi-tautological features if configured
    from config import SENSITIVITY_DROP_TAUTOLOGICAL, TAUTOLOGICAL_FEATURES
    if SENSITIVITY_DROP_TAUTOLOGICAL:
        drop_cols = [c for c in TAUTOLOGICAL_FEATURES if c in coded.columns]
        print(f"  [SENSITIVITY] Will drop {drop_cols} after filtering")

    # 6. Complete-case filter
    filtered, comparison = apply_complete_case(coded)

    # 7. Extract X and y
    feature_cols = FEATURE_NAMES
    if SENSITIVITY_DROP_TAUTOLOGICAL:
        feature_cols = [c for c in feature_cols if c not in TAUTOLOGICAL_FEATURES]
        print(f"  [SENSITIVITY] Dropped {TAUTOLOGICAL_FEATURES} — {len(feature_cols)} features remain")

    X = filtered[feature_cols].reset_index(drop=True)
    y = filtered["depressed"].reset_index(drop=True)

    print(f"\nFinal dataset: n={len(y)}, p={X.shape[1]}, "
          f"prevalence={y.mean():.3f}")

    # Cache
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) if os.path.dirname(cache_path) else ".", exist_ok=True)
        filtered.to_pickle(cache_path)
        print(f"Cached to {cache_path}")

    return X, y, comparison, filtered


# ============================================================
# SYNTHETIC DATA (for testing)
# ============================================================

def generate_synthetic_data(n=1000, p=30, prevalence=0.08, seed=42):
    """Generate synthetic data mimicking NHANES structure for testing."""
    rng = np.random.RandomState(seed)

    X = pd.DataFrame(
        rng.randn(n, p),
        columns=FEATURE_NAMES[:p] if p <= len(FEATURE_NAMES)
        else [f"feature_{i}" for i in range(p)]
    )

    # Make some features binary
    for col in X.columns:
        if "female" in col or "race" in col or "smoking" in col or \
           "alcohol" in col or "diabetes" in col or "stroke" in col or \
           "cancer" in col or "heart" in col or "sleep_disorder" in col or \
           "vigorous" in col or "partnered" in col:
            X[col] = (X[col] > 0).astype(float)

    # Generate outcome correlated with first few features
    logits = 0.5 * X.iloc[:, 0] + 0.3 * X.iloc[:, 1] - 0.4 * X.iloc[:, 2]
    # Adjust intercept for target prevalence
    intercept = np.log(prevalence / (1 - prevalence)) - logits.mean()
    probs = 1 / (1 + np.exp(-(logits + intercept)))
    y = pd.Series((rng.random(n) < probs).astype(float))

    return X, y
