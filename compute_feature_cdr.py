"""
Compute per-feature CDR for a genuine 2D diagnostic matrix.

For each feature j:
  1. Split R(ε) into high-MR and low-MR models (median split on MR(f,j))
  2. Get predictions from each subgroup
  3. Per-feature CDR(j) = fraction of individuals whose classification
     flips between the high-reliance and low-reliance subgroups

This makes the 2×2 matrix genuinely two-dimensional:
  x-axis: MCR width (feature-level, already computed)
  y-axis: per-feature CDR (prediction-level, computed here)

Usage:
    python compute_feature_cdr.py
    python compute_feature_cdr.py --data-path data/nhanes_preprocessed.pkl
"""

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss
from xgboost import XGBClassifier

# ============================================================
# CONFIG — matches main pipeline exactly
# ============================================================
MASTER_SEED = 42
EPSILON = 0.02
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20
MCR_N_PERMUTATIONS = 5
PM_THRESHOLD = 0.5

SOBOL_N_LOGREG = 50
SOBOL_N_RF = 200
SOBOL_N_XGB = 500

LOGREG_SPACE = {
    "C": ("log_uniform", 0.001, 100.0),
    "l1_ratio": ("uniform", 0.0, 1.0),
}
RF_SPACE = {
    "n_estimators": ("choice", [100, 200, 300, 500]),
    "max_depth": ("choice", [2, 3, 4, 5, 6, 8, 10, None]),
    "min_samples_leaf": ("choice", [1, 5, 10, 20, 50]),
    "max_features": ("choice", [0.3, 0.5, 0.7, 1.0]),
}
XGB_SPACE = {
    "n_estimators": ("choice", [30, 50, 80, 100, 150, 200, 300]),
    "max_depth": ("choice", [1, 2, 3, 4, 5, 6]),
    "learning_rate": ("choice", [0.01, 0.03, 0.05, 0.1, 0.2, 0.3]),
    "subsample": ("uniform", 0.5, 1.0),
    "colsample_bytree": ("uniform", 0.3, 1.0),
    "reg_alpha": ("choice", [0, 0.01, 0.1, 1.0, 5.0]),
    "reg_lambda": ("choice", [0.1, 1.0, 3.0, 10.0, 20.0]),
    "min_child_weight": ("choice", [1, 3, 5, 10, 20, 50]),
}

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


# ============================================================
# HELPERS
# ============================================================

def sample_config(space, rng):
    config = {}
    for param, spec in space.items():
        if spec[0] == "choice":
            config[param] = rng.choice(spec[1])
        elif spec[0] == "uniform":
            config[param] = rng.uniform(spec[1], spec[2])
        elif spec[0] == "log_uniform":
            config[param] = float(np.exp(rng.uniform(np.log(spec[1]), np.log(spec[2]))))
    return config


def train_logreg(config, X, y, seed):
    return LogisticRegression(
        C=float(config.get("C", 1.0)), solver="saga",
        l1_ratio=float(config.get("l1_ratio", 0.5)),
        max_iter=5000, random_state=seed,
    ).fit(X, y)


def train_rf(config, X, y, seed):
    return RandomForestClassifier(
        n_estimators=int(config.get("n_estimators", 300)),
        max_depth=config.get("max_depth", None),
        min_samples_leaf=int(config.get("min_samples_leaf", 10)),
        max_features=config.get("max_features", 0.7),
        random_state=seed, n_jobs=1,
    ).fit(X, y)


def train_xgb(config, X, y, seed):
    return XGBClassifier(
        n_estimators=int(config.get("n_estimators", 100)),
        max_depth=int(config.get("max_depth", 3)),
        learning_rate=float(config.get("learning_rate", 0.05)),
        subsample=float(config.get("subsample", 0.8)),
        colsample_bytree=float(config.get("colsample_bytree", 0.7)),
        reg_alpha=float(config.get("reg_alpha", 0)),
        reg_lambda=float(config.get("reg_lambda", 1.0)),
        min_child_weight=int(config.get("min_child_weight", 5)),
        eval_metric="logloss", random_state=seed, n_jobs=1,
    ).fit(X, y)


def compute_mr(model, X, y, feature_idx, n_perms, rng):
    X_arr = np.array(X)
    y_arr = np.array(y)
    p = model.predict_proba(X_arr)[:, 1]
    loss_orig = log_loss(y_arr, np.clip(p, 1e-7, 1 - 1e-7))
    if loss_orig < 1e-10:
        return 1.0
    losses = []
    for _ in range(n_perms):
        Xp = X_arr.copy()
        Xp[:, feature_idx] = rng.permutation(Xp[:, feature_idx])
        pp = model.predict_proba(Xp)[:, 1]
        losses.append(log_loss(y_arr, np.clip(pp, 1e-7, 1 - 1e-7)))
    return float(np.mean(losses) / loss_orig)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default="data/nhanes_preprocessed.pkl")
    args = parser.parse_args()

    os.makedirs("outputs/tables", exist_ok=True)

    print("Loading data...")
    data = pd.read_pickle(args.data_path)
    X = np.array(data[FEATURE_NAMES])
    y = np.array(data["depressed"])
    print(f"  n={len(y)}, p={X.shape[1]}, prevalence={y.mean():.3f}")

    # Split — same seeds as main pipeline
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=MASTER_SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=VALIDATION_SIZE, stratify=y_dev,
        random_state=MASTER_SEED + 1
    )
    print(f"  train={len(y_train)}, val={len(y_val)}, dev={len(y_dev)}, test={len(y_test)}")

    # ========================================
    # STEP 1: Train 750 models (same as main)
    # ========================================
    print("\n[1/4] Training 750 models...")
    rng = np.random.RandomState(MASTER_SEED)
    models = []
    t0 = time.time()

    print("  LogReg...")
    for i in range(SOBOL_N_LOGREG):
        try:
            cfg = sample_config(LOGREG_SPACE, rng)
            seed_i = rng.randint(0, 100000)
            m = train_logreg(cfg, X_train, y_train, seed_i)
            p = m.predict_proba(X_val)[:, 1]
            loss = log_loss(y_val, np.clip(p, 1e-7, 1 - 1e-7))
            models.append({"model": m, "class": "logreg", "val_loss": loss})
        except:
            pass

    print("  RandomForest...")
    for i in range(SOBOL_N_RF):
        try:
            cfg = sample_config(RF_SPACE, rng)
            seed_i = rng.randint(0, 100000)
            m = train_rf(cfg, X_train, y_train, seed_i)
            p = m.predict_proba(X_val)[:, 1]
            loss = log_loss(y_val, np.clip(p, 1e-7, 1 - 1e-7))
            models.append({"model": m, "class": "rf", "val_loss": loss})
        except:
            pass

    print("  XGBoost...")
    for i in range(SOBOL_N_XGB):
        try:
            cfg = sample_config(XGB_SPACE, rng)
            seed_i = rng.randint(0, 100000)
            m = train_xgb(cfg, X_train, y_train, seed_i)
            p = m.predict_proba(X_val)[:, 1]
            loss = log_loss(y_val, np.clip(p, 1e-7, 1 - 1e-7))
            models.append({"model": m, "class": "xgb", "val_loss": loss})
        except:
            pass

    print(f"  Trained {len(models)} models in {time.time()-t0:.0f}s")

    # Filter to R(epsilon)
    best_loss = min(m["val_loss"] for m in models)
    threshold = best_loss * (1 + EPSILON)
    rashomon = [m for m in models if m["val_loss"] <= threshold]
    print(f"  F* loss = {best_loss:.4f}, threshold = {threshold:.4f}")
    print(f"  R(eps): {len(rashomon)} models")

    n_models = len(rashomon)
    n_features = len(FEATURE_NAMES)

    # ========================================
    # STEP 2: Compute MR matrix
    # ========================================
    print(f"\n[2/4] Computing MR matrix ({n_models} models × {n_features} features)...")
    t0 = time.time()
    mr_matrix = np.zeros((n_models, n_features))

    for i in range(n_models):
        if (i + 1) % 10 == 0 or i == 0:
            elapsed = time.time() - t0
            eta = (elapsed / (i + 1)) * (n_models - i - 1)
            print(f"  Model {i+1}/{n_models} (ETA {eta/60:.0f}min)")
        model = rashomon[i]["model"]
        model_rng = np.random.RandomState(MASTER_SEED + i)
        for j in range(n_features):
            mr_matrix[i, j] = compute_mr(
                model, X_dev, y_dev, j, MCR_N_PERMUTATIONS, model_rng
            )

    print(f"  MR matrix computed in {time.time()-t0:.0f}s")

    # ========================================
    # STEP 3: Compute prediction matrix
    # ========================================
    print(f"\n[3/4] Computing prediction matrix...")
    pred_matrix = np.zeros((n_models, len(y_dev)))
    for i, m_info in enumerate(rashomon):
        pred_matrix[i] = m_info["model"].predict_proba(X_dev)[:, 1]

    # Global CDR for reference
    pred_max = pred_matrix.max(axis=0)
    pred_min = pred_matrix.min(axis=0)
    global_cdr = np.mean((pred_max >= PM_THRESHOLD) & (pred_min < PM_THRESHOLD))
    print(f"  Global CDR = {global_cdr:.4f}")

    # ========================================
    # STEP 4: Per-feature CDR
    # ========================================
    print(f"\n[4/4] Computing per-feature CDR...")
    feature_cdr = {}

    for j, fname in enumerate(FEATURE_NAMES):
        mr_vals = mr_matrix[:, j]
        median_mr = np.median(mr_vals)

        # Split models into high-reliance and low-reliance on feature j
        high_idx = np.where(mr_vals > median_mr)[0]
        low_idx = np.where(mr_vals <= median_mr)[0]

        if len(high_idx) < 2 or len(low_idx) < 2:
            feature_cdr[fname] = {
                "cdr": 0.0,
                "mean_pred_diff": 0.0,
                "max_pred_diff": 0.0,
                "n_high": len(high_idx),
                "n_low": len(low_idx),
                "note": "insufficient split",
            }
            continue

        # Predictions from each subgroup
        preds_high = pred_matrix[high_idx]  # (n_high, n_individuals)
        preds_low = pred_matrix[low_idx]    # (n_low, n_individuals)

        # Per-individual: does the MAJORITY classification differ between subgroups?
        # Method: mean prediction per subgroup, then check if classification flips
        mean_high = preds_high.mean(axis=0)
        mean_low = preds_low.mean(axis=0)

        class_high = (mean_high >= PM_THRESHOLD).astype(int)
        class_low = (mean_low >= PM_THRESHOLD).astype(int)
        disagree = class_high != class_low
        cdr_j = float(np.mean(disagree))

        # Also: max across high vs min across low (more conservative)
        max_high = preds_high.max(axis=0)
        min_low = preds_low.min(axis=0)
        any_flip = ((max_high >= PM_THRESHOLD) & (min_low < PM_THRESHOLD))
        cdr_j_conservative = float(np.mean(any_flip))

        # Prediction difference
        pred_diff = np.abs(mean_high - mean_low)

        feature_cdr[fname] = {
            "cdr_mean": cdr_j,
            "cdr_any": cdr_j_conservative,
            "mean_pred_diff": float(np.mean(pred_diff)),
            "max_pred_diff": float(np.max(pred_diff)),
            "median_pred_diff": float(np.median(pred_diff)),
            "n_high": int(len(high_idx)),
            "n_low": int(len(low_idx)),
            "median_mr_threshold": float(median_mr),
        }

    # ========================================
    # RESULTS
    # ========================================
    print(f"\n{'='*70}")
    print(f"PER-FEATURE CDR RESULTS")
    print(f"{'='*70}")
    print(f"  Global CDR: {global_cdr:.4f}")
    print(f"\n  {'Feature':25s} {'CDR(mean)':>10s} {'CDR(any)':>10s} {'PredDiff':>10s} {'MCR_width':>10s}")

    # Load MCR for comparison
    try:
        mcr_df = pd.read_csv("outputs/tables/mcr_summary.csv", index_col=0)
    except:
        mcr_df = None

    sorted_feats = sorted(FEATURE_NAMES,
                          key=lambda f: feature_cdr[f].get("cdr_mean", 0),
                          reverse=True)

    for fname in sorted_feats:
        fc = feature_cdr[fname]
        mcr_w = mcr_df.loc[fname, "MCR_width"] if mcr_df is not None and fname in mcr_df.index else 0
        print(f"  {fname:25s} {fc.get('cdr_mean',0):10.4f} {fc.get('cdr_any',0):10.4f} "
              f"{fc.get('mean_pred_diff',0):10.4f} {mcr_w:10.4f}")

    # Save
    rows = []
    for fname in FEATURE_NAMES:
        fc = feature_cdr[fname]
        row = {"feature": fname}
        row.update({k: v for k, v in fc.items() if k != "note"})
        if mcr_df is not None and fname in mcr_df.index:
            row["MCR_width"] = mcr_df.loc[fname, "MCR_width"]
            row["MCR_minus"] = mcr_df.loc[fname, "MCR_minus"]
            row["MCR_plus"] = mcr_df.loc[fname, "MCR_plus"]
            row["MCR_mean"] = mcr_df.loc[fname, "MCR_mean"]
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("cdr_mean", ascending=False)
    df.to_csv("outputs/tables/feature_cdr.csv", index=False)

    with open("outputs/feature_cdr.json", "w") as f:
        json.dump({
            "global_cdr": float(global_cdr),
            "per_feature": feature_cdr,
            "n_models_in_rashomon": n_models,
            "epsilon": EPSILON,
        }, f, indent=2)

    print(f"\nSaved: outputs/tables/feature_cdr.csv")
    print(f"Saved: outputs/feature_cdr.json")

    # 2x2 classification with per-feature CDR
    print(f"\n{'='*70}")
    print(f"2x2 MATRIX WITH PER-FEATURE CDR")
    print(f"{'='*70}")

    mcr_threshold = mcr_df["MCR_width"].median() if mcr_df is not None else 0.04
    cdr_threshold = 0.005  # Threshold for per-feature CDR

    print(f"  MCR width threshold (median): {mcr_threshold:.4f}")
    print(f"  Per-feature CDR threshold: {cdr_threshold}")

    counts = {"STABLE": 0, "REPRESENTATIONAL": 0, "UNUSUAL": 0, "EPISTEMIC": 0}
    classifications = {}

    for fname in FEATURE_NAMES:
        fc = feature_cdr[fname]
        wide_mcr = (mcr_df.loc[fname, "MCR_width"] > mcr_threshold) if mcr_df is not None else False
        high_cdr = fc.get("cdr_mean", 0) > cdr_threshold

        if wide_mcr and high_cdr:
            cls = "EPISTEMIC"
        elif wide_mcr and not high_cdr:
            cls = "REPRESENTATIONAL"
        elif not wide_mcr and high_cdr:
            cls = "UNUSUAL"
        else:
            cls = "STABLE"

        counts[cls] += 1
        classifications[fname] = cls

    print(f"\n  Counts: {counts}")
    print(f"\n  {'Feature':25s} {'MCR_width':>10s} {'CDR(feat)':>10s} {'Class':>18s}")
    for fname in sorted(FEATURE_NAMES,
                        key=lambda f: feature_cdr[f].get("cdr_mean", 0),
                        reverse=True):
        fc = feature_cdr[fname]
        mcr_w = mcr_df.loc[fname, "MCR_width"] if mcr_df is not None and fname in mcr_df.index else 0
        print(f"  {fname:25s} {mcr_w:10.4f} {fc.get('cdr_mean',0):10.4f} {classifications[fname]:>18s}")

    with open("outputs/matrix_2x2_feature_cdr.json", "w") as f:
        json.dump({
            "classifications": classifications,
            "counts": counts,
            "mcr_threshold": float(mcr_threshold),
            "cdr_threshold": cdr_threshold,
            "global_cdr": float(global_cdr),
        }, f, indent=2)

    print(f"\nSaved: outputs/matrix_2x2_feature_cdr.json")


if __name__ == "__main__":
    main()
