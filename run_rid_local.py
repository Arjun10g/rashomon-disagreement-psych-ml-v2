"""
Standalone RID runner — ε = 2% matching primary analysis.
400 models per bootstrap for adequate R(ε) coverage.

Usage:
    python run_rid_local.py --n-workers 7 --n-bootstraps 100
    python run_rid_local.py --n-workers 7 --n-bootstraps 100 --resume
    python run_rid_local.py --sequential --n-bootstraps 100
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
import pickle
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss, roc_auc_score
from xgboost import XGBClassifier

# ============================================================
# CONFIG — matches primary analysis
# ============================================================
MASTER_SEED = 42
EPSILON = 0.05  # 5% Rashomon tolerance
N_BOOTSTRAPS = 100
MCR_N_PERMUTATIONS = 3
MCR_MAX_MODELS = 100

# 400 models per bootstrap (up from 200) for adequate R(ε) at 2%
RID_MODELS = {"logreg": 30, "rf": 120, "xgb": 250}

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

CHECKPOINT_DIR = "rid_checkpoints"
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
        else:
            config[param] = spec[1]
    return config


def train_logreg(config, X, y, seed):
    return LogisticRegression(
        C=float(config.get("C", 1.0)),
        solver="saga", l1_ratio=float(config.get("l1_ratio", 0.5)),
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


def run_single_bootstrap(boot_idx, X_full, y_full, feature_names):
    t0 = time.time()
    rng = np.random.RandomState(MASTER_SEED + boot_idx)
    n = len(y_full)

    # 1. Resample
    idx = rng.choice(n, size=n, replace=True)
    X_boot = X_full[idx]
    y_boot = y_full[idx]

    # 2. Split
    X_dev, _, y_dev, _ = train_test_split(
        X_boot, y_boot, test_size=0.2, stratify=y_boot,
        random_state=MASTER_SEED + boot_idx
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.2, stratify=y_dev,
        random_state=MASTER_SEED + boot_idx + 1
    )

    # 3. Train models
    models = []
    for i in range(RID_MODELS["logreg"]):
        try:
            cfg = sample_config(LOGREG_SPACE, rng)
            seed_i = rng.randint(0, 100000)
            m = train_logreg(cfg, X_train, y_train, seed_i)
            p = m.predict_proba(X_val)[:, 1]
            loss = log_loss(y_val, np.clip(p, 1e-7, 1 - 1e-7))
            models.append({"model": m, "class": "logreg", "val_loss": loss})
        except Exception:
            pass

    for i in range(RID_MODELS["rf"]):
        try:
            cfg = sample_config(RF_SPACE, rng)
            seed_i = rng.randint(0, 100000)
            m = train_rf(cfg, X_train, y_train, seed_i)
            p = m.predict_proba(X_val)[:, 1]
            loss = log_loss(y_val, np.clip(p, 1e-7, 1 - 1e-7))
            models.append({"model": m, "class": "rf", "val_loss": loss})
        except Exception:
            pass

    for i in range(RID_MODELS["xgb"]):
        try:
            cfg = sample_config(XGB_SPACE, rng)
            seed_i = rng.randint(0, 100000)
            m = train_xgb(cfg, X_train, y_train, seed_i)
            p = m.predict_proba(X_val)[:, 1]
            loss = log_loss(y_val, np.clip(p, 1e-7, 1 - 1e-7))
            models.append({"model": m, "class": "xgb", "val_loss": loss})
        except Exception:
            pass

    if len(models) < 5:
        return {"boot_idx": boot_idx, "error": "Too few models trained",
                "n_models_trained": len(models)}

    # 4. Find F* and filter to R(epsilon = 5%)
    best_loss = min(m["val_loss"] for m in models)
    f_star_class = [m for m in models if m["val_loss"] == best_loss][0]["class"]
    threshold = best_loss * (1 + EPSILON)
    rashomon = [m for m in models if m["val_loss"] <= threshold]

    per_class = {}
    for m in rashomon:
        per_class[m["class"]] = per_class.get(m["class"], 0) + 1

    logreg_in = "logreg" in per_class

    if len(rashomon) < 3:
        return {"boot_idx": boot_idx, "error": "R(eps) too small",
                "f_star_class": f_star_class, "f_star_loss": float(best_loss),
                "n_in_rashomon": len(rashomon), "n_models_trained": len(models),
                "per_class": per_class, "logreg_in_rashomon": logreg_in}

    # 5. MCR
    if len(rashomon) > MCR_MAX_MODELS:
        sub_idx = rng.choice(len(rashomon), MCR_MAX_MODELS, replace=False)
        rashomon_sub = [rashomon[i] for i in sub_idx]
    else:
        rashomon_sub = rashomon

    mcr_result = {}
    for j, fname in enumerate(feature_names):
        mr_vals = []
        for m_info in rashomon_sub:
            mr = compute_mr(m_info["model"], X_dev, y_dev, j,
                           MCR_N_PERMUTATIONS,
                           np.random.RandomState(MASTER_SEED + boot_idx + j))
            mr_vals.append(mr)
        mcr_result[fname] = {
            "MCR_minus": float(np.min(mr_vals)),
            "MCR_plus": float(np.max(mr_vals)),
            "MCR_width": float(np.max(mr_vals) - np.min(mr_vals)),
            "MCR_mean": float(np.mean(mr_vals)),
        }

    elapsed = time.time() - t0
    return {
        "boot_idx": boot_idx,
        "f_star_class": f_star_class,
        "f_star_loss": float(best_loss),
        "n_in_rashomon": len(rashomon),
        "n_models_trained": len(models),
        "per_class": per_class,
        "logreg_in_rashomon": logreg_in,
        "mcr_summary": mcr_result,
        "elapsed": elapsed,
        "error": None,
    }


def _worker_fn(args):
    boot_idx, X_full, y_full, feature_names, checkpoint_dir = args
    cp_path = os.path.join(checkpoint_dir, f"boot_{boot_idx:04d}.json")
    if os.path.exists(cp_path):
        with open(cp_path) as f:
            return json.load(f)

    result = run_single_bootstrap(boot_idx, X_full, y_full, feature_names)

    with open(cp_path, "w") as f:
        json.dump(result, f)

    return result


# ============================================================
# AGGREGATION
# ============================================================

def aggregate_results(results, feature_names):
    successful = [r for r in results if r.get("error") is None]
    failed = [r for r in results if r.get("error") is not None]
    n_ok = len(successful)

    if n_ok == 0:
        print("ERROR: No successful bootstraps!")
        return None

    fail_reasons = {}
    for r in failed:
        e = r.get("error", "unknown")
        fail_reasons[e] = fail_reasons.get(e, 0) + 1
    print(f"\nSuccess: {n_ok}/{len(results)}")
    if fail_reasons:
        print(f"Failures: {fail_reasons}")

    # F* distribution
    f_star_dist = {}
    for r in successful:
        cls = r["f_star_class"]
        f_star_dist[cls] = f_star_dist.get(cls, 0) + 1

    print(f"\nF* class distribution ({n_ok} bootstraps):")
    for cls, count in sorted(f_star_dist.items(), key=lambda x: -x[1]):
        print(f"  {cls}: {count}/{n_ok} ({100*count/n_ok:.1f}%)")

    # LogReg in R(ε) rate
    logreg_count = sum(1 for r in successful if r.get("logreg_in_rashomon", False))
    print(f"\nLogReg in R(ε): {logreg_count}/{n_ok} ({100*logreg_count/n_ok:.1f}%)")

    # R(ε) size stats
    r_sizes = [r["n_in_rashomon"] for r in successful]
    print(f"R(ε) size: median={np.median(r_sizes):.0f}, "
          f"range=[{min(r_sizes)}, {max(r_sizes)}]")

    # Per-feature RID
    per_feature = {}
    for feat in feature_names:
        widths = [r["mcr_summary"][feat]["MCR_width"] for r in successful]
        means = [r["mcr_summary"][feat]["MCR_mean"] for r in successful]
        minus = [r["mcr_summary"][feat]["MCR_minus"] for r in successful]
        plus_ = [r["mcr_summary"][feat]["MCR_plus"] for r in successful]

        per_feature[feat] = {
            "width_median": float(np.median(widths)),
            "width_q25": float(np.percentile(widths, 25)),
            "width_q75": float(np.percentile(widths, 75)),
            "width_p05": float(np.percentile(widths, 5)),
            "width_p95": float(np.percentile(widths, 95)),
            "mean_median": float(np.median(means)),
            "minus_median": float(np.median(minus)),
            "plus_median": float(np.median(plus_)),
        }

    print(f"\nRID Summary (top 10 by median MCR width):")
    print(f"  {'Feature':25s} {'Median':>8s} {'IQR':>16s} {'90% CI':>20s}")
    sorted_feats = sorted(feature_names,
                          key=lambda f: per_feature[f]["width_median"],
                          reverse=True)
    for feat in sorted_feats[:10]:
        pf = per_feature[feat]
        print(f"  {feat:25s} {pf['width_median']:8.4f} "
              f"[{pf['width_q25']:.4f}, {pf['width_q75']:.4f}] "
              f"[{pf['width_p05']:.4f}, {pf['width_p95']:.4f}]")

    return {
        "f_star_distribution": f_star_dist,
        "logreg_in_rashomon_rate": logreg_count / n_ok if n_ok > 0 else 0,
        "rashomon_size_median": float(np.median(r_sizes)),
        "per_feature": per_feature,
        "n_successful": n_ok,
        "n_bootstraps": len(results),
        "failure_reasons": fail_reasons,
    }


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Run RID locally (ε=2%)")
    parser.add_argument("--n-bootstraps", type=int, default=N_BOOTSTRAPS)
    parser.add_argument("--n-workers", type=int, default=None)
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--data-path", type=str, default="data/nhanes_preprocessed.pkl")
    args = parser.parse_args()

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs("outputs/tables", exist_ok=True)

    print(f"Loading data from {args.data_path}...")
    if os.path.exists(args.data_path):
        data = pd.read_pickle(args.data_path)
        X = np.array(data[FEATURE_NAMES])
        y = np.array(data["depressed"])
    else:
        print(f"ERROR: {args.data_path} not found.")
        print("Run download_nhanes.py first.")
        sys.exit(1)

    print(f"  n={len(y)}, p={X.shape[1]}, prevalence={y.mean():.3f}")
    print(f"  epsilon={EPSILON} (matching primary analysis)")
    print(f"  Models per bootstrap: {sum(RID_MODELS.values())} "
          f"({RID_MODELS['logreg']}LR + {RID_MODELS['rf']}RF + {RID_MODELS['xgb']}XGB)")

    n_bootstraps = args.n_bootstraps

    if not args.resume:
        for f in os.listdir(CHECKPOINT_DIR):
            if f.endswith(".json"):
                os.remove(os.path.join(CHECKPOINT_DIR, f))
    else:
        existing = [f for f in os.listdir(CHECKPOINT_DIR) if f.endswith(".json")]
        print(f"  Resuming: {len(existing)} existing checkpoints")

    t0 = time.time()

    if args.sequential:
        print(f"\nRunning {n_bootstraps} bootstraps SEQUENTIALLY...")
        results = []
        for i in range(n_bootstraps):
            cp_path = os.path.join(CHECKPOINT_DIR, f"boot_{i:04d}.json")
            if args.resume and os.path.exists(cp_path):
                with open(cp_path) as f:
                    result = json.load(f)
                status = "OK" if not result.get("error") else result["error"]
                print(f"  [{i+1}/{n_bootstraps}] loaded ({status})")
            else:
                result = run_single_bootstrap(i, X, y, FEATURE_NAMES)
                with open(cp_path, "w") as f:
                    json.dump(result, f)

                elapsed = time.time() - t0
                per_boot = elapsed / (i + 1)
                eta = per_boot * (n_bootstraps - i - 1)

                if result.get("error"):
                    print(f"  [{i+1}/{n_bootstraps}] FAILED: {result['error']} "
                          f"R(e)={result.get('n_in_rashomon', '?')} "
                          f"({result.get('elapsed', 0):.0f}s)")
                else:
                    print(f"  [{i+1}/{n_bootstraps}] F*={result['f_star_class']} "
                          f"R(e)={result['n_in_rashomon']} "
                          f"LR_in={result.get('logreg_in_rashomon', '?')} "
                          f"({result['elapsed']:.0f}s, ETA {eta/60:.0f}min)")

            results.append(result)
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        n_workers = args.n_workers or max(1, mp.cpu_count() - 1)
        print(f"\nRunning {n_bootstraps} bootstraps with {n_workers} workers (spawn)...")

        args_list = [
            (i, X, y, FEATURE_NAMES, CHECKPOINT_DIR)
            for i in range(n_bootstraps)
        ]

        completed = 0
        results = []
        with ctx.Pool(n_workers) as pool:
            for result in pool.imap_unordered(_worker_fn, args_list):
                completed += 1
                elapsed = time.time() - t0
                per_boot = elapsed / completed
                eta = per_boot * (n_bootstraps - completed)

                if result.get("error"):
                    print(f"  [{completed}/{n_bootstraps}] boot_{result['boot_idx']:04d} "
                          f"FAILED: {result['error']} "
                          f"R(e)={result.get('n_in_rashomon', '?')}")
                else:
                    print(f"  [{completed}/{n_bootstraps}] boot_{result['boot_idx']:04d} "
                          f"F*={result['f_star_class']} "
                          f"R(e)={result['n_in_rashomon']} "
                          f"LR={result.get('logreg_in_rashomon', '?')} "
                          f"(ETA {eta/60:.0f}min)")
                results.append(result)

    total_time = time.time() - t0
    print(f"\nCompleted in {total_time:.0f}s ({total_time/60:.1f} min)")

    rid_summary = aggregate_results(results, FEATURE_NAMES)

    if rid_summary:
        with open("outputs/rid_summary.json", "w") as f:
            json.dump(rid_summary, f, indent=2)

        rows = []
        for feat, vals in rid_summary["per_feature"].items():
            rows.append({"feature": feat, **vals})
        df = pd.DataFrame(rows).sort_values("width_median", ascending=False)
        df.to_csv("outputs/tables/rid_summary.csv", index=False)

        print(f"\nSaved: outputs/rid_summary.json")
        print(f"Saved: outputs/tables/rid_summary.csv")


if __name__ == "__main__":
    main()
