"""
Simulation Study: Validating the 2×2 Diagnostic Matrix

2×2 factorial design:
  - Noise: low (σ=0.5) vs high (σ=2.0)
  - Predictor correlation: low (ρ=0.1) vs high (ρ=0.9)

For each cell, generates data, constructs Rashomon set, computes MCR
and CDR. Predictions:
  - Low noise, any corr  → Convergent (small R(ε), narrow MCR, CDR ≈ 0)
  - High noise, low corr → Ambiguous (large R(ε), wide MCR, CDR > 0)
  - High noise, high corr→ Divergent (large R(ε), wide MCR, CDR ≈ 0)

Parallelized across replications using spawn context.

Usage:
    python simulation_study.py                        # Default: 50 reps, 4 workers
    python simulation_study.py --n-reps 100 --n-workers 8
    python simulation_study.py --sequential           # Debug mode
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
# SIMULATION PARAMETERS
# ============================================================
N_SAMPLES = 2000
N_FEATURES = 10
N_CAUSAL = 3          # X1, X2, X3 are truly predictive
N_CORRELATED = 3      # X4, X5, X6 are correlated copies of X1-X3
N_NOISE_FEATURES = 4  # X7-X10 are pure noise

BETAS = [1.0, 0.7, 0.5]  # Coefficients for causal features

# Rashomon construction
N_LOGREG = 30
N_RF = 70
N_XGB = 100
EPSILON = 0.05
MCR_N_PERMS = 3
PM_THRESHOLD = 0.5

# Factorial conditions
CONDITIONS = {
    "low_noise_low_corr":  {"sigma": 0.5, "rho": 0.1},
    "low_noise_high_corr": {"sigma": 0.5, "rho": 0.9},
    "high_noise_low_corr": {"sigma": 2.0, "rho": 0.1},
    "high_noise_high_corr":{"sigma": 2.0, "rho": 0.9},
}

PREDICTED_CELLS = {
    "low_noise_low_corr":   "CONVERGENT",
    "low_noise_high_corr":  "CONVERGENT",
    "high_noise_low_corr":  "AMBIGUOUS",
    "high_noise_high_corr": "DIVERGENT",
}

LOGREG_SPACE = {"C": ("log_uniform", 0.01, 100.0), "l1_ratio": ("uniform", 0.0, 1.0)}
RF_SPACE = {
    "n_estimators": ("choice", [50, 100, 200]),
    "max_depth": ("choice", [2, 3, 5, 8, None]),
    "min_samples_leaf": ("choice", [1, 5, 10, 20]),
    "max_features": ("choice", [0.3, 0.5, 0.7, 1.0]),
}
XGB_SPACE = {
    "n_estimators": ("choice", [30, 50, 100, 150]),
    "max_depth": ("choice", [1, 2, 3, 4, 5]),
    "learning_rate": ("choice", [0.01, 0.05, 0.1, 0.2]),
    "subsample": ("uniform", 0.5, 1.0),
    "colsample_bytree": ("uniform", 0.3, 1.0),
    "reg_alpha": ("choice", [0, 0.1, 1.0]),
    "reg_lambda": ("choice", [0.1, 1.0, 5.0]),
    "min_child_weight": ("choice", [1, 5, 10]),
}


# ============================================================
# DATA GENERATION
# ============================================================

def generate_data(n, sigma, rho, seed):
    """
    Generate data for one simulation cell.

    Features:
      X1-X3: causal (independent standard normal)
      X4-X6: correlated copies of X1-X3 (correlation = rho)
      X7-X10: pure noise

    Outcome: logistic(beta1*X1 + beta2*X2 + beta3*X3 + N(0, sigma^2))
    """
    rng = np.random.RandomState(seed)

    # Causal features
    X_causal = rng.randn(n, N_CAUSAL)

    # Correlated copies: X_corr_j = rho * X_causal_j + sqrt(1-rho^2) * noise
    eta = rng.randn(n, N_CORRELATED)
    X_correlated = rho * X_causal + np.sqrt(1 - rho**2) * eta

    # Pure noise features
    X_noise = rng.randn(n, N_NOISE_FEATURES)

    # Combine
    X = np.hstack([X_causal, X_correlated, X_noise])

    # Outcome
    logits = X_causal @ np.array(BETAS) + rng.normal(0, sigma, n)
    probs = 1 / (1 + np.exp(-logits))
    y = (rng.random(n) < probs).astype(float)

    feature_names = (
        [f"causal_{i+1}" for i in range(N_CAUSAL)] +
        [f"corr_{i+1}" for i in range(N_CORRELATED)] +
        [f"noise_{i+1}" for i in range(N_NOISE_FEATURES)]
    )

    return X, y, feature_names


# ============================================================
# MODEL TRAINING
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


def train_models(X_train, y_train, X_val, y_val, seed):
    """Train all models and return with validation losses."""
    rng = np.random.RandomState(seed)
    models = []

    # LogReg
    for i in range(N_LOGREG):
        try:
            cfg = sample_config(LOGREG_SPACE, rng)
            m = LogisticRegression(
                C=float(cfg["C"]), solver="saga",
                l1_ratio=float(cfg["l1_ratio"]),
                max_iter=5000, random_state=rng.randint(100000),
            ).fit(X_train, y_train)
            p = m.predict_proba(X_val)[:, 1]
            loss = log_loss(y_val, np.clip(p, 1e-7, 1-1e-7))
            models.append({"model": m, "class": "logreg", "val_loss": loss})
        except:
            pass

    # RF
    for i in range(N_RF):
        try:
            cfg = sample_config(RF_SPACE, rng)
            m = RandomForestClassifier(
                n_estimators=int(cfg["n_estimators"]),
                max_depth=cfg["max_depth"],
                min_samples_leaf=int(cfg["min_samples_leaf"]),
                max_features=cfg["max_features"],
                random_state=rng.randint(100000), n_jobs=1,
            ).fit(X_train, y_train)
            p = m.predict_proba(X_val)[:, 1]
            loss = log_loss(y_val, np.clip(p, 1e-7, 1-1e-7))
            models.append({"model": m, "class": "rf", "val_loss": loss})
        except:
            pass

    # XGB
    for i in range(N_XGB):
        try:
            cfg = sample_config(XGB_SPACE, rng)
            m = XGBClassifier(
                n_estimators=int(cfg["n_estimators"]),
                max_depth=int(cfg["max_depth"]),
                learning_rate=float(cfg["learning_rate"]),
                subsample=float(cfg["subsample"]),
                colsample_bytree=float(cfg["colsample_bytree"]),
                reg_alpha=float(cfg["reg_alpha"]),
                reg_lambda=float(cfg["reg_lambda"]),
                min_child_weight=int(cfg["min_child_weight"]),
                eval_metric="logloss",
                random_state=rng.randint(100000), n_jobs=1,
            ).fit(X_train, y_train)
            p = m.predict_proba(X_val)[:, 1]
            loss = log_loss(y_val, np.clip(p, 1e-7, 1-1e-7))
            models.append({"model": m, "class": "xgb", "val_loss": loss})
        except:
            pass

    return models


# ============================================================
# MCR AND CDR
# ============================================================

def compute_mr(model, X, y, feature_idx, n_perms, rng):
    p = model.predict_proba(X)[:, 1]
    loss_orig = log_loss(y, np.clip(p, 1e-7, 1-1e-7))
    if loss_orig < 1e-10:
        return 1.0
    losses = []
    for _ in range(n_perms):
        Xp = X.copy()
        Xp[:, feature_idx] = rng.permutation(Xp[:, feature_idx])
        pp = model.predict_proba(Xp)[:, 1]
        losses.append(log_loss(y, np.clip(pp, 1e-7, 1-1e-7)))
    return float(np.mean(losses) / loss_orig)


def compute_mcr_cdr(rashomon_models, X, y, feature_names, seed):
    """Compute MCR for all features and CDR."""
    n_models = len(rashomon_models)
    n_features = len(feature_names)

    # MCR
    mr_matrix = np.zeros((n_models, n_features))
    for i, m_info in enumerate(rashomon_models):
        model_rng = np.random.RandomState(seed + i)
        for j in range(n_features):
            mr_matrix[i, j] = compute_mr(
                m_info["model"], X, y, j, MCR_N_PERMS, model_rng
            )

    mcr = {}
    for j, fname in enumerate(feature_names):
        vals = mr_matrix[:, j]
        mcr[fname] = {
            "MCR_minus": float(np.min(vals)),
            "MCR_plus": float(np.max(vals)),
            "MCR_width": float(np.max(vals) - np.min(vals)),
            "MCR_mean": float(np.mean(vals)),
        }

    # CDR
    pred_matrix = np.zeros((n_models, len(y)))
    for i, m_info in enumerate(rashomon_models):
        pred_matrix[i] = m_info["model"].predict_proba(X)[:, 1]

    pred_max = pred_matrix.max(axis=0)
    pred_min = pred_matrix.min(axis=0)
    cdr = float(np.mean((pred_max >= PM_THRESHOLD) & (pred_min < PM_THRESHOLD)))
    mean_pred_range = float(np.mean(pred_max - pred_min))

    return mcr, cdr, mean_pred_range


# ============================================================
# SINGLE REPLICATION
# ============================================================

def run_single_replication(args):
    """Run one replication of one condition."""
    rep_idx, condition_name, sigma, rho, base_seed = args

    seed = base_seed + rep_idx * 1000
    t0 = time.time()

    # Generate data
    X, y, feature_names = generate_data(N_SAMPLES, sigma, rho, seed)

    # Split
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.2, stratify=y_dev, random_state=seed+1
    )

    # Train
    models = train_models(X_train, y_train, X_val, y_val, seed+2)

    if len(models) < 5:
        return {
            "rep": rep_idx, "condition": condition_name,
            "error": "too few models",
        }

    # Filter to R(ε)
    best_loss = min(m["val_loss"] for m in models)
    threshold = best_loss * (1 + EPSILON)
    rashomon = [m for m in models if m["val_loss"] <= threshold]

    per_class = {}
    for m in rashomon:
        per_class[m["class"]] = per_class.get(m["class"], 0) + 1

    if len(rashomon) < 3:
        return {
            "rep": rep_idx, "condition": condition_name,
            "n_models": len(models), "n_rashomon": len(rashomon),
            "per_class": per_class, "f_star_loss": float(best_loss),
            "error": "R(eps) too small",
        }

    # Compute MCR and CDR
    mcr, cdr, mean_pred_range = compute_mcr_cdr(
        rashomon, X_dev, y_dev, feature_names, seed+3
    )

    # Summary metrics
    causal_widths = [mcr[f"causal_{i+1}"]["MCR_width"] for i in range(N_CAUSAL)]
    corr_widths = [mcr[f"corr_{i+1}"]["MCR_width"] for i in range(N_CORRELATED)]
    noise_widths = [mcr[f"noise_{i+1}"]["MCR_width"] for i in range(N_NOISE_FEATURES)]
    all_widths = [mcr[f]["MCR_width"] for f in feature_names]

    elapsed = time.time() - t0

    return {
        "rep": rep_idx,
        "condition": condition_name,
        "sigma": sigma,
        "rho": rho,
        "n_models": len(models),
        "n_rashomon": len(rashomon),
        "per_class": per_class,
        "f_star_loss": float(best_loss),
        "cdr": cdr,
        "mean_pred_range": mean_pred_range,
        "mean_causal_mcr_width": float(np.mean(causal_widths)),
        "mean_corr_mcr_width": float(np.mean(corr_widths)),
        "mean_noise_mcr_width": float(np.mean(noise_widths)),
        "max_mcr_width": float(np.max(all_widths)),
        "mean_mcr_width": float(np.mean(all_widths)),
        "mcr_full": mcr,
        "elapsed": elapsed,
        "error": None,
    }


# ============================================================
# MAIN
# ============================================================

def aggregate_and_report(all_results):
    """Aggregate results across replications and report."""
    print(f"\n{'='*80}")
    print(f"SIMULATION RESULTS")
    print(f"{'='*80}")

    summary_rows = []

    for cond_name, predicted_cell in PREDICTED_CELLS.items():
        results = [r for r in all_results if r["condition"] == cond_name and r.get("error") is None]
        n_ok = len(results)
        n_total = len([r for r in all_results if r["condition"] == cond_name])

        if n_ok == 0:
            print(f"\n{cond_name}: 0/{n_total} successful")
            continue

        cdrs = [r["cdr"] for r in results]
        rashomon_sizes = [r["n_rashomon"] for r in results]
        causal_widths = [r["mean_causal_mcr_width"] for r in results]
        corr_widths = [r["mean_corr_mcr_width"] for r in results]
        noise_widths = [r["mean_noise_mcr_width"] for r in results]
        max_widths = [r["max_mcr_width"] for r in results]
        pred_ranges = [r["mean_pred_range"] for r in results]

        sigma = results[0]["sigma"]
        rho = results[0]["rho"]

        print(f"\n{'─'*80}")
        print(f"Condition: {cond_name} (σ={sigma}, ρ={rho})")
        print(f"Predicted cell: {predicted_cell}")
        print(f"Successful: {n_ok}/{n_total}")
        print(f"  R(ε) size:        median={np.median(rashomon_sizes):.0f}, "
              f"IQR=[{np.percentile(rashomon_sizes,25):.0f}, {np.percentile(rashomon_sizes,75):.0f}]")
        print(f"  CDR:              median={np.median(cdrs):.4f}, "
              f"IQR=[{np.percentile(cdrs,25):.4f}, {np.percentile(cdrs,75):.4f}]")
        print(f"  Mean pred range:  median={np.median(pred_ranges):.4f}")
        print(f"  Causal MCR width: median={np.median(causal_widths):.4f}, "
              f"IQR=[{np.percentile(causal_widths,25):.4f}, {np.percentile(causal_widths,75):.4f}]")
        print(f"  Corr MCR width:   median={np.median(corr_widths):.4f}")
        print(f"  Noise MCR width:  median={np.median(noise_widths):.4f}")
        print(f"  Max MCR width:    median={np.median(max_widths):.4f}")

        # Classify observed cell
        wide_mcr = np.median(max_widths) > 0.05
        high_cdr = np.median(cdrs) > 0.01
        if wide_mcr and high_cdr:
            observed = "AMBIGUOUS"
        elif wide_mcr and not high_cdr:
            observed = "DIVERGENT"
        elif not wide_mcr and high_cdr:
            observed = "DISCORDANT"
        else:
            observed = "CONVERGENT"

        match = "✓" if observed == predicted_cell else "✗"
        print(f"  Observed cell:    {observed} {match}")

        summary_rows.append({
            "condition": cond_name,
            "sigma": sigma,
            "rho": rho,
            "predicted": predicted_cell,
            "observed": observed,
            "match": observed == predicted_cell,
            "n_successful": n_ok,
            "median_rashomon_size": float(np.median(rashomon_sizes)),
            "median_cdr": float(np.median(cdrs)),
            "median_causal_mcr": float(np.median(causal_widths)),
            "median_corr_mcr": float(np.median(corr_widths)),
            "median_noise_mcr": float(np.median(noise_widths)),
            "median_max_mcr": float(np.median(max_widths)),
            "median_pred_range": float(np.median(pred_ranges)),
        })

    # Summary table
    print(f"\n{'='*80}")
    print(f"SUMMARY TABLE")
    print(f"{'='*80}")
    print(f"{'Condition':25s} {'Predicted':12s} {'Observed':12s} {'Match':6s} "
          f"{'R(ε)':>6s} {'CDR':>8s} {'MaxMCR':>8s}")
    for row in summary_rows:
        m = "✓" if row["match"] else "✗"
        print(f"{row['condition']:25s} {row['predicted']:12s} {row['observed']:12s} {m:6s} "
              f"{row['median_rashomon_size']:6.0f} {row['median_cdr']:8.4f} "
              f"{row['median_max_mcr']:8.4f}")

    n_match = sum(1 for r in summary_rows if r["match"])
    print(f"\nPredictions confirmed: {n_match}/{len(summary_rows)}")

    return summary_rows


def main():
    parser = argparse.ArgumentParser(description="Simulation study for 2×2 matrix validation")
    parser.add_argument("--n-reps", type=int, default=50,
                        help="Replications per condition")
    parser.add_argument("--n-workers", type=int, default=None,
                        help="Parallel workers (default: cpu_count - 1)")
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs("simulation_outputs", exist_ok=True)
    t0 = time.time()

    # Build task list: all conditions × all reps
    tasks = []
    for cond_name, params in CONDITIONS.items():
        cond_seed = args.seed + hash(cond_name) % 10000
        for rep in range(args.n_reps):
            tasks.append((rep, cond_name, params["sigma"], params["rho"], cond_seed))

    total = len(tasks)
    print(f"Simulation study: {len(CONDITIONS)} conditions × {args.n_reps} reps = {total} tasks")

    if args.sequential:
        print("Running sequentially...")
        all_results = []
        for i, task in enumerate(tasks):
            result = run_single_replication(task)
            all_results.append(result)
            elapsed = time.time() - t0
            eta = (elapsed / (i+1)) * (total - i - 1)
            status = "OK" if not result.get("error") else result["error"]
            print(f"  [{i+1}/{total}] {task[1]} rep={task[0]} → {status} "
                  f"(ETA {eta/60:.0f}min)")
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        n_workers = args.n_workers or max(1, mp.cpu_count() - 1)
        print(f"Running with {n_workers} workers (spawn)...")

        completed = 0
        all_results = []
        with ctx.Pool(n_workers) as pool:
            for result in pool.imap_unordered(run_single_replication, tasks):
                completed += 1
                elapsed = time.time() - t0
                eta = (elapsed / completed) * (total - completed)
                status = "OK" if not result.get("error") else result["error"]
                if completed % 10 == 0 or completed == total:
                    print(f"  [{completed}/{total}] {result['condition']} "
                          f"rep={result['rep']} → {status} (ETA {eta/60:.0f}min)")
                all_results.append(result)

    total_time = time.time() - t0
    print(f"\nCompleted in {total_time:.0f}s ({total_time/60:.1f} min)")

    # Aggregate
    summary = aggregate_and_report(all_results)

    # Save
    df = pd.DataFrame(summary)
    df.to_csv("simulation_outputs/simulation_summary.csv", index=False)

    # Save full results (without model objects)
    clean_results = []
    for r in all_results:
        cr = {k: v for k, v in r.items() if k != "mcr_full"}
        clean_results.append(cr)
    with open("simulation_outputs/simulation_full.json", "w") as f:
        json.dump(clean_results, f, indent=2)

    # Save per-condition MCR details
    for cond_name in CONDITIONS:
        cond_results = [r for r in all_results
                        if r["condition"] == cond_name and r.get("error") is None]
        if cond_results and "mcr_full" in cond_results[0]:
            rows = []
            for r in cond_results:
                for fname, vals in r["mcr_full"].items():
                    rows.append({
                        "rep": r["rep"], "feature": fname,
                        **vals,
                    })
            pd.DataFrame(rows).to_csv(
                f"simulation_outputs/mcr_detail_{cond_name}.csv", index=False
            )

    print(f"\nSaved: simulation_outputs/simulation_summary.csv")
    print(f"Saved: simulation_outputs/simulation_full.json")
    print(f"Saved: simulation_outputs/mcr_detail_*.csv")


if __name__ == "__main__":
    main()
