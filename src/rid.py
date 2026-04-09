"""
Rashomon Importance Distribution (RID).

Per Donnelly, Katta, Rudin & Browne (NeurIPS 2023):
Bootstrap the dataset B times. For each bootstrap:
  1. Resample data with replacement
  2. Train-test split within resample
  3. Construct full Rashomon set (Sobol retraining across classes)
  4. Find F*_i for this bootstrap (may be different class)
  5. Filter to R(ε)
  6. Compute MCR for all features
  7. Store the MCR distribution

Average the MCR CDFs across bootstraps → RID.

Key output: which class produces F* across bootstraps.
If F* is LogReg in 40% and XGBoost in 35%, no principled basis for choosing.
"""

import numpy as np
import pandas as pd
import time
import os
import pickle
from multiprocessing import Pool, cpu_count
from sklearn.model_selection import train_test_split

from src.rashomon_sobol import SobolRashomonSet
from src.mcr import compute_mcr


def _run_single_bootstrap(args):
    """
    Run one RID bootstrap iteration. Designed for multiprocessing.Pool.

    Parameters (packed as tuple for Pool.map):
        boot_idx, X, y, feature_names, config
    """
    boot_idx, X_arr, y_arr, feature_names, config = args

    rng = np.random.RandomState(config["seed"] + boot_idx)

    # 1. Resample with replacement
    n = len(y_arr)
    idx = rng.choice(n, size=n, replace=True)
    X_boot = X_arr[idx]
    y_boot = y_arr[idx]

    # 2. Split within resample
    X_dev, X_test, y_dev, y_test = train_test_split(
        X_boot, y_boot, test_size=0.2,
        stratify=y_boot, random_state=config["seed"] + boot_idx
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.2,
        stratify=y_dev, random_state=config["seed"] + boot_idx + 1
    )

    # 3. Construct Rashomon set
    sobol = SobolRashomonSet(
        n_logreg=config["n_logreg"],
        n_rf=config["n_rf"],
        n_xgb=config["n_xgb"],
        logreg_space=config["logreg_space"],
        rf_space=config["rf_space"],
        xgb_space=config["xgb_space"],
        seed=config["seed"] + boot_idx * 100,
    )
    sobol.fit(X_train, y_train, X_val, y_val, verbose=False)

    # 4. Filter to R(ε)
    sobol.filter_rashomon(config["epsilon"], epsilon_type="pct", verbose=False)

    if len(sobol.rashomon_set) < 3:
        return {
            "boot_idx": boot_idx,
            "f_star_class": sobol.f_star["class"],
            "f_star_loss": float(sobol.f_star_loss),
            "n_in_rashomon": len(sobol.rashomon_set),
            "mcr_summary": None,
            "error": "Too few models in R(ε)",
        }

    # 5. Compute MCR
    models = sobol.get_models()
    mcr_summary, _, _ = compute_mcr(
        models, X_dev, y_dev, feature_names,
        n_permutations=config["n_permutations"],
        max_models=config["mcr_max_models"],
        seed=config["seed"] + boot_idx,
        verbose=False,
    )

    # 6. Extract per-feature MCR values
    mcr_result = {}
    for feat in feature_names:
        mcr_result[feat] = {
            "MCR_minus": mcr_summary[feat]["MCR_minus"],
            "MCR_plus": mcr_summary[feat]["MCR_plus"],
            "MCR_width": mcr_summary[feat]["MCR_width"],
            "MCR_mean": mcr_summary[feat]["MCR_mean"],
        }

    # Per-class count in R(ε)
    per_class = {}
    for m in sobol.rashomon_set:
        per_class[m["class"]] = per_class.get(m["class"], 0) + 1

    return {
        "boot_idx": boot_idx,
        "f_star_class": sobol.f_star["class"],
        "f_star_loss": float(sobol.f_star_loss),
        "n_in_rashomon": len(sobol.rashomon_set),
        "per_class": per_class,
        "mcr_summary": mcr_result,
        "error": None,
    }


def run_rid(X, y, feature_names, config, n_bootstraps=100,
            n_workers=None, verbose=True):
    """
    Run the full RID analysis.

    Parameters
    ----------
    X : np.ndarray or pd.DataFrame
    y : np.ndarray or pd.Series
    feature_names : list of str
    config : dict with keys:
        seed, n_logreg, n_rf, n_xgb, logreg_space, rf_space, xgb_space,
        epsilon, n_permutations, mcr_max_models
    n_bootstraps : int
    n_workers : int or None (defaults to cpu_count - 1)
    verbose : bool

    Returns
    -------
    rid_results : dict with:
        per_feature : {feat: {median, q25, q75, p05, p95, values}}
        f_star_distribution : {class: count}
        n_successful : int
        boot_results : list of per-bootstrap results
    """
    if n_workers is None:
        n_workers = max(1, cpu_count() - 1)

    X_arr = np.array(X)
    y_arr = np.array(y)

    if verbose:
        print("=" * 60)
        print("RID: RASHOMON IMPORTANCE DISTRIBUTION")
        print("=" * 60)
        print(f"  Bootstraps: {n_bootstraps}")
        print(f"  Workers: {n_workers}")
        print(f"  Models per bootstrap: {config['n_logreg']}LR + "
              f"{config['n_rf']}RF + {config['n_xgb']}XGB")
        print(f"  MCR subsample: {config['mcr_max_models']}")
        print(f"  ε: {config['epsilon']}")

    # Build args for each bootstrap
    args_list = [
        (i, X_arr, y_arr, feature_names, config)
        for i in range(n_bootstraps)
    ]

    t0 = time.time()

    if n_workers == 1:
        # Sequential (for debugging)
        results = []
        for i, args in enumerate(args_list):
            if verbose and i % 10 == 0:
                elapsed = time.time() - t0
                eta = (elapsed / max(i, 1)) * (n_bootstraps - i)
                print(f"  Bootstrap {i}/{n_bootstraps} "
                      f"({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)")
            results.append(_run_single_bootstrap(args))
    else:
        # Parallel
        if verbose:
            print(f"  Launching {n_bootstraps} bootstraps across {n_workers} workers...")
        with Pool(n_workers) as pool:
            results = pool.map(_run_single_bootstrap, args_list)

    elapsed = time.time() - t0

    # Aggregate results
    successful = [r for r in results if r["error"] is None]
    n_successful = len(successful)

    if verbose:
        n_failed = len(results) - n_successful
        print(f"\n  Completed in {elapsed:.0f}s ({elapsed/60:.1f} min)")
        print(f"  Successful: {n_successful}/{n_bootstraps}")
        if n_failed > 0:
            print(f"  Failed: {n_failed}")

    # F* class distribution
    f_star_dist = {}
    for r in successful:
        cls = r["f_star_class"]
        f_star_dist[cls] = f_star_dist.get(cls, 0) + 1

    if verbose:
        print(f"\n  F* class distribution across bootstraps:")
        for cls, count in sorted(f_star_dist.items(), key=lambda x: -x[1]):
            print(f"    {cls}: {count}/{n_successful} "
                  f"({100*count/n_successful:.1f}%)")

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
            "width_values": widths,
            "mean_median": float(np.median(means)),
            "mean_values": means,
            "minus_median": float(np.median(minus)),
            "plus_median": float(np.median(plus_)),
        }

    if verbose:
        print(f"\n  RID Summary (top 10 by median MCR width):")
        sorted_feats = sorted(feature_names,
                              key=lambda f: per_feature[f]["width_median"],
                              reverse=True)
        print(f"  {'Feature':25s} {'Median':>8s} {'IQR':>12s} {'90% CI':>16s}")
        for feat in sorted_feats[:10]:
            pf = per_feature[feat]
            print(f"  {feat:25s} {pf['width_median']:8.4f} "
                  f"[{pf['width_q25']:.4f}, {pf['width_q75']:.4f}] "
                  f"[{pf['width_p05']:.4f}, {pf['width_p95']:.4f}]")

    return {
        "per_feature": per_feature,
        "f_star_distribution": f_star_dist,
        "n_successful": n_successful,
        "n_bootstraps": n_bootstraps,
        "elapsed_seconds": elapsed,
        "boot_results": results,
    }


def save_rid_results(rid_results, output_dir="outputs"):
    """Save RID results to disk."""
    import json

    # Save full results as pickle
    pickle.dump(rid_results,
                open(os.path.join(output_dir, "rid_results.pkl"), "wb"))

    # Save summary as JSON (without large arrays)
    summary = {
        "f_star_distribution": rid_results["f_star_distribution"],
        "n_successful": rid_results["n_successful"],
        "n_bootstraps": rid_results["n_bootstraps"],
        "elapsed_seconds": rid_results["elapsed_seconds"],
        "per_feature": {
            feat: {k: v for k, v in vals.items()
                   if not isinstance(v, list)}
            for feat, vals in rid_results["per_feature"].items()
        },
    }
    with open(os.path.join(output_dir, "rid_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Save per-feature table
    rows = []
    for feat, vals in rid_results["per_feature"].items():
        rows.append({
            "feature": feat,
            "width_median": vals["width_median"],
            "width_q25": vals["width_q25"],
            "width_q75": vals["width_q75"],
            "width_p05": vals["width_p05"],
            "width_p95": vals["width_p95"],
            "mean_median": vals["mean_median"],
            "minus_median": vals["minus_median"],
            "plus_median": vals["plus_median"],
        })
    df = pd.DataFrame(rows).sort_values("width_median", ascending=False)
    df.to_csv(os.path.join(output_dir, "tables", "rid_summary.csv"), index=False)

    print(f"  RID results saved to {output_dir}/")
