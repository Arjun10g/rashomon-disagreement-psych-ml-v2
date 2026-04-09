"""
Main pipeline orchestrator — v3.

Sobol retraining across model classes. Unified Rashomon set.
One F*. No tier distinction.

Usage:
    python main.py                    # Full run (skip RID)
    python main.py --skip-rid         # Same (default)
    python main.py --step rid         # RID only (overnight)
    python main.py --sensitivity      # Drop general_health + sleep_disorder
    python main.py --synthetic        # Test with synthetic data
"""

import os
import sys
import json
import time
import pickle
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    FEATURE_NAMES, MASTER_SEED, TEST_SIZE, VALIDATION_SIZE,
    SOBOL_N_LOGREG, SOBOL_N_RF, SOBOL_N_XGB,
    SOBOL_LOGREG_SPACE, SOBOL_RF_SPACE, SOBOL_XGB_SPACE,
    EPSILON_PCT, MCR_N_PERMUTATIONS, MCR_MAX_MODELS,
    PM_CLASSIFICATION_THRESHOLD, OUTPUT_DIR, TABLE_DIR, FIGURE_DIR,
)


def ensure_dirs():
    for d in [OUTPUT_DIR, TABLE_DIR, FIGURE_DIR, "data"]:
        os.makedirs(d, exist_ok=True)


def run_pipeline(args):
    ensure_dirs()
    t_start = time.time()

    # Handle sensitivity
    if hasattr(args, 'sensitivity') and args.sensitivity:
        import config
        config.SENSITIVITY_DROP_TAUTOLOGICAL = True
        print("  [SENSITIVITY] Will drop general_health and sleep_disorder")

    # ============================================================
    # [1/8] LOAD DATA
    # ============================================================
    print("=" * 60)
    print("[1/8] DATA LOADING")
    print("=" * 60)

    if args.synthetic:
        from src.data import generate_synthetic_data
        print("  Using SYNTHETIC data for testing")
        X, y = generate_synthetic_data(n=2000, p=30, seed=MASTER_SEED)
    else:
        from src.data import preprocess_nhanes
        X, y, comparison, _ = preprocess_nhanes(
            cache_path="data/nhanes_preprocessed.pkl"
        )
        if comparison is not None:
            comparison.to_csv(f"{TABLE_DIR}/sample_comparison.csv")

    feature_names = list(X.columns)
    print(f"  Final: n={len(y)}, p={X.shape[1]}, prevalence={y.mean():.3f}")

    # ============================================================
    # [2/8] TRAIN-TEST-VAL SPLIT
    # ============================================================
    print("\n" + "=" * 60)
    print("[2/8] TRAIN-TEST SPLIT")
    print("=" * 60)

    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=MASTER_SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=VALIDATION_SIZE, stratify=y_dev,
        random_state=MASTER_SEED + 1
    )

    print(f"  Development: n={len(X_dev)} (train={len(X_train)}, val={len(X_val)})")
    print(f"  Test (held out): n={len(X_test)}")
    print(f"  Depression prevalence: dev={y_dev.mean():.3f}, test={y_test.mean():.3f}")

    # ============================================================
    # [3/8] STEP 0: RASHOMON RATIO DIAGNOSTIC
    # ============================================================
    print("\n" + "=" * 60)
    print("[3/8] STEP 0: RASHOMON RATIO DIAGNOSTIC")
    print("=" * 60)

    from src.step0 import run_step0
    step0_results = run_step0(X_dev, y_dev)

    # Save
    with open(f"{OUTPUT_DIR}/step0_results.json", "w") as f:
        # Convert numpy types for JSON
        clean = {}
        for k, v in step0_results.items():
            if isinstance(v, dict):
                clean[k] = {kk: float(vv) if isinstance(vv, (np.floating, float)) else vv
                            for kk, vv in v.items()}
            elif isinstance(v, (np.floating, float)):
                clean[k] = float(v)
            else:
                clean[k] = v
        json.dump(clean, f, indent=2, default=str)

    # ============================================================
    # [4/8] SOBOL RASHOMON CONSTRUCTION
    # ============================================================
    print("\n" + "=" * 60)
    print("[4/8] SOBOL RASHOMON CONSTRUCTION")
    print("=" * 60)

    from src.rashomon_sobol import SobolRashomonSet

    sobol = SobolRashomonSet(
        n_logreg=SOBOL_N_LOGREG,
        n_rf=SOBOL_N_RF,
        n_xgb=SOBOL_N_XGB,
        logreg_space=SOBOL_LOGREG_SPACE,
        rf_space=SOBOL_RF_SPACE,
        xgb_space=SOBOL_XGB_SPACE,
        seed=MASTER_SEED,
    )
    sobol.fit(X_train, y_train, X_val, y_val, verbose=True)

    # Use 1SE from Step 0 if available
    if "best_se" in step0_results:
        sobol.f_star_se = step0_results["best_se"]

    # Filter at multiple epsilons
    print("\n  ε-sensitivity analysis:")
    eps_results = sobol.filter_at_multiple_epsilons(
        epsilons=EPSILON_PCT, verbose=True
    )

    # Use primary epsilon (first in list) for main analysis
    primary_eps = EPSILON_PCT[0]
    sobol.filter_rashomon(primary_eps, epsilon_type="pct", verbose=True)
    sobol.summary()

    # Save
    pickle.dump(sobol, open(f"{OUTPUT_DIR}/sobol_rashomon.pkl", "wb"))
    with open(f"{OUTPUT_DIR}/filter_stats.json", "w") as f:
        json.dump({
            "f_star_class": sobol.f_star["class"],
            "f_star_loss": float(sobol.f_star_loss),
            "primary_epsilon": primary_eps,
            "n_in_rashomon": len(sobol.rashomon_set),
            "epsilon_sensitivity": {
                str(k): {kk: vv for kk, vv in v.items() if kk != "loss_range"}
                for k, v in eps_results.items()
            },
        }, f, indent=2, default=str)

    # Complexity distribution
    cdf = sobol.complexity_distribution()
    cdf.to_csv(f"{TABLE_DIR}/complexity_distribution.csv", index=False)

    # ============================================================
    # [5/8] PREDICTIVE MULTIPLICITY
    # ============================================================
    print("\n" + "=" * 60)
    print("[5/8] PREDICTIVE MULTIPLICITY")
    print("=" * 60)

    from src.predictive_multiplicity import (
        compute_predictive_multiplicity, apply_2x2_matrix
    )

    # Predictions on dev set
    all_preds_dev = sobol.predict_all(X_dev)
    pm_dev = compute_predictive_multiplicity(
        all_preds_dev, threshold=PM_CLASSIFICATION_THRESHOLD
    )

    # Predictions on test set
    all_preds_test = sobol.predict_all(X_test)
    pm_test = compute_predictive_multiplicity(
        all_preds_test, threshold=PM_CLASSIFICATION_THRESHOLD
    )

    print(f"  Dev CDR:  {pm_dev['classification_disagreement_rate']:.4f}")
    print(f"  Dev mean pred range: {pm_dev['mean_prediction_range']:.4f}")
    print(f"  Dev max pred range:  {pm_dev['max_prediction_range']:.4f}")
    print(f"  Test CDR: {pm_test['classification_disagreement_rate']:.4f}")
    print(f"  Test mean pred range: {pm_test['mean_prediction_range']:.4f}")

    # Save (without large arrays)
    pm_save = {k: v for k, v in pm_dev.items()
               if not isinstance(v, np.ndarray)}
    with open(f"{OUTPUT_DIR}/pm_results.json", "w") as f:
        json.dump({"dev": pm_save, "test": {
            k: v for k, v in pm_test.items() if not isinstance(v, np.ndarray)
        }}, f, indent=2)

    # ============================================================
    # [6/8] MCR COMPUTATION
    # ============================================================
    print("\n" + "=" * 60)
    print("[6/8] MCR COMPUTATION")
    print("=" * 60)

    from src.mcr import compute_mcr, mcr_saturation_curve

    models = sobol.get_models()

    # Saturation curve (does MCR stabilize?)
    print("  Running saturation check...")
    sat_sizes = [50, 100, 200, 300]
    sat_sizes = [s for s in sat_sizes if s <= len(models)]
    if sat_sizes:
        sat_results = mcr_saturation_curve(
            models, X_dev, y_dev, feature_names,
            sizes=sat_sizes, n_permutations=3, seed=MASTER_SEED,
            verbose=True,
        )

    # Full MCR
    print(f"\n  Full MCR computation...")
    mcr_summary, mr_matrix, mcr_df = compute_mcr(
        models, X_dev, y_dev, feature_names,
        n_permutations=MCR_N_PERMUTATIONS,
        max_models=MCR_MAX_MODELS,
        seed=MASTER_SEED,
        verbose=True,
    )

    # Save
    mcr_df.to_csv(f"{TABLE_DIR}/mcr_summary.csv")
    pickle.dump(mcr_summary, open(f"{OUTPUT_DIR}/mcr_summary.pkl", "wb"))

    # ============================================================
    # [6.5/8] 2×2 MATRIX
    # ============================================================
    print("\n" + "=" * 60)
    print("[6.5/8] 2×2 DIAGNOSTIC MATRIX")
    print("=" * 60)

    classifications, matrix_info = apply_2x2_matrix(
        mcr_summary, pm_dev, feature_names
    )

    print(f"  2×2 Matrix counts: {matrix_info['counts']}")
    print(f"  MCR threshold: {matrix_info['mcr_threshold']:.4f}")
    print(f"  CDR: {matrix_info['cdr']:.4f}")

    # Print per-feature classification (top 10 by MCR width)
    sorted_feats = sorted(feature_names,
                          key=lambda f: mcr_summary[f]["MCR_width"],
                          reverse=True)
    for f in sorted_feats[:10]:
        print(f"  {f:25s}: width={mcr_summary[f]['MCR_width']:.4f} "
              f"→ {classifications[f]}")

    with open(f"{OUTPUT_DIR}/matrix_2x2.json", "w") as f:
        json.dump({
            "classifications": classifications,
            "counts": matrix_info["counts"],
            "mcr_threshold": float(matrix_info["mcr_threshold"]),
            "cdr": float(matrix_info["cdr"]),
        }, f, indent=2)

    # ============================================================
    # [7/8] CROSS-PAPER VALIDATION
    # ============================================================
    print("\n" + "=" * 60)
    print("[7/8] CROSS-PAPER VALIDATION")
    print("=" * 60)

    from src.cross_paper import run_cross_paper_validation
    cp_results = run_cross_paper_validation(
        mcr_summary, mcr_df, feature_names, verbose=True
    )

    # ============================================================
    # [8/8] SEED STABILITY CHECK
    # ============================================================
    print("\n" + "=" * 60)
    print("[8/8] SEED STABILITY CHECK (XGBoost)")
    print("=" * 60)

    from xgboost import XGBClassifier
    from sklearn.metrics import log_loss as sk_log_loss

    # Find best XGBoost config from Sobol set
    xgb_models = [m for m in sobol.models if m["class"] == "xgb"]
    if xgb_models:
        best_xgb = min(xgb_models, key=lambda m: m["val_loss"])
        best_config = best_xgb["config"]
        print(f"  Best XGBoost config: {best_config}")

        # Refit 20 times with different seeds
        seed_importances = []
        for seed_i in range(20):
            xgb = XGBClassifier(
                n_estimators=int(best_config.get("n_estimators", 100)),
                max_depth=int(best_config.get("max_depth", 3)),
                learning_rate=float(best_config.get("learning_rate", 0.05)),
                subsample=float(best_config.get("subsample", 0.8)),
                colsample_bytree=float(best_config.get("colsample_bytree", 0.7)),
                reg_alpha=float(best_config.get("reg_alpha", 0)),
                reg_lambda=float(best_config.get("reg_lambda", 1.0)),
                min_child_weight=int(best_config.get("min_child_weight", 5)),
                eval_metric="logloss", random_state=seed_i * 1000, n_jobs=1,
            )
            xgb.fit(X_train, y_train)
            imp = xgb.feature_importances_
            seed_importances.append(imp)

        seed_imp_array = np.array(seed_importances)
        seed_std = np.std(seed_imp_array, axis=0)
        seed_mean = np.mean(seed_imp_array, axis=0)

        print(f"\n  Seed stability (20 seeds, same config):")
        print(f"  {'Feature':25s} {'Mean imp':>10s} {'Std':>8s} {'CV':>8s}")
        sorted_idx = np.argsort(seed_mean)[::-1]
        for idx in sorted_idx[:10]:
            cv = seed_std[idx] / seed_mean[idx] if seed_mean[idx] > 0 else 0
            print(f"  {feature_names[idx]:25s} {seed_mean[idx]:10.4f} "
                  f"{seed_std[idx]:8.4f} {cv:8.2f}")

        # Save
        seed_df = pd.DataFrame({
            "feature": feature_names,
            "mean_importance": seed_mean,
            "std_importance": seed_std,
            "cv": seed_std / np.maximum(seed_mean, 1e-10),
        }).sort_values("mean_importance", ascending=False)
        seed_df.to_csv(f"{TABLE_DIR}/seed_stability.csv", index=False)
    else:
        print("  No XGBoost models found, skipping seed stability check.")

    # ============================================================
    # DONE
    # ============================================================

    # Generate figures
    from src.viz import generate_all_figures
    try:
        seed_df_path = f"{TABLE_DIR}/seed_stability.csv"
        seed_df_for_fig = pd.read_csv(seed_df_path) if os.path.exists(seed_df_path) else None
    except Exception:
        seed_df_for_fig = None

    generate_all_figures(
        step0_results=step0_results,
        sobol=sobol,
        mcr_summary=mcr_summary,
        mcr_df=mcr_df,
        pm_results=pm_dev,
        classifications=classifications,
        feature_names=feature_names,
        seed_df=seed_df_for_fig,
    )

    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"CORE PIPELINE COMPLETE in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"{'='*60}")
    print(f"  Outputs in: {OUTPUT_DIR}/")
    print(f"  Tables in:  {TABLE_DIR}/")
    print(f"  Figures in: {FIGURE_DIR}/")

    # Run RID if requested
    if hasattr(args, 'with_rid') and args.with_rid:
        print("\n" + "=" * 60)
        print("STARTING RID (this will take a while)...")
        print("=" * 60)
        run_rid_standalone(args)


def main():
    parser = argparse.ArgumentParser(description="Rashomon analysis pipeline v3")
    parser.add_argument("--skip-rid", action="store_true", default=True,
                        help="Skip RID (default: skip)")
    parser.add_argument("--with-rid", action="store_true",
                        help="Run RID after core pipeline (overnight)")
    parser.add_argument("--step", type=str, default=None,
                        help="Run a specific step only (e.g., 'rid')")
    parser.add_argument("--synthetic", action="store_true",
                        help="Use synthetic data for testing")
    parser.add_argument("--sensitivity", action="store_true",
                        help="Drop quasi-tautological features")
    args = parser.parse_args()

    if args.step == "rid":
        print("Running RID only...")
        run_rid_standalone(args)
        return

    run_pipeline(args)


def run_rid_standalone(args):
    """Run RID as a standalone overnight job."""
    ensure_dirs()
    from src.data import preprocess_nhanes
    from src.rid import run_rid, save_rid_results
    from config import (
        SOBOL_LOGREG_SPACE, SOBOL_RF_SPACE, SOBOL_XGB_SPACE,
        RID_N_BOOTSTRAPS, RID_MCR_SUBSAMPLE, RID_N_PERMUTATIONS,
        MASTER_SEED, FEATURE_NAMES,
    )

    # Handle sensitivity
    if hasattr(args, 'sensitivity') and args.sensitivity:
        import config
        config.SENSITIVITY_DROP_TAUTOLOGICAL = True

    X, y, _, _ = preprocess_nhanes(cache_path="data/nhanes_preprocessed.pkl")
    feature_names = list(X.columns)

    # Reduced model budget for RID (200 per bootstrap, not 750)
    rid_config = {
        "seed": MASTER_SEED,
        "n_logreg": 15,
        "n_rf": 60,
        "n_xgb": 125,
        "logreg_space": SOBOL_LOGREG_SPACE,
        "rf_space": SOBOL_RF_SPACE,
        "xgb_space": SOBOL_XGB_SPACE,
        "epsilon": 0.05,
        "n_permutations": RID_N_PERMUTATIONS,
        "mcr_max_models": RID_MCR_SUBSAMPLE,
    }

    n_workers = max(1, os.cpu_count() - 2) if os.cpu_count() else 4
    print(f"  Using {n_workers} parallel workers")

    rid_results = run_rid(
        X, y, feature_names, rid_config,
        n_bootstraps=RID_N_BOOTSTRAPS,
        n_workers=n_workers,
        verbose=True,
    )

    save_rid_results(rid_results, OUTPUT_DIR)
    print("\nRID COMPLETE.")


if __name__ == "__main__":
    main()
