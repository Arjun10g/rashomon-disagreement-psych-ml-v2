"""
Step 0: Rashomon Ratio Diagnostic.

Quick check: fit 5 algorithm families with symmetric tuning.
If inter-algorithm AUC range is small, the Rashomon set is large.
"""

import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, log_loss, make_scorer
from xgboost import XGBClassifier

from config import (
    STEP0_N_CONFIGS, STEP0_INNER_CV, CV_FOLDS, CV_REPEATS,
    RASHOMON_RATIO_LARGE, RASHOMON_RATIO_MODERATE, MASTER_SEED
)


MODEL_CLASSES = {
    "LogisticRegression": LogisticRegression,
    "RandomForestClassifier": RandomForestClassifier,
    "XGBClassifier": XGBClassifier,
}

# Optional: EBM
try:
    from interpret.glassbox import ExplainableBoostingClassifier
    MODEL_CLASSES["ExplainableBoostingClassifier"] = ExplainableBoostingClassifier
except ImportError:
    pass


def _build_param_grid(search_space):
    """Convert config search space to sklearn param distributions."""
    grid = {}
    for param, (dist_type, values) in search_space.items():
        if dist_type == "choice":
            grid[param] = values
        else:
            grid[param] = values  # fallback
    return grid


def _get_model(class_name, seed):
    """Instantiate a model with appropriate defaults."""
    cls = MODEL_CLASSES.get(class_name)
    if cls is None:
        raise ValueError(f"Unknown model class: {class_name}")

    if class_name == "LogisticRegression":
        return cls(max_iter=2000, random_state=seed)
    elif class_name == "RandomForestClassifier":
        return cls(random_state=seed, n_jobs=1)
    elif class_name == "XGBClassifier":
        return cls(eval_metric="logloss", random_state=seed, n_jobs=1)
    elif class_name == "ExplainableBoostingClassifier":
        return cls(random_state=seed, n_jobs=1)
    else:
        return cls(random_state=seed)


def run_step0(X, y, algo_params=None, verbose=True):
    """
    Run Step 0: Rashomon ratio diagnostic.

    Returns dict with per-algorithm AUC/loss and overall diagnostic.
    """
    from config import STEP0_ALGO_PARAMS
    if algo_params is None:
        algo_params = STEP0_ALGO_PARAMS

    if verbose:
        print("=" * 60)
        print("STEP 0: RASHOMON RATIO DIAGNOSTIC")
        print("=" * 60)
        print(f"  Algorithms: {list(algo_params.keys())}")
        print(f"  Configs per algo: {STEP0_N_CONFIGS}")
        print(f"  Outer CV: {CV_FOLDS}-fold x {CV_REPEATS} repeats")
        print(f"  Inner CV: {STEP0_INNER_CV}-fold")

    outer_cv = RepeatedStratifiedKFold(
        n_splits=CV_FOLDS, n_repeats=CV_REPEATS,
        random_state=MASTER_SEED
    )

    X_arr = np.array(X)
    y_arr = np.array(y)

    results = {}
    algo_aucs = {}
    algo_losses = {}

    for algo_name, algo_spec in algo_params.items():
        if verbose:
            print(f"  Fitting {algo_name}...")

        model_class = algo_spec["model_class"]
        search_space = algo_spec["search_space"]
        param_grid = _build_param_grid(search_space)

        # For LogReg with elasticnet, need special handling
        if model_class == "LogisticRegression" and \
           search_space.get("penalty", ("choice", ["l2"]))[1] == ["elasticnet"]:
            # Remove penalty and solver from grid — set on model directly
            fixed_params = {"penalty": "elasticnet", "solver": "saga"}
            param_grid = {k: v for k, v in param_grid.items()
                         if k not in ["penalty", "solver"]}
        else:
            fixed_params = {}

        try:
            fold_aucs = []
            fold_losses = []

            for train_idx, test_idx in outer_cv.split(X_arr, y_arr):
                X_tr, X_te = X_arr[train_idx], X_arr[test_idx]
                y_tr, y_te = y_arr[train_idx], y_arr[test_idx]

                # Inner CV for hyperparameter tuning
                base_model = _get_model(model_class, MASTER_SEED)
                for k, v in fixed_params.items():
                    setattr(base_model, k, v)

                n_iter = min(STEP0_N_CONFIGS, max(1, len(param_grid)))
                if param_grid:
                    search = RandomizedSearchCV(
                        base_model, param_grid,
                        n_iter=n_iter,
                        cv=STEP0_INNER_CV,
                        scoring="neg_log_loss",
                        random_state=MASTER_SEED,
                        n_jobs=1,
                        error_score=np.nan,
                    )
                    search.fit(X_tr, y_tr)
                    best = search.best_estimator_
                else:
                    base_model.fit(X_tr, y_tr)
                    best = base_model

                # Evaluate on outer fold
                p = best.predict_proba(X_te)[:, 1]
                auc = roc_auc_score(y_te, p)
                loss = log_loss(y_te, np.clip(p, 1e-7, 1 - 1e-7))
                fold_aucs.append(auc)
                fold_losses.append(loss)

            mean_auc = np.mean(fold_aucs)
            std_auc = np.std(fold_aucs)
            mean_loss = np.mean(fold_losses)
            std_loss = np.std(fold_losses)

            results[algo_name] = {
                "auc_mean": mean_auc, "auc_std": std_auc,
                "loss_mean": mean_loss, "loss_std": std_loss,
                "fold_aucs": fold_aucs, "fold_losses": fold_losses,
            }
            algo_aucs[algo_name] = mean_auc
            algo_losses[algo_name] = mean_loss

            if verbose:
                print(f"    AUC = {mean_auc:.4f} ± {std_auc:.4f}")
                print(f"    Loss = {mean_loss:.4f} ± {std_loss:.4f}")

        except Exception as e:
            if verbose:
                print(f"    [ERROR] {algo_name} failed: {e}")
            results[algo_name] = {"error": str(e)}

    # Summary
    valid_aucs = {k: v for k, v in algo_aucs.items()}
    valid_losses = {k: v for k, v in algo_losses.items()}

    if len(valid_aucs) >= 2:
        auc_range = max(valid_aucs.values()) - min(valid_aucs.values())
        best_algo = min(valid_losses, key=valid_losses.get)
        best_loss = valid_losses[best_algo]
        best_se = results[best_algo]["loss_std"]

        # Count fold wins
        if verbose:
            print(f"\n{'='*60}")
            print(f"STEP 0 RESULTS")
            print(f"{'='*60}")
            print(f"  Inter-algorithm AUC range: {auc_range:.4f}")
            print(f"  Best algorithm: {best_algo} (loss = {best_loss:.4f})")
            print(f"  1 SE threshold: {best_se:.4f}")

            if auc_range < RASHOMON_RATIO_LARGE:
                print(f"  Verdict: LARGE Rashomon ratio. Proceed to full analysis.")
            elif auc_range < RASHOMON_RATIO_MODERATE:
                print(f"  Verdict: MODERATE Rashomon ratio.")
            else:
                print(f"  Verdict: SMALL Rashomon ratio. One algorithm dominates.")

        results["auc_range"] = auc_range
        results["best_algo"] = best_algo
        results["best_loss"] = best_loss
        results["best_se"] = best_se
    else:
        if verbose:
            print("  WARNING: Fewer than 2 algorithms completed.")
        results["auc_range"] = None

    return results
