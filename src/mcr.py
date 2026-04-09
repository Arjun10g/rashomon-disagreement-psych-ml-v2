"""
Model Class Reliance (MCR) computation.

Per Fisher, Rudin, & Dominici (2019):
  MR(f, j) = E[L(f, X_permuted_j, Y)] / E[L(f, X, Y)]
  MCR⁻(j) = min MR(f, j) over f in R(ε)
  MCR⁺(j) = max MR(f, j) over f in R(ε)
  MCR width = MCR⁺ - MCR⁻

Works with any list of sklearn-compatible models (not tied to RashomonGB).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from tqdm import tqdm


def compute_mr(model, X, y, feature_idx, n_permutations=5, rng=None):
    """
    Compute Model Reliance for a single model on a single feature.

    MR = mean(loss with feature permuted) / loss without permutation.
    MR > 1 means the model relies on this feature.
    MR = 1 means it doesn't.

    Parameters
    ----------
    model : sklearn-compatible model with predict_proba
    X : np.ndarray or pd.DataFrame
    y : np.ndarray
    feature_idx : int
    n_permutations : int
    rng : np.random.RandomState or None

    Returns
    -------
    float : Model Reliance ratio
    """
    if rng is None:
        rng = np.random.RandomState(42)

    X_arr = np.array(X)
    y_arr = np.array(y)

    # Original loss
    p_orig = model.predict_proba(X_arr)[:, 1]
    loss_orig = log_loss(y_arr, np.clip(p_orig, 1e-7, 1 - 1e-7))

    if loss_orig < 1e-10:
        return 1.0  # Perfect model, no reliance measurable

    # Permuted losses
    permuted_losses = []
    for _ in range(n_permutations):
        X_perm = X_arr.copy()
        X_perm[:, feature_idx] = rng.permutation(X_perm[:, feature_idx])
        p_perm = model.predict_proba(X_perm)[:, 1]
        loss_perm = log_loss(y_arr, np.clip(p_perm, 1e-7, 1 - 1e-7))
        permuted_losses.append(loss_perm)

    mr = np.mean(permuted_losses) / loss_orig
    return mr


def compute_mcr(models, X, y, feature_names, n_permutations=5,
                max_models=None, seed=42, verbose=True):
    """
    Compute MCR across a Rashomon set for all features.

    Parameters
    ----------
    models : list of sklearn-compatible models
    X : pd.DataFrame or np.ndarray
    y : np.ndarray or pd.Series
    feature_names : list of str
    n_permutations : int
    max_models : int or None
        Subsample models if set is large.
    seed : int
    verbose : bool

    Returns
    -------
    mcr_summary : dict of {feature: {MCR_minus, MCR_plus, MCR_width, MCR_mean, MR_values}}
    mr_matrix : np.ndarray of shape (n_models, n_features)
    mcr_df : pd.DataFrame summary table
    """
    rng = np.random.RandomState(seed)
    X_arr = np.array(X)
    y_arr = np.array(y)
    n_features = len(feature_names)

    # Subsample models if needed
    if max_models and len(models) > max_models:
        indices = rng.choice(len(models), max_models, replace=False)
        models_sub = [models[i] for i in indices]
        if verbose:
            print(f"  Subsampling {max_models} from {len(models)} models for MCR")
    else:
        models_sub = models

    n_models = len(models_sub)

    if verbose:
        print(f"Computing MCR: {n_models} models × {n_features} features "
              f"× {n_permutations} permutations")

    # Compute MR for each model × each feature (sequential, no joblib)
    mr_matrix = np.zeros((n_models, n_features))
    iterator = tqdm(range(n_models), desc="MCR") if verbose else range(n_models)

    for i in iterator:
        model = models_sub[i]
        model_rng = np.random.RandomState(seed + i)
        for j in range(n_features):
            mr_matrix[i, j] = compute_mr(
                model, X_arr, y_arr, j,
                n_permutations=n_permutations, rng=model_rng
            )

    # Compute MCR summary
    mcr_summary = {}
    for j, fname in enumerate(feature_names):
        mr_values = mr_matrix[:, j]
        mcr_summary[fname] = {
            "MCR_minus": float(np.min(mr_values)),
            "MCR_plus": float(np.max(mr_values)),
            "MCR_width": float(np.max(mr_values) - np.min(mr_values)),
            "MCR_mean": float(np.mean(mr_values)),
            "MR_values": mr_values.tolist(),
        }

    # Create summary DataFrame
    mcr_df = pd.DataFrame({
        fname: {
            "MCR_minus": mcr_summary[fname]["MCR_minus"],
            "MCR_plus": mcr_summary[fname]["MCR_plus"],
            "MCR_width": mcr_summary[fname]["MCR_width"],
            "MCR_mean": mcr_summary[fname]["MCR_mean"],
        }
        for fname in feature_names
    }).T
    mcr_df = mcr_df.sort_values("MCR_width", ascending=False)

    if verbose:
        print(f"\nMCR Summary (top 10 by width):")
        print(mcr_df.head(10).to_string())

    return mcr_summary, mr_matrix, mcr_df


def mcr_saturation_curve(models, X, y, feature_names,
                          sizes=[50, 100, 200, 300, 500],
                          n_permutations=3, seed=42, verbose=True):
    """
    Compute MCR at increasing model counts to check saturation.
    If MCR ranges stabilize, the Rashomon set is adequately sampled.
    """
    rng = np.random.RandomState(seed)
    results = {}

    for size in sizes:
        if size > len(models):
            size = len(models)
        indices = rng.choice(len(models), size, replace=False)
        models_sub = [models[i] for i in indices]

        _, _, mcr_df = compute_mcr(
            models_sub, X, y, feature_names,
            n_permutations=n_permutations, seed=seed, verbose=False
        )
        results[size] = mcr_df["MCR_width"].to_dict()

        if verbose:
            max_width = mcr_df["MCR_width"].max()
            mean_width = mcr_df["MCR_width"].mean()
            print(f"  n={size:4d}: max_width={max_width:.4f}, "
                  f"mean_width={mean_width:.4f}")

    return results
