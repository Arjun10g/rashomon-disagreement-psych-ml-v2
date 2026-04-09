"""
Predictive Multiplicity Analysis.

Measures prediction-level disagreement across the Rashomon set.
CDR (Classification Disagreement Rate) = fraction of individuals
whose classification changes across models.

Combined with MCR (feature-level), populates the 2×2 diagnostic matrix
(epistemic vs. representational instability).
"""

import numpy as np
import pandas as pd


def compute_predictive_multiplicity(all_preds, threshold=0.5):
    """
    Compute prediction-level disagreement metrics.

    Parameters
    ----------
    all_preds : np.ndarray of shape (n_models, n_samples)
        Predicted probabilities from each model in R(ε).
    threshold : float
        Classification threshold for CDR.

    Returns
    -------
    dict with:
        classification_disagreement_rate : float
        mean_prediction_range : float
        max_prediction_range : float
        prediction_ranges : np.ndarray (per-individual)
        prediction_stds : np.ndarray (per-individual)
        n_models : int
    """
    n_models, n_samples = all_preds.shape

    # Per-individual prediction range
    pred_min = np.min(all_preds, axis=0)
    pred_max = np.max(all_preds, axis=0)
    pred_ranges = pred_max - pred_min
    pred_stds = np.std(all_preds, axis=0)

    # CDR: individuals whose classification flips across models
    any_above = pred_max >= threshold
    any_below = pred_min < threshold
    disagree = any_above & any_below
    cdr = np.mean(disagree)

    return {
        "classification_disagreement_rate": float(cdr),
        "mean_prediction_range": float(np.mean(pred_ranges)),
        "max_prediction_range": float(np.max(pred_ranges)),
        "median_prediction_range": float(np.median(pred_ranges)),
        "mean_prediction_std": float(np.mean(pred_stds)),
        "prediction_ranges": pred_ranges,
        "prediction_stds": pred_stds,
        "n_models": n_models,
    }


def apply_2x2_matrix(mcr_summary, pm_results, feature_names,
                      mcr_threshold=None, cdr_threshold=0.01):
    """
    Classify each feature using the epistemic vs. representational
    diagnostic matrix.

    Feature-level: MCR width (wide = disagreement on explanations)
    Prediction-level: CDR (high = disagreement on decisions)

    2×2 Matrix:
        Feature HIGH + Prediction HIGH → STABLE
        Feature LOW  + Prediction HIGH → REPRESENTATIONAL (explain differs, decide agrees)
        Feature HIGH + Prediction LOW  → UNUSUAL (decide differs, explain agrees)
        Feature LOW  + Prediction LOW  → EPISTEMIC (both differ)

    Wait — the user's original matrix was:
        Feature agree HIGH + Prediction agree HIGH → STABLE
        Feature agree LOW  + Prediction agree HIGH → REPRESENTATIONAL
        Feature agree LOW  + Prediction agree LOW  → EPISTEMIC
        Feature agree HIGH + Prediction agree LOW  → UNUSUAL

    Let me use MCR width as feature disagreement (wide = LOW agreement)
    and CDR as prediction disagreement.

    Parameters
    ----------
    mcr_summary : dict from compute_mcr
    pm_results : dict from compute_predictive_multiplicity
    feature_names : list
    mcr_threshold : float or None
        Threshold for "wide" MCR. If None, uses median MCR width.
    cdr_threshold : float
        Threshold for "high" CDR.
    """
    cdr = pm_results["classification_disagreement_rate"]

    widths = [mcr_summary[f]["MCR_width"] for f in feature_names]
    if mcr_threshold is None:
        mcr_threshold = np.median(widths)

    classifications = {}
    for f in feature_names:
        wide_mcr = mcr_summary[f]["MCR_width"] > mcr_threshold
        high_cdr = cdr > cdr_threshold

        if not wide_mcr and not high_cdr:
            classifications[f] = "STABLE"
        elif wide_mcr and not high_cdr:
            classifications[f] = "REPRESENTATIONAL"
        elif not wide_mcr and high_cdr:
            classifications[f] = "UNUSUAL"
        else:
            classifications[f] = "EPISTEMIC"

    # Count
    counts = {}
    for v in classifications.values():
        counts[v] = counts.get(v, 0) + 1

    return classifications, {"counts": counts, "mcr_threshold": mcr_threshold,
                             "cdr": cdr, "cdr_threshold": cdr_threshold}
