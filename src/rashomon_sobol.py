"""
Sobol Rashomon Set Construction.

Replaces RashomonGB. Trains independent models across multiple classes
(LogReg, RandomForest, XGBoost) with genuinely different architectures.
F* = global best across all classes. R(ε) = unified set.

Key design: each model is independently trained with different hyperparameters.
This produces FUNCTIONAL diversity, not just combinatorial diversity.
"""

import numpy as np
import pandas as pd
import time
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss, roc_auc_score
from xgboost import XGBClassifier


def _sample_config(space, rng):
    """Sample a single hyperparameter configuration from a search space."""
    config = {}
    for param, spec in space.items():
        dist_type = spec[0]
        if dist_type == "choice":
            config[param] = rng.choice(spec[1])
        elif dist_type == "uniform":
            config[param] = rng.uniform(spec[1], spec[2])
        elif dist_type == "log_uniform":
            config[param] = np.exp(rng.uniform(np.log(spec[1]), np.log(spec[2])))
        else:
            raise ValueError(f"Unknown distribution type: {dist_type}")
    return config


def _train_logreg(config, X_train, y_train, seed):
    """Train a single logistic regression model.

    Uses solver='saga' with l1_ratio to control penalty mix.
    l1_ratio=0 → pure L2, l1_ratio=1 → pure L1, between → elasticnet.
    This avoids the sklearn 1.8+ deprecation of the penalty parameter.
    """
    l1_ratio = float(config.get("l1_ratio", 0.5))
    C = float(config.get("C", 1.0))

    model = LogisticRegression(
        C=C, solver="saga", l1_ratio=l1_ratio,
        max_iter=2000, random_state=seed,
    )
    model.fit(X_train, y_train)
    return model


def _train_rf(config, X_train, y_train, seed):
    """Train a single random forest model."""
    max_features = config.get("max_features", 0.7)
    if isinstance(max_features, float) and max_features > 0 and max_features <= 1:
        pass  # Use as fraction
    else:
        max_features = "sqrt"

    model = RandomForestClassifier(
        n_estimators=int(config.get("n_estimators", 300)),
        max_depth=config.get("max_depth", None),
        min_samples_leaf=int(config.get("min_samples_leaf", 10)),
        max_features=max_features,
        random_state=seed,
        n_jobs=1,
    )
    model.fit(X_train, y_train)
    return model


def _train_xgb(config, X_train, y_train, seed):
    """Train a single XGBoost model."""
    model = XGBClassifier(
        n_estimators=int(config.get("n_estimators", 100)),
        max_depth=int(config.get("max_depth", 3)),
        learning_rate=float(config.get("learning_rate", 0.05)),
        subsample=float(config.get("subsample", 0.8)),
        colsample_bytree=float(config.get("colsample_bytree", 0.7)),
        reg_alpha=float(config.get("reg_alpha", 0)),
        reg_lambda=float(config.get("reg_lambda", 1.0)),
        min_child_weight=int(config.get("min_child_weight", 5)),
        eval_metric="logloss",
        random_state=seed,
        n_jobs=1,
    )
    model.fit(X_train, y_train)
    return model


TRAINERS = {
    "logreg": _train_logreg,
    "rf": _train_rf,
    "xgb": _train_xgb,
}


class SobolRashomonSet:
    """
    Unified Rashomon set constructed via Sobol quasi-random retraining
    across multiple model classes.

    Attributes
    ----------
    models : list of (model, class_name, config, val_loss, val_auc) tuples
        All trained models with their metadata.
    f_star : tuple
        The best model (lowest validation loss) across all classes.
    f_star_loss : float
        Validation loss of F*.
    f_star_se : float
        Standard error of F*'s loss (from CV, if available).
    rashomon_set : list
        Models within ε of F*.
    """

    def __init__(self, n_logreg=50, n_rf=200, n_xgb=500,
                 logreg_space=None, rf_space=None, xgb_space=None,
                 seed=42):
        self.n_logreg = n_logreg
        self.n_rf = n_rf
        self.n_xgb = n_xgb
        self.logreg_space = logreg_space or {}
        self.rf_space = rf_space or {}
        self.xgb_space = xgb_space or {}
        self.seed = seed

        self.models = []
        self.f_star = None
        self.f_star_loss = None
        self.f_star_se = None
        self.rashomon_set = []

    def fit(self, X_train, y_train, X_val, y_val, verbose=True):
        """
        Train all models and evaluate on validation set.

        Parameters
        ----------
        X_train, y_train : training data
        X_val, y_val : validation data (for filtering)
        verbose : bool
        """
        rng = np.random.RandomState(self.seed)
        self.models = []
        t0 = time.time()

        # --- Train LogReg models ---
        if verbose:
            print(f"  Training {self.n_logreg} LogReg models...")
        for i in range(self.n_logreg):
            try:
                config = _sample_config(self.logreg_space, rng)
                seed_i = rng.randint(0, 100000)
                model = _train_logreg(config, X_train, y_train, seed_i)
                p = model.predict_proba(X_val)[:, 1]
                loss = log_loss(y_val, np.clip(p, 1e-7, 1 - 1e-7))
                auc = roc_auc_score(y_val, p)
                self.models.append({
                    "model": model, "class": "logreg", "config": config,
                    "seed": seed_i, "val_loss": loss, "val_auc": auc,
                })
            except Exception as e:
                if verbose:
                    print(f"    LogReg {i} failed: {e}")

        # --- Train RF models ---
        if verbose:
            print(f"  Training {self.n_rf} RandomForest models...")
        for i in range(self.n_rf):
            try:
                config = _sample_config(self.rf_space, rng)
                seed_i = rng.randint(0, 100000)
                model = _train_rf(config, X_train, y_train, seed_i)
                p = model.predict_proba(X_val)[:, 1]
                loss = log_loss(y_val, np.clip(p, 1e-7, 1 - 1e-7))
                auc = roc_auc_score(y_val, p)
                self.models.append({
                    "model": model, "class": "rf", "config": config,
                    "seed": seed_i, "val_loss": loss, "val_auc": auc,
                })
            except Exception as e:
                if verbose:
                    print(f"    RF {i} failed: {e}")

        # --- Train XGBoost models ---
        if verbose:
            print(f"  Training {self.n_xgb} XGBoost models...")
        for i in range(self.n_xgb):
            try:
                config = _sample_config(self.xgb_space, rng)
                seed_i = rng.randint(0, 100000)
                model = _train_xgb(config, X_train, y_train, seed_i)
                p = model.predict_proba(X_val)[:, 1]
                loss = log_loss(y_val, np.clip(p, 1e-7, 1 - 1e-7))
                auc = roc_auc_score(y_val, p)
                self.models.append({
                    "model": model, "class": "xgb", "config": config,
                    "seed": seed_i, "val_loss": loss, "val_auc": auc,
                })
            except Exception as e:
                if verbose:
                    print(f"    XGB {i} failed: {e}")

        elapsed = time.time() - t0

        # --- Find F* ---
        losses = [m["val_loss"] for m in self.models]
        best_idx = np.argmin(losses)
        self.f_star = self.models[best_idx]
        self.f_star_loss = self.f_star["val_loss"]

        if verbose:
            print(f"\n  Total models trained: {len(self.models)} in {elapsed:.1f}s")
            per_class = {}
            for m in self.models:
                per_class[m["class"]] = per_class.get(m["class"], 0) + 1
            print(f"  Per class: {per_class}")
            print(f"  F* = {self.f_star['class']} (loss={self.f_star_loss:.4f}, "
                  f"AUC={self.f_star['val_auc']:.4f})")

        return self

    def filter_rashomon(self, epsilon, epsilon_type="pct", verbose=True):
        """
        Filter models to Rashomon set R(ε).

        Parameters
        ----------
        epsilon : float
            Threshold value.
        epsilon_type : str
            "pct" = percentage of F* loss (e.g., 0.05 = 5%)
            "absolute" = absolute loss threshold
            "1se" = requires self.f_star_se to be set
        verbose : bool

        Returns
        -------
        list of model dicts in R(ε)
        """
        if epsilon_type == "pct":
            threshold = self.f_star_loss * (1 + epsilon)
        elif epsilon_type == "absolute":
            threshold = self.f_star_loss + epsilon
        elif epsilon_type == "1se":
            if self.f_star_se is None:
                raise ValueError("f_star_se not set. Run Step 0 first.")
            threshold = self.f_star_loss + self.f_star_se
        else:
            raise ValueError(f"Unknown epsilon_type: {epsilon_type}")

        self.rashomon_set = [
            m for m in self.models if m["val_loss"] <= threshold
        ]

        if verbose:
            n = len(self.rashomon_set)
            total = len(self.models)
            print(f"\n  Rashomon filtering (ε={epsilon}, type={epsilon_type}):")
            print(f"    Threshold: {threshold:.4f}")
            print(f"    Retained: {n}/{total} ({100*n/total:.1f}%)")

            # Per-class breakdown
            per_class = {}
            for m in self.rashomon_set:
                per_class[m["class"]] = per_class.get(m["class"], 0) + 1
            print(f"    Per class in R(ε): {per_class}")

            # Loss range in R(ε)
            r_losses = [m["val_loss"] for m in self.rashomon_set]
            r_aucs = [m["val_auc"] for m in self.rashomon_set]
            print(f"    Loss range: [{min(r_losses):.4f}, {max(r_losses):.4f}]")
            print(f"    AUC range:  [{min(r_aucs):.4f}, {max(r_aucs):.4f}]")

            # Which classes are present?
            classes_present = set(per_class.keys())
            if "logreg" in classes_present:
                print(f"    → LogReg in R(ε): complexity unjustified ✓")

        return self.rashomon_set

    def filter_at_multiple_epsilons(self, epsilons=[0.02, 0.05, 0.10],
                                     verbose=True):
        """Filter and report at multiple ε values for sensitivity analysis."""
        results = {}
        for eps in epsilons:
            rset = self.filter_rashomon(eps, epsilon_type="pct", verbose=False)
            per_class = {}
            for m in rset:
                per_class[m["class"]] = per_class.get(m["class"], 0) + 1
            results[eps] = {
                "n_models": len(rset),
                "per_class": per_class,
                "loss_range": (
                    min(m["val_loss"] for m in rset),
                    max(m["val_loss"] for m in rset),
                ) if rset else (None, None),
            }
            if verbose:
                print(f"  ε={eps:5.1%}: {len(rset):4d} models | "
                      f"classes={per_class} | "
                      f"logreg_in={'logreg' in per_class}")
        return results

    def predict_all(self, X):
        """
        Get predictions from all models in R(ε).

        Returns: np.array of shape (n_models, n_samples)
        """
        preds = []
        for m in self.rashomon_set:
            p = m["model"].predict_proba(X)[:, 1]
            preds.append(p)
        return np.array(preds)

    def get_models(self):
        """Return list of sklearn model objects from R(ε)."""
        return [m["model"] for m in self.rashomon_set]

    def get_class_labels(self):
        """Return class label for each model in R(ε)."""
        return [m["class"] for m in self.rashomon_set]

    def complexity_distribution(self):
        """
        Compute effective complexity for each model in R(ε).

        Returns DataFrame with class, loss, auc, and complexity measures.
        """
        rows = []
        for m in self.rashomon_set:
            row = {
                "class": m["class"],
                "val_loss": m["val_loss"],
                "val_auc": m["val_auc"],
            }
            if m["class"] == "logreg":
                model = m["model"]
                n_nonzero = np.sum(np.abs(model.coef_[0]) > 1e-6)
                row["n_features_used"] = n_nonzero
                row["effective_depth"] = 0  # Linear = no depth
                row["complexity_label"] = "linear"
            elif m["class"] == "rf":
                cfg = m["config"]
                row["n_features_used"] = None  # Would need to check trees
                row["effective_depth"] = cfg.get("max_depth", "None")
                d = cfg.get("max_depth", 999)
                row["complexity_label"] = (
                    "shallow_ensemble" if d and d <= 4 else "deep_ensemble"
                )
            elif m["class"] == "xgb":
                cfg = m["config"]
                d = int(cfg.get("max_depth", 3))
                row["n_features_used"] = None
                row["effective_depth"] = d
                if d <= 1:
                    row["complexity_label"] = "additive"  # GAM-like
                elif d <= 3:
                    row["complexity_label"] = "low_interaction"
                else:
                    row["complexity_label"] = "high_interaction"
            rows.append(row)
        return pd.DataFrame(rows)

    def summary(self):
        """Print summary statistics."""
        print(f"\n{'='*60}")
        print(f"SOBOL RASHOMON SET SUMMARY")
        print(f"{'='*60}")
        print(f"  Total trained: {len(self.models)}")
        print(f"  F*: {self.f_star['class']} (loss={self.f_star_loss:.4f})")
        print(f"  In R(ε): {len(self.rashomon_set)}")

        if self.rashomon_set:
            cdf = self.complexity_distribution()
            print(f"\n  Complexity distribution in R(ε):")
            for label, count in cdf["complexity_label"].value_counts().items():
                print(f"    {label}: {count}")

            print(f"\n  Class breakdown in R(ε):")
            for cls, grp in cdf.groupby("class"):
                print(f"    {cls}: {len(grp)} models, "
                      f"loss=[{grp['val_loss'].min():.4f}, {grp['val_loss'].max():.4f}]")
