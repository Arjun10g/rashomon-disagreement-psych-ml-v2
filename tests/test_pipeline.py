"""
Test suite for Rashomon analysis pipeline v3.
Run: python -m pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from config import FEATURE_NAMES, PREDICTOR_SPEC, PHQ9_ITEMS, MASTER_SEED
from src.data import (
    recode_female, recode_race, recode_education, recode_partnered,
    recode_yes_no, recode_smoking, recode_general_health,
    log_transform, mean_bp, compute_phq9, generate_synthetic_data,
)
from src.rashomon_sobol import SobolRashomonSet
from src.mcr import compute_mcr, compute_mr
from src.predictive_multiplicity import (
    compute_predictive_multiplicity, apply_2x2_matrix,
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def synthetic_data():
    X, y = generate_synthetic_data(n=500, p=30, seed=42)
    return X, y


@pytest.fixture
def split_data(synthetic_data):
    X, y = synthetic_data
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.2, stratify=y_dev, random_state=43
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


@pytest.fixture
def small_sobol(split_data):
    X_train, X_val, _, y_train, y_val, _ = split_data
    sobol = SobolRashomonSet(
        n_logreg=3, n_rf=5, n_xgb=10,
        logreg_space={"C": ("log_uniform", 0.01, 10.0),
                      "l1_ratio": ("uniform", 0.0, 1.0)},
        rf_space={"n_estimators": ("choice", [50, 100]),
                  "max_depth": ("choice", [2, 4]),
                  "min_samples_leaf": ("choice", [5, 10]),
                  "max_features": ("choice", [0.5, 1.0])},
        xgb_space={"n_estimators": ("choice", [30, 50]),
                   "max_depth": ("choice", [1, 2, 3]),
                   "learning_rate": ("choice", [0.05, 0.1]),
                   "subsample": ("uniform", 0.7, 1.0),
                   "colsample_bytree": ("uniform", 0.5, 1.0),
                   "reg_alpha": ("choice", [0, 0.1]),
                   "reg_lambda": ("choice", [1.0, 3.0]),
                   "min_child_weight": ("choice", [5, 10])},
        seed=42,
    )
    sobol.fit(X_train, y_train, X_val, y_val, verbose=False)
    sobol.filter_rashomon(0.10, epsilon_type="pct", verbose=False)
    return sobol


# ============================================================
# DATA CODING TESTS
# ============================================================

class TestRecodeFunctions:
    def test_recode_female(self):
        s = pd.Series([1, 2, 1, 2])
        result = recode_female(s)
        assert result.iloc[0] == 0.0
        assert result.iloc[1] == 1.0

    def test_recode_race_all_levels(self):
        s = pd.Series([1, 2, 3, 4, 6, 7])
        assert recode_race(s, "nh_black").iloc[3] == 1.0
        assert recode_race(s, "hispanic").iloc[0] == 1.0
        assert recode_race(s, "asian").iloc[4] == 1.0
        assert recode_race(s, "other").iloc[5] == 1.0
        # NH-White (3) should be 0 for all
        for level in ["nh_black", "hispanic", "asian", "other"]:
            assert recode_race(s, level).iloc[2] == 0.0

    def test_recode_education(self):
        s = pd.Series([1, 3, 5, 7, 9])
        result = recode_education(s)
        assert result.iloc[0] == 1.0
        assert result.iloc[2] == 5.0
        assert pd.isna(result.iloc[3])  # 7 = refused
        assert pd.isna(result.iloc[4])  # 9 = don't know

    def test_recode_partnered(self):
        s = pd.Series([1, 2, 6, 77])
        result = recode_partnered(s)
        assert result.iloc[0] == 1.0   # married
        assert result.iloc[1] == 0.0   # widowed
        assert result.iloc[2] == 1.0   # living with
        assert pd.isna(result.iloc[3])  # refused

    def test_recode_yes_no(self):
        s = pd.Series([1, 2, 7, 9])
        result = recode_yes_no(s)
        assert result.iloc[0] == 1.0
        assert result.iloc[1] == 0.0
        assert pd.isna(result.iloc[2])
        assert pd.isna(result.iloc[3])

    def test_recode_smoking(self):
        df = pd.DataFrame({
            "SMQ020": [2, 1, 1, 1],
            "SMQ040": [np.nan, 3, 1, 2],
        })
        former = recode_smoking(df, ["SMQ020", "SMQ040"], "former")
        current = recode_smoking(df, ["SMQ020", "SMQ040"], "current")
        assert former.iloc[0] == 0.0  # never
        assert former.iloc[1] == 1.0  # quit
        assert current.iloc[2] == 1.0  # every day
        assert current.iloc[3] == 1.0  # some days
        # Mutual exclusivity
        for i in range(4):
            if not pd.isna(former.iloc[i]) and not pd.isna(current.iloc[i]):
                assert former.iloc[i] + current.iloc[i] <= 1.0

    def test_recode_general_health(self):
        s = pd.Series([1, 2, 3, 4, 5, 7, 9])
        result = recode_general_health(s)
        assert result.iloc[0] == 1.0
        assert result.iloc[4] == 5.0
        assert pd.isna(result.iloc[5])
        assert pd.isna(result.iloc[6])

    def test_log_transform(self):
        s = pd.Series([0, 1, 10])
        result = log_transform(s)
        assert abs(result.iloc[0]) < 0.01  # log(1+0) = 0
        assert result.iloc[0] < result.iloc[1] < result.iloc[2]
        assert result.notna().all()

    def test_mean_bp(self):
        df = pd.DataFrame({
            "BP1": [120.0, np.nan, np.nan],
            "BP2": [118.0, 125.0, np.nan],
            "BP3": [122.0, np.nan, np.nan],
        })
        result = mean_bp(df, ["BP1", "BP2", "BP3"])
        assert abs(result.iloc[0] - 120.0) < 0.1
        assert abs(result.iloc[1] - 125.0) < 0.1
        assert pd.isna(result.iloc[2])

    def test_mean_bp_zeros_are_nan(self):
        df = pd.DataFrame({"BP1": [0, 120], "BP2": [0, 0], "BP3": [0, 122]})
        result = mean_bp(df, ["BP1", "BP2", "BP3"])
        assert pd.isna(result.iloc[0])
        assert abs(result.iloc[1] - 121.0) < 0.1


class TestPHQ9:
    def test_valid_scores(self):
        df = pd.DataFrame({col: [0, 1, 2] for col in PHQ9_ITEMS})
        result = compute_phq9(df)
        assert result["phq9_total"].notna().all()
        assert result["phq9_total"].iloc[0] == 0
        assert result["phq9_total"].max() <= 27

    def test_refused_produces_nan(self):
        df = pd.DataFrame({col: [7] for col in PHQ9_ITEMS})
        result = compute_phq9(df)
        assert result["phq9_total"].isna().all()

    def test_threshold(self):
        df = pd.DataFrame({col: [0] for col in PHQ9_ITEMS})
        df.iloc[0, 0] = 3  # DPQ010 = 3, rest = 0, total = 3 < 10
        result = compute_phq9(df)
        assert result["depressed"].iloc[0] == 0.0


class TestSyntheticData:
    def test_shapes(self, synthetic_data):
        X, y = synthetic_data
        assert X.shape == (500, 30)
        assert len(y) == 500

    def test_binary_target(self, synthetic_data):
        _, y = synthetic_data
        assert set(y.unique()) <= {0.0, 1.0}

    def test_no_nans(self, synthetic_data):
        X, y = synthetic_data
        assert X.isna().sum().sum() == 0
        assert y.isna().sum() == 0


# ============================================================
# SOBOL RASHOMON TESTS
# ============================================================

class TestSobolConstruction:
    def test_fit_produces_models(self, small_sobol):
        assert len(small_sobol.models) == 18  # 3 + 5 + 10

    def test_f_star_exists(self, small_sobol):
        assert small_sobol.f_star is not None
        assert small_sobol.f_star_loss > 0

    def test_rashomon_set_not_empty(self, small_sobol):
        assert len(small_sobol.rashomon_set) > 0

    def test_all_in_rashomon_within_threshold(self, small_sobol):
        threshold = small_sobol.f_star_loss * 1.10
        for m in small_sobol.rashomon_set:
            assert m["val_loss"] <= threshold + 1e-10

    def test_multiple_classes_possible(self, small_sobol):
        classes = set(m["class"] for m in small_sobol.models)
        assert len(classes) >= 2  # At least 2 classes trained

    def test_predict_all_shape(self, small_sobol, split_data):
        _, X_val, _, _, _, _ = split_data
        preds = small_sobol.predict_all(X_val)
        assert preds.shape[0] == len(small_sobol.rashomon_set)
        assert preds.shape[1] == len(X_val)

    def test_predictions_are_probabilities(self, small_sobol, split_data):
        _, X_val, _, _, _, _ = split_data
        preds = small_sobol.predict_all(X_val)
        assert np.all(preds >= 0) and np.all(preds <= 1)

    def test_complexity_distribution(self, small_sobol):
        cdf = small_sobol.complexity_distribution()
        assert len(cdf) == len(small_sobol.rashomon_set)
        assert "complexity_label" in cdf.columns
        assert "class" in cdf.columns

    def test_filter_at_multiple_epsilons(self, small_sobol):
        results = small_sobol.filter_at_multiple_epsilons(
            epsilons=[0.05, 0.10, 0.20], verbose=False
        )
        # Larger epsilon should retain more models
        assert results[0.10]["n_models"] >= results[0.05]["n_models"]
        assert results[0.20]["n_models"] >= results[0.10]["n_models"]


# ============================================================
# MCR TESTS
# ============================================================

class TestMCR:
    def test_mr_range(self, small_sobol, split_data):
        X_train, X_val, _, y_train, y_val, _ = split_data
        models = small_sobol.get_models()
        features = list(X_val.columns)
        mr = compute_mr(models[0], X_val, y_val, 0, n_permutations=2)
        assert mr >= 0.99  # MR should be >= 1 (or very close)

    def test_mcr_output_structure(self, small_sobol, split_data):
        X_train, X_val, _, y_train, y_val, _ = split_data
        models = small_sobol.get_models()
        features = list(X_val.columns)
        mcr_summary, mr_matrix, mcr_df = compute_mcr(
            models, X_val, y_val, features,
            n_permutations=2, max_models=5, verbose=False
        )
        assert len(mcr_summary) == len(features)
        assert "MCR_minus" in mcr_summary[features[0]]
        assert "MCR_plus" in mcr_summary[features[0]]
        assert "MCR_width" in mcr_summary[features[0]]
        assert mr_matrix.shape == (min(5, len(models)), len(features))
        assert len(mcr_df) == len(features)

    def test_mcr_width_nonnegative(self, small_sobol, split_data):
        X_train, X_val, _, y_train, y_val, _ = split_data
        models = small_sobol.get_models()
        features = list(X_val.columns)
        mcr_summary, _, _ = compute_mcr(
            models, X_val, y_val, features,
            n_permutations=2, max_models=5, verbose=False
        )
        for f in features:
            assert mcr_summary[f]["MCR_width"] >= -1e-10


# ============================================================
# PREDICTIVE MULTIPLICITY TESTS
# ============================================================

class TestPredictiveMultiplicity:
    def test_identical_models(self):
        preds = np.array([[0.1, 0.9, 0.5]] * 5)
        pm = compute_predictive_multiplicity(preds)
        assert pm["classification_disagreement_rate"] == 0.0
        assert pm["mean_prediction_range"] < 1e-10

    def test_disagreeing_models(self):
        preds = np.array([
            [0.1, 0.9, 0.3],
            [0.6, 0.2, 0.8],
        ])
        pm = compute_predictive_multiplicity(preds, threshold=0.5)
        assert pm["classification_disagreement_rate"] > 0
        assert pm["mean_prediction_range"] > 0

    def test_cdr_range(self):
        preds = np.random.rand(10, 100)
        pm = compute_predictive_multiplicity(preds)
        assert 0 <= pm["classification_disagreement_rate"] <= 1

    def test_prediction_ranges_shape(self):
        preds = np.random.rand(5, 50)
        pm = compute_predictive_multiplicity(preds)
        assert len(pm["prediction_ranges"]) == 50
        assert len(pm["prediction_stds"]) == 50


class TestTwoByTwoMatrix:
    def test_all_stable(self):
        mcr = {f"feat_{i}": {"MCR_width": 0.001, "MCR_mean": 1.0}
               for i in range(5)}
        pm = {"classification_disagreement_rate": 0.0}
        features = list(mcr.keys())
        cls, info = apply_2x2_matrix(mcr, pm, features, cdr_threshold=0.01)
        assert all(v == "STABLE" for v in cls.values())

    def test_representational(self):
        mcr = {"feat_0": {"MCR_width": 0.1, "MCR_mean": 1.05},
               "feat_1": {"MCR_width": 0.001, "MCR_mean": 1.0}}
        pm = {"classification_disagreement_rate": 0.0}
        cls, _ = apply_2x2_matrix(mcr, pm, list(mcr.keys()),
                                   mcr_threshold=0.01, cdr_threshold=0.01)
        assert cls["feat_0"] == "REPRESENTATIONAL"
        assert cls["feat_1"] == "STABLE"

    def test_epistemic(self):
        mcr = {"feat_0": {"MCR_width": 0.1, "MCR_mean": 1.05}}
        pm = {"classification_disagreement_rate": 0.15}
        cls, _ = apply_2x2_matrix(mcr, pm, ["feat_0"],
                                   mcr_threshold=0.01, cdr_threshold=0.01)
        assert cls["feat_0"] == "EPISTEMIC"


# ============================================================
# PIPELINE INTEGRATION TESTS
# ============================================================

class TestPipelineIntegration:
    def test_end_to_end(self, small_sobol, split_data):
        """Full pipeline: sobol → predict → MCR → PM → 2x2."""
        X_train, X_val, X_test, y_train, y_val, y_test = split_data
        features = list(X_val.columns)

        # PM
        preds = small_sobol.predict_all(X_val)
        pm = compute_predictive_multiplicity(preds)
        assert "classification_disagreement_rate" in pm

        # MCR
        models = small_sobol.get_models()
        mcr_summary, _, mcr_df = compute_mcr(
            models, X_val, y_val, features,
            n_permutations=2, max_models=5, verbose=False
        )

        # 2x2
        cls, info = apply_2x2_matrix(mcr_summary, pm, features)
        assert len(cls) == len(features)
        assert "counts" in info

    def test_test_set_isolation(self, split_data):
        """Test set indices don't overlap with dev set."""
        X_train, X_val, X_test, y_train, y_val, y_test = split_data
        train_idx = set(X_train.index)
        val_idx = set(X_val.index)
        test_idx = set(X_test.index)
        assert len(train_idx & test_idx) == 0
        assert len(val_idx & test_idx) == 0
        assert len(train_idx & val_idx) == 0

    def test_feature_names_consistent(self):
        assert len(FEATURE_NAMES) == 30
        assert set(FEATURE_NAMES) == set(PREDICTOR_SPEC.keys())


# ============================================================
# CONFIG VALIDATION
# ============================================================

class TestConfig:
    def test_nhanes_files(self):
        from config import NHANES_FILES
        assert "huq" in NHANES_FILES
        assert NHANES_FILES["huq"]["2017-2020pre"] == "P_HUQ"

    def test_general_health_variable(self):
        assert PREDICTOR_SPEC["general_health"]["source"] == "HUQ010"

    def test_bp_variables(self):
        assert PREDICTOR_SPEC["systolic_bp"]["source"] == ["BPXOSY1", "BPXOSY2", "BPXOSY3"]
        assert PREDICTOR_SPEC["diastolic_bp"]["source"] == ["BPXODI1", "BPXODI2", "BPXODI3"]

    def test_alcohol_variable(self):
        assert PREDICTOR_SPEC["alcohol_any"]["source"] == "ALQ111"

    def test_partnered_variable(self):
        assert PREDICTOR_SPEC["partnered"]["source"] == "DMDMARTZ"

    def test_crp_variable(self):
        assert PREDICTOR_SPEC["crp_log"]["source"] == "LBXHSCRP"

    def test_feature_count(self):
        assert len(FEATURE_NAMES) == 30

    def test_sensitivity_config(self):
        from config import TAUTOLOGICAL_FEATURES
        assert TAUTOLOGICAL_FEATURES == ["general_health", "sleep_disorder"]
