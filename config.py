"""
Configuration for Rashomon analysis pipeline — v3.
NHANES 2017-March 2020 pre-pandemic (P_ files).
All parameters locked before analysis.

KEY CHANGE FROM v2: Sobol retraining across model classes replaces RashomonGB.
One unified Rashomon set. One F*. No tier distinction.
"""

# ============================================================
# PATHS
# ============================================================
DATA_DIR = "data"
OUTPUT_DIR = "outputs"
TABLE_DIR = "outputs/tables"
FIGURE_DIR = "outputs/figures"

# ============================================================
# NHANES DATA SOURCE
# ============================================================
NHANES_CYCLES = {
    "2017-2020pre": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles",
}

NHANES_FILES = {
    "demo":    {"2017-2020pre": "P_DEMO"},
    "dpq":     {"2017-2020pre": "P_DPQ"},
    "bmx":     {"2017-2020pre": "P_BMX"},
    "bpx":     {"2017-2020pre": "P_BPXO"},
    "ghb":     {"2017-2020pre": "P_GHB"},
    "biopro":  {"2017-2020pre": "P_BIOPRO"},
    "cbc":     {"2017-2020pre": "P_CBC"},
    "tchol":   {"2017-2020pre": "P_TCHOL"},
    "hdl":     {"2017-2020pre": "P_HDL"},
    "hscrp":   {"2017-2020pre": "P_HSCRP"},
    "slq":     {"2017-2020pre": "P_SLQ"},
    "smq":     {"2017-2020pre": "P_SMQ"},
    "alq":     {"2017-2020pre": "P_ALQ"},
    "paq":     {"2017-2020pre": "P_PAQ"},
    "diq":     {"2017-2020pre": "P_DIQ"},
    "mcq":     {"2017-2020pre": "P_MCQ"},
    "huq":     {"2017-2020pre": "P_HUQ"},
}

PHQ9_ITEMS = [f"DPQ0{i}0" for i in range(1, 10)]
PHQ9_THRESHOLD = 10  # Clinical cutoff for moderate depression

# ============================================================
# PREDICTOR CODING PROTOCOL (locked before analysis)
# ============================================================
PREDICTOR_SPEC = {
    # --- Domain 1: Demographics (9 features) ---
    "age":              {"source": "RIDAGEYR",  "type": "continuous", "transform": None},
    "female":           {"source": "RIAGENDR",  "type": "binary",    "transform": "recode_female"},
    "race_nh_black":    {"source": "RIDRETH3",  "type": "dummy",     "transform": "recode_race", "level": "nh_black"},
    "race_hispanic":    {"source": "RIDRETH3",  "type": "dummy",     "transform": "recode_race", "level": "hispanic"},
    "race_asian":       {"source": "RIDRETH3",  "type": "dummy",     "transform": "recode_race", "level": "asian"},
    "race_other":       {"source": "RIDRETH3",  "type": "dummy",     "transform": "recode_race", "level": "other"},
    "education":        {"source": "DMDEDUC2",  "type": "ordinal",   "transform": "recode_education"},
    "partnered":        {"source": "DMDMARTZ",  "type": "binary",    "transform": "recode_partnered"},
    "poverty_ratio":    {"source": "INDFMPIR",  "type": "continuous", "transform": None},
    # --- Domain 2: Cardiometabolic (4 features) ---
    "bmi":              {"source": "BMXBMI",    "type": "continuous", "transform": None},
    "waist_circ":       {"source": "BMXWAIST",  "type": "continuous", "transform": None},
    "systolic_bp":      {"source": ["BPXOSY1", "BPXOSY2", "BPXOSY3"], "type": "continuous", "transform": "mean_bp"},
    "diastolic_bp":     {"source": ["BPXODI1", "BPXODI2", "BPXODI3"], "type": "continuous", "transform": "mean_bp"},
    # --- Domain 3: Laboratory (6 features) ---
    "hba1c":            {"source": "LBXGH",     "type": "continuous", "transform": None},
    "total_cholesterol": {"source": "LBXTC",    "type": "continuous", "transform": None},
    "hdl_cholesterol":  {"source": "LBDHDD",    "type": "continuous", "transform": None},
    "hemoglobin":       {"source": "LBXHGB",    "type": "continuous", "transform": None},
    "albumin":          {"source": "LBXSAL",    "type": "continuous", "transform": None},
    "crp_log":          {"source": "LBXHSCRP",  "type": "continuous", "transform": "log_transform"},
    # --- Domain 4: Lifestyle (6 features) ---
    "sleep_hours":      {"source": "SLD012",    "type": "continuous", "transform": None},
    "sleep_disorder":   {"source": "SLQ050",    "type": "binary",    "transform": "recode_yes_no"},
    "smoking_former":   {"source": ["SMQ020", "SMQ040"], "type": "binary", "transform": "recode_smoking", "level": "former"},
    "smoking_current":  {"source": ["SMQ020", "SMQ040"], "type": "binary", "transform": "recode_smoking", "level": "current"},
    "alcohol_any":      {"source": "ALQ111",    "type": "binary",    "transform": "recode_yes_no"},
    "vigorous_activity": {"source": "PAQ650",   "type": "binary",    "transform": "recode_yes_no"},
    # --- Domain 5: Health Conditions (5 features) ---
    "diabetes":         {"source": "DIQ010",    "type": "binary",    "transform": "recode_yes_no"},
    "heart_disease":    {"source": "MCQ160C",   "type": "binary",    "transform": "recode_yes_no"},
    "stroke":           {"source": "MCQ160F",   "type": "binary",    "transform": "recode_yes_no"},
    "cancer":           {"source": "MCQ220",    "type": "binary",    "transform": "recode_yes_no"},
    "general_health":   {"source": "HUQ010",    "type": "ordinal",   "transform": "recode_general_health"},
}

FEATURE_NAMES = list(PREDICTOR_SPEC.keys())

# ============================================================
# PIPELINE PARAMETERS
# ============================================================
MASTER_SEED = 42
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20
CV_FOLDS = 10
CV_REPEATS = 3

# ============================================================
# STEP 0: ALGORITHM COMPARISON (quick diagnostic)
# ============================================================
STEP0_N_CONFIGS = 15
STEP0_INNER_CV = 5
RASHOMON_RATIO_LARGE = 0.01    # ΔAUC > 0.01 = large
RASHOMON_RATIO_MODERATE = 0.005

STEP0_ALGO_PARAMS = {
    "LogReg_L2": {
        "model_class": "LogisticRegression",
        "search_space": {
            "C": ("choice", [0.001, 0.01, 0.1, 1.0, 10.0]),
        },
    },
    "ElasticNet": {
        "model_class": "LogisticRegression",  # FIXED: was SGDClassifier
        "search_space": {
            "C": ("choice", [0.01, 0.1, 1.0, 10.0]),
            "l1_ratio": ("choice", [0.1, 0.3, 0.5, 0.7, 0.9]),
            "penalty": ("choice", ["elasticnet"]),
            "solver": ("choice", ["saga"]),
        },
    },
    "RandomForest": {
        "model_class": "RandomForestClassifier",
        "search_space": {
            "n_estimators": ("choice", [100, 300, 500]),
            "max_depth": ("choice", [3, 5, 8, None]),
            "min_samples_leaf": ("choice", [5, 10, 20]),
        },
    },
    "XGBoost": {
        "model_class": "XGBClassifier",
        "search_space": {
            "n_estimators": ("choice", [50, 100, 150]),
            "max_depth": ("choice", [2, 3, 4]),
            "learning_rate": ("choice", [0.01, 0.03, 0.05]),
            "subsample": ("choice", [0.7, 0.8, 0.9]),
            "colsample_bytree": ("choice", [0.6, 0.7, 0.8]),
            "reg_alpha": ("choice", [0, 0.1, 1.0]),
            "reg_lambda": ("choice", [1.0, 3.0, 10.0]),
            "min_child_weight": ("choice", [5, 10, 20]),
        },
    },
    "EBM": {
        "model_class": "ExplainableBoostingClassifier",
        "search_space": {
            "max_bins": ("choice", [128, 256]),
            "interactions": ("choice", [0, 5, 10]),
            "learning_rate": ("choice", [0.01, 0.02, 0.05]),
        },
    },
}

# ============================================================
# SOBOL RASHOMON CONSTRUCTION (replaces RashomonGB)
# ============================================================
# Total models trained: SOBOL_N_LOGREG + SOBOL_N_RF + SOBOL_N_XGB = 750
# F* = global best across ALL classes. R(ε) = everything within ε.
SOBOL_N_LOGREG = 50    # LogReg + ElasticNet combined
SOBOL_N_RF = 200
SOBOL_N_XGB = 500

SOBOL_LOGREG_SPACE = {
    "C": ("log_uniform", 0.001, 100.0),
    "l1_ratio": ("uniform", 0.0, 1.0),  # 0.0 = pure L2, 1.0 = pure L1
}

SOBOL_RF_SPACE = {
    "n_estimators": ("choice", [100, 200, 300, 500]),
    "max_depth": ("choice", [2, 3, 4, 5, 6, 8, 10, None]),
    "min_samples_leaf": ("choice", [1, 5, 10, 20, 50]),
    "max_features": ("choice", [0.3, 0.5, 0.7, 1.0]),
}

SOBOL_XGB_SPACE = {
    "n_estimators": ("choice", [30, 50, 80, 100, 150, 200, 300]),
    "max_depth": ("choice", [1, 2, 3, 4, 5, 6]),
    "learning_rate": ("choice", [0.01, 0.03, 0.05, 0.1, 0.2, 0.3]),
    "subsample": ("uniform", 0.5, 1.0),
    "colsample_bytree": ("uniform", 0.3, 1.0),
    "reg_alpha": ("choice", [0, 0.01, 0.1, 1.0, 5.0]),
    "reg_lambda": ("choice", [0.1, 1.0, 3.0, 10.0, 20.0]),
    "min_child_weight": ("choice", [1, 3, 5, 10, 20, 50]),
}

# Epsilon thresholds for Rashomon set filtering
EPSILON_1SE = "1se"       # Computed from CV: best_loss + 1*SE
EPSILON_PCT = [0.02, 0.05, 0.10]  # % of best loss

# ============================================================
# MCR / PM
# ============================================================
MCR_N_PERMUTATIONS = 5
MCR_MAX_MODELS = 300       # Subsample from R(ε) for MCR computation
PM_THRESHOLD = 0.5         # Classification threshold for CDR
PM_CLASSIFICATION_THRESHOLD = PM_THRESHOLD

# ============================================================
# RID
# ============================================================
RID_N_BOOTSTRAPS = 200
RID_MODELS_PER_CLASS = {"logreg": 50, "rf": 200, "xgb": 500}
RID_MCR_SUBSAMPLE = 300
RID_N_PERMUTATIONS = 3

# ============================================================
# CROSS-PAPER VALIDATION
# ============================================================
PUBLISHED_RANKINGS = {
    "Vu_2025_BMC": [
        "poverty_ratio", "sleep_disorder", "age", "education", "bmi",
        "general_health", "female", "hemoglobin", "smoking_current", "partnered"
    ],
    "Huang_2023_HSR": [
        "age", "bmi", "poverty_ratio", "education",
        "total_cholesterol", "hemoglobin", "female", "sleep_hours", "crp_log"
    ],
    "Lin_2025_BrainBehav": [
        "hemoglobin", "albumin", "hba1c", "age", "bmi",
        "total_cholesterol", "hdl_cholesterol", "crp_log", "female", "poverty_ratio"
    ],
    "Stroke_2025_BMCGeriatr": [
        "sleep_disorder", "age", "poverty_ratio", "vigorous_activity",
        "total_cholesterol", "bmi", "female", "education", "diabetes"
    ],
}

# ============================================================
# SENSITIVITY ANALYSIS
# ============================================================
TAUTOLOGICAL_FEATURES = ["general_health", "sleep_disorder"]
SENSITIVITY_DROP_TAUTOLOGICAL = False
