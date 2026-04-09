# Rashomon Disagreement in Psychological ML

Analysis code for "When Many Models Fit Equally Well: A Diagnostic Framework for Model Disagreement in Psychological Machine Learning."

## Overview

This repository contains the simulation study and empirical analysis pipeline for examining model disagreement (the Rashomon effect) in machine learning applications to psychological data. The empirical demonstration uses NHANES 2017-2020 pre-pandemic data to predict moderate depression (PHQ-9 >= 10) and quantify how feature importance rankings vary across equally accurate models.

## Repository Structure

```
.
├── main.py                  # Pipeline orchestrator (empirical analysis)
├── simulation_study.py      # Simulation study (4 conditions, 100 reps each)
├── config.py                # All parameters (locked before analysis)
├── run_rid_local.py         # Rashomon Importance Distribution (bootstrap)
├── compute_feature_cdr.py   # Per-feature CDR computation
├── download_nhanes.py       # NHANES data download script
├── requirements.txt         # Python dependencies
├── src/
│   ├── data.py              # NHANES preprocessing and predictor coding
│   ├── step0.py             # Algorithm comparison (Rashomon ratio diagnostic)
│   ├── rashomon_sobol.py    # Sobol quasi-random Rashomon set construction
│   ├── mcr.py               # Model Class Reliance computation
│   ├── predictive_multiplicity.py  # CDR and prediction ranges
│   ├── rid.py               # Rashomon Importance Distribution
│   ├── cross_paper.py       # Cross-paper feature ranking comparison
│   └── viz.py               # Figure generation
├── tests/
│   └── test_pipeline.py     # Pipeline tests
├── data/                    # NHANES .pkl files (downloaded via download_nhanes.py)
├── outputs/
│   ├── figures/             # Generated figures (fig1-fig6)
│   ├── tables/              # Generated CSV tables
│   └── *.json, *.pkl        # Intermediate pipeline outputs
├── simulation_outputs/      # Simulation results (4 conditions)
└── rid_checkpoints/         # Bootstrap checkpoint files
```

## Reproducing the Analysis

### Requirements

- Python 3.12+
- Dependencies listed in `requirements.txt`

```bash
pip install -r requirements.txt
```

### Step 1: Download NHANES Data

```bash
python download_nhanes.py
```

This downloads the NHANES 2017-2020 pre-pandemic data files from the CDC website into `data/`.

### Step 2: Run the Empirical Pipeline

```bash
python main.py
```

This runs the full empirical analysis: algorithm comparison, Rashomon set construction (750 models across 3 classes), MCR, predictive multiplicity, and cross-paper validation. Outputs are saved to `outputs/`.

### Step 3: Run the Simulation Study

```bash
python simulation_study.py
```

This runs the simulation study validating the diagnostic matrix (4 conditions, 100 replications each). Results are saved to `simulation_outputs/`.

### Step 4: Rashomon Importance Distribution (Optional)

```bash
python run_rid_local.py
```

This runs the RID bootstrap analysis (computationally intensive). Checkpoints are saved to `rid_checkpoints/`.

## Key Parameters

All analytic parameters are defined in `config.py` and were fixed before analysis:

- **Rashomon tolerance:** epsilon = 4% (conservative), 5%, 10% (sensitivity)
- **Models trained:** 50 logistic regressions + 200 random forests + 500 XGBoost = 750 total
- **MCR permutations:** 5 per feature
- **RID bootstraps:** 200
- **Classification threshold:** 0.5 (for CDR)
- **Master seed:** 42

## Data

All data are publicly available from the [National Health and Nutrition Examination Survey (NHANES)](https://wwwn.cdc.gov/nchs/nhanes/). The `download_nhanes.py` script retrieves the required files. No private or restricted data are used.

## Citation

If you use this code, please cite the accompanying manuscript:

> Singh, A. (2026). When many models fit equally well: A diagnostic framework for model disagreement in psychological machine learning. *Manuscript in preparation.*

## License

This project is provided for academic and research use.
