# Project #10 — Superconducting Critical Temperature and High-Tc Status
M1 Data Science — Machine Learning Mini-Project — Group 10
Members: ZIDANE Anes, DADDI ADDOUNE Youcef, BENCHERNINE Imad, AOUF Mohamed Abderraouf

## Contents
- `Report_Project10_Superconductors.pdf`: final project report
- `code/main.py`: full pipeline (audit, PCA, regression, classification, clustering, NumPy vs. scikit-learn comparison)
- `code/numpy_models.py`: Ridge (closed-form solution) and logistic regression (Newton's method) implemented from scratch in NumPy
- `code/data/`: `train.csv` and `unique_m.csv` (UCI dataset 464)
- `code/outputs/`: figures, CSV tables, and `results.json` produced by the script
- `code/requirements.txt`: dependencies

## Reproduction
```bash
cd code
pip install -r requirements.txt
python main.py --data data/train.csv --unique data/unique_m.csv
```
Runtime: approximately 4 minutes on 2 CPU cores. Fixed random seed: `SEED = 42`.
All outputs are regenerated in `code/outputs/`.

## Data
Source: UCI Machine Learning Repository, *Superconductivty Data*,
https://archive.ics.uci.edu/dataset/464 (`train.csv` and `unique_m.csv`).
If the `data/` directory is missing, download the archive from this page and place both CSV files in `code/data/`.

## Key Methodological Points
- `critical_temp` is never used as a predictor (neither for regression nor for the derived 77 K classification).
- 6,093 rows repeat the feature vector of another compound: **grouped** splitting and cross-validation (`GroupShuffleSplit`, `GroupKFold`, `StratifiedGroupKFold`) are used to prevent data leakage.
- Standardization and PCA are placed inside scikit-learn pipelines (fitted only on each training fold).
