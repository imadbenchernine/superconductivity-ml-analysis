"""
Project #10 — Superconducting Critical Temperature and High-Tc Status
M1 Data Science — Machine Learning Mini-Project

Research Question:
    Can the 81 aggregated physicochemical descriptors (atomic mass, first
    ionization energy, atomic radius, density, electron affinity, heat of
    fusion, thermal conductivity, valence), computed solely from the chemical
    formula, (i) predict the critical temperature Tc, (ii) identify "high-Tc"
    materials (Tc >= 77 K, liquid nitrogen boiling point), and (iii) reveal
    unsupervised material families that align with this distinction?

Usage:
    python main.py --data path/to/train.csv --unique path/to/unique_m.csv
Outputs: ./outputs directory (PNG figures, CSV tables, results.json)
"""
import argparse, json, time, os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import (GroupShuffleSplit, GroupKFold, StratifiedGroupKFold,
                                     KFold, cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
                              HistGradientBoostingRegressor, HistGradientBoostingClassifier)
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             balanced_accuracy_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix, roc_curve,
                             precision_recall_curve, silhouette_score,
                             normalized_mutual_info_score, adjusted_rand_score,
                             precision_score, recall_score)
from sklearn.inspection import permutation_importance

from numpy_models import NumpyRidge, NumpyLogisticRegression

warnings.filterwarnings("ignore")
SEED = 42                      # single random seed for the entire study
np.random.seed(SEED)
THRESH = 77.0                  # high-Tc threshold (K) defined by the problem statement
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})
BLUE, ORANGE, GREY = "#2b6cb0", "#dd6b20", "#718096"
R = {}                         # all numerical results -> results.json


def savefig(name):
    plt.tight_layout()
    plt.savefig(f"{OUT}/{name}.png", bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# 1. Data Loading and Audit
# ---------------------------------------------------------------------------
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/train.csv")
ap.add_argument("--unique", default="data/unique_m.csv")
args = ap.parse_args()

df = pd.read_csv(args.data)
um = pd.read_csv(args.unique)
assert len(df) == len(um) and np.allclose(df.critical_temp, um.critical_temp), \
    "train.csv and unique_m.csv must be aligned row by row"

FEATURES = [c for c in df.columns if c != "critical_temp"]
X_all = df[FEATURES].to_numpy()
tc = df["critical_temp"].to_numpy()
y_cls = (tc >= THRESH).astype(int)
# IMPORTANT: the continuous target critical_temp is NEVER included in X
# (neither for regression, nor for derived classification, nor for clustering).
assert "critical_temp" not in FEATURES

# Groups: all records sharing the exact same feature vector (= same chemical
# composition measured multiple times in the literature) form one group.
# They must never be split across train and test -> otherwise data leakage
# occurs (the model "recognizes" a previously seen compound).
groups = pd.util.hash_pandas_object(df[FEATURES].round(8), index=False).to_numpy()
_, groups = np.unique(groups, return_inverse=True)

R["audit"] = {
    "n_rows": int(len(df)), "n_features": len(FEATURES),
    "missing_values": int(df.isna().sum().sum()),
    "exact_duplicate_rows": int(df.duplicated().sum()),
    "rows_with_duplicated_X": int(df[FEATURES].duplicated().sum()),
    "n_unique_formulas": int(um.material.nunique()),
    "n_groups_identical_X": int(groups.max() + 1),
    "share_high_tc": float(y_cls.mean()),
    "tc_mean": float(tc.mean()), "tc_median": float(np.median(tc)),
    "tc_min": float(tc.min()), "tc_max": float(tc.max()),
}
# Standard deviation of Tc within duplicate groups ("irreducible" measurement noise)
g = pd.DataFrame({"g": groups, "tc": tc})
gs = g.groupby("g").tc.agg(["size", "std"])
R["audit"]["within_group_tc_std_mean"] = float(gs.loc[gs["size"] > 1, "std"].mean())
R["audit"]["n_groups_size_gt1"] = int((gs["size"] > 1).sum())
print("Audit:", R["audit"])

# Figure 1: Tc distribution and top correlated features
fig, ax = plt.subplots(1, 2, figsize=(8, 2.8))
ax[0].hist(tc, bins=60, color=BLUE, alpha=.85)
ax[0].axvline(THRESH, color=ORANGE, ls="--", lw=1.5, label="77 K")
ax[0].set_xlabel("Tc (K)"); ax[0].set_ylabel("Number of materials"); ax[0].legend()
ax[0].set_title("Distribution of Critical Temperature")
corr = df.corr(numeric_only=True)["critical_temp"].drop("critical_temp")
top = corr.reindex(corr.abs().sort_values(ascending=False).index)[:10][::-1]
ax[1].barh(top.index, top.values, color=[BLUE if v > 0 else ORANGE for v in top.values])
ax[1].set_xlabel("Pearson correlation with Tc"); ax[1].set_title("Top 10 Most Correlated Features")
ax[1].tick_params(axis="y", labelsize=7)
savefig("fig1_eda")
R["top_corr"] = {k: float(v) for k, v in top[::-1].items()}

# ---------------------------------------------------------------------------
# 2. Grouped Train / Test Split (80 / 20)
# ---------------------------------------------------------------------------
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
tr, te = next(gss.split(X_all, tc, groups))
Xtr, Xte = X_all[tr], X_all[te]
ytr_r, yte_r = tc[tr], tc[te]
ytr_c, yte_c = y_cls[tr], y_cls[te]
gtr = groups[tr]
assert len(set(gtr) & set(groups[te])) == 0          # no shared compound between splits
R["split"] = {"n_train": int(len(tr)), "n_test": int(len(te)),
              "high_tc_train": float(ytr_c.mean()), "high_tc_test": float(yte_c.mean())}

CV_R = GroupKFold(n_splits=5)
CV_C = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

# ---------------------------------------------------------------------------
# 3. PCA (fitted on the training set only)
# ---------------------------------------------------------------------------
sc = StandardScaler().fit(Xtr)
pca_full = PCA(random_state=SEED).fit(sc.transform(Xtr))
cum = np.cumsum(pca_full.explained_variance_ratio_)
R["pca"] = {f"n_comp_{int(q*100)}": int(np.searchsorted(cum, q) + 1) for q in (0.8, 0.9, 0.95, 0.99)}
R["pca"]["var_pc1"] = float(pca_full.explained_variance_ratio_[0])
R["pca"]["var_pc2"] = float(pca_full.explained_variance_ratio_[1])
loadings = pd.Series(pca_full.components_[0], index=FEATURES)
R["pca"]["pc1_top_loadings"] = {k: float(v) for k, v in
                               loadings.reindex(loadings.abs().sort_values(ascending=False).index)[:6].items()}
loadings2 = pd.Series(pca_full.components_[1], index=FEATURES)
R["pca"]["pc2_top_loadings"] = {k: float(v) for k, v in
                               loadings2.reindex(loadings2.abs().sort_values(ascending=False).index)[:6].items()}
Ztr = pca_full.transform(sc.transform(Xtr))[:, :2]

fig, ax = plt.subplots(1, 2, figsize=(8, 3))
ax[0].plot(np.arange(1, len(cum) + 1), cum, color=BLUE)
for q, c in [(0.9, GREY), (0.95, ORANGE)]:
    ax[0].axhline(q, ls=":", color=c, lw=1)
ax[0].axvline(R["pca"]["n_comp_95"], ls="--", color=ORANGE, lw=1,
              label=f"{R['pca']['n_comp_95']} comp. = 95%")
ax[0].set_xlabel("Number of components"); ax[0].set_ylabel("Cumulative explained variance")
ax[0].legend(); ax[0].set_title("PCA: Explained Variance")
rng = np.random.RandomState(SEED); idx = rng.choice(len(Ztr), 5000, replace=False)
for lab, col, name in [(0, BLUE, "Tc < 77 K"), (1, ORANGE, "Tc ≥ 77 K")]:
    m = ytr_c[idx] == lab
    ax[1].scatter(Ztr[idx][m, 0], Ztr[idx][m, 1], s=3, alpha=.5, color=col, label=name)
ax[1].set_xlabel("PC1"); ax[1].set_ylabel("PC2"); ax[1].legend(markerscale=4)
ax[1].set_title("PC1–PC2 Projection (5,000 points)")
savefig("fig2_pca")


def cv_table(models, X, y, cv, scoring, grp, task):
    """Evaluate each pipeline via grouped cross-validation; return a DataFrame."""
    rows = []
    for name, model in models.items():
        t0 = time.time()
        res = cross_validate(model, X, y, cv=cv, groups=grp, scoring=scoring, n_jobs=1)
        row = {"model": name, "fit_time_s": res["fit_time"].mean()}
        for k in scoring:
            v = res[f"test_{k}"]
            if k.startswith("neg_"):
                v = -v; k = k[4:]
            row[k + "_mean"], row[k + "_std"] = v.mean(), v.std()
        rows.append(row)
        print(f"[{task}] {name:28s} {time.time()-t0:6.1f}s  ",
              {k: round(v, 4) for k, v in row.items() if k.endswith("_mean")})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. REGRESSION: predict Tc (K)
# ---------------------------------------------------------------------------
def scaled(est):
    return Pipeline([("scaler", StandardScaler()), ("model", est)])


reg_models = {
    "Baseline (mean)": DummyRegressor(strategy="mean"),
    "Ridge NumPy (from scratch)": scaled(NumpyRidge(alpha=1.0)),
    "Ridge scikit-learn": scaled(Ridge(alpha=1.0)),
    "PCA(95%) + Ridge": Pipeline([("scaler", StandardScaler()),
                                  ("pca", PCA(n_components=0.95, random_state=SEED)),
                                  ("model", Ridge(alpha=1.0))]),
    "Random Forest": RandomForestRegressor(n_estimators=150, min_samples_leaf=2,
                                           max_features=0.33, n_jobs=2, random_state=SEED),
    "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=600, learning_rate=0.08,
                                                          max_leaf_nodes=63, min_samples_leaf=10,
                                                          l2_regularization=1.0, random_state=SEED),
}
reg_scoring = ["neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"]
reg_cv = cv_table(reg_models, Xtr, ytr_r, CV_R, reg_scoring, gtr, "REG")
reg_cv.to_csv(f"{OUT}/regression_cv.csv", index=False)
R["regression_cv"] = reg_cv.to_dict(orient="records")

# Ridge alpha selection (small grid, same grouped CV)
ridge_grid = {}
for a in [0.01, 0.1, 1, 10, 100, 1000]:
    s = cross_validate(scaled(Ridge(alpha=a)), Xtr, ytr_r, cv=CV_R, groups=gtr,
                       scoring="neg_root_mean_squared_error")
    ridge_grid[a] = float(-s["test_score"].mean())
R["ridge_alpha_grid_rmse"] = ridge_grid

# Leakage effect: same model evaluated with random (ungrouped) KFold
leak = cross_validate(reg_models["HistGradientBoosting"], Xtr, ytr_r,
                      cv=KFold(5, shuffle=True, random_state=SEED),
                      scoring=["neg_root_mean_squared_error", "r2"])
R["leakage_check_random_kfold_hgb"] = {"rmse": float(-leak["test_neg_root_mean_squared_error"].mean()),
                                       "r2": float(leak["test_r2"].mean())}
print("Random KFold (optimistic):", R["leakage_check_random_kfold_hgb"])

# Final evaluation on the test set (once) for the main models
reg_test = {}
fitted_reg = {}
for name in ["Baseline (mean)", "Ridge scikit-learn", "Random Forest", "HistGradientBoosting"]:
    m = reg_models[name].fit(Xtr, ytr_r)
    p = m.predict(Xte)
    fitted_reg[name] = (m, p)
    reg_test[name] = {"rmse": float(np.sqrt(mean_squared_error(yte_r, p))),
                      "mae": float(mean_absolute_error(yte_r, p)), "r2": float(r2_score(yte_r, p))}
R["regression_test"] = reg_test
best_reg = "HistGradientBoosting"
p_best = fitted_reg[best_reg][1]
# Error breakdown by Tc range
bins = [0, 10, 30, 77, 200]
err = pd.DataFrame({"tc": yte_r, "abs": np.abs(yte_r - p_best)})
err["range"] = pd.cut(err.tc, bins, right=False, labels=["<10 K", "10–30 K", "30–77 K", "≥77 K"])
R["regression_mae_by_range"] = {str(k): float(v) for k, v in err.groupby("range").abs.mean().items()}

# Permutation importance (on test set, HGB model)
pi = permutation_importance(fitted_reg[best_reg][0], Xte, yte_r, n_repeats=5,
                            random_state=SEED, scoring="neg_root_mean_squared_error", n_jobs=2)
imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values(ascending=False)
R["regression_perm_importance_top10"] = {k: float(v) for k, v in imp[:10].items()}

fig, ax = plt.subplots(1, 2, figsize=(8, 3.1))
ax[0].scatter(yte_r, p_best, s=3, alpha=.35, color=BLUE)
ax[0].plot([0, 190], [0, 190], color=ORANGE, lw=1)
ax[0].axvline(THRESH, color=GREY, ls=":", lw=1); ax[0].axhline(THRESH, color=GREY, ls=":", lw=1)
ax[0].set_xlabel("Observed Tc (K)"); ax[0].set_ylabel("Predicted Tc (K)")
ax[0].set_title(f"HistGradientBoosting — test (R² = {reg_test[best_reg]['r2']:.3f})")
t10 = imp[:10][::-1]
ax[1].barh(t10.index, t10.values, color=BLUE)
ax[1].set_xlabel("RMSE increase when feature is permuted (K)")
ax[1].set_title("Permutation Importance (Test)"); ax[1].tick_params(axis="y", labelsize=7)
savefig("fig3_regression")

# ---------------------------------------------------------------------------
# 5. CLASSIFICATION: high-Tc (Tc >= 77 K) vs lower Tc
# ---------------------------------------------------------------------------
clf_models = {
    "Baseline (majority class)": DummyClassifier(strategy="most_frequent"),
    "Baseline (stratified random)": DummyClassifier(strategy="stratified", random_state=SEED),
    "Logistic NumPy (from scratch)": scaled(NumpyLogisticRegression(C=1.0, class_weight="balanced")),
    "Logistic scikit-learn": scaled(LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)),
    "PCA(95%) + Logistic": Pipeline([("scaler", StandardScaler()),
                                     ("pca", PCA(n_components=0.95, random_state=SEED)),
                                     ("model", LogisticRegression(C=1.0, class_weight="balanced",
                                                                  max_iter=5000))]),
    "Random Forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=2, max_features="sqrt",
                                            class_weight="balanced", n_jobs=2, random_state=SEED),
    "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=500, learning_rate=0.08,
                                                           max_leaf_nodes=63, min_samples_leaf=10,
                                                           l2_regularization=1.0, class_weight="balanced",
                                                           random_state=SEED),
}
clf_scoring = ["balanced_accuracy", "f1", "roc_auc", "average_precision"]
clf_cv = cv_table(clf_models, Xtr, ytr_c, CV_C, clf_scoring, gtr, "CLF")
clf_cv.to_csv(f"{OUT}/classification_cv.csv", index=False)
R["classification_cv"] = clf_cv.to_dict(orient="records")


def clf_metrics(y, pred, score):
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "f1": float(f1_score(y, pred)), "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred)),
            "roc_auc": float(roc_auc_score(y, score)) if score is not None else None,
            "pr_auc": float(average_precision_score(y, score)) if score is not None else None,
            "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]]}


clf_test, fitted_clf = {}, {}
for name in ["Baseline (majority class)", "Logistic scikit-learn", "Random Forest", "HistGradientBoosting"]:
    m = clf_models[name].fit(Xtr, ytr_c)
    s = m.predict_proba(Xte)[:, 1]
    fitted_clf[name] = (m, s)
    clf_test[name] = clf_metrics(yte_c, m.predict(Xte), s if "Baseline" not in name else None)
# Indirect approach: threshold the regressor's prediction at 77 K
pred_from_reg = (p_best >= THRESH).astype(int)
clf_test["HGB Regressor thresholded at 77 K"] = clf_metrics(yte_c, pred_from_reg, p_best)
R["classification_test"] = clf_test

fig, ax = plt.subplots(1, 3, figsize=(9.5, 2.9))
for name, col, short in [("Logistic scikit-learn", GREY, "Logistic"), ("Random Forest", ORANGE, "Random Forest"), ("HistGradientBoosting", BLUE, "HGB")]:
    s = fitted_clf[name][1]
    fpr, tpr, _ = roc_curve(yte_c, s); pr, rc, _ = precision_recall_curve(yte_c, s)
    ax[0].plot(fpr, tpr, color=col, lw=1.3, label=f"{short} ({roc_auc_score(yte_c, s):.3f})")
    ax[1].plot(rc, pr, color=col, lw=1.3, label=f"{short} ({average_precision_score(yte_c, s):.3f})")
ax[0].plot([0, 1], [0, 1], ls=":", color="k", lw=.8)
ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate"); ax[0].set_title("ROC (test)")
ax[1].axhline(yte_c.mean(), ls=":", color="k", lw=.8)
ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("Precision–Recall (test)")
ax[0].legend(fontsize=7); ax[1].legend(fontsize=7)
cm = np.array(clf_test["HistGradientBoosting"]["confusion"])
ax[2].imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax[2].text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max()/2 else "black")
ax[2].set_xticks([0, 1], ["< 77 K", "≥ 77 K"]); ax[2].set_yticks([0, 1], ["< 77 K", "≥ 77 K"])
ax[2].set_xlabel("Predicted"); ax[2].set_ylabel("Actual"); ax[2].set_title("Confusion Matrix — HGB")
savefig("fig4_classification")

# ---------------------------------------------------------------------------
# 6. NumPy vs scikit-learn Comparison (same data, same hyperparameters)
# ---------------------------------------------------------------------------
Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
t0 = time.time(); nr = NumpyRidge(alpha=1.0).fit(Xtr_s, ytr_r); t_nr = time.time() - t0
t0 = time.time(); sr = Ridge(alpha=1.0).fit(Xtr_s, ytr_r); t_sr = time.time() - t0
t0 = time.time(); nl = NumpyLogisticRegression(C=1.0, class_weight="balanced").fit(Xtr_s, ytr_c); t_nl = time.time() - t0
t0 = time.time(); sl = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, tol=1e-10).fit(Xtr_s, ytr_c); t_sl = time.time() - t0
R["numpy_vs_sklearn"] = {
    "ridge": {"max_abs_coef_diff": float(np.max(np.abs(nr.coef_ - sr.coef_))),
              "intercept_diff": float(abs(nr.intercept_ - sr.intercept_)),
              "rmse_test_numpy": float(np.sqrt(mean_squared_error(yte_r, nr.predict(Xte_s)))),
              "rmse_test_sklearn": float(np.sqrt(mean_squared_error(yte_r, sr.predict(Xte_s)))),
              "r2_test_numpy": float(r2_score(yte_r, nr.predict(Xte_s))),
              "r2_test_sklearn": float(r2_score(yte_r, sr.predict(Xte_s))),
              "fit_time_numpy_s": t_nr, "fit_time_sklearn_s": t_sr},
    "logistic": {"max_abs_coef_diff": float(np.max(np.abs(nl.coef_ - sl.coef_))),
                 "intercept_diff": float(abs(nl.intercept_[0] - sl.intercept_[0])),
                 "newton_iterations": int(nl.n_iter_),
                 "pred_agreement_test": float((nl.predict(Xte_s) == sl.predict(Xte_s)).mean()),
                 "roc_auc_numpy": float(roc_auc_score(yte_c, nl.predict_proba(Xte_s)[:, 1])),
                 "roc_auc_sklearn": float(roc_auc_score(yte_c, sl.predict_proba(Xte_s)[:, 1])),
                 "bal_acc_numpy": float(balanced_accuracy_score(yte_c, nl.predict(Xte_s))),
                 "bal_acc_sklearn": float(balanced_accuracy_score(yte_c, sl.predict(Xte_s))),
                 "fit_time_numpy_s": t_nl, "fit_time_sklearn_s": t_sl},
}
print("NumPy vs sklearn:", R["numpy_vs_sklearn"])

# ---------------------------------------------------------------------------
# 7. CLUSTERING (unsupervised): material families
# ---------------------------------------------------------------------------
# Space: standardization + PCA 95% (fitted on training set). Neither the 77 K
# label nor Tc is EVER used during fitting—only for external evaluation.
k_pca95 = R["pca"]["n_comp_95"]
Ptr = pca_full.transform(Xtr_s)[:, :k_pca95]
Pte = pca_full.transform(Xte_s)[:, :k_pca95]
rng = np.random.RandomState(SEED)
sub = rng.choice(len(Ptr), 6000, replace=False)       # subsample for silhouette / Ward HAC

ks = list(range(2, 11))
km_stats = []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Ptr)
    lab = km.labels_
    km_stats.append({"k": k, "inertia": float(km.inertia_),
                     "silhouette": float(silhouette_score(Ptr[sub], lab[sub], random_state=SEED)),
                     "nmi": float(normalized_mutual_info_score(ytr_c, lab)),
                     "ari": float(adjusted_rand_score(ytr_c, lab))})
km_df = pd.DataFrame(km_stats); km_df.to_csv(f"{OUT}/kmeans_k_selection.csv", index=False)
R["kmeans_k_selection"] = km_stats
# Select k via silhouette score (internal criterion, without looking at labels)
k_best = int(km_df.loc[km_df.silhouette.idxmax(), "k"])
# Also analyze an interpretable k (k=4) when silhouette selects k=2
k_interp = 4
R["k_best_silhouette"] = k_best

clust_res = {}
for name, k in [("KMeans (k silhouette)", k_best), ("KMeans (k=4)", k_interp)]:
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Ptr)
    lt = km.predict(Pte)
    clust_res[name] = {"k": k, "nmi_train": float(normalized_mutual_info_score(ytr_c, km.labels_)),
                       "ari_train": float(adjusted_rand_score(ytr_c, km.labels_)),
                       "nmi_test": float(normalized_mutual_info_score(yte_c, lt)),
                       "ari_test": float(adjusted_rand_score(yte_c, lt)),
                       "silhouette": float(silhouette_score(Ptr[sub], km.labels_[sub], random_state=SEED))}
    if k == k_interp:
        km4 = km
gmm = GaussianMixture(n_components=k_interp, covariance_type="full", random_state=SEED, n_init=3).fit(Ptr)
lg_tr, lg_te = gmm.predict(Ptr), gmm.predict(Pte)
clust_res["GMM (4 components)"] = {"k": k_interp,
    "nmi_train": float(normalized_mutual_info_score(ytr_c, lg_tr)), "ari_train": float(adjusted_rand_score(ytr_c, lg_tr)),
    "nmi_test": float(normalized_mutual_info_score(yte_c, lg_te)), "ari_test": float(adjusted_rand_score(yte_c, lg_te)),
    "silhouette": float(silhouette_score(Ptr[sub], lg_tr[sub], random_state=SEED))}
agg = AgglomerativeClustering(n_clusters=k_interp, linkage="ward").fit(Ptr[sub])
clust_res["Ward HAC (4, 6,000 subsample)"] = {"k": k_interp,
    "nmi_train": float(normalized_mutual_info_score(ytr_c[sub], agg.labels_)),
    "ari_train": float(adjusted_rand_score(ytr_c[sub], agg.labels_)), "nmi_test": None, "ari_test": None,
    "silhouette": float(silhouette_score(Ptr[sub], agg.labels_, random_state=SEED))}
R["clustering"] = clust_res

# KMeans k=4 cluster profiles (on training set)
prof = pd.DataFrame(Xtr, columns=FEATURES)
prof["cluster"] = km4.labels_; prof["Tc"] = ytr_r; prof["high"] = ytr_c
key = ["number_of_elements", "wtd_mean_atomic_mass", "wtd_mean_Valence",
       "wtd_mean_ThermalConductivity", "range_atomic_radius", "wtd_entropy_atomic_mass"]
summary = prof.groupby("cluster").agg(n=("Tc", "size"), Tc_median=("Tc", "median"),
                                      high_Tc_share=("high", "mean"),
                                      **{k: (k, "mean") for k in key}).round(3)
# Chemical composition: share of materials containing Cu+O (cuprates) and Fe
um_tr = um.iloc[tr].reset_index(drop=True)
summary["Cu_and_O_share"] = ((um_tr.Cu > 0) & (um_tr.O > 0)).groupby(km4.labels_).mean().round(3)
summary["Fe_share"] = (um_tr.Fe > 0).groupby(km4.labels_).mean().round(3)
summary.to_csv(f"{OUT}/cluster_profiles_k4.csv")
R["cluster_profiles_k4"] = summary.reset_index().to_dict(orient="records")
# Share of cuprates among high-Tc materials (physical context)
cu_o = ((um.Cu > 0) & (um.O > 0)).to_numpy()
R["share_cuprate_among_high_tc"] = float(cu_o[y_cls == 1].mean())
R["share_cuprate_among_low_tc"] = float(cu_o[y_cls == 0].mean())

fig, ax = plt.subplots(1, 3, figsize=(10, 2.9))
ax[0].plot(km_df.k, km_df.silhouette, "o-", color=BLUE, ms=3, label="Silhouette")
ax0b = ax[0].twinx(); ax0b.plot(km_df.k, km_df.nmi, "s--", color=ORANGE, ms=3, label="NMI vs 77 K")
ax[0].set_xlabel("k"); ax[0].set_ylabel("Silhouette", color=BLUE); ax0b.set_ylabel("NMI", color=ORANGE)
ax[0].set_title("K-means: Choice of k")
cols = ["#2b6cb0", "#dd6b20", "#38a169", "#805ad5", "#d53f8c", "#718096"]
for c in range(k_interp):
    m = km4.labels_[idx] == c
    ax[1].scatter(Ztr[idx][m, 0], Ztr[idx][m, 1], s=3, alpha=.5, color=cols[c], label=f"C{c}")
ax[1].set_xlabel("PC1"); ax[1].set_ylabel("PC2"); ax[1].legend(markerscale=4, fontsize=7)
ax[1].set_title("K-means k=4 in PC1–PC2 Plane")
ax[2].bar([f"C{c}" for c in summary.index], summary.high_Tc_share, color=[cols[c] for c in summary.index])
ax[2].axhline(ytr_c.mean(), ls=":", color="k", lw=.8, label="overall mean")
ax[2].set_ylabel("Share of materials ≥ 77 K"); ax[2].set_title("High-Tc Share by Cluster"); ax[2].legend(fontsize=7)
savefig("fig5_clustering")

with open(f"{OUT}/results.json", "w") as f:
    json.dump(R, f, indent=2, ensure_ascii=False, default=float)
print("Done. Results saved to", OUT)
