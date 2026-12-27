import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import spearmanr
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    average_precision_score, roc_auc_score, precision_score,
    recall_score, f1_score, precision_recall_curve
)

from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR, SVC
from sklearn.ensemble import (
    RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor,
    RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
)
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor, CatBoostClassifier

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

# Create output folders
os.makedirs("outputs/tables", exist_ok=True)
os.makedirs("outputs/figures", exist_ok=True)

print("1) Loading datasets...")
train_raw = pd.read_csv("data/01_training_labeled.csv")
test_raw = pd.read_csv("data/02_blind_test_features.csv")
add_desc = pd.read_csv("data/03_additional_descriptors.csv")
folds_df = pd.read_csv("data/05_fixed_training_cv_folds.csv")
review_df = pd.read_csv("data/06_review_flags_training_only.csv")

# Join additional descriptors by row_id
train_df = train_raw.merge(add_desc, on="row_id", how="left").merge(folds_df, on="row_id", how="inner")
test_df = test_raw.merge(add_desc, on="row_id", how="left")

# Sanity checks
assert len(train_df) == len(train_raw), "Training row count mismatch after merge!"
assert len(test_df) == 1803, f"Expected 1803 blind test rows, got {len(test_df)}"

# Target variables
y_reg = train_df["ZT"].values.astype(float)
y_cls = (y_reg >= 1.0).astype(int)
prevalence = y_cls.mean()

# Feature set definitions (ZERO leakage / ID columns)
orig_desc = [
    "n_elements", "max_fraction", "composition_entropy", "fraction_heavy_Z50",
    "atomic_number_mean", "atomic_number_std", "atomic_number_range",
    "atomic_mass_mean", "atomic_mass_std", "atomic_mass_range",
    "covalent_radius_mean", "covalent_radius_std", "covalent_radius_range",
    "vdw_radius_mean", "vdw_radius_std", "vdw_radius_range",
    "outer_electrons_mean", "outer_electrons_std", "outer_electrons_range",
    "period_mean", "period_std", "period_range", "temperature_K"
]

eng_stats = [
    "temperature_1000K", "temperature_squared_1e6", "temperature_inverse_1000K",
    "mass_harmonic_mean", "mass_geometric_mean", "mass_coefficient_variation",
    "covalent_radius_coefficient_variation", "mass_pairwise_disorder",
    "radius_pairwise_disorder", "outer_electron_pairwise_disorder",
    "max_atomic_number", "min_atomic_number", "fraction_light_elements_Z20",
    "fraction_very_heavy_elements_Z70", "stoich_l2", "stoich_l3", "stoich_l5"
]

elem_fracs = [c for c in add_desc.columns if c.startswith("frac_")]

FEATURE_SETS = {
    "Temp_Only": ["temperature_K"],
    "Set_A": orig_desc,
    "Set_B": orig_desc + eng_stats,
    "Set_C": orig_desc + eng_stats + elem_fracs,
}

# Print quick data audit summary
print(f"   Training rows: {len(train_df)} | Blind test rows: {len(test_df)}")
print(f"   High-ZT (>=1.0) prevalence: {prevalence:.4f} ({y_cls.sum()} / {len(y_cls)})")
print(f"   Review-flagged training rows: {len(review_df)}")
print(f"   Feature counts: " + ", ".join([f"{k}={len(v)}" for k, v in FEATURE_SETS.items()]))

# Define models
def get_reg_models():
    return {
        "DummyMedian": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", DummyRegressor(strategy="median"))]),
        "Ridge": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", Ridge(alpha=1.0))]),
        "KNN": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", KNeighborsRegressor(n_neighbors=7, n_jobs=-1))]),
        "SVR-RBF": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", SVR(C=1.0, epsilon=0.1))]),
        "RandomForest": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1))]),
        "ExtraTrees": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", ExtraTreesRegressor(n_estimators=200, random_state=SEED, n_jobs=-1))]),
        "HistGradientBoosting": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", HistGradientBoostingRegressor(random_state=SEED))]),
        "XGBoost": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, random_state=SEED, n_jobs=-1, verbosity=0))]),
        "LightGBM": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", LGBMRegressor(n_estimators=300, learning_rate=0.05, random_state=SEED, n_jobs=-1, verbose=-1))]),
        "CatBoost": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", CatBoostRegressor(iterations=400, learning_rate=0.05, depth=6, random_seed=SEED, verbose=0))]),
    }

def get_cls_models():
    return {
        "DummyPrior": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", DummyClassifier(strategy="prior"))]),
        "LogisticRegression": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", LogisticRegression(max_iter=1000, random_state=SEED))]),
        "SVC-RBF": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", SVC(probability=True, random_state=SEED))]),
        "RandomForest": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1))]),
        "ExtraTrees": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", ExtraTreesClassifier(n_estimators=200, random_state=SEED, n_jobs=-1))]),
        "HistGradientBoosting": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", HistGradientBoostingClassifier(random_state=SEED))]),
        "XGBoost": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, random_state=SEED, n_jobs=-1, eval_metric="logloss", verbosity=0))]),
        "CatBoost": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", CatBoostClassifier(iterations=400, learning_rate=0.05, depth=6, random_seed=SEED, verbose=0))]),
    }

# Metric helpers
def reg_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    rho = spearmanr(y_true, y_pred).correlation
    m1 = y_true >= 1.0
    m15 = y_true >= 1.5
    bias_1 = float(np.mean(y_pred[m1] - y_true[m1])) if m1.any() else np.nan
    mae_1 = float(mean_absolute_error(y_true[m1], y_pred[m1])) if m1.any() else np.nan
    bias_15 = float(np.mean(y_pred[m15] - y_true[m15])) if m15.any() else np.nan
    mae_15 = float(mean_absolute_error(y_true[m15], y_pred[m15])) if m15.any() else np.nan
    return {
        "RMSE": rmse, "MAE": mae, "R2": r2, "Spearman": rho,
        "Bias_ZT_ge_1": bias_1, "MAE_ZT_ge_1": mae_1,
        "Bias_ZT_ge_1.5": bias_15, "MAE_ZT_ge_1.5": mae_15
    }

def cls_metrics(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int)
    ap = average_precision_score(y_true, y_prob)
    roc = roc_auc_score(y_true, y_prob)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    top20_idx = np.argsort(y_prob)[-20:]
    p_at_20 = float(np.mean(y_true[top20_idx]))
    return {
        "PR_AUC": ap, "ROC_AUC": roc, "Precision": prec,
        "Recall": rec, "F1": f1, "Precision_at_20": p_at_20,
        "Prevalence": float(np.mean(y_true))
    }

# 2) Run Main Benchmark on Set_C across both CV protocols
PROTOCOLS = ["cv_fold_chemistry", "cv_fold_publication"]
reg_fold_rows = []
cls_fold_rows = []
oof_reg_preds = {}
oof_cls_probs = {}

print("\n2) Running 10 Regression + 8 Classification models on Set_C (both CV protocols)...")
X_C = train_df[FEATURE_SETS["Set_C"]].values

for proto in PROTOCOLS:
    folds = train_df[proto].values
    unique_folds = sorted(np.unique(folds))
    print(f"\n  --- Protocol: {proto} ---")

    # Regression
    for name in get_reg_models().keys():
        oof = np.zeros(len(train_df))
        for f in unique_folds:
            tr, va = (folds != f), (folds == f)
            model = get_reg_models()[name]
            model.fit(X_C[tr], y_reg[tr])
            preds = model.predict(X_C[va])
            oof[va] = preds
            m = reg_metrics(y_reg[va], preds)
            m.update({"protocol": proto, "model": name, "fold": f})
            reg_fold_rows.append(m)
        oof_reg_preds[(proto, name)] = oof
        print(f"    [REG] {name:22s} | RMSE={np.sqrt(mean_squared_error(y_reg, oof)):.4f} | R2={r2_score(y_reg, oof):.4f}")

    # Classification
    for name in get_cls_models().keys():
        oof_p = np.zeros(len(train_df))
        for f in unique_folds:
            tr, va = (folds != f), (folds == f)
            model = get_cls_models()[name]
            model.fit(X_C[tr], y_cls[tr])
            probs = model.predict_proba(X_C[va])[:, 1]
            oof_p[va] = probs
            m = cls_metrics(y_cls[va], probs)
            m.update({"protocol": proto, "model": name, "fold": f})
            cls_fold_rows.append(m)
        oof_cls_probs[(proto, name)] = oof_p
        print(f"    [CLS] {name:22s} | PR-AUC={average_precision_score(y_cls, oof_p):.4f} | ROC-AUC={roc_auc_score(y_cls, oof_p):.4f}")

reg_folds_df = pd.DataFrame(reg_fold_rows)
cls_folds_df = pd.DataFrame(cls_fold_rows)
reg_folds_df.to_csv("outputs/tables/regression_fold_level.csv", index=False)
cls_folds_df.to_csv("outputs/tables/classification_fold_level.csv", index=False)

reg_summary = reg_folds_df.groupby(["protocol", "model"]).agg(["mean", "std"]).drop(columns="fold")
cls_summary = cls_folds_df.groupby(["protocol", "model"]).agg(["mean", "std"]).drop(columns="fold")
reg_summary.to_csv("outputs/tables/regression_summary.csv")
cls_summary.to_csv("outputs/tables/classification_summary.csv")

# 3) Feature Ablation (using CatBoost across all 4 feature sets)
print("\n3) Running Feature Ablation (Temp_Only, Set_A, Set_B, Set_C)...")
ablation_rows = []
for proto in PROTOCOLS:
    folds = train_df[proto].values
    for fset_name, cols in FEATURE_SETS.items():
        X_f = train_df[cols].values
        for f in sorted(np.unique(folds)):
            tr, va = (folds != f), (folds == f)
            m_reg = CatBoostRegressor(iterations=400, learning_rate=0.05, depth=6, random_seed=SEED, verbose=0)
            m_reg.fit(X_f[tr], y_reg[tr])
            p_reg = m_reg.predict(X_f[va])
            rm = reg_metrics(y_reg[va], p_reg)
            rm.update({"protocol": proto, "feature_set": fset_name, "fold": f})
            ablation_rows.append(rm)

ablation_df = pd.DataFrame(ablation_rows)
ablation_df.to_csv("outputs/tables/feature_ablation_fold_level.csv", index=False)
ablation_summary = ablation_df.groupby(["protocol", "feature_set"])[["RMSE", "MAE", "R2", "Spearman"]].agg(["mean", "std"])
ablation_summary.to_csv("outputs/tables/feature_ablation_summary.csv")

# 4) Two Controlled Improvements (CatBoost on Set_C)
print("\n4) Running 2 Controlled Improvement Experiments...")
imp_rows = []
for proto in PROTOCOLS:
    folds = train_df[proto].values
    for f in sorted(np.unique(folds)):
        tr, va = (folds != f), (folds == f)

        # (a) Baseline: direct ZT, uniform weights
        m_base = CatBoostRegressor(iterations=400, learning_rate=0.05, depth=6, random_seed=SEED, verbose=0)
        m_base.fit(X_C[tr], y_reg[tr])
        mb = reg_metrics(y_reg[va], m_base.predict(X_C[va]))
        mb.update({"protocol": proto, "experiment": "Baseline_Direct_ZT", "fold": f})
        imp_rows.append(mb)

        # (b) Improvement 1: log1p(ZT) target transform
        m_log = CatBoostRegressor(iterations=400, learning_rate=0.05, depth=6, random_seed=SEED, verbose=0)
        m_log.fit(X_C[tr], np.log1p(np.clip(y_reg[tr], 0, None)))
        pred_log = np.expm1(m_log.predict(X_C[va]))
        ml = reg_metrics(y_reg[va], pred_log)
        ml.update({"protocol": proto, "experiment": "Imp1_Log1p_ZT", "fold": f})
        imp_rows.append(ml)

        # (c) Improvement 2: Sample weighting (3x for ZT >= 1.0)
        sw = np.where(y_reg[tr] >= 1.0, 3.0, 1.0)
        m_wt = CatBoostRegressor(iterations=400, learning_rate=0.05, depth=6, random_seed=SEED, verbose=0)
        m_wt.fit(X_C[tr], y_reg[tr], sample_weight=sw)
        mw = reg_metrics(y_reg[va], m_wt.predict(X_C[va]))
        mw.update({"protocol": proto, "experiment": "Imp2_Weighted_HighZT_3x", "fold": f})
        imp_rows.append(mw)

imp_df = pd.DataFrame(imp_rows)
imp_df.to_csv("outputs/tables/controlled_improvements_fold_level.csv", index=False)
imp_summary = imp_df.groupby(["protocol", "experiment"])[["RMSE", "MAE", "R2", "Bias_ZT_ge_1", "MAE_ZT_ge_1"]].agg(["mean", "std"])
imp_summary.to_csv("outputs/tables/controlled_improvements_summary.csv")

# 5) Generate all 8 required figures
print("\n5) Generating 8 required figures in outputs/figures/...")
sns.set_theme(style="whitegrid")

# Fig 1: ZT & Temperature Distribution
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.histplot(train_df["ZT"], bins=40, kde=True, ax=axes[0], color="steelblue")
axes[0].axvline(1.0, color="red", linestyle="--", label="ZT = 1.0")
axes[0].axvline(1.5, color="darkred", linestyle=":", label="ZT = 1.5")
axes[0].set_title("Training ZT Distribution")
axes[0].legend()
sns.histplot(train_df["temperature_K"], bins=30, kde=True, ax=axes[1], color="darkorange")
axes[1].set_title("Training Temperature (K) Distribution")
plt.tight_layout()
plt.savefig("outputs/figures/01_zt_temp_distribution.png", dpi=150)
plt.close()

# Fig 2: Regression Leaderboard (RMSE)
reg_plot = reg_folds_df.groupby(["protocol", "model"])["RMSE"].mean().reset_index()
plt.figure(figsize=(10, 5))
sns.barplot(data=reg_plot, x="RMSE", y="model", hue="protocol")
plt.title("Regression Leaderboard: Mean 5-Fold RMSE (Lower is Better)")
plt.tight_layout()
plt.savefig("outputs/figures/02_regression_leaderboard.png", dpi=150)
plt.close()

# Fig 3: Classification AP Leaderboard
cls_plot = cls_folds_df.groupby(["protocol", "model"])["PR_AUC"].mean().reset_index()
plt.figure(figsize=(10, 5))
sns.barplot(data=cls_plot, x="PR_AUC", y="model", hue="protocol")
plt.axvline(prevalence, color="black", linestyle="--", label=f"Prevalence ({prevalence:.2f})")
plt.title("High-ZT (>=1.0) Classification Leaderboard: Mean 5-Fold PR-AUC")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/figures/03_ap_leaderboard.png", dpi=150)
plt.close()

# Fig 4: Chemistry vs Publication CV Comparison
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
sns.scatterplot(data=reg_plot.pivot(index="model", columns="protocol", values="RMSE"),
                x="cv_fold_publication", y="cv_fold_chemistry", s=90, ax=axes[0])
lims = [reg_plot["RMSE"].min()*0.9, reg_plot["RMSE"].max()*1.05]
axes[0].plot(lims, lims, "k--", alpha=0.5)
axes[0].set_title("Regression RMSE: Chemistry vs Publication CV")
sns.scatterplot(data=cls_plot.pivot(index="model", columns="protocol", values="PR_AUC"),
                x="cv_fold_publication", y="cv_fold_chemistry", s=90, ax=axes[1])
lims2 = [0, 1]
axes[1].plot(lims2, lims2, "k--", alpha=0.5)
axes[1].set_title("Classification PR-AUC: Chemistry vs Publication CV")
plt.tight_layout()
plt.savefig("outputs/figures/04_chemistry_vs_publication.png", dpi=150)
plt.close()

# Fig 5: Feature Ablation
abl_plot = ablation_df.groupby(["protocol", "feature_set"])["RMSE"].mean().reset_index()
plt.figure(figsize=(8, 4.5))
sns.barplot(data=abl_plot, x="feature_set", y="RMSE", hue="protocol",
            order=["Temp_Only", "Set_A", "Set_B", "Set_C"])
plt.title("Feature Set Ablation (CatBoost Mean 5-Fold RMSE)")
plt.tight_layout()
plt.savefig("outputs/figures/05_feature_ablation.png", dpi=150)
plt.close()

# Fig 6: Regression Parity & High-ZT Residuals (CatBoost, Chemistry CV)
best_oof = oof_reg_preds[("cv_fold_chemistry", "CatBoost")]
resid = best_oof - y_reg
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].scatter(y_reg, best_oof, alpha=0.25, s=12, color="steelblue")
axes[0].plot([0, y_reg.max()], [0, y_reg.max()], "r--")
axes[0].set_xlabel("Observed ZT")
axes[0].set_ylabel("Predicted ZT")
axes[0].set_title("Parity Plot (CatBoost, Chemistry-Held-Out CV)")
axes[1].scatter(y_reg, resid, alpha=0.25, s=12, color="darkorange")
axes[1].axhline(0, color="red", linestyle="--")
axes[1].axvline(1.0, color="gray", linestyle=":")
axes[1].set_xlabel("Observed ZT")
axes[1].set_ylabel("Residual (Pred - Obs)")
axes[1].set_title("Residuals vs Observed ZT")
plt.tight_layout()
plt.savefig("outputs/figures/06_parity_and_residuals.png", dpi=150)
plt.close()

# Fig 7: Precision-Recall Curve (CatBoost)
plt.figure(figsize=(7, 5))
for proto in PROTOCOLS:
    p_oof = oof_cls_probs[(proto, "CatBoost")]
    prec_c, rec_c, _ = precision_recall_curve(y_cls, p_oof)
    ap_val = average_precision_score(y_cls, p_oof)
    plt.plot(rec_c, prec_c, label=f"CatBoost ({proto}, AP={ap_val:.3f})")
plt.axhline(prevalence, color="black", linestyle="--", label=f"Baseline Prevalence ({prevalence:.3f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve for High-ZT (>=1.0)")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/figures/07_precision_recall_curve.png", dpi=150)
plt.close()

# Fig 8: Feature Importance (Final CatBoost Regressor on full training Set_C)
print("\n6) Training final CatBoost models on full training set & generating blind_test_predictions.csv...")
final_reg = CatBoostRegressor(iterations=400, learning_rate=0.05, depth=6, random_seed=SEED, verbose=0)
final_reg.fit(X_C, y_reg)

final_cls = CatBoostClassifier(iterations=400, learning_rate=0.05, depth=6, random_seed=SEED, verbose=0)
final_cls.fit(X_C, y_cls)

fi = pd.Series(final_reg.get_feature_importance(), index=FEATURE_SETS["Set_C"]).sort_values(ascending=False).head(20)
plt.figure(figsize=(9, 6))
sns.barplot(x=fi.values, y=fi.index, color="teal")
plt.title("Top 20 Feature Importances (CatBoost Regressor, Set_C)")
plt.tight_layout()
plt.savefig("outputs/figures/08_feature_importance.png", dpi=150)
plt.close()

# 6) Blind test predictions CSV
X_test_C = test_df[FEATURE_SETS["Set_C"]].values
pred_zt = final_reg.predict(X_test_C)
prob_ge_1 = np.clip(final_cls.predict_proba(X_test_C)[:, 1], 0.0, 1.0)

sub = pd.DataFrame({
    "row_id": test_df["row_id"].values,
    "predicted_ZT": pred_zt,
    "probability_ZT_ge_1": prob_ge_1
})

assert len(sub) == 1803, "Submission row count error!"
assert sub.isna().sum().sum() == 0, "NaNs found in blind_test_predictions.csv!"
assert sub["row_id"].nunique() == 1803, "Duplicate row_id values found!"

sub.to_csv("blind_test_predictions.csv", index=False)
print("\nDONE! All tables, figures, and blind_test_predictions.csv (1,803 rows, 0 NaNs) are saved.")