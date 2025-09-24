# ===========================================
# XGBoost Toxicity Classifier — STRICT SPLIT
# (No gene–drug overlap between train/val/test)
# ===========================================
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_recall_fscore_support, confusion_matrix
)
from xgboost import DMatrix, train as xgb_train

# ------------- CONFIG -------------
DATA = Path("/Users/naeem/Desktop/Drugs/pgx-risk/FINAL EDA and Feature Engineering/pgx_ML_final.csv")  # your single ML file
OUT_DIR = Path("/Users/naeem/Desktop/Drugs/pgx-risk/models/xgb_tox_strict")
RANDOM_SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15
NTHREAD = 4

# Toggle to ablate likely evidence-proxy features (for honest generalization)
DROP_PROXIES = True
EVIDENCE_PROXIES = [
    "pmid_n", "evidence_strength_score", "significance_score",
    "Significance_enc", "atc2_tox_rate_prior"
]

OUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------- LOAD -------------
df = pd.read_csv(DATA)
print(f"[load] {DATA.name}  shape={df.shape}")

# Identify targets and features
target_col = "y_primary"
all_targets = [c for c in df.columns if c.startswith("y_")]
feature_cols = [c for c in df.columns if c not in all_targets]

# ------------- STRICT GROUPS (Gene, Drug) -------------
# Use encoded columns available in pgx_ML_final.csv
gd_cols = [c for c in ["Gene_enc", "drug_name_pgx_enc"] if c in df.columns]
if len(gd_cols) < 2:
    raise ValueError("Expected 'Gene_enc' and 'drug_name_pgx_enc' columns in pgx_ML_final.csv")

groups = df[gd_cols].astype(str).agg("__".join, axis=1)

# Helper to split groups with zero overlap
def split_groups(groups_series, y, test_size, seed):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    idx_train, idx_test = next(gss.split(np.zeros(len(groups_series)), y, groups=groups_series))
    return idx_train, idx_test

# First: test split
idx_all = np.arange(len(df))
y_all = df[target_col].astype(int).values
idx_trainval, idx_test = split_groups(groups, y_all, TEST_SIZE, RANDOM_SEED)

# Now: val split from remaining trainval (again group-wise)
groups_trainval = groups.iloc[idx_trainval].reset_index(drop=True)
y_trainval = y_all[idx_trainval]
idx_tv_local, idx_val_local = split_groups(groups_trainval, y_trainval, VAL_SIZE / (1 - TEST_SIZE), RANDOM_SEED+1)

# Map local indices to global indices
idx_train = idx_trainval[idx_tv_local]
idx_val   = idx_trainval[idx_val_local]

# ------------- VERIFY NO OVERLAP -------------
def count_pair_overlap(df, idx_a, idx_b, cols):
    a = pd.MultiIndex.from_frame(df.loc[idx_a, cols])
    b = pd.MultiIndex.from_frame(df.loc[idx_b, cols])
    return len(a.intersection(b))

overlap_tr_te = count_pair_overlap(df, idx_train, idx_test, gd_cols)
overlap_tr_va = count_pair_overlap(df, idx_train, idx_val,  gd_cols)
overlap_va_te = count_pair_overlap(df, idx_val,   idx_test, gd_cols)

print(f"[strict split] (Gene,Drug) overlaps — train↔test={overlap_tr_te}, train↔val={overlap_tr_va}, val↔test={overlap_va_te}")

# ------------- BUILD MATRICES -------------
X = df[feature_cols].copy()

if DROP_PROXIES:
    proxies_present = [c for c in EVIDENCE_PROXIES if c in X.columns]
    if proxies_present:
        print(f"[ablate] dropping evidence-proxy features: {proxies_present}")
        X.drop(columns=proxies_present, inplace=True, errors="ignore")

# Ensure numeric
X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
y = df[target_col].astype(int).values

X_train, y_train = X.iloc[idx_train], y[idx_train]
X_val,   y_val   = X.iloc[idx_val],   y[idx_val]
X_test,  y_test  = X.iloc[idx_test],  y[idx_test]

print(f"[split] train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")

# ------------- CLASS BALANCE -------------
pos = int((y_train == 1).sum())
neg = int((y_train == 0).sum())
scale_pos_weight = float(neg) / max(pos, 1)
print(f"[class balance] train pos={pos}, neg={neg}, scale_pos_weight={scale_pos_weight:.3f}")

# ------------- Booster API (version-safe) -------------
dtrain = DMatrix(X_train, label=y_train)
dval   = DMatrix(X_val,   label=y_val)
dtest  = DMatrix(X_test,  label=y_test)

params = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "eta": 0.05,
    "max_depth": 6,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "min_child_weight": 2,
    "lambda": 1.0,
    "alpha": 0.0,
    "gamma": 0.0,
    "tree_method": "hist",
    "nthread": NTHREAD,
    "seed":  RANDOM_SEED,
    "scale_pos_weight": scale_pos_weight
}

watchlist = [(dtrain, "train"), (dval, "val")]
print("[train] booster API …")
booster = xgb_train(
    params,
    dtrain,
    num_boost_round=2000,
    evals=watchlist,
    early_stopping_rounds=50,
    verbose_eval=50
)
best_iter = booster.best_iteration
print(f"[fit] best_iteration={best_iter}")

# ------------- EVALUATION -------------
def eval_split(prefix, dmat, y_true):
    y_prob = booster.predict(dmat, iteration_range=(0, best_iter))
    y_pred = (y_prob >= 0.5).astype(int)
    auroc = roc_auc_score(y_true, y_prob)
    auprc = average_precision_score(y_true, y_prob)
    f1 = f1_score(y_true, y_pred)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    metrics = {
        "AUROC": round(auroc, 4),
        "AUPRC": round(auprc, 4),
        "F1": round(f1, 4),
        "Precision": round(p, 4),
        "Recall": round(r, 4),
        "Support_pos": int((y_true == 1).sum()),
        "Support_neg": int((y_true == 0).sum())
    }
    print(f"\n[{prefix}] metrics:", json.dumps(metrics, indent=2))
    print(f"[{prefix}] confusion_matrix:\n{cm}")
    return metrics

m_train = eval_split("train", dtrain, y_train)
m_val   = eval_split("val",   dval,   y_val)
m_test  = eval_split("test",  dtest,  y_test)

with open(OUT_DIR / ("metrics_ablate.json" if DROP_PROXIES else "metrics_full.json"), "w") as f:
    json.dump({"train": m_train, "val": m_val, "test": m_test}, f, indent=2)

# ------------- FEATURE IMPORTANCE -------------
score_dict = booster.get_score(importance_type="gain")
imp_df = pd.DataFrame([(k, v) for k, v in score_dict.items()], columns=["feature", "gain"])\
         .sort_values("gain", ascending=False)
imp_df.to_csv(OUT_DIR / ("feature_importance_gain_ablate.csv" if DROP_PROXIES else "feature_importance_gain_full.csv"), index=False)

plt.figure(figsize=(10, 7))
topn = min(25, len(imp_df))
plt.barh(imp_df["feature"].head(topn)[::-1], imp_df["gain"].head(topn)[::-1])
plt.title(f"XGB Feature Importance (Gain) - Top {topn} {'(ablate)' if DROP_PROXIES else '(full)'}")
plt.tight_layout()
plt.savefig(OUT_DIR / ("feature_importance_gain_top25_ablate.png" if DROP_PROXIES else "feature_importance_gain_top25_full.png"), dpi=160)
plt.close()

print(f"\n[done] Artifacts -> {OUT_DIR.resolve()}")