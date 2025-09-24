# ===========================================
# XGBoost Toxicity Classifier (Version-safe)
# ===========================================
import os, json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_recall_fscore_support, confusion_matrix
)
from xgboost import XGBClassifier, DMatrix, train as xgb_train

# ---------------- CONFIG ----------------
DATA = Path("/Users/naeem/Desktop/Drugs/pgx-risk/FINAL EDA and Feature Engineering/pgx_ML_final.csv")
OUT_DIR = Path("/Users/naeem/Desktop/Drugs/pgx-risk/models/xgb_tox")
RANDOM_SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15
NTHREAD = 4

OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------- LOAD ----------------
df = pd.read_csv(DATA)
print(f"[load] {DATA.name}  shape={df.shape}")

target_col = "y_primary"
all_targets = [c for c in df.columns if c.startswith("y_")]
feature_cols = [c for c in df.columns if c not in all_targets]

X = df[feature_cols].copy().apply(pd.to_numeric, errors="coerce").fillna(0)
y = df[target_col].astype(int).values

# ---------------- SPLIT ----------------
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED
)
rel_val = VAL_SIZE / (1.0 - TEST_SIZE)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=rel_val, stratify=y_trainval, random_state=RANDOM_SEED
)
print(f"[split] train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")

# ---------------- CLASS BALANCE ----------------
pos = int((y_train == 1).sum())
neg = int((y_train == 0).sum())
scale_pos_weight = float(neg) / max(pos, 1)
print(f"[class balance] train pos={pos}, neg={neg}, scale_pos_weight={scale_pos_weight:.3f}")

# ---------------- BOOSTER API ----------------
dtrain = DMatrix(X_train, label=y_train)
dval   = DMatrix(X_val, label=y_val)
dtest  = DMatrix(X_test, label=y_test)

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
    "seed": RANDOM_SEED,
    "scale_pos_weight": scale_pos_weight
}

watchlist = [(dtrain, "train"), (dval, "val")]

print("[train] starting booster API training …")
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

# ---------------- EVALUATION ----------------
def evaluate(prefix, dmat, y_true):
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

m_train = evaluate("train", dtrain, y_train)
m_val   = evaluate("val",   dval,   y_val)
m_test  = evaluate("test",  dtest,  y_test)

with open(OUT_DIR / "metrics.json", "w") as f:
    json.dump({"train": m_train, "val": m_val, "test": m_test}, f, indent=2)

# ---------------- FEATURE IMPORTANCE ----------------
score_dict = booster.get_score(importance_type="gain")
imp_df = pd.DataFrame([(k, v) for k, v in score_dict.items()], columns=["feature", "gain"])\
         .sort_values("gain", ascending=False)
imp_df.to_csv(OUT_DIR / "feature_importance_gain.csv", index=False)

plt.figure(figsize=(10, 7))
topn = min(25, len(imp_df))
plt.barh(imp_df["feature"].head(topn)[::-1], imp_df["gain"].head(topn)[::-1])
plt.title("XGB Feature Importance (Gain) - Top 25")
plt.tight_layout()
plt.savefig(OUT_DIR / "feature_importance_gain_top25.png", dpi=160)
plt.close()

# ---------------- SAVE ----------------
booster.save_model(OUT_DIR / "xgb_toxicity_booster.json")
print(f"\n[done] Artifacts written to: {OUT_DIR.resolve()}")