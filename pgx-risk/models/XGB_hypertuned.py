# ===========================================
# XGBoost Toxicity — Strict + Hyperparam Tuning
# ===========================================
import json, random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, \
    precision_recall_fscore_support, confusion_matrix
from xgboost import DMatrix, train as xgb_train

# ---------------- CONFIG ----------------
DATA = Path("/Users/naeem/Desktop/Drugs/pgx-risk/FINAL EDA and Feature Engineering/pgx_ML_final.csv")
OUT_DIR = Path("/Users/naeem/Desktop/Drugs/pgx-risk/models/xgb_tox_tuned_strict")
RANDOM_SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15
NTHREAD = 4
N_TRIALS = 20            # bump to ~40–60 if you want a bit more lift
N_FOLDS  = 3             # GroupKFold folds during tuning
EARLY_STOP = 50
MAX_ROUNDS = 2000

DROP_PROXIES = True
EVIDENCE_PROXIES = [
    "pmid_n", "evidence_strength_score", "significance_score",
    "Significance_enc", "atc2_tox_rate_prior"
]

OUT_DIR.mkdir(parents=True, exist_ok=True)
rng = np.random.RandomState(RANDOM_SEED)
random.seed(RANDOM_SEED)

# ---------------- LOAD ----------------
df = pd.read_csv(DATA)
print(f"[load] {DATA.name}  shape={df.shape}")

target_col = "y_primary"
all_targets = [c for c in df.columns if c.startswith("y_")]
feature_cols = [c for c in df.columns if c not in all_targets]

# Groups by (Gene, Drug)
gd_cols = [c for c in ["Gene_enc", "drug_name_pgx_enc"] if c in df.columns]
if len(gd_cols) < 2:
    raise ValueError("Expected 'Gene_enc' and 'drug_name_pgx_enc' in dataset.")
groups = df[gd_cols].astype(str).agg("__".join, axis=1)

X_all = df[feature_cols].copy()
if DROP_PROXIES:
    X_all.drop(columns=[c for c in EVIDENCE_PROXIES if c in X_all.columns],
               inplace=True, errors="ignore")
X_all = X_all.apply(pd.to_numeric, errors="coerce").fillna(0)
y_all = df[target_col].astype(int).values

# ---------------- STRICT HOLDOUT SPLIT ----------------
def split_groups(groups_series, y, test_size, seed):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    idx_tr, idx_te = next(gss.split(np.zeros(len(groups_series)), y, groups=groups_series))
    return idx_tr, idx_te

idx_all = np.arange(len(df))
idx_trainval, idx_test = split_groups(groups, y_all, TEST_SIZE, RANDOM_SEED)

# From trainval, carve out a val set (still group-wise) — used only for final fit checkpointing
groups_tv = groups.iloc[idx_trainval].reset_index(drop=True)
y_tv      = y_all[idx_trainval]
X_tv      = X_all.iloc[idx_trainval].reset_index(drop=True)

idx_tv_local, idx_val_local = split_groups(groups_tv, y_tv, VAL_SIZE / (1 - TEST_SIZE), RANDOM_SEED+1)
idx_train_local = np.setdiff1d(np.arange(len(X_tv)), idx_val_local)

# Map back to global indices
idx_train = idx_trainval[idx_train_local]
idx_val   = idx_trainval[idx_val_local]

# Verify strict no-overlap
def count_pair_overlap(df, idx_a, idx_b, cols):
    a = pd.MultiIndex.from_frame(df.loc[idx_a, cols])
    b = pd.MultiIndex.from_frame(df.loc[idx_b, cols])
    return len(a.intersection(b))
print("[strict split] overlaps:",
      "train↔val=",  count_pair_overlap(df, idx_train, idx_val,  gd_cols),
      "train↔test=", count_pair_overlap(df, idx_train, idx_test, gd_cols),
      "val↔test=",   count_pair_overlap(df, idx_val,   idx_test, gd_cols))

# Build final strict sets
X_train, y_train = X_all.iloc[idx_train], y_all[idx_train]
X_val,   y_val   = X_all.iloc[idx_val],   y_all[idx_val]
X_test,  y_test  = X_all.iloc[idx_test],  y_all[idx_test]
groups_train     = groups.iloc[idx_train].reset_index(drop=True)  # for GroupKFold during tuning

# ---------------- SEARCH SPACE ----------------
def sample_params():
    return {
        "eta": rng.uniform(0.02, 0.08),                # learning_rate
        "max_depth": int(rng.randint(4, 8)),           # 4..7
        "min_child_weight": float(rng.randint(1, 4)),  # 1..3
        "subsample": rng.uniform(0.7, 0.95),
        "colsample_bytree": rng.uniform(0.7, 0.95),
        "lambda": rng.uniform(0.8, 1.5),
        "alpha": rng.uniform(0.0, 0.5),
        "gamma": rng.uniform(0.0, 0.3),
    }

# ---------------- TUNING (GroupKFold) ----------------
def scale_pos_weight_from_labels(y):
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    return float(neg) / max(pos, 1)

def cv_score(params):
    params_full = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "nthread": NTHREAD,
        "seed": RANDOM_SEED,
        **params
    }
    gkf = GroupKFold(n_splits=N_FOLDS)
    aucs = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_train, y_train, groups=groups_train)):
        X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
        y_tr, y_va = y_train[tr_idx], y_train[va_idx]

        dtr = DMatrix(X_tr, label=y_tr)
        dva = DMatrix(X_va, label=y_va)

        params_full["scale_pos_weight"] = scale_pos_weight_from_labels(y_tr)

        booster = xgb_train(
            params_full,
            dtr,
            num_boost_round=MAX_ROUNDS,
            evals=[(dtr, "train"), (dva, "val")],
            early_stopping_rounds=EARLY_STOP,
            verbose_eval=False
        )
        best_iter = booster.best_iteration
        y_prob = booster.predict(dva, iteration_range=(0, best_iter))
        aucs.append(roc_auc_score(y_va, y_prob))
    return float(np.mean(aucs)), float(np.std(aucs))

results = []
best_auc, best_std, best_params = -1.0, 0.0, None

print(f"[tune] starting randomized search over {N_TRIALS} trials …")
for t in range(N_TRIALS):
    p = sample_params()
    mean_auc, std_auc = cv_score(p)
    results.append({"trial": t+1, "mean_auc": mean_auc, "std_auc": std_auc, **p})
    if mean_auc > best_auc:
        best_auc, best_std, best_params = mean_auc, std_auc, p
    print(f"  trial {t+1:02d}: AUROC={mean_auc:.4f} ± {std_auc:.4f} | params={p}")

res_df = pd.DataFrame(results).sort_values("mean_auc", ascending=False)
res_df.to_csv(OUT_DIR / "tuning_results.csv", index=False)
print(f"[tune] best AUROC={best_auc:.4f} ± {best_std:.4f}")
print("[tune] best params:", json.dumps(best_params, indent=2))

# ---------------- FINAL TRAIN (train+val) ----------------
X_trfinal = pd.concat([X_train, X_val], axis=0).reset_index(drop=True)
y_trfinal = np.concatenate([y_train, y_val], axis=0)

dtrf = DMatrix(X_trfinal, label=y_trfinal)
dtes = DMatrix(X_test,    label=y_test)

final_params = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "tree_method": "hist",
    "nthread": NTHREAD,
    "seed": RANDOM_SEED,
    **best_params
}
final_params["scale_pos_weight"] = scale_pos_weight_from_labels(y_trfinal)

booster = xgb_train(
    final_params, dtrf,
    num_boost_round=MAX_ROUNDS,
    evals=[(dtrf, "train")],
    early_stopping_rounds=EARLY_STOP,
    verbose_eval=50
)
best_iter = booster.best_iteration
print(f"[final] best_iteration={best_iter}")

# ---------------- EVALUATION ----------------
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

m_test = eval_split("test_strict", dtes, y_test)

with open(OUT_DIR / "best_params.json", "w") as f:
    json.dump(best_params, f, indent=2)
with open(OUT_DIR / "metrics_test.json", "w") as f:
    json.dump({"test": m_test}, f, indent=2)

# ---------------- FEATURE IMPORTANCE ----------------
score_dict = booster.get_score(importance_type="gain")
imp_df = pd.DataFrame([(k, v) for k, v in score_dict.items()], columns=["feature", "gain"])\
         .sort_values("gain", ascending=False)
imp_df.to_csv(OUT_DIR / "feature_importance_gain.csv", index=False)

plt.figure(figsize=(10, 7))
topn = min(25, len(imp_df))
plt.barh(imp_df["feature"].head(topn)[::-1], imp_df["gain"].head(topn)[::-1])
plt.title("XGB Feature Importance (Gain) — Tuned Strict")
plt.tight_layout()
plt.savefig(OUT_DIR / "feature_importance_gain_top25.png", dpi=160)
plt.close()

# ---------------- SAVE ----------------
booster.save_model(OUT_DIR / "xgb_toxicity_booster_tuned.json")
print(f"\n[done] Tuned model + artifacts -> {OUT_DIR.resolve()}")