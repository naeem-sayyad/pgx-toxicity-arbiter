# === ONE-FILE ML PREP (no IDs, single output) ===
# Input : pgx_clean_golden_finalultimate_toxmaj_fe_v3_tox45_SCHEMA_LOCK.csv
# Output: pgx_ML_final.csv  (numeric-only features + targets; no chembl_id)

import re, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# ---------- CONFIG ----------
INP = Path("/Users/naeem/Desktop/Drugs/pgx_clean_golden_finalultimate_toxmaj_fe_v3_tox45_SCHEMA_LOCK.csv")  # change if needed
OUT = INP.with_name("pgx_ML_final.csv")
SAVE_ENCODERS_JSON = False  # set True if you want the label encoder maps saved

# ---------- LOAD ----------
df = pd.read_csv(INP)
print(f"[load] rows={len(df)} cols={df.shape[1]} from {INP.name}")

# ---------- TARGETS ----------
def split_tags(x):
    if pd.isna(x): return []
    return [t.strip().lower() for t in str(x).split(",") if t.strip()]

# multilabel flags
df["y_toxicity"]   = df["Phenotype Category"].apply(lambda s: "toxicity" in split_tags(s)).astype(int)
df["y_efficacy"]   = df["Phenotype Category"].apply(lambda s: "efficacy" in split_tags(s)).astype(int)
df["y_metabolism"] = df["Phenotype Category"].apply(lambda s: "metabolism/pk" in split_tags(s)).astype(int)
df["y_dosage"]     = df["Phenotype Category"].apply(lambda s: "dosage" in split_tags(s)).astype(int)
df["y_other"]      = df["Phenotype Category"].apply(lambda s: "other" in split_tags(s)).astype(int)
df["y_pd"]         = df["Phenotype Category"].apply(lambda s: "pd" in split_tags(s)).astype(int)

# primary binary target: toxicity vs rest
df["y_primary"] = df["y_toxicity"].astype(int)

# ---------- FEATURE SELECTION (keep only useful stuff) ----------
# Numeric/evidence signals if present
num_keep = [
    "pmid_n", "evidence_strength_score", "significance_score",
    "freq_gene","freq_drug","freq_gene_drug",
    "log_freq_gene","log_freq_drug","log_freq_gene_drug",
    "rank_gene","rank_drug",
    "atc2_tox_rate_prior"
]
num_keep = [c for c in num_keep if c in df.columns]

# Variant-derived lightweight features
if "Variant/Haplotypes" in df.columns:
    v = df["Variant/Haplotypes"].astype(str)
    df["is_rsid"]         = v.str.contains(r"\brs\d+\b", flags=re.I, regex=True).astype(int)
    df["is_starallele"]   = v.str.contains(r"\*[0-9]+", flags=re.I, regex=True).astype(int)
    df["has_copy_number"] = v.str.contains(r"(x\d+|dup|del)", flags=re.I, regex=True).astype(int)
    df["variant_len"]     = v.str.len().fillna(0).astype(int)
    num_keep += ["is_rsid","is_starallele","has_copy_number","variant_len"]

# Simple text lengths (no raw text in final file)
def word_len(s): 
    return 0 if pd.isna(s) else len(str(s).split())

text_len_cols = []
if "Sentence" in df.columns:
    df["sentence_len_w"] = df["Sentence"].apply(word_len).astype(int)
    text_len_cols.append("sentence_len_w")
if "Notes" in df.columns:
    df["notes_len_w"] = df["Notes"].apply(word_len).astype(int)
    text_len_cols.append("notes_len_w")
num_keep += text_len_cols

# Categorical columns to encode (compact)
cat_cols = [c for c in [
    "Gene","drug_name_pgx","atc_level2_clean","atc_level4_clean","Significance","Metabolizer types"
] if c in df.columns]

# ---------- ENCODE CATEGORICALS ----------
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    vals = df[col].astype(str).fillna("MISSING")
    df[col+"_enc"] = le.fit_transform(vals)
    encoders[col] = dict(zip(le.classes_.tolist(), le.transform(le.classes_).tolist()))

enc_keep = [c+"_enc" for c in cat_cols]

# Evidence bucket (ordinal encoding)
def bucketize(v, cuts=(0.25,0.60,0.85)):
    try:
        v = float(v)
    except:
        v = 0.0
    if v < cuts[0]: return "low"
    if v < cuts[1]: return "mid"
    if v < cuts[2]: return "high"
    return "very_high"

if "evidence_strength_score" in df.columns:
    df["evidence_bucket"] = df["evidence_strength_score"].apply(bucketize)
    le_ev = LabelEncoder()
    df["evidence_bucket_enc"] = le_ev.fit_transform(df["evidence_bucket"].astype(str))
    encoders["evidence_bucket"] = dict(zip(le_ev.classes_.tolist(), le_ev.transform(le_ev.classes_).tolist()))
    enc_keep.append("evidence_bucket_enc")

# ---------- BUILD FINAL ONE-FILE DATASET ----------
targets = ["y_primary","y_toxicity","y_efficacy","y_metabolism","y_dosage","y_other","y_pd"]

# All-numeric features: encoded categoricals + numerics
X_cols = enc_keep + num_keep

# Do NOT include chembl_id or any other ID
id_cols = []  # intentionally empty

final_cols = id_cols + X_cols + targets
final_cols = [c for c in final_cols if c in df.columns]  # guard

df_final = df[final_cols].copy()

# Ensure numeric dtype for features
for c in X_cols:
    df_final[c] = pd.to_numeric(df_final[c], errors="coerce").fillna(0)

# ---------- SAVE ----------
df_final.to_csv(OUT, index=False)
print(f"[save] {OUT.name}  rows={len(df_final)}  cols={df_final.shape[1]}")

# ---------- REPORT ----------
print("\n[report]")
print("targets (%):")
print(df_final[targets].mean().round(3))
print("\nfeature count:", len(X_cols))
print("sample features:", X_cols[:12])

# Optional: save encoders mapping for inference-time consistency
if SAVE_ENCODERS_JSON:
    enc_path = INP.with_name("pgx_ML_final_label_encoders.json")
    with open(enc_path, "w") as f:
        json.dump(encoders, f, indent=2)
    print(f"[encoders] saved -> {enc_path.name}")