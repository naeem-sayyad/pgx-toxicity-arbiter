# 01_cleaning_golden.py
"""
Golden Data Preprocessing for PGx project
Input : /Users/naeem/Desktop/Drugs/processed_topN/pgx_var_drug_with_chembl_topN.csv
Output: cleaned/  (clean parquet/csv, rejects, QC report, distributions)
"""

import re, json, hashlib
from pathlib import Path
import pandas as pd
import numpy as np

# ---------------- CONFIG ----------------
IN_FILE  = "/Users/naeem/Desktop/Drugs/processed_topN/pgx_var_drug_with_chembl_topN.csv"
OUT_DIR  = Path("/Users/naeem/Desktop/Drugs/processed_topN/cleaned")
SAVE_PARQUET = True
MIN_COUNT_RARE = 10       # threshold for rare-category consolidation
OUT_DIR.mkdir(parents=True, exist_ok=True)
# ----------------------------------------

# ---- helpers ----
def norm_spaces(s: str) -> str:
    if pd.isna(s): return ""
    s = str(s).replace("\u200b"," ").strip()
    return re.sub(r"\s+", " ", s)

def norm_lower(s: str) -> str:
    return norm_spaces(s).lower()

def sha1_row(*parts) -> str:
    return hashlib.sha1("||".join([norm_spaces(str(p)) for p in parts]).encode()).hexdigest()

def split_list(s: str):
    s = norm_spaces(s)
    if not s: return []
    items = re.split(r"[;,|/]+", s)
    items = [norm_spaces(x) for x in items if norm_spaces(x)]
    # de-dup but keep order
    seen, out = set(), []
    for x in items:
        if x not in seen:
            seen.add(x); out.append(x)
    return out

# brand→generic to stabilize joins (extend if needed)
SYNONYMS = {
    "plavix": "clopidogrel",
    "coumadin": "warfarin",
    "tegretol": "carbamazepine",
    "imuran": "azathioprine",
    "ritalin": "methylphenidate",
    "zofran": "ondansetron",
    "pacerone": "amiodarone",
    "zyloprim": "allopurinol",
    "ultram": "tramadol",
}
def norm_drug_name(s: str) -> str:
    s = norm_lower(s)
    s = re.sub(r"[®™'\"\(\)\[\]\.,/+:-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return SYNONYMS.get(s, s)

def is_valid_chembl(s: str) -> bool:
    return bool(re.fullmatch(r"CHEMBL\d+", str(s).strip()))

def norm_gene(s: str) -> str:
    # enforce uppercase gene symbols (common convention)
    return norm_spaces(s).upper()

def map_phenotype_cat(s: str) -> str:
    s = norm_lower(s)
    if s in {"efficacy", "response", "response to drug"}: return "efficacy"
    if s in {"toxicity", "adverse event", "side effect"}: return "toxicity"
    if s in {"dosage", "dose", "dose adjustment", "dose requirement"}: return "dosage"
    if not s: return "unknown"
    return s

def map_significance(s: str) -> str:
    s = norm_lower(s)
    if s in {"yes", "y", "true", "significant"}: return "yes"
    if s in {"no", "n", "false", "not significant"}: return "no"
    return "unknown"

def collapse_rare(series: pd.Series, min_count=10, other_label="other"):
    vc = series.value_counts()
    rare = vc[vc < min_count].index
    return series.where(~series.isin(rare), other_label), int((series.isin(rare)).sum())

# ================= MAIN =================
print("\n========== GOLDEN PREPROCESSING START ==========")
print(f"[config] IN_FILE={IN_FILE}")
print(f"[config] OUT_DIR={OUT_DIR}")
print(f"[config] SAVE_PARQUET={SAVE_PARQUET}, MIN_COUNT_RARE={MIN_COUNT_RARE}")

# ---- 0) Load & schema sanity ----
df = pd.read_csv(IN_FILE, dtype=str)
orig_rows, orig_cols = df.shape
print(f"[load] rows={orig_rows}, cols={orig_cols}")

REQ = [
    "Variant/Haplotypes","Gene","Alleles",
    "drug_name_pgx","drug_name_norm","chembl_id","drug_name_chembl",
    "Phenotype Category","Significance","Sentence","PMID",
    "indications","moa","atc",
    "Notes","Comparison Allele(s) or Genotype(s)","Metabolizer types"
]
missing = [c for c in REQ if c not in df.columns]
if missing:
    raise ValueError(f"[schema] Missing expected columns: {missing}")

# ---- 1) Column selection (keep core + audit helpers) ----
df = df[REQ].copy()
after_select_rows = df.shape[0]

# ---- 2) Basic cleaning & normalization ----
for c in ["Notes","Sentence","indications","moa","atc"]:
    df[c] = df[c].map(lambda x: "" if pd.isna(x) else norm_spaces(x))

for c in ["drug_name_pgx","drug_name_norm","drug_name_chembl"]:
    df[c] = df[c].map(norm_drug_name)

df["Gene"] = df["Gene"].map(norm_gene)
df["Variant/Haplotypes"] = df["Variant/Haplotypes"].map(norm_spaces)

df["Phenotype Category"] = df["Phenotype Category"].map(map_phenotype_cat)
df["Significance"]       = df["Significance"].map(map_significance)

df["Alleles"] = df["Alleles"].fillna("NA").map(norm_spaces)
df["Comparison Allele(s) or Genotype(s)"] = (
    df["Comparison Allele(s) or Genotype(s)"].fillna("NA").map(norm_spaces)
)
df["Metabolizer types"] = df["Metabolizer types"].fillna("unknown").map(norm_lower)

# parse list-likes
df["PMID_list"]  = df["PMID"].fillna("").map(split_list)
df["PMID_count"] = df["PMID_list"].map(len)

for col in ["indications","moa","atc"]:
    df[f"{col}_list"] = df[col].map(split_list)
    df[f"{col}_primary"] = df[f"{col}_list"].map(lambda xs: xs[0] if xs else "unknown")

# ---- 3) Integrity checks & rejects ----
invalid_chembl_mask = ~df["chembl_id"].map(is_valid_chembl)
critical_empty_mask = (df["drug_name_pgx"]=="") | (df["Gene"]=="") | (df["Variant/Haplotypes"]=="")
rejects = df[ invalid_chembl_mask | critical_empty_mask ].copy()
if not rejects.empty:
    rejects.to_csv(OUT_DIR/"rejects_invalid_rows.csv", index=False)
    print(f"[rejects] wrote {len(rejects)} invalid rows → {OUT_DIR/'rejects_invalid_rows.csv'}")

df = df[ ~(invalid_chembl_mask | critical_empty_mask) ].copy()

# ---- 4) De-duplication with deterministic tie-breaking ----
df["__key"] = (
    df["Variant/Haplotypes"].str.lower()+"|"+
    df["Gene"].str.upper()+"|"+
    df["drug_name_pgx"]
)
sig_rank = {"yes":2, "unknown":1, "no":0}
df["__sig_rank"] = df["Significance"].map(sig_rank).fillna(0)
df["__sent_len"] = df["Sentence"].map(lambda s: len(s) if isinstance(s,str) else 0)

pre_dedup = df.shape[0]
df = df.sort_values(
    by=["__key","__sig_rank","PMID_count","__sent_len"],
    ascending=[True, False, False, False]
)
df = df.drop_duplicates(subset="__key", keep="first").copy()
dedup_removed = pre_dedup - df.shape[0]
df = df.drop(columns=["__key","__sig_rank","__sent_len"])

# ---- 5) Stable row_id for audit ----
df["row_id"] = [
    sha1_row(v, g, d, cid)
    for v,g,d,cid in zip(df["Variant/Haplotypes"], df["Gene"], df["drug_name_pgx"], df["chembl_id"])
]

# ---- 6) Rare-category consolidation ----
before_collapse_counts = {
    "Phenotype Category": df["Phenotype Category"].nunique(),
    "atc_primary": df["atc_primary"].nunique(),
    "moa_primary": df["moa_primary"].nunique(),
    "indications_primary": df["indications_primary"].nunique(),
}

df["Phenotype Category"], rare_p = collapse_rare(df["Phenotype Category"], min_count=MIN_COUNT_RARE)
df["atc_primary"],       rare_a = collapse_rare(df["atc_primary"],       min_count=MIN_COUNT_RARE)
df["moa_primary"],       rare_m = collapse_rare(df["moa_primary"],       min_count=MIN_COUNT_RARE)
df["indications_primary"], rare_i = collapse_rare(df["indications_primary"], min_count=MIN_COUNT_RARE)

after_collapse_counts = {
    "Phenotype Category": df["Phenotype Category"].nunique(),
    "atc_primary": df["atc_primary"].nunique(),
    "moa_primary": df["moa_primary"].nunique(),
    "indications_primary": df["indications_primary"].nunique(),
}

# ---- 7) Defensive NA fill (final pass) ----
for k in ["Notes","Sentence","indications","moa","atc"]:
    df[k] = df[k].fillna("")
for col in ["Phenotype Category","Significance","drug_name_pgx","drug_name_chembl",
            "atc_primary","moa_primary","indications_primary","Metabolizer types"]:
    df[col] = df[col].fillna("unknown")

# ---- 8) Save clean data & artifacts ----
clean_csv = OUT_DIR/"pgx_clean_golden.csv"
df.to_csv(clean_csv, index=False)
if SAVE_PARQUET:
    df.to_parquet(OUT_DIR/"pgx_clean_golden.parquet", index=False)

# value maps (for reproducibility + UI)
maps = {
    "synonyms": SYNONYMS,
    "phenotype_mapping": {"efficacy":"efficacy","toxicity":"toxicity","dosage":"dosage","unknown":"unknown"},
    "significance_mapping": {"yes":"yes","no":"no","unknown":"unknown"}
}
with open(OUT_DIR/"value_maps.json","w") as f:
    json.dump(maps, f, indent=2)

# ---- 9) QC report (also print-friendly) ----
report = {
    "input_rows": int(orig_rows),
    "after_select_rows": int(after_select_rows),
    "clean_rows": int(df.shape[0]),
    "reject_rows": int(rejects.shape[0]),
    "uniq_genes": int(df["Gene"].nunique()),
    "uniq_drugs": int(df["drug_name_pgx"].nunique()),
    "uniq_variants": int(df["Variant/Haplotypes"].nunique()),
    "phenotype_distribution": df["Phenotype Category"].value_counts().to_dict(),
    "significance_distribution": df["Significance"].value_counts().to_dict(),
    "null_counts": df.isna().sum().to_dict(),
    "before_collapse_uniques": before_collapse_counts,
    "after_collapse_uniques": after_collapse_counts,
    "collapsed_counts": {"pheno_rare": rare_p, "atc_rare": rare_a, "moa_rare": rare_m, "ind_rare": rare_i}
}
with open(OUT_DIR/"qc_report.json","w") as f:
    json.dump(report, f, indent=2)

# ---- 10) Console summary (screenshot this) ----
print("\n----------- GOLDEN PREP SUMMARY (screenshot) -----------")
print(f"Input rows               : {report['input_rows']}")
print(f"Rows after selection     : {report['after_select_rows']}")
print(f"Rejected invalid rows    : {report['reject_rows']}")
print(f"Clean rows (final)       : {report['clean_rows']}")
print(f"Unique genes/drugs/vars  : {report['uniq_genes']} / {report['uniq_drugs']} / {report['uniq_variants']}")
print(f"Phenotype distribution   : {report['phenotype_distribution']}")
print(f"Significance distribution: {report['significance_distribution']}")
print(f"Uniques before collapse  : {report['before_collapse_uniques']}")
print(f"Uniques after collapse   : {report['after_collapse_uniques']}")
print(f"Collapsed counts         : {report['collapsed_counts']}")
print(f"Saved clean CSV          : {clean_csv}")
if SAVE_PARQUET:
    print(f"Saved clean Parquet      : {OUT_DIR/'pgx_clean_golden.parquet'}")
if report['reject_rows'] > 0:
    print(f"Saved rejects            : {OUT_DIR/'rejects_invalid_rows.csv'}")
print(f"Saved QC report          : {OUT_DIR/'qc_report.json'}")
print("--------------------------------------------------------")
print("========== GOLDEN PREPROCESSING COMPLETE ==========\n")