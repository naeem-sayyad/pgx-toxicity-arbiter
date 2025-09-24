

import re, json, ast
from pathlib import Path
import pandas as pd
import numpy as np

# ---------- CONFIG ----------
BASE = Path("/Users/naeem/Desktop/Drugs/processed_topN/cleaned")
INP  = BASE / "pgx_clean_golden.csv"
OUTP = BASE / "pgx_clean_golden_expanded.csv"
SPLIT_DIR = BASE / "splits"
SPLIT_DIR.mkdir(parents=True, exist_ok=True)
# ----------------------------

# --------- Helpers ----------
RSID_RE   = re.compile(r"^rs\d+$", re.IGNORECASE)
STAR_RE   = re.compile(r"^[A-Z0-9\-]+(\*[0-9A-Z]+)?$")
CHEMBL_RE = re.compile(r"^CHEMBL\d+$")

def split_multi_gene(g):
    """Split 'Gene' like 'UGT1A1, UGT1A3' into ['UGT1A1','UGT1A3']."""
    if pd.isna(g) or not str(g).strip(): return []
    parts = re.split(r"[;,]", str(g))
    return [p.strip().upper() for p in parts if p.strip()]

def primary_from_list_cell(x):
    if isinstance(x, list) and x: return x[0]
    if pd.isna(x) or not str(x).strip(): return "unknown"
    parts = re.split(r"[;|,]+", str(x))
    return parts[0].strip() if parts and parts[0].strip() else "unknown"

def safe_val_counts(s: pd.Series, n=5):
    vc = s.value_counts()
    return vc.head(n).to_dict(), int(vc.sum())

def to_index_map(series: pd.Series):
    uniq = ["<UNK>"] + sorted([u for u in series.dropna().unique().tolist() if str(u).strip()!=""])
    return {v: i for i, v in enumerate(uniq)}

# Normalize list-like columns that may be strings after CSV round-trip
def ensure_list_pmids(x):
    """Return a list of PMID strings from mixed inputs (list/str/NaN)."""
    if isinstance(x, list):
        return [str(t) for t in x if str(t).strip()]
    if pd.isna(x) or str(x).strip()=="":
        return []
    sx = str(x).strip()
    if sx.startswith("[") and sx.endswith("]"):
        try:
            parsed = ast.literal_eval(sx)
            return [str(t) for t in parsed if str(t).strip()]
        except Exception:
            pass
    # fallback: pull all digit tokens
    return re.findall(r"\d+", sx)

def ensure_list_generic(x):
    """Return list of cleaned tokens from mixed inputs (list/str/NaN)."""
    if isinstance(x, list):
        return [str(t).strip() for t in x if str(t).strip()]
    if pd.isna(x) or str(x).strip()=="":
        return []
    sx = str(x).strip()
    if sx.startswith("[") and sx.endswith("]"):
        try:
            parsed = ast.literal_eval(sx)
            return [str(t).strip() for t in parsed if str(t).strip()]
        except Exception:
            pass
    # split on common delimiters
    parts = re.split(r"[;,|/]+", sx)
    return [p.strip() for p in parts if p.strip()]

def flatten_unique_pmids(series):
    out = set()
    for cell in series:
        for tok in ensure_list_pmids(cell):
            out.add(tok)
    return sorted(out)

def flatten_unique_generic(series):
    out = set()
    for cell in series:
        for tok in ensure_list_generic(cell):
            out.add(tok)
    return sorted(out)

# ----------------------------

print(f"[load] {INP}")
df = pd.read_csv(INP)

# Defensive: ensure helper columns exist
if "PMID_list" not in df.columns:
    def split_pmids(s):
        if pd.isna(s): return []
        parts = re.split(r"[;,|/ ]+", str(s))
        return [p for p in parts if p.isdigit()]
    df["PMID_list"] = df["PMID"].fillna("").map(split_pmids)

for col in ("indications_list","moa_list","atc_list"):
    if col not in df.columns:
        base = col.replace("_list","")
        def split_any(s):
            if pd.isna(s) or not str(s).strip(): return []
            items = re.split(r"[;,|/]+", str(s))
            return [i.strip() for i in items if i.strip()]
        df[col] = df[base].fillna("").map(split_any)

for col in ("indications_primary","moa_primary","atc_primary"):
    if col not in df.columns:
        df[col] = df[col.replace("_primary","_list")].map(primary_from_list_cell)

# 1) Schema & vocab checks
required = [
    "Variant/Haplotypes","Gene","drug_name_pgx","chembl_id","Phenotype Category",
    "Significance","PMID","PMID_list","indications_primary","moa_primary","atc_primary"
]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"[schema] Missing required columns: {missing}")

bad_chembl = df[~df["chembl_id"].astype(str).str.match(CHEMBL_RE)]
if not bad_chembl.empty:
    print(f"[warn] {len(bad_chembl)} rows have invalid chembl_id; they remain but are flagged.")

# 2) Expand multi-gene rows
df["_Gene_list"] = df["Gene"].map(split_multi_gene)
exploded = df.explode("_Gene_list")
exploded["Gene"] = exploded["_Gene_list"].fillna(exploded["Gene"]).astype(str)
exploded = exploded.drop(columns=["_Gene_list"])
exploded = exploded[exploded["Gene"].astype(str).str.len() > 0].copy()

# 3) ID validation flags (non-destructive)
exploded["is_rsid"]       = exploded["Variant/Haplotypes"].astype(str).str.match(RSID_RE)
exploded["is_starallele"] = exploded["Variant/Haplotypes"].astype(str).str.match(STAR_RE)
exploded["chembl_ok"]     = exploded["chembl_id"].astype(str).str.match(CHEMBL_RE)

# 4) Leakage-safe keys
exploded["key_variant"] = exploded["Variant/Haplotypes"].astype(str).str.lower().str.strip()
exploded["key_drug"]    = exploded["drug_name_pgx"].astype(str).str.lower().str.strip()
exploded["key_gene"]    = exploded["Gene"].astype(str).str.upper().str.strip()

# 5) Save expanded dataset
OUTP.parent.mkdir(parents=True, exist_ok=True)
exploded.to_csv(OUTP, index=False)
print(f"[save] expanded dataset → {OUTP}  (rows={len(exploded)})")

# 6) Class weights (multi-class Phenotype Category)
pheno = exploded["Phenotype Category"].fillna("unknown")
freq = pheno.value_counts()
class_weights = {k: round(float(len(pheno)/(len(freq)*v)), 4) for k, v in freq.items()}
(Path(BASE/"class_weights.json")).write_text(json.dumps(class_weights, indent=2))
print("[info] class weights →", class_weights)

# 7) Encoders (category→index maps)
encoders = {
    "phenotype_label": to_index_map(exploded["Phenotype Category"]),
    "significance":    to_index_map(exploded["Significance"]),
    "gene":            to_index_map(exploded["Gene"]),
    "drug":            to_index_map(exploded["drug_name_pgx"]),
    "atc":             to_index_map(exploded["atc_primary"]),
    "moa":             to_index_map(exploded["moa_primary"]),
    "indication":      to_index_map(exploded["indications_primary"]),
    "metabolizer":     to_index_map(exploded.get("Metabolizer types", pd.Series([], dtype=str))),
}
(Path(BASE/"encoders.json")).write_text(json.dumps(encoders, indent=2))
print(f"[save] encoders.json with {len(encoders)} maps")

# === PATCH: Normalize list-like columns (robust to CSV round-trip) ===
exploded["PMID_list"]        = exploded["PMID_list"].apply(ensure_list_pmids)
exploded["indications_list"] = exploded["indications_list"].apply(ensure_list_generic)
exploded["moa_list"]         = exploded["moa_list"].apply(ensure_list_generic)
exploded["atc_list"]         = exploded["atc_list"].apply(ensure_list_generic)

# Safe flatteners for groupby
def _flatten_unique(series, ensure_fn):
    out = set()
    for cell in series:
        for tok in ensure_fn(cell):
            if str(tok).strip():
                out.add(str(tok).strip())
    return sorted(out)
# === END PATCH ===

# 8) Fast lookup indexes for UI / RAG / What-If
gene_to_drugs    = exploded.groupby("Gene")["drug_name_pgx"].apply(lambda s: sorted(set(s))).to_dict()
drug_to_genes    = exploded.groupby("drug_name_pgx")["Gene"].apply(lambda s: sorted(set(s))).to_dict()
drug_to_variants = exploded.groupby("drug_name_pgx")["Variant/Haplotypes"].apply(lambda s: sorted(set(s))).to_dict()
var_to_drugs     = exploded.groupby("Variant/Haplotypes")["drug_name_pgx"].apply(lambda s: sorted(set(s))).to_dict()
drug_to_pmids    = exploded.groupby("drug_name_pgx")["PMID_list"].apply(lambda s: _flatten_unique(s, ensure_list_pmids)).to_dict()
gene_to_pmids    = exploded.groupby("Gene")["PMID_list"].apply(lambda s: _flatten_unique(s, ensure_list_pmids)).to_dict()

indexes = {
    "gene_to_drugs": gene_to_drugs,
    "drug_to_genes": drug_to_genes,
    "drug_to_variants": drug_to_variants,
    "variant_to_drugs": var_to_drugs,
    "drug_to_pmids": drug_to_pmids,
    "gene_to_pmids": gene_to_pmids,
}
(Path(BASE/"indexes.json")).write_text(json.dumps(indexes, indent=2))
print(f"[save] indexes.json  (keys: {list(indexes.keys())})")

# 9) Splits: random stratified; drug-disjoint; variant-disjoint
try:
    from sklearn.model_selection import StratifiedKFold, GroupKFold
except Exception as e:
    print("[warn] scikit-learn not found. Install with: pip install scikit-learn")
    StratifiedKFold = GroupKFold = None

def save_split_csv(name, df_split):
    outp = SPLIT_DIR / f"split_{name}.csv"
    df_split[["row_id","Phenotype Category","Gene","drug_name_pgx","Variant/Haplotypes"]].to_csv(outp, index=False)
    print(f"[save] {name} split → {outp}  (rows={len(df_split)})")

if StratifiedKFold is not None:
    # Random stratified (80/10/10) using 10-fold template
    y = exploded["Phenotype Category"].fillna("unknown")
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    splits = list(skf.split(np.zeros(len(y)), y))
    train_idx = np.setdiff1d(np.arange(len(y)), np.concatenate([splits[0][1], splits[1][1]]))
    val_idx   = splits[0][1]
    test_idx  = splits[1][1]
    save_split_csv("random_stratified_train", exploded.iloc[train_idx])
    save_split_csv("random_stratified_val",   exploded.iloc[val_idx])
    save_split_csv("random_stratified_test",  exploded.iloc[test_idx])

    # Drug-disjoint (5 folds, use 3/1/1)
    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(exploded, y, groups=exploded["key_drug"]))
    tr, va = folds[0][0], folds[0][1]
    te     = folds[1][1]
    save_split_csv("drug_disjoint_train", exploded.iloc[tr])
    save_split_csv("drug_disjoint_val",   exploded.iloc[va])
    save_split_csv("drug_disjoint_test",  exploded.iloc[te])

    # Variant-disjoint (by rsID/star allele)
    folds_v = list(gkf.split(exploded, y, groups=exploded["key_variant"]))
    tr, va = folds_v[0][0], folds_v[0][1]
    te     = folds_v[1][1]
    save_split_csv("variant_disjoint_train", exploded.iloc[tr])
    save_split_csv("variant_disjoint_val",   exploded.iloc[va])
    save_split_csv("variant_disjoint_test",  exploded.iloc[te])
else:
    print("[skip] splits: scikit-learn not installed.")

# 10) Final console summary (paste into report)
print("\n----- QUALITY GUARDRAILS SUMMARY -----")
print(f"Rows in golden         : {len(pd.read_csv(INP))}")
print(f"Rows after expansion   : {len(exploded)}")
top_genes, _ = safe_val_counts(exploded['Gene'])
top_drugs, _ = safe_val_counts(exploded['drug_name_pgx'])
print(f"Top genes (sample)     : {top_genes}")
print(f"Top drugs (sample)     : {top_drugs}")
print(f"Phenotype dist         : {exploded['Phenotype Category'].value_counts().to_dict()}")
print(f"Invalid chembl_id rows : {int((~exploded['chembl_ok']).sum())}")
print("Artifacts written      : expanded CSV, indexes.json, encoders.json, class_weights.json, splits/")
print("--------------------------------------")