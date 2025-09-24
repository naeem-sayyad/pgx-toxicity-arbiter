# build_drug_catalog_targeted_ultimate.py
# Targeted, robust ChEMBL enrichment for only the drugs in your PharmGKB file.
# - No heavy .all() pulls
# - Handles max_phase as string/int
# - Retries + pacing
# - Checkpoints every 25 items
# - Brand→generic synonyms + normalized joins
# - Safe merges + clear outputs

from chembl_webresource_client.new_client import new_client
import pandas as pd, numpy as np, re, time, sys, os
from pathlib import Path
from rapidfuzz import process, fuzz

# ==================== EDIT THESE TWO PATHS ====================
PHARMGKB_VAR_DRUG = "/Users/naeem/Desktop/Drugs/data/variantAnnotations-2/var_drug_ann.tsv"
OUT_DIR = Path("/Users/naeem/Desktop/Drugs/processed")
# =============================================================

OUT_DIR.mkdir(parents=True, exist_ok=True)
CATALOG_CSV    = OUT_DIR/"drug_catalog_small.csv"
MAPPING_CSV    = OUT_DIR/"drug_name_to_chembl.csv"
MERGED_PARQUET = OUT_DIR/"pgx_var_drug_with_chembl_api.parquet"
PREVIEW_CSV    = OUT_DIR/"preview_pgx_chembl_api.csv"
UNMAPPED_TXT   = OUT_DIR/"unmapped_drugs.txt"

# ---------- utilities ----------
def norm_name(s: str) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)): return ""
    s = s.lower().strip()
    s = re.sub(r"[®™\(\)\[\]\.,/+\-']", " ", s)
    return re.sub(r"\s+", " ", s)

SYNONYMS = {
    "plavix": "clopidogrel",
    "coumadin": "warfarin",
    "tegretol": "carbamazepine",
    "imuran": "azathioprine",
    "ritalin": "methylphenidate",
    "pacerone": "amiodarone",
    "zyloprim": "allopurinol",
    "zofran": "ondansetron",
    "ultram": "tramadol",
}
def apply_synonym(n: str) -> str:
    return SYNONYMS.get(n, n) if n else n

def safe_phase(v):
    try: return int(v)
    except Exception: return 0

def sleep_paced(sec=0.25): time.sleep(sec)

def to_list(it):
    try: return list(it)
    except Exception: return []

# ---------- ChEMBL endpoints ----------
mol  = new_client.molecule
ind  = new_client.drug_indication
mech = new_client.mechanism
atc  = new_client.atc_class

# ---------- lookup and fetch ----------
def lookup_chembl_id(name_norm: str, retries=2):
    """Resolve normalized drug name → (chembl_id, pref_name).
       Exact match first, then search. Prefer max_phase=4."""
    for attempt in range(retries+1):
        try:
            exact = to_list(mol.filter(pref_name__iexact=name_norm).only(
                ['molecule_chembl_id','pref_name','max_phase']).all())
            if exact:
                exact = sorted(exact, key=lambda r: -safe_phase(r.get('max_phase')))
                rec = exact[0]
                return rec.get('molecule_chembl_id'), rec.get('pref_name') or name_norm

            hits = to_list(mol.search(name_norm))
            if hits:
                hits = sorted(hits, key=lambda r: -safe_phase(r.get('max_phase')))
                rec = hits[0]
                return rec.get('molecule_chembl_id'), rec.get('pref_name') or name_norm

            return None, None
        except Exception:
            if attempt == retries: return None, None
            sleep_paced(0.6)
        finally:
            sleep_paced()

def fetch_per_drug(chembl_id: str):
    """Fetch small slices for a single drug. Always returns dict with lists (possibly empty)."""
    out = {"indications": [], "moa": [], "atc": []}
    # Indications
    try:
        di = to_list(ind.filter(molecule_chembl_id=chembl_id).only(['efo_term']).all())
        out["indications"] = sorted({d.get('efo_term') for d in di if d.get('efo_term')})
    except Exception:
        pass
    sleep_paced()
    # Mechanism
    try:
        mc = to_list(mech.filter(molecule_chembl_id=chembl_id).only(['mechanism_of_action']).all())
        out["moa"] = sorted({m.get('mechanism_of_action') for m in mc if m.get('mechanism_of_action')})
    except Exception:
        pass
    sleep_paced()
    # ATC
    try:
        ac = to_list(atc.filter(molecule_chembl_id=chembl_id).only(['level2_description']).all())
        out["atc"] = sorted({a.get('level2_description') for a in ac if a.get('level2_description')})
    except Exception:
        pass
    sleep_paced()
    return out

# ---------- main ----------
def main():
    # Step 0: PharmGKB file check
    p = Path(PHARMGKB_VAR_DRUG)
    if not p.exists():
        print(f"ERROR: PharmGKB file not found at {p}", file=sys.stderr); sys.exit(1)

    # Step 1: Read PharmGKB & unique normalized drug names
    pgx = pd.read_csv(p, sep="\t", dtype=str)
    if "Drug(s)" not in pgx.columns:
        print("ERROR: 'Drug(s)' column missing in PharmGKB TSV", file=sys.stderr); sys.exit(2)

    names = (pgx["Drug(s)"].fillna("")
             .str.split(r";|,|\|").explode()
             .astype(str).str.strip()
             .map(norm_name).map(apply_synonym))
    names = [n for n in names if n]
    names = sorted(set(names))
    print(f"Unique PharmGKB drugs: {len(names)}")

    # Step 2: Name→chembl_id mapping (with checkpoint)
    mapping_rows = []
    if MAPPING_CSV.exists():
        try:
            mapping_rows = pd.read_csv(MAPPING_CSV, dtype=str).fillna("").to_dict("records")
        except Exception:
            mapping_rows = []
    seen = {r.get("drug_name_norm",""): r for r in mapping_rows if r.get("drug_name_norm","")}

    unmapped_log = open(UNMAPPED_TXT, "w", encoding="utf-8")

    for i, dn in enumerate(names, 1):
        if dn in seen and seen[dn].get("chembl_id"):
            continue
        cid, pref = lookup_chembl_id(dn)
        row = {"drug_name_norm": dn, "chembl_id": cid or "", "pref_name": pref or ""}
        if not cid:
            unmapped_log.write(dn + "\n")
        seen[dn] = row
        mapping_rows.append(row)
        if i % 25 == 0:
            pd.DataFrame(mapping_rows).to_csv(MAPPING_CSV, index=False)
            print(f"[map] {i}/{len(names)} saved → {MAPPING_CSV}")
    unmapped_log.close()
    pd.DataFrame(mapping_rows).to_csv(MAPPING_CSV, index=False)
    print(f"Name→ChEMBL mapping saved: {MAPPING_CSV}")

    # Step 3: Per-drug metadata (indication/moa/atc) for resolved IDs (with checkpoint)
    mapping_df = pd.DataFrame(mapping_rows)
    mapping_df["chembl_id"] = mapping_df["chembl_id"].replace({"": np.nan})
    todo = mapping_df.dropna(subset=["chembl_id"]).copy()

    # Load cache if exists
    if CATALOG_CSV.exists():
        cat_cache = pd.read_csv(CATALOG_CSV, dtype=str).fillna("")
        catalog_rows = cat_cache.to_dict("records")
        done_ids = set(cat_cache["chembl_id"].tolist())
    else:
        catalog_rows, done_ids = [], set()

    print(f"Resolved drugs with ChEMBL IDs: {len(todo)} (already cached: {len(done_ids)})")

    for j, r in enumerate(todo.to_dict("records"), 1):
        cid = r["chembl_id"]
        if cid in done_ids:
            continue
        meta = fetch_per_drug(cid)
        catalog_rows.append({
            "chembl_id": cid,
            "drug_name": r.get("pref_name") or "",
            "drug_name_norm": r["drug_name_norm"],
            "indications": "; ".join(meta["indications"]) if meta["indications"] else "",
            "moa": "; ".join(meta["moa"]) if meta["moa"] else "",
            "atc": "; ".join(meta["atc"]) if meta["atc"] else "",
        })
        done_ids.add(cid)
        if j % 25 == 0:
            pd.DataFrame(catalog_rows).to_csv(CATALOG_CSV, index=False)
            print(f"[meta] {j}/{len(todo)} saved → {CATALOG_CSV}")

    pd.DataFrame(catalog_rows).to_csv(CATALOG_CSV, index=False)
    print(f"Drug catalog saved: {CATALOG_CSV} (rows={len(catalog_rows)})")

    # Step 4: Merge back into PharmGKB annotations (clubbed dataset)
    if not catalog_rows:
        print("WARNING: Catalog empty; nothing to merge. Check unmapped list:", UNMAPPED_TXT)
        sys.exit(0)

    keep = [c for c in [
        "Variant/Haplotypes","Gene","Drug(s)","Phenotype Category",
        "Significance","Evidence","Association","PMID","Sentence"
    ] if c in pgx.columns]
    pgx_small = pgx[keep].copy()
    pgx_small = (pgx_small.assign(drug_name_raw=pgx_small["Drug(s)"].fillna("").str.split(r";|,|\|"))
                           .explode("drug_name_raw"))
    pgx_small["drug_name"] = pgx_small["drug_name_raw"].astype(str).str.strip()
    pgx_small = pgx_small[pgx_small["drug_name"] != ""].copy()
    pgx_small["drug_name_norm"] = pgx_small["drug_name"].map(norm_name).map(apply_synonym)

    cat_df = pd.DataFrame(catalog_rows)
    merged = pgx_small.merge(
        cat_df[["chembl_id","drug_name","drug_name_norm","indications","moa","atc"]],
        how="left", on="drug_name_norm", suffixes=("_pgx","_chembl")
    )

    match_rate = float(merged["chembl_id"].notna().mean()) if len(merged) else 0.0
    print(f"Final match rate PharmGKB→ChEMBL: {match_rate*100:.1f}%")

    merged.to_parquet(MERGED_PARQUET, index=False)
    preview_cols = [c for c in [
        "Variant/Haplotypes","Gene","drug_name","Phenotype Category",
        "chembl_id","drug_name_norm","indications","moa","atc","Significance","Evidence"
    ] if c in merged.columns]
    merged[preview_cols].head(200).to_csv(PREVIEW_CSV, index=False)

    print("Wrote:")
    print(f"  - {CATALOG_CSV}")
    print(f"  - {MAPPING_CSV}")
    print(f"  - {MERGED_PARQUET}")
    print(f"  - {PREVIEW_CSV}")
    print(f"Also wrote unmapped names to: {UNMAPPED_TXT}")
    print("Done.")

if __name__ == "__main__":
    main()