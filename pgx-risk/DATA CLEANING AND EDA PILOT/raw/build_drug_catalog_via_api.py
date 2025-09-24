# build_drug_catalog_via_api_robust.py
# Robust ChEMBL API -> compact drug_catalog, then join with PharmGKB var_drug_ann.tsv
# Handles: correct field names, empty payloads, fuzzy matching, simple synonym map, and safe aggregations.

from chembl_webresource_client.new_client import new_client
import pandas as pd, numpy as np, re, time, sys
from pathlib import Path
from rapidfuzz import process, fuzz

# ------------------- EDIT THIS -------------------
PHARMGKB_VAR_DRUG = "/Users/naeem/Desktop/Drugs/data/variantAnnotations-2/var_drug_ann.tsv"
OUT_DIR = Path("/Users/naeem/Desktop/Drugs")
# -------------------------------------------------

OUT_DIR.mkdir(parents=True, exist_ok=True)

def norm_name(s: str) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    s = s.lower().strip()
    s = re.sub(r"[®™\(\)\[\]\.,/+\-']", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s

# Common brand↔generic synonyms (extend as needed)
SYNONYMS = {
    "plavix": "clopidogrel",
    "coumadin": "warfarin",
    "tegretol": "carbamazepine",
    "imuran": "azathioprine",
    "floxuridine": "fluorouracil",   # family
    "ritalin": "methylphenidate",
    "pacerone": "amiodarone",
    "zyloprim": "allopurinol",
    "zofran": "ondansetron",
    "ultram": "tramadol",
}

def apply_synonym(n: str) -> str:
    if not n: 
        return n
    return SYNONYMS.get(n, n)

def df_or_empty(rows, cols=None) -> pd.DataFrame:
    try:
        data = list(rows)
    except Exception:
        data = []
    df = pd.DataFrame(data)
    if cols:
        for c in cols:
            if c not in df.columns:
                df[c] = None
        df = df[cols]
    return df

def fetch_with_fields(endpoint, fields, pause=0.2):
    # Ask only for fields we need (prevents schema surprises)
    it = endpoint.only(fields).all()
    time.sleep(pause)  # be gentle with API
    return df_or_empty(it, cols=fields)

def safe_groupby_list(df, key, col, outname):
    if df.empty: 
        return pd.DataFrame({key:[], outname:[]})
    return (df.groupby(key)[col]
              .apply(lambda x: sorted(set([t for t in x if pd.notna(t) and str(t).strip()!=""])))
              .reset_index(name=outname))

def main():
    # --- Pre-flight checks ---
    p = Path(PHARMGKB_VAR_DRUG)
    if not p.exists():
        print(f"ERROR: PharmGKB file not found at {p}. Fix PHARMGKB_VAR_DRUG and retry.", file=sys.stderr)
        sys.exit(1)

    molecule = new_client.molecule
    drug_ind = new_client.drug_indication
    mech     = new_client.mechanism
    atc      = new_client.atc_class

    print("Step 1/6: Fetch approved molecules (name + id)...")
    md = fetch_with_fields(molecule, ['molecule_chembl_id','pref_name','max_phase'])
    if md.empty:
        print("ERROR: Could not fetch molecule list from ChEMBL API.", file=sys.stderr)
        sys.exit(2)
    md.rename(columns={'molecule_chembl_id':'chembl_id','pref_name':'drug_name'}, inplace=True)
    md['drug_name_norm'] = md['drug_name'].map(norm_name).map(apply_synonym)
    # Keep approved
    if 'max_phase' in md.columns:
        md = md[md['max_phase'] == 4].copy()
    print(f"  Approved molecules: {len(md)}")

    print("Step 2/6: Fetch indications...")
    di = fetch_with_fields(drug_ind, ['molecule_chembl_id','efo_term','efo_id'])
    if not di.empty:
        di.rename(columns={'molecule_chembl_id':'chembl_id'}, inplace=True)
    ind_terms = safe_groupby_list(di, 'chembl_id', 'efo_term', 'indication_terms')
    ind_efo   = safe_groupby_list(di, 'chembl_id', 'efo_id',   'indication_efo')
    ind_grp   = ind_terms.merge(ind_efo, how='outer', on='chembl_id') if not ind_terms.empty or not ind_efo.empty else pd.DataFrame({'chembl_id':[], 'indication_terms':[], 'indication_efo':[]})
    print(f"  Indication rows: {len(di)} / Drugs with indications: {len(ind_grp)}")

    print("Step 3/6: Fetch mechanisms (MoA)...")
    mec = fetch_with_fields(mech, ['molecule_chembl_id','mechanism_of_action','action_type'])
    if not mec.empty:
        mec.rename(columns={'molecule_chembl_id':'chembl_id'}, inplace=True)
    moa_grp = safe_groupby_list(mec, 'chembl_id', 'mechanism_of_action', 'moa')
    act_grp = safe_groupby_list(mec, 'chembl_id', 'action_type',          'action_types')
    mech_grp = moa_grp.merge(act_grp, how='outer', on='chembl_id') if not moa_grp.empty or not act_grp.empty else pd.DataFrame({'chembl_id':[], 'moa':[], 'action_types':[]})
    print(f"  Mechanism rows: {len(mec)} / Drugs with MoA: {len(moa_grp)}")

    print("Step 4/6: Fetch ATC classes...")
    atc_df = fetch_with_fields(atc, ['molecule_chembl_id','level2_description','level4_description'])
    if not atc_df.empty:
        atc_df.rename(columns={'molecule_chembl_id':'chembl_id'}, inplace=True)
    atc_l2 = safe_groupby_list(atc_df, 'chembl_id', 'level2_description', 'atc_level2')
    atc_l4 = safe_groupby_list(atc_df, 'chembl_id', 'level4_description', 'atc_level4')
    atc_grp = atc_l2.merge(atc_l4, how='outer', on='chembl_id') if not atc_l2.empty or not atc_l4.empty else pd.DataFrame({'chembl_id':[], 'atc_level2':[], 'atc_level4':[]})
    print(f"  ATC rows: {len(atc_df)} / Drugs with ATC: {len(atc_grp)}")

    print("Step 5/6: Build compact drug_catalog...")
    drug_catalog = (md[['chembl_id','drug_name','drug_name_norm','max_phase']]
                      .merge(ind_grp,  how='left', on='chembl_id')
                      .merge(atc_grp,  how='left', on='chembl_id')
                      .merge(mech_grp, how='left', on='chembl_id'))
    OUT_DIR.joinpath("drug_catalog_api.parquet").write_bytes(b"")  # ensure path exists/permissions are OK
    drug_catalog.to_parquet(OUT_DIR/'drug_catalog_api.parquet', index=False)
    print(f"  Saved: {OUT_DIR/'drug_catalog_api.parquet'}  (rows={len(drug_catalog)})")

    print("Step 6/6: Load PharmGKB and join...")
    pgx = pd.read_csv(PHARMGKB_VAR_DRUG, sep="\t", dtype=str)
    needed = ["Variant/Haplotypes","Gene","Drug(s)","Phenotype Category","Significance","Evidence","Association","PMID","Sentence"]
    keep = [c for c in needed if c in pgx.columns]
    if "Drug(s)" not in pgx.columns:
        print("ERROR: 'Drug(s)' column not found in PharmGKB TSV. Please verify you pointed to var_drug_ann.tsv", file=sys.stderr)
        sys.exit(3)
    pgx = pgx[keep].copy()

    # explode multi-drug cells
    pgx["Drug(s)"] = pgx["Drug(s)"].fillna("")
    pgx = pgx.assign(drug_name_raw=pgx["Drug(s)"].str.split(r";|,")).explode("drug_name_raw")
    pgx["drug_name"] = pgx["drug_name_raw"].astype(str).str.strip()
    pgx = pgx[pgx["drug_name"] != ""].copy()

    # normalize + synonyms
    pgx["drug_name_norm"] = pgx["drug_name"].map(norm_name).map(apply_synonym)

    # exact join
    merged = pgx.merge(
        drug_catalog[["chembl_id","drug_name","drug_name_norm","indication_terms","atc_level2","atc_level4","moa"]],
        how="left", on="drug_name_norm", suffixes=("_pgx","_chembl")
    )

    # fuzzy join for unmatched (brand/generic edge cases)
    unmatched_mask = merged["chembl_id"].isna()
    if unmatched_mask.any():
        print(f"  Exact match rate: {(1 - unmatched_mask.mean())*100:.1f}%. Running fuzzy resolution...")
        catalog_names = drug_catalog["drug_name_norm"].dropna().unique().tolist()

        def fuzzy_pick(name):
            if not name: return None
            hit = process.extractOne(name, catalog_names, scorer=fuzz.WRatio, score_cutoff=92)
            return hit[0] if hit else None

        fuzz_df = merged.loc[unmatched_mask, ["drug_name_norm"]].copy()
        fuzz_df["drug_name_norm_fuzzy"] = fuzz_df["drug_name_norm"].map(fuzzy_pick)

        # join using fuzzy key
        fuzz_join = fuzz_df.merge(
            drug_catalog[["chembl_id","drug_name","drug_name_norm","indication_terms","atc_level2","atc_level4","moa"]],
            how="left", left_on="drug_name_norm_fuzzy", right_on="drug_name_norm"
        )

        # fill back results where fuzz matched
        idx = merged.index[unmatched_mask]
        for col in ["chembl_id","drug_name_chembl","indication_terms","atc_level2","atc_level4","moa"]:
            merged.loc[idx, col] = merged.loc[idx, col].fillna(fuzz_join[col].values)

    match_rate = merged["chembl_id"].notna().mean()
    print(f"Final match rate PharmGKB→ChEMBL: {match_rate*100:.1f}%")

    # save outputs + small preview
    merged.to_parquet(OUT_DIR/"pgx_var_drug_with_chembl_api.parquet", index=False)
    preview_cols = [c for c in [
        "Variant/Haplotypes","Gene","drug_name","Phenotype Category",
        "chembl_id","drug_name_norm","indication_terms","atc_level2","moa","Significance","Evidence"
    ] if c in merged.columns]
    merged[preview_cols].head(200).to_csv(OUT_DIR/"preview_pgx_chembl_api.csv", index=False)

    print("Wrote:")
    print(f"  - {OUT_DIR/'drug_catalog_api.parquet'}")
    print(f"  - {OUT_DIR/'pgx_var_drug_with_chembl_api.parquet'}")
    print(f"  - {OUT_DIR/'preview_pgx_chembl_api.csv'}")
    print("Done.")

if __name__ == "__main__":
    main()