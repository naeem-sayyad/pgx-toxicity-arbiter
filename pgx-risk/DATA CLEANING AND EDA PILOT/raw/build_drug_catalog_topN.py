from chembl_webresource_client.new_client import new_client
import pandas as pd, numpy as np, re, time, sys
from pathlib import Path

# ---------- CONFIG ----------
PHARMGKB_VAR_DRUG = "/Users/naeem/Desktop/Drugs/data/variantAnnotations-2/var_drug_ann.tsv"
OUT_DIR = Path("/Users/naeem/Desktop/Drugs/processed_topN")
TOP_N = 150  # set between 100 and 200
PAUSE = 0.25  # seconds between API calls (be polite)
# ----------------------------

OUT_DIR.mkdir(parents=True, exist_ok=True)
CATALOG_CSV  = OUT_DIR/"drug_catalog_small.csv"
MERGED_CSV   = OUT_DIR/"pgx_var_drug_with_chembl_topN.csv"
UNMAPPED_TXT = OUT_DIR/"unmapped_drugs.txt"

def norm(s):
    s = "" if s is None else str(s)
    s = s.lower().strip()
    s = re.sub(r"[®™\(\)\[\]\.,/+\-']", " ", s)
    return re.sub(r"\s+", " ", s)

# brand -> generic (extend if needed)
SYN = {
    "plavix":"clopidogrel","coumadin":"warfarin","tegretol":"carbamazepine",
    "imuran":"azathioprine","ritalin":"methylphenidate","zofran":"ondansetron",
    "pacerone":"amiodarone","zyloprim":"allopurinol","ultram":"tramadol"
}
def syn(x): return SYN.get(x, x)

def safe_phase(v):
    try: return int(v)
    except: return 0

def pause(): time.sleep(PAUSE)

mol  = new_client.molecule
ind  = new_client.drug_indication
mech = new_client.mechanism
atc  = new_client.atc_class

def to_list(it):
    try: return list(it)
    except Exception: return []

def lookup_chembl_id(name_norm: str, retries=2):
    """Exact pref_name, then search; prefer approved (max_phase high)."""
    for a in range(retries+1):
        try:
            exact = to_list(mol.filter(pref_name__iexact=name_norm)
                                .only(['molecule_chembl_id','pref_name','max_phase']).all())
            if exact:
                exact = sorted(exact, key=lambda r: -safe_phase(r.get('max_phase')))
                r = exact[0]
                return r.get('molecule_chembl_id'), (r.get('pref_name') or name_norm)
            hits = to_list(mol.search(name_norm))
            if hits:
                hits = sorted(hits, key=lambda r: -safe_phase(r.get('max_phase')))
                r = hits[0]
                return r.get('molecule_chembl_id'), (r.get('pref_name') or name_norm)
            return None, None
        except Exception:
            if a == retries: return None, None
            time.sleep(0.6)  # brief backoff
        finally:
            pause()

def fetch_meta(cid: str):
    """Return dict with lists (may be empty); always safe."""
    out = {"ind": [], "moa": [], "atc": []}
    try:
        di = to_list(ind.filter(molecule_chembl_id=cid).only(['efo_term']).all())
        out["ind"] = sorted({d.get('efo_term') for d in di if d.get('efo_term')})
    except Exception: pass
    pause()
    try:
        mc = to_list(mech.filter(molecule_chembl_id=cid).only(['mechanism_of_action']).all())
        out["moa"] = sorted({m.get('mechanism_of_action') for m in mc if m.get('mechanism_of_action')})
    except Exception: pass
    pause()
    try:
        ac = to_list(atc.filter(molecule_chembl_id=cid).only(['level2_description']).all())
        out["atc"] = sorted({a.get('level2_description') for a in ac if a.get('level2_description')})
    except Exception: pass
    pause()
    return out

def main():
    # 1) Read PharmGKB and pick top-N drugs by frequency
    p = Path(PHARMGKB_VAR_DRUG)
    if not p.exists():
        print(f"ERROR: PharmGKB file not found at {p}", file=sys.stderr); sys.exit(1)

    pgx = pd.read_csv(p, sep="\t", dtype=str)
    if "Drug(s)" not in pgx.columns:
        print("ERROR: 'Drug(s)' column missing in PharmGKB TSV", file=sys.stderr); sys.exit(2)

    drugs = (pgx["Drug(s)"].fillna("")
             .str.split(r";|,|\|").explode()
             .astype(str).str.strip().map(norm).map(syn))
    drugs = drugs[drugs != ""]
    top = drugs.value_counts().head(TOP_N).index.tolist()
    print(f"Selected top {len(top)} drugs from PharmGKB.")

    # 2) Map each top drug to ChEMBL ID
    unmapped = []
    rows = []
    for i, dn in enumerate(top, 1):
        cid, pref = lookup_chembl_id(dn)
        if not cid:
            unmapped.append(dn)
            print(f"[{i}/{len(top)}] {dn}: NOT FOUND")
            continue
        meta = fetch_meta(cid)
        rows.append({
            "chembl_id": cid,
            "drug_name": pref or dn,
            "drug_name_norm": dn,
            "indications": "; ".join(meta["ind"]),
            "moa": "; ".join(meta["moa"]),
            "atc": "; ".join(meta["atc"]),
        })
        print(f"[{i}/{len(top)}] {dn} → {pref} ({cid})")

        if i % 25 == 0:
            pd.DataFrame(rows).to_csv(CATALOG_CSV, index=False)
            print(f"Checkpoint saved → {CATALOG_CSV}")

    cat = pd.DataFrame(rows)
    if len(unmapped):
        Path(UNMAPPED_TXT).write_text("\n".join(unmapped), encoding="utf-8")
        print(f"Unmapped drugs written to {UNMAPPED_TXT}")

    cat.to_csv(CATALOG_CSV, index=False)
    print(f"Saved catalog {len(cat)} rows → {CATALOG_CSV}")

    # 3) Merge back: keep only rows involving these top drugs
    pgx_small = (pgx.assign(drug_name_raw=pgx["Drug(s)"].fillna("").str.split(r";|,|\|")).explode("drug_name_raw"))
    pgx_small["drug_name"] = pgx_small["drug_name_raw"].astype(str).str.strip()
    pgx_small = pgx_small[pgx_small["drug_name"] != ""].copy()
    pgx_small["drug_name_norm"] = pgx_small["drug_name"].map(norm).map(syn)
    pgx_small = pgx_small[pgx_small["drug_name_norm"].isin(top)].copy()

    merged = pgx_small.merge(cat[["chembl_id","drug_name","drug_name_norm","indications","moa","atc"]],
                             how="left", on="drug_name_norm", suffixes=("_pgx","_chembl"))
    merged.to_csv(MERGED_CSV, index=False)
    match_rate = float(merged["chembl_id"].notna().mean()) if len(merged) else 0.0
    print(f"Match rate on Top-{TOP_N}: {match_rate*100:.1f}%  → Saved {MERGED_CSV}")

if __name__ == "__main__":
    main()