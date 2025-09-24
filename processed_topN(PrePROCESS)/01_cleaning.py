import pandas as pd

# Load dataset
file_path = "/Users/naeem/Desktop/Drugs/processed_topN/pgx_var_drug_with_chembl_topN.csv"
df = pd.read_csv(file_path)

# Quick check
print("Shape:", df.shape)
print("Columns:", df.columns.tolist()[:15])  # first 15 columns
print(df.head(3))
keep_cols = [
    'Variant/Haplotypes',
    'Gene',
    'Alleles',
    'drug_name_pgx',
    'chembl_id',
    'drug_name_chembl',
    'Phenotype Category',
    'Significance',
    'Sentence',
    'PMID',
    'indications',
    'moa',
    'atc',
    'Notes',
    'Comparison Allele(s) or Genotype(s)',
    'Metabolizer types'  # optional, but useful
]

df = df[keep_cols].copy()
print("Reduced Shape:", df.shape)