# %% [markdown]
# # HPA drug-target labels for the Complex Portal protein set
#
# Input:  cp/master_protein_list.csv (from cp_clean.py) and a file downloaded by hand
#         from the Human Protein Atlas:
#           drug_target/new/direct_extract_protein_atlas.tsv
#         (HPA proteins with a drug target annotation; one row per gene.)
#         HPA version and download date: FILL IN. The file itself does not record them.
#
# Steps:
#   1. Load the HPA file and keep the Uniprot column.
#   2. Clean IDs: drop missing IDs, split rows listing several IDs, collapse isoform
#      suffixes (as in cp_clean.py) and remove duplicates.
#   3. Label each protein in the master list: 1 if it is an HPA drug target, else 0.
#
# Output:
#   cp/drug_target_hpa.csv   ProteinId, target

# %% Config
MASTER_PROTEIN_LIST = '../../data/lookup_tables/cp/master_protein_list.csv'
HPA_TSV = '../../data/drug_target/direct_extract_protein_atlas.tsv'
OUTPUT_DIR = '../../data/lookup_tables/cp'

# %% Imports
from pathlib import Path

import pandas as pd

output_path = Path(OUTPUT_DIR) / 'drug_target_hpa.csv'

# %% 1. Load the HPA file
hpa = pd.read_csv(HPA_TSV, sep='\t', usecols=['Uniprot'])
print(f"HPA rows: {len(hpa)}")

# %% 2. Clean IDs
n_missing = hpa['Uniprot'].isna().sum()
hpa = hpa.dropna(subset=['Uniprot'])
print(f"  missing UniProt IDs removed: {n_missing}")

# Some rows list several IDs separated by commas or spaces; split them
multi = hpa['Uniprot'].str.contains(r'[,\s]')
print(f"  rows with several IDs: {multi.sum()}")
for ids in hpa.loc[multi, 'Uniprot']:
    print(f"    {ids}")

ids = hpa['Uniprot'].str.split(r'[,\s]+').explode().str.strip()
ids = ids[ids != '']

# Collapse isoform suffixes to the base UniProt ID, as in cp_clean.py
ids = ids.str.split('-').str[0]

print(f"  IDs after splitting: {len(ids)}  (duplicates removed: {ids.duplicated().sum()})")
target_ids = set(ids)
print(f"HPA drug-target UniProt IDs: {len(target_ids)}")

# %% 3. Label the master protein list
proteins = pd.read_csv(MASTER_PROTEIN_LIST)['ProteinId'].dropna().drop_duplicates()
protein_set = set(proteins)
print(f"\nMaster protein list: {len(proteins)} proteins")

out = pd.DataFrame({'ProteinId': proteins.values})
out['target'] = out['ProteinId'].isin(target_ids).astype(int)

k = int(out['target'].sum())
print(f"  n+ = {k}, n- = {len(out) - k}  ({100 * k / len(out):.1f}% positive)")
print(f"  HPA UniProt IDs not in master list: {len(target_ids - protein_set)} "
      f"(of {len(target_ids)}; most drug targets are not in complexes)")

# %% Write output
output_path.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(output_path, index=False)
print(f"\nWrote {len(out)} proteins to {output_path}")