# %% [markdown]
# # ChEMBL drug-target labels for the Complex Portal protein set
#
# Input:  cp/master_protein_list.csv (from cp_clean.py) and two ChEMBL files kept in
#         chembl_cache/. If a cached file is missing it is fetched fresh, which gives
#         the CURRENT ChEMBL release rather than 36:
#           chembl_uniprot_mapping.txt  downloaded from the ChEMBL FTP site ("latest")
#           chembl_mechanisms.json      built from the ChEMBL API (current release only)
#
# Steps:
#   1. Load the UniProt-to-target mapping (one row per target subunit).
#   2. Load drug mechanisms and collect the targets they act on.
#   3. Keep targets of the chosen types and collect their UniProt IDs.
#   4. Label each protein in the master list: 1 if it is in a kept target, else 0.
#   5. Check proteins in PROTEIN NUCLEIC-ACID COMPLEX targets (80S ribosome).
#
# Label sets (LABEL_SET, one output file per run):
#   single  SINGLE PROTEIN targets only (main paper)
#   mixed   SINGLE PROTEIN + PROTEIN COMPLEX (Supplementary)
#
# PROTEIN NUCLEIC-ACID COMPLEX is excluded from both (80S ribosome, cross-split
# leakage). Other target types (PROTEIN FAMILY, PROTEIN COMPLEX GROUP,
# PROTEIN-PROTEIN INTERACTION, SELECTIVITY GROUP, CHIMERIC PROTEIN, NUCLEIC-ACID)
# are curatorial groupings rather than physical entities and are not used.
#
# Labels are per protein, so the complex version IDs (CPX-102_v1 etc.) do not
# affect this script.
#
# Output:
#   cp/drug_target_chembl_{single|mixed}.csv   ProteinId, target

# %% Config
MASTER_PROTEIN_LIST = '../../data/lookup_tables/cp/master_protein_list.csv'
CACHE_DIR = '../../data/chembl_cache'
OUTPUT_DIR = '../../data/lookup_tables/cp'

LABEL_SET = 'single'      # 'single' | 'mixed'

EXPECTED_RELEASE = '36'

UNIPROT_URL = 'https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/chembl_uniprot_mapping.txt'
MECHANISM_URL = 'https://www.ebi.ac.uk/chembl/api/data/mechanism.json'
STATUS_URL = 'https://www.ebi.ac.uk/chembl/api/data/status.json'

# %% Imports
import json
import re
import urllib.request
from pathlib import Path

import pandas as pd

TYPES = ['SINGLE PROTEIN'] if LABEL_SET == 'single' else ['SINGLE PROTEIN', 'PROTEIN COMPLEX']
EXCLUDED_TYPE = 'PROTEIN NUCLEIC-ACID COMPLEX'
assert EXCLUDED_TYPE not in TYPES, "Nucleic-acid complexes must not be used as labels"

cache = Path(CACHE_DIR)
cache.mkdir(parents=True, exist_ok=True)
uniprot_file = cache / 'chembl_uniprot_mapping.txt'
mechanisms_file = cache / 'chembl_mechanisms.json'
output_path = Path(OUTPUT_DIR) / f'drug_target_chembl_{LABEL_SET}.csv'

# %% 1. Mapping file
if uniprot_file.exists():
    print(f"Using cached mapping file: {uniprot_file}")
else:
    print("No cached mapping file: downloading the CURRENT release from the ChEMBL FTP site")
    urllib.request.urlretrieve(UNIPROT_URL, uniprot_file)

# First line is a comment such as '# chembl_36'; record the release, then skip it
with open(uniprot_file) as f:
    match = re.search(r'chembl_(\d+)', f.readline())
map_release = match.group(1) if match else 'unknown'
print(f"Mapping file release: {map_release}")
if map_release != EXPECTED_RELEASE:
    print(f"  WARNING: expected ChEMBL {EXPECTED_RELEASE}")

df_map = pd.read_csv(uniprot_file, sep='\t', header=None, comment='#',
                     names=['uniprot_id', 'chembl_id', 'pref_name', 'target_type'])

# Collapse isoform suffixes to the base UniProt ID, as in cp_clean.py
df_map['uniprot_id'] = df_map['uniprot_id'].str.split('-').str[0]
print(f"Target-UniProt rows (all types): {len(df_map)}")

# NOTE: one-to-many by design. A PROTEIN COMPLEX target has one row per subunit.

# %% 2. Mechanisms
if mechanisms_file.exists():
    print(f"Using cached mechanisms: {mechanisms_file}")
    with open(mechanisms_file) as f:
        all_mechanisms = json.load(f)
else:
    print("No cached mechanisms: querying the ChEMBL API (CURRENT release only)")
    with urllib.request.urlopen(STATUS_URL, timeout=60) as response:
        api_release = str(json.loads(response.read().decode()).get('chembl_db_version', 'unknown'))
    print(f"Mechanism API release: {api_release}")
    if EXPECTED_RELEASE not in api_release:
        print(f"  WARNING: expected ChEMBL {EXPECTED_RELEASE}")

    all_mechanisms, offset, limit = [], 0, 1000
    while True:
        url = f"{MECHANISM_URL}?limit={limit}&offset={offset}"
        print(f"  Fetching records {offset} to {offset + limit}...")
        with urllib.request.urlopen(url, timeout=60) as response:
            mechanisms = json.loads(response.read().decode()).get('mechanisms', [])
        all_mechanisms.extend(mechanisms)
        offset += limit
        if len(mechanisms) < limit:
            break
    with open(mechanisms_file, 'w') as f:
        json.dump(all_mechanisms, f)

mechanism_target_ids = {m['target_chembl_id'] for m in all_mechanisms if m.get('target_chembl_id')}
print(f"Mechanisms: {len(all_mechanisms)}  (distinct targets: {len(mechanism_target_ids)})")

# %% 3. Resolve targets to UniProt IDs, by target type
hits = df_map[df_map['chembl_id'].isin(mechanism_target_ids)]
print(f"\nMechanism targets by type:\n"
      f"{hits.groupby('target_type')['chembl_id'].nunique().sort_values(ascending=False)}")

used = hits[hits['target_type'].isin(TYPES)]
target_ids = set(used['uniprot_id'])
print(f"\n[{LABEL_SET}] {len(target_ids)} UniProt IDs from {used['chembl_id'].nunique()} targets")

# %% 4. Label the master protein list
proteins = pd.read_csv(MASTER_PROTEIN_LIST)['ProteinId'].dropna().drop_duplicates()
protein_set = set(proteins)
print(f"\nMaster protein list: {len(proteins)} proteins")

out = pd.DataFrame({'ProteinId': proteins.values})
out['target'] = out['ProteinId'].isin(target_ids).astype(int)

k = int(out['target'].sum())
print(f"  n+ = {k}, n- = {len(out) - k}  ({100 * k / len(out):.1f}% positive)")
print(f"  ChEMBL UniProt IDs not in master list: {len(target_ids - protein_set)}")

# %% 5. 80S ribosome / nucleic-acid complex check
nucacid = hits[hits['target_type'] == EXCLUDED_TYPE]
nucacid_ids = set(nucacid['uniprot_id']) & protein_set

print(f"\n{EXCLUDED_TYPE} check:")
print(f"  targets: {nucacid['chembl_id'].nunique()}  ({', '.join(sorted(nucacid['pref_name'].unique()))})")
print(f"  master-list proteins in these targets: {len(nucacid_ids)}")
print(f"    labelled positive through another target type: {len(nucacid_ids & target_ids)}")
print(f"    kept negative (nucleic-acid route only): {len(nucacid_ids - target_ids)}")

# %% Write output
output_path.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(output_path, index=False)
print(f"\nWrote {len(out)} proteins to {output_path}")