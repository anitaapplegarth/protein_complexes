# %%
"""
Complex-partner leakage: old vs new structure-aware splits.

For each split, the % of labelled TEST proteins that have at least one
complex partner in TRAIN (any label), and at least one partner in TRAIN
with the SAME label. Compared between the old splits (majority vote, all
chains) and the new splits (own chains only).
"""
from pathlib import Path

import pandas as pd

# =======================================================
# CONFIG
# =======================================================
DATA_DIR = Path("../../../data/lookup_tables/cp/")
MEMBERSHIP_FILE = "stoich_protein.csv"     # ComplexId, ProteinId

SPLIT_FILES = {
    "Essentiality": ("ess_protein_splits.csv",    "ess_protein_splits_ownchains.csv"),
    "HPA":          ("hpa_protein_splits.csv",    "hpa_protein_splits_ownchains.csv"),
    "ChEMBL":       ("chembl_protein_splits.csv", "chembl_protein_splits_ownchains.csv"),
}

OUTPUT_CSV = DATA_DIR / "complex_leakage_old_vs_new.csv"

# =======================================================
# Partners: every pair of proteins that share a complex
# =======================================================
mem = (pd.read_csv(DATA_DIR / MEMBERSHIP_FILE)[['ComplexId', 'ProteinId']]
       .drop_duplicates())
pairs = mem.merge(mem, on='ComplexId', suffixes=('', '_partner'))
pairs = (pairs[pairs['ProteinId'] != pairs['ProteinId_partner']]
         [['ProteinId', 'ProteinId_partner']].drop_duplicates())
print(f"Partner pairs: {len(pairs):,}")


def leakage(splits_file):
    df = pd.read_csv(DATA_DIR / splits_file).rename(
        columns={'UniProt_AC': 'ProteinId'})
    rows = []
    for idx, s in df.groupby('split_index'):
        side = dict(zip(s['ProteinId'], s['split']))
        label = dict(zip(s['ProteinId'], s['protein_label']))
        test = set(s.loc[(s['split'] == 'test') & s['label_mask'], 'ProteinId'])

        p = pairs[pairs['ProteinId'].isin(test)].copy()
        p['partner_side'] = p['ProteinId_partner'].map(side)
        p = p[p['partner_side'] == 'train']
        p['same_label'] = (p['ProteinId'].map(label)
                           == p['ProteinId_partner'].map(label))

        any_partner = p['ProteinId'].nunique()
        same_partner = p.loc[p['same_label'], 'ProteinId'].nunique()
        rows.append({'split_index': idx, 'n_test': len(test),
                     'pct_any_partner_in_train': 100 * any_partner / len(test),
                     'pct_same_label_partner_in_train': 100 * same_partner / len(test)})
    return pd.DataFrame(rows)


# =======================================================
# Run
# =======================================================
out = []
for task, (old_file, new_file) in SPLIT_FILES.items():
    for version, f in (("old", old_file), ("new", new_file)):
        r = leakage(f)
        out.append({'task': task, 'splits': version,
                    'any_partner_mean': r['pct_any_partner_in_train'].mean(),
                    'any_partner_sd': r['pct_any_partner_in_train'].std(),
                    'same_label_mean': r['pct_same_label_partner_in_train'].mean(),
                    'same_label_sd': r['pct_same_label_partner_in_train'].std()})

res = pd.DataFrame(out)
res.to_csv(OUTPUT_CSV, index=False)
print("\n% of labelled test proteins with a complex partner in train "
      "(mean over 50 splits):")
print(res.round(1).to_string(index=False))
print(f"\nSaved: {OUTPUT_CSV}")
