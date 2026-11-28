# %%
"""
Case 2 check: are proteins with the same fold kept in the same structural group?

Case 2 = a protein's OWN chain loses the majority vote to partner chains, so it
is not grouped with proteins that really share its fold. Those pairs can then
land on opposite sides of a train/test split.

Method (no re-download, no re-run of Foldseek):
  1. Work out which chains in each structure file belong to the protein itself
     (UniProt 'Chains' field saved in the coverage report).
  2. Two proteins are "true structural relatives" if one of their own chains
     sits in the same Foldseek chain-level cluster.
  3. Count how many of those pairs were put into DIFFERENT groups in
     mapping_struct.csv. Those are the pairs the structure-aware split can
     separate.

Inputs must all come from the SAME retrieval + Foldseek run.
"""

import re
from itertools import combinations
from pathlib import Path

import pandas as pd

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'cluster_tsv': '../../data/lookup_tables/cp_foldseek_work/cluster_results_cluster.tsv',
    'coverage_report': '../../data/lookup_tables/cp/structure_coverage_report.csv',
    'mapping': '../../data/lookup_tables/cp/mapping_struct.csv',
    'mapping_id_col': 'uniprot_id',
    'mapping_group_col': 'group_id',
    'structures_dir': '../../data/lookup_tables/cp_protein_structures',
    'output_pairs': '../../data/lookup_tables/cp/case2_separated_pairs.csv',

    # Fraction of data in train for the random group allocation (80/20)
    'train_frac': 0.8,

    # Proteins to print in detail
    'trace_ids': ['P01308', 'O00303'],
}

# UniProt accession (6 or 10 characters), followed by '_' or end of string
UNI = re.compile(
    r'^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?=_|$)'
)

# ============================================================================
# HELPERS
# ============================================================================

def split_name(name):
    """'P01308_A' -> ('P01308', 'A');  'P04637' -> ('P04637', None);
    'O00168_MODEL_2_B' -> ('O00168', 'B')."""
    name = str(name).strip()
    m = UNI.match(name)
    if not m:
        return None, None
    uid = m.group(0)
    rest = name[len(uid):].lstrip('_')
    rest = re.sub(r'^MODEL_\d+_?', '', rest)
    return uid, (rest or None)


def parse_uniprot_chains(s):
    """'A/C=90-110, B/D=25-54' -> {'A', 'B', 'C', 'D'}."""
    if pd.isna(s) or not str(s).strip():
        return set()
    out = set()
    for seg in str(s).split(','):
        ids = seg.split('=')[0]
        out.update(c.strip() for c in ids.split('/') if c.strip())
    return out


def file_entry_id(path):
    """PDB ID from the first line of a CIF file ('data_3W7Y' -> '3w7y')."""
    with open(path) as f:
        first = f.readline().strip()
    return first[5:].lower() if first.startswith('data_') else None

# ============================================================================
# LOAD
# ============================================================================

# %%
clusters = pd.read_csv(CONFIG['cluster_tsv'], sep='\t', header=None, names=['rep', 'mem'])
report = pd.read_csv(CONFIG['coverage_report'])
mapping = pd.read_csv(CONFIG['mapping'])
group_of = dict(zip(mapping[CONFIG['mapping_id_col']], mapping[CONFIG['mapping_group_col']]))

print(f"Chain rows in cluster file : {len(clusters)}")
print(f"Proteins in coverage report: {len(report)}")
print(f"Proteins in mapping        : {len(group_of)}")

# ============================================================================
# 1. Does the report describe the files Foldseek actually clustered?
# ============================================================================

# %%
report_pdb = report[report['source'] == 'pdb']
stale, missing = [], []
for uid, sid in zip(report_pdb['uniprot_id'], report_pdb['structure_id']):
    p = Path(CONFIG['structures_dir']) / f"{uid}.cif"
    if not p.exists():
        missing.append(uid)
    elif file_entry_id(p) != str(sid).lower():
        stale.append(uid)

print(f"\nPDB-sourced proteins       : {len(report_pdb)}")
print(f"  file missing             : {len(missing)}")
print(f"  file is a DIFFERENT entry: {len(stale)}   (excluded below)")
if len(stale) > 0.05 * len(report_pdb):
    print("  WARNING: report and structures do not match. Results below are unreliable.")

exclude = set(stale) | set(missing)
own = {uid: parse_uniprot_chains(ch)
       for uid, ch in zip(report_pdb['uniprot_id'], report_pdb['chains'])
       if uid not in exclude}

# ============================================================================
# 2. Label every Foldseek chain as the protein's own chain or not
# ============================================================================

# %%
parsed = clusters['mem'].map(split_name)
clusters['mem_uid'] = parsed.str[0]
clusters['mem_chain'] = parsed.str[1]


def is_own(uid, chain):
    if uid is None or uid in exclude:
        return False
    if uid not in own:          # AlphaFold file: one chain, always the protein
        return True
    if chain is None:           # single-chain file
        return True
    return chain in own[uid]


clusters['own'] = [is_own(u, c) for u, c in zip(clusters['mem_uid'], clusters['mem_chain'])]

pdb_rows = clusters[clusters['mem_uid'].isin(own.keys())]
found = pdb_rows[pdb_rows['own']]['mem_uid'].nunique()
print(f"\nPDB proteins with >=1 own chain found in Foldseek output: {found}/{len(own)}")
print(f"Share of PDB chain rows that are the protein's own chain: "
      f"{100 * pdb_rows['own'].mean():.1f}%")
if found < 0.8 * len(own):
    print("  WARNING: few own chains matched. Foldseek may be using different chain "
          "names (label_asym_id) from UniProt/SIFTS (auth_asym_id). Check a few by eye.")

# ============================================================================
# 3. True structural relatives: own chains in the same chain-level cluster
# ============================================================================

# %%
own_rows = clusters[clusters['own']]
members = own_rows.groupby('rep')['mem_uid'].apply(lambda s: sorted(set(s)))

pairs = set()
for uids in members:
    if len(uids) > 1:
        pairs.update(combinations(uids, 2))

rows = []
for a, b in pairs:
    ga, gb = group_of.get(a), group_of.get(b)
    if ga is None or gb is None:
        continue
    rows.append({'protein_a': a, 'protein_b': b, 'group_a': ga, 'group_b': gb,
                 'separated': ga != gb,
                 'pdb_involved': (a in own) or (b in own)})
pairs_df = pd.DataFrame(rows)
sep = pairs_df[pairs_df['separated']]

with_relative = set(pairs_df['protein_a']) | set(pairs_df['protein_b'])
with_sep = set(sep['protein_a']) | set(sep['protein_b'])

# ============================================================================
# 4. Summary
# ============================================================================

# %%
p_diff = 2 * CONFIG['train_frac'] * (1 - CONFIG['train_frac'])

print("\n" + "=" * 60)
print("CASE 2: structural relatives put in different groups")
print("=" * 60)
print(f"Relative pairs (own chains share a Foldseek cluster): {len(pairs_df)}")
print(f"  in the SAME group      : {len(pairs_df) - len(sep)}")
print(f"  in DIFFERENT groups    : {len(sep)}  ({100 * len(sep) / max(len(pairs_df), 1):.1f}%)")
print(f"    involving a PDB file : {int(sep['pdb_involved'].sum())}")
print(f"\nProteins with >=1 relative           : {len(with_relative)}")
print(f"Proteins with >=1 separated relative : {len(with_sep)} "
      f"({100 * len(with_sep) / len(group_of):.1f}% of all proteins)")
print(f"\nWith random 80/20 group allocation, a separated pair ends up in different")
print(f"splits about {100 * p_diff:.0f}% of the time, i.e. roughly "
      f"{p_diff * len(sep):.0f} leaked pairs per split.")

sep.to_csv(CONFIG['output_pairs'], index=False)
print(f"\nSaved separated pairs: {CONFIG['output_pairs']}")

# ============================================================================
# 5. Trace examples
# ============================================================================

# %%
for uid in CONFIG['trace_ids']:
    sub = clusters[clusters['mem_uid'] == uid]
    if sub.empty:
        print(f"\n{uid}: not in cluster file")
        continue
    print(f"\n{uid}  group={group_of.get(uid)}  own chains={sorted(own.get(uid, []))}")
    print(sub[['mem', 'own', 'rep']].to_string(index=False))
