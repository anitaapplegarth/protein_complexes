# %%
"""
Rebuild structural groups with the SAME method as before, but only letting
each protein's OWN chains vote.

Unchanged: the Foldseek clusters (same file, same parameters: 0% sequence
identity, 80% target coverage), and the majority vote that turns chain-level
clusters into one group per protein.

Changed: partner chains (other proteins in the same PDB entry) no longer vote.
Which chains are the protein's own comes from the UniProt 'Chains' field in the
coverage report. This is only used to label chains; it plays no part in
deciding similarity.

Ties are broken alphabetically, so the result does not depend on row order.

Output has the same columns as mapping_struct.csv, so the split code can read
it by changing one path.
"""

import re
from pathlib import Path

import pandas as pd

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'cluster_tsv': '../../data/lookup_tables/cp_foldseek_work/cluster_results_cluster.tsv',
    'coverage_report': '../../data/lookup_tables/cp/structure_coverage_report.csv',
    'old_mapping': '../../data/lookup_tables/cp/mapping_struct.csv',
    'id_col': 'uniprot_id',
    'group_col': 'group_id',
    'structures_dir': '../../data/lookup_tables/cp_protein_structures',
    'check_files': True,
    'output_mapping': '../../data/lookup_tables/cp/mapping_struct_ownchains.csv',
    'trace_ids': ['O15392', 'Q53HL2', 'Q96GD4', 'Q9NQS7',
                  'P07333', 'P09603', 'Q6ZMJ4'],
}

UNI = re.compile(
    r'^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?=_|$)'
)

# ============================================================================
# HELPERS (same as check_case2_leakage.py)
# ============================================================================

def split_name(name):
    name = str(name).strip()
    m = UNI.match(name)
    if not m:
        return None, None
    uid = m.group(0)
    rest = name[len(uid):].lstrip('_')
    rest = re.sub(r'^MODEL_\d+_?', '', rest)
    return uid, (rest or None)


def parse_uniprot_chains(s):
    if pd.isna(s) or not str(s).strip():
        return set()
    out = set()
    for seg in str(s).split(','):
        ids = seg.split('=')[0]
        out.update(c.strip() for c in ids.split('/') if c.strip())
    return out


def file_entry_id(path):
    with open(path) as f:
        first = f.readline().strip()
    return first[5:].lower() if first.startswith('data_') else None


# ============================================================================
# LOAD AND LABEL OWN CHAINS
# ============================================================================

# %%
clusters = pd.read_csv(CONFIG['cluster_tsv'], sep='\t', header=None, names=['rep', 'mem'])
report = pd.read_csv(CONFIG['coverage_report'])
old = pd.read_csv(CONFIG['old_mapping'])
proteins = sorted(old[CONFIG['id_col']].unique())

report_pdb = report[report['source'] == 'pdb']
unchecked = set()
if CONFIG['check_files']:
    for uid, sid in zip(report_pdb['uniprot_id'], report_pdb['structure_id']):
        p = Path(CONFIG['structures_dir']) / f"{uid}.cif"
        if not p.exists() or file_entry_id(p) != str(sid).lower():
            unchecked.add(uid)
    if len(unchecked) == len(report_pdb):
        raise SystemExit("No structure files matched. Fix 'structures_dir'.")

# Proteins whose file could not be checked: treat ALL chains as own.
# This links more proteins, so it errs on the safe (conservative) side.
own = {uid: parse_uniprot_chains(ch)
       for uid, ch in zip(report_pdb['uniprot_id'], report_pdb['chains'])
       if uid not in unchecked}

parsed = clusters['mem'].map(split_name)
clusters['mem_uid'] = parsed.str[0]
clusters['mem_chain'] = parsed.str[1]


def is_own(uid, chain):
    if uid is None:
        return False
    if uid not in own or chain is None:
        return True
    return chain in own[uid]


clusters['own'] = [is_own(u, c) for u, c in zip(clusters['mem_uid'], clusters['mem_chain'])]
own_rows = clusters[clusters['own'] & clusters['mem_uid'].isin(proteins)]

print(f"Proteins                           : {len(proteins)}")
print(f"Files not checked (all chains used): {len(unchecked)}")
print(f"Chain rows kept as own chains      : {len(own_rows)} of {len(clusters)}")

no_own = set(proteins) - set(own_rows['mem_uid'])
print(f"Proteins with no own chain found   : {len(no_own)}  (all chains vote, as before)")

# ============================================================================
# BUILD GROUPS (majority vote, own chains only)
# ============================================================================

# %%
voters = pd.concat([own_rows,
                    clusters[clusters['mem_uid'].isin(no_own)]])
voters = voters.assign(rep_clean=voters['rep'])

votes = (voters.groupby(['mem_uid', 'rep_clean']).size()
         .reset_index(name='n')
         .sort_values(['mem_uid', 'n', 'rep_clean'], ascending=[True, False, True]))
winner = votes.groupby('mem_uid').head(1).set_index('mem_uid')['rep_clean']

n_tied = int((votes.groupby('mem_uid')['n']
              .apply(lambda s: (s == s.max()).sum() > 1)).sum())
print(f"Proteins with a tied vote          : {n_tied}  (broken alphabetically)")

gid = {r: f"grp_{i:04d}" for i, r in enumerate(sorted(set(winner)))}
new = pd.DataFrame({CONFIG['id_col']: proteins,
                    CONFIG['group_col']: [gid.get(winner.get(p), f"single_{p}")
                                          for p in proteins],
                    'representative': [winner.get(p, p) for p in proteins]})

# ============================================================================
# SUMMARY
# ============================================================================

# %%
def size_summary(df, label):
    sizes = df[CONFIG['group_col']].value_counts()
    print(f"\n{label}")
    print(f"  groups               : {len(sizes)}")
    print(f"  singletons           : {int((sizes == 1).sum())}")
    print(f"  largest group        : {sizes.iloc[0]}  "
          f"({100 * sizes.iloc[0] / len(df):.1f}% of proteins)")
    print(f"  10 largest           : {sizes.head(10).tolist()}")


size_summary(old, "OLD (majority vote)")
size_summary(new, "NEW (majority vote, own chains only)")

try:
    from sklearn.metrics import adjusted_rand_score
    m = old.merge(new, on=CONFIG['id_col'], suffixes=('_old', '_new'))
    ari = adjusted_rand_score(m[f"{CONFIG['group_col']}_old"], m[f"{CONFIG['group_col']}_new"])
    print(f"\nAgreement old vs new (ARI): {ari:.3f}   (1 = identical)")
except ImportError:
    pass

new.to_csv(CONFIG['output_mapping'], index=False)
print(f"\nSaved: {CONFIG['output_mapping']}")

for uid in CONFIG['trace_ids']:
    g = new.loc[new[CONFIG['id_col']] == uid, CONFIG['group_col']]
    if g.empty:
        continue
    g = g.iloc[0]
    size = int((new[CONFIG['group_col']] == g).sum())
    print(f"{uid}: {g} (size {size})")
