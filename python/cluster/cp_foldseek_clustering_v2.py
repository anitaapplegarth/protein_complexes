# %%
"""
Foldseek structural grouping, v2
================================
Run this AFTER cp_pdb_structures_v2.py.

What it does
    1. Checks every structure file is the one the coverage report says it is.
    2. Runs Foldseek easy-cluster on the folder (or reuses the cluster file if
       it already exists and RERUN_FOLDSEEK is False).
       Foldseek splits every file into chains, names each one
       {file name}_{chain letter}, compares every chain with every other by
       shape, and puts each chain in exactly one cluster.
    3. Gives each protein ONE group, using only its OWN chains:
         - own chains = the chains listed for it in the report's 'chains'
           column (from UniProt); partner chains in the same file are ignored
         - single-chain files (all AlphaFold, some PDB) have no chain letter;
           that chain is the protein's own
         - the cluster most of its own chains fall into wins
         - ties are settled alphabetically by cluster name (counted and saved)
    4. Prints counts and saves a per-protein diagnostics file.

Changes from the earlier scripts (cp_foldseek_clustering.py, then
regroup_own_chains.py)
    - Own chains only vote (was: every chain in the file).
    - Cluster names keep their chain letter. Clusters are never merged because
      their names come from the same file (was: letter removed, so different
      clusters from one file were merged into one group).
    - Group numbers follow the alphabetical order of cluster names, so they
      don't depend on row order.
    - One script instead of two, with more counts.

Requirements: Foldseek on PATH; pip install pandas
"""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

# ============================================================================
# CONFIGURATION
# ============================================================================

OUT = '../../data/lookup_tables/cp_v2/'

CONFIG = {
    # Trimmed files (one chain per protein) from cp_trim_structures_v2.py.
    # Use OUT + 'structures/' instead to cluster the untrimmed downloads.
    'structures_dir': OUT + 'structures_trimmed/',
    'coverage_report': OUT + 'structure_coverage_report.csv',
    'foldseek_work_dir': OUT + 'foldseek_work/',
    'rerun_foldseek': False,       # False: reuse cluster file if it exists
    # Full path to the Foldseek program if it isn't on PATH,
    # e.g. '/home/<you>/foldseek/bin/foldseek'
    'foldseek_bin': '/home/reub0580/foldseek/bin/foldseek',

    # Outputs
    'output_group_mapping': OUT + 'mapping_struct.csv',
    'output_diagnostics': OUT + 'mapping_struct_diagnostics.csv',

    # Foldseek parameters (same as the submitted paper)
    'min_seq_id': 0.0,     # no sequence identity needed
    'coverage': 0.8,       # at least 80% of the chain must line up...
    'cov_mode': 1,         # ...measured on the member chain (target), not both
    'cluster_mode': 0,     # greedy: chain with most matches names the next cluster

    # Proteins with no own chain in the Foldseek output (e.g. very short
    # peptides that Foldseek leaves out):
    #   'all_chains' = let every chain in the file vote (as before)
    #   'singleton'  = put the protein in a group of its own
    'no_own_chain': 'all_chains',

    'trace_ids': [
        'A0A5B9', 'P01848', 'P07766', 'P01308', 'Q15061',
        'O15392', 'Q53HL2', 'Q96GD4', 'Q9NQS7', 'P07333', 'P09603', 'Q6ZMJ4',
    ],
}

# UniProt accession at the start of a Foldseek chain name
UNI = re.compile(
    r'^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?=_|$)'
)

# ============================================================================
# HELPERS
# ============================================================================

def split_name(name):
    """
    Foldseek chain name -> (uniprot_id, chain letter).
        A0A5B9_B          -> ('A0A5B9', 'B')
        P10966            -> ('P10966', None)   single-chain file
        O00168_MODEL_2_A  -> ('O00168', 'A')    NMR model
    """
    name = str(name).strip()
    m = UNI.match(name)
    if not m:
        return None, None
    uid = m.group(0)
    rest = name[len(uid):].lstrip('_')
    rest = re.sub(r'^MODEL_\d+_?', '', rest)
    return uid, (rest or None)


def parse_chains(s):
    """Report 'chains' value -> set of chain letters.  'B/D=1-129, F=5-20' -> {B, D, F}"""
    if pd.isna(s) or not str(s).strip():
        return set()
    out = set()
    for seg in str(s).split(','):
        out.update(c.strip() for c in seg.split('=')[0].split('/') if c.strip())
    return out


def chain_ranges(s):
    """'A=363-444, B=445-686' -> {'A': '363-444', 'B': '445-686'}"""
    out = {}
    if pd.isna(s):
        return out
    for seg in str(s).split(','):
        ids, _, rng = seg.partition('=')
        for c in ids.split('/'):
            if c.strip():
                out[c.strip()] = rng.strip()
    return out


def first_line_id(path):
    try:
        with open(path) as f:
            first = f.readline().strip()
    except OSError:
        return None
    return first[5:].lower() if first.startswith('data_') else None

# ============================================================================
# STEP 1: CHECK FILES
# ============================================================================

def check_files(report):
    """
    Returns the set of PDB proteins whose file can't be confirmed as the
    structure in the report. Their chain letters can't be trusted, so ALL
    chains in their file will vote.
    """
    sdir = Path(CONFIG['structures_dir'])
    avail = report[report['available']]
    missing, wrong = [], []
    for uid, src, sid in zip(avail['uniprot_id'], avail['source'], avail['structure_id']):
        fid = first_line_id(sdir / f"{uid}.cif")
        if fid is None:
            missing.append(uid)
        elif src == 'pdb' and fid != str(sid).lower():
            wrong.append(uid)

    print(f"Structures expected:             {len(avail)}")
    print(f"  missing or unreadable:         {len(missing)}  {missing[:10]}")
    print(f"  PDB file is a different entry: {len(wrong)}  {wrong[:10]}")
    if len(missing) == len(avail):
        sys.exit("No structure files found. Check 'structures_dir'.")
    return set(missing) | set(wrong)

# ============================================================================
# STEP 2: FOLDSEEK
# ============================================================================

def run_foldseek():
    work = Path(CONFIG['foldseek_work_dir'])
    prefix = work / 'cluster_results'
    tsv = Path(f"{prefix}_cluster.tsv")

    if tsv.exists() and not CONFIG['rerun_foldseek']:
        print(f"Reusing existing cluster file: {tsv}")
        return tsv

    fs = CONFIG['foldseek_bin']
    if shutil.which(fs) is None:
        sys.exit(f"Foldseek not found: '{fs}'. Install it or set 'foldseek_bin' "
                 "to its full path.")

    tmp = work / 'tmp'
    tmp.mkdir(parents=True, exist_ok=True)
    cmd = [fs, 'easy-cluster',
           str(Path(CONFIG['structures_dir']).resolve()), str(prefix.resolve()), str(tmp.resolve()),
           '--min-seq-id', str(CONFIG['min_seq_id']),
           '-c', str(CONFIG['coverage']),
           '--cov-mode', str(CONFIG['cov_mode']),
           '--cluster-mode', str(CONFIG['cluster_mode'])]
    print("Running:", ' '.join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(work))
    if res.returncode != 0:
        print(res.stdout[-1000:])
        print(res.stderr[-1000:])
        sys.exit("Foldseek failed.")
    if not tsv.exists():
        sys.exit(f"Foldseek finished but {tsv} is missing: {[p.name for p in work.iterdir()]}")
    print(f"Cluster file: {tsv}")
    return tsv

# ============================================================================
# STEP 3: ONE GROUP PER PROTEIN
# ============================================================================

def build_groups(clusters, report, unchecked):
    proteins = sorted(report.loc[report['available'], 'uniprot_id'])
    pdb = report[report['source'] == 'pdb']
    own = {u: parse_chains(c) for u, c in zip(pdb['uniprot_id'], pdb['chains'])
           if u not in unchecked}

    parsed = clusters['mem'].map(split_name)
    clusters['uid'] = parsed.str[0]
    clusters['chain'] = parsed.str[1]

    def is_own(uid, chain):
        if uid is None:
            return False
        if uid not in own or chain is None:   # AlphaFold, unchecked file, or single chain
            return True
        return chain in own[uid]

    clusters['own'] = [is_own(u, c) for u, c in zip(clusters['uid'], clusters['chain'])]
    own_rows = clusters[clusters['own'] & clusters['uid'].isin(proteins)]

    in_output = set(clusters['uid'].dropna())
    not_in_output = sorted(set(proteins) - in_output)
    no_own = sorted((set(proteins) & in_output) - set(own_rows['uid']))

    if CONFIG['no_own_chain'] == 'all_chains':
        voters = pd.concat([own_rows, clusters[clusters['uid'].isin(no_own)]])
    else:
        voters = own_rows

    votes = (voters.groupby(['uid', 'rep']).size().reset_index(name='n')
             .sort_values(['uid', 'n', 'rep'], ascending=[True, False, True]))
    winner = votes.groupby('uid').head(1).set_index('uid')['rep']
    top = votes.groupby('uid')['n'].transform('max')
    n_top = votes[votes['n'] == top].groupby('uid').size()
    tied = set(n_top[n_top > 1].index)

    gid = {r: f"grp_{i:04d}" for i, r in enumerate(sorted(set(winner)))}
    mapping = pd.DataFrame({
        'uniprot_id': proteins,
        'group_id': [gid[winner[p]] if p in winner else f"single_{p}" for p in proteins],
        'representative': [winner.get(p, p) for p in proteins],
    })

    # ---- per-protein diagnostics ----
    ranges = {u: chain_ranges(c) for u, c in zip(pdb['uniprot_id'], pdb['chains'])}
    diag = []
    for p, g in own_rows.groupby('uid'):
        n_clu = g['rep'].nunique()
        kind = ''
        if n_clu > 1:
            if g['mem'].str.contains('MODEL').any():
                kind = 'nmr_models'
            elif len({ranges.get(p, {}).get(c) for c in g['chain'] if c}) > 1:
                kind = 'different_pieces'
            else:
                kind = 'copies_same_part'
        diag.append({'uniprot_id': p, 'n_own_chains': len(g),
                     'n_own_clusters': n_clu, 'split_kind': kind})
    diag = pd.DataFrame(diag, columns=['uniprot_id', 'n_own_chains',
                                       'n_own_clusters', 'split_kind'])
    diag = mapping.merge(diag, on='uniprot_id', how='left')
    diag['tie'] = diag['uniprot_id'].isin(tied)
    diag['no_own_chain'] = diag['uniprot_id'].isin(no_own)
    diag['not_in_foldseek_output'] = diag['uniprot_id'].isin(not_in_output)
    diag['file_unchecked'] = diag['uniprot_id'].isin(unchecked)

    # Own chain shared with another protein in the list (same file, same chain)
    shared_chain = (own_rows[own_rows['chain'].notna()]
                    .assign(fileid=lambda d: d['uid'].map(
                        dict(zip(report['uniprot_id'], report['structure_id']))))
                    .drop_duplicates(['fileid', 'chain', 'uid'])
                    .groupby(['fileid', 'chain'])['uid'].apply(sorted))
    partners = {}
    for uids in shared_chain[shared_chain.map(len) > 1]:
        for u in uids:
            partners.setdefault(u, set()).update(set(uids) - {u})
    diag['shares_own_chain_with'] = diag['uniprot_id'].map(
        lambda u: ';'.join(sorted(partners.get(u, []))))

    # Split proteins: does a losing cluster hold other proteins from a different group?
    grp = dict(zip(mapping['uniprot_id'], mapping['group_id']))
    rep_members = own_rows.groupby('rep')['uid'].apply(set)
    cross = {}
    for p in diag.loc[diag['n_own_clusters'] > 1, 'uniprot_id']:
        losing = set(own_rows.loc[own_rows['uid'] == p, 'rep']) - {winner[p]}
        others = set().union(*(rep_members.get(r, set()) for r in losing)) - {p}
        cross[p] = sorted(o for o in others if grp.get(o) != grp[p])
    diag['other_group_links'] = diag['uniprot_id'].map(lambda u: len(cross.get(u, [])))

    return mapping, diag, own_rows, no_own, not_in_output

# ============================================================================
# STEP 4: COUNTS
# ============================================================================

def summarise(mapping, diag, own_rows, clusters, report, no_own, not_in_output):
    print()
    print("=" * 60)
    print("CHAINS")
    print(f"  Chain rows in Foldseek output:          {len(clusters)}")
    print(f"  Foldseek clusters:                      {clusters['rep'].nunique()}")
    print(f"  Rows kept as own chains:                {len(own_rows)}")
    print(f"  Proteins not in Foldseek output:        {len(not_in_output)}  {not_in_output[:10]}")
    print(f"  Proteins with no own chain found:       {len(no_own)}  {no_own[:10]}"
          f"  -> {CONFIG['no_own_chain']}")
    print(f"  Proteins sharing an own chain with another protein "
          f"(always grouped together): {(diag['shares_own_chain_with'] != '').sum()}")

    print()
    print("VOTING")
    split = diag[diag['n_own_clusters'] > 1]
    print(f"  Proteins with own chains in >1 cluster: {len(split)}")
    print(f"  Ties settled alphabetically:            {diag['tie'].sum()}")
    if len(split):
        t = pd.crosstab(split['split_kind'], split['tie'])
        t.columns = ['clear majority' if not c else 'tie' for c in t.columns]
        print(t.to_string())
    risky = diag[diag['other_group_links'] > 0]
    print(f"  Split proteins whose other cluster(s) hold proteins "
          f"in a different group: {len(risky)}")

    sizes = mapping['group_id'].value_counts()
    print()
    print("GROUPS (as in Table 9)")
    print(f"  Proteins with a structure:              {len(mapping)}")
    print(f"  Structural groups:                      {len(sizes)}")
    print(f"  Singletons:                             {(sizes == 1).sum()}")
    print(f"  Groups of 2-5 proteins:                 {((sizes >= 2) & (sizes <= 5)).sum()}")
    print(f"  Groups of 6-20 proteins:                {((sizes >= 6) & (sizes <= 20)).sum()}")
    print(f"  Groups of more than 20 proteins:        {(sizes > 20).sum()}")
    print(f"  Largest group:                          {sizes.max()}  "
          f"(representative {mapping.loc[mapping['group_id'] == sizes.index[0], 'representative'].iloc[0]})")

    # Same statistic as section 3.1 of the supplementary material
    m = mapping.merge(report[['uniprot_id', 'source', 'structure_id']], on='uniprot_id')
    m = m[m['group_id'].map(sizes) >= 2]
    pdbm = m[m['source'] == 'pdb']
    shares = (pdbm.groupby(['group_id', 'structure_id'])['uniprot_id'].transform('size') > 1).sum()
    one_entry = m.groupby('group_id').apply(
        lambda d: (d['source'] == 'pdb').all() and d['structure_id'].nunique() == 1).sum()
    print()
    print("SHARED PDB ENTRIES WITHIN GROUPS")
    print(f"  Proteins in groups of 2+:               {len(m)}")
    print(f"  ...sharing a PDB entry with a member:   {shares} ({100 * shares / len(m):.1f}%)")
    print(f"  Groups of 2+ from a single entry:       {one_entry} of {m['group_id'].nunique()}")
    print("=" * 60)


def trace(mapping, diag, own_rows):
    sizes = mapping['group_id'].value_counts()
    print("\nProteins of interest:")
    for uid in CONFIG['trace_ids']:
        row = diag[diag['uniprot_id'] == uid]
        if row.empty:
            print(f"  {uid}: not in output")
            continue
        row = row.iloc[0]
        chains = own_rows.loc[own_rows['uid'] == uid, ['mem', 'rep']]
        print(f"  {uid}: {row['group_id']} (size {sizes[row['group_id']]}), "
              f"representative {row['representative']}, tie={row['tie']}")
        for mem, rep in chains.itertuples(index=False):
            print(f"      own chain {mem:<20} -> cluster {rep}")

# ============================================================================
# MAIN
# ============================================================================

# %%
report = pd.read_csv(CONFIG['coverage_report'])
report['available'] = report['available'].astype(bool)

print("--- Step 1: checking structure files ---")
unchecked = check_files(report)

# %%
print("\n--- Step 2: Foldseek ---")
tsv = run_foldseek()
clusters = pd.read_csv(tsv, sep='\t', header=None, names=['rep', 'mem'])

# %%
print("\n--- Step 3: one group per protein (own chains only) ---")
mapping, diag, own_rows, no_own, not_in_output = build_groups(clusters, report, unchecked)
mapping.to_csv(CONFIG['output_group_mapping'], index=False)
diag.to_csv(CONFIG['output_diagnostics'], index=False)
print(f"Saved: {CONFIG['output_group_mapping']}")
print(f"Saved: {CONFIG['output_diagnostics']}")

# %%
summarise(mapping, diag, own_rows, clusters, report, no_own, not_in_output)
trace(mapping, diag, own_rows)