# %% [markdown]
# # Clean Complex Portal data into a complex-protein-stoichiometry lookup table
#
# Input:  cp_9606_0825.tsv, the human complex file from the EMBL-EBI Complex Portal.
#
# Steps:
#   1. Expand molecule sets. A set such as [CALM1,CALM2,CALM3](1) means one position
#      that can be filled by any one of the listed proteins. Each complex with sets is
#      replaced by one variant per possible combination (e.g. CPX-102 -> CPX-102_v1,
#      _v2, _v3), matching how the Complex Portal records other paralogue variants.
#      Optionally, complexes listed in NO_EXPAND_SETS (empty by default) are kept
#      whole instead: every set member is a member, but stoichiometry is unknown.
#   2. Parse the expanded participant list into one row per complex-protein pair.
#      The expanded list already flattens subcomplexes into their proteins and
#      leaves out small molecules.
#   3. Clean protein IDs: collapse isoform and PRO_ chain suffixes to the base
#      UniProt accession.
#   4. Merge repeated complex-protein pairs created by step 3: chains of one protein
#      take the largest chain count; isoforms and other repeats are added.
#   5. Leave stoichiometry as given (0 = unknown). Partly known complexes are kept as
#      they are; the features script must leave them out of totals and shares.
#   6. Drop complexes with an identical set of (protein, stoichiometry), keeping the
#      one with the strongest evidence (then the lowest complex number).
#
# Outputs:
#   cp/stoich_protein.csv        ComplexId, ProteinId, Stoichiometry, Evidence
#                                Stoichiometry 0 means unknown (see step 5).
#                                A complex can be all known, partly known or all unknown.
#   cp/master_protein_list.csv   ProteinId (sorted, unique)

# %% Config
INPUT_TSV = '../../data/complexes/cp_9606_0825.tsv'
OUTPUT_LOOKUP = '../../data/lookup_tables/cp/stoich_protein.csv'
OUTPUT_PROTEINS = '../../data/lookup_tables/cp/master_protein_list.csv'

# Complexes whose molecule sets are NOT expanded into variants (kept whole, with all
# set members as members and stoichiometry unknown). Empty by default: every set is
# expanded, so each complex is a real combination of proteins. Keeping a complex whole
# would list alternative proteins together as if they co-occur.
# Note: expanding the four V-ATPase complexes (CPX-2470, CPX-6904, CPX-6905, CPX-6912)
# gives 96 variants each, so their subunits belong to up to ~384 complexes.
# To keep them whole: NO_EXPAND_SETS = ['CPX-2470', 'CPX-6904', 'CPX-6905', 'CPX-6912']
NO_EXPAND_SETS = []

# Evidence codes from strongest to weakest, used to choose which duplicate to keep.
# Experimental evidence first, then inference by orthology, paralogy, homology and
# background knowledge.
EVIDENCE_RANK = [
    'ECO:0000353',  # physical interaction evidence
    'ECO:0005543',  # experimental evidence from mixed species
    'ECO:0005544',  # inferred from orthology
    'ECO:0005546',  # inferred from paralogy
    'ECO:0005610',  # inferred from homology
    'ECO:0005547',  # inferred from background scientific knowledge
]

# %% Imports
import itertools
import re
from pathlib import Path

import pandas as pd

# %% Load
raw = pd.read_csv(INPUT_TSV, sep='\t')
raw = raw.rename(columns={'#Complex ac': 'ComplexId', 'Expanded participant list': 'Participants'})
raw['Evidence'] = raw['Evidence Code'].str[:11]
raw = raw[['ComplexId', 'Participants', 'Evidence']]

print(f"Complexes in raw file: {len(raw)}")
print(f"\nEvidence codes:\n{raw['Evidence'].value_counts()}")

unknown_codes = set(raw['Evidence']) - set(EVIDENCE_RANK)
assert not unknown_codes, f"Evidence codes missing from EVIDENCE_RANK: {unknown_codes}"

# %% 1. Expand molecule sets into variants
SET_PATTERN = re.compile(r'\[([^\]]+)\](\(\d+\))')


def expand_sets(participants):
    """'A(1)|[B,C](2)' -> ['A(1)|B(2)', 'A(1)|C(2)']"""
    sets = SET_PATTERN.findall(participants)
    template = SET_PATTERN.sub('{}', participants)
    options = [[member.strip() + count for member in members.split(',')] for members, count in sets]
    return [template.format(*choice) for choice in itertools.product(*options)]


has_set = raw['Participants'].str.contains(r'\[')
expand = has_set & ~raw['ComplexId'].isin(NO_EXPAND_SETS)
keep_whole = has_set & raw['ComplexId'].isin(NO_EXPAND_SETS)

variants = []
for _, row in raw[expand].iterrows():
    for i, participants in enumerate(expand_sets(row['Participants']), start=1):
        variants.append({'ComplexId': f"{row['ComplexId']}_v{i}",
                         'Participants': participants, 'Evidence': row['Evidence']})

# Complexes kept whole: every set member becomes a member (brackets removed).
whole = raw[keep_whole].copy()
whole['Participants'] = whole['Participants'].str.replace(
    SET_PATTERN, lambda m: '|'.join(p.strip() + m.group(2) for p in m.group(1).split(',')), regex=True)

raw = pd.concat([raw[~has_set], pd.DataFrame(variants), whole], ignore_index=True)
assert not raw['Participants'].str.contains(r'\[').any()

print(f"\nComplexes with molecule sets: {has_set.sum()}")
print(f"  expanded: {expand.sum()} complexes -> {len(variants)} variants")
print(f"  kept whole (stoichiometry unknown): {keep_whole.sum()}")
print(f"Complexes after expansion: {len(raw)}")

# %% 2. Parse participants into long format
long = raw.assign(Participant=raw['Participants'].str.split('|')).explode('Participant')
parts = long['Participant'].str.strip().str.extract(r'^(?P<ProteinId>.+)\((?P<Stoichiometry>\d+)\)$')
assert parts.notna().all().all(), "Some participants did not match the 'ID(n)' pattern"

long = pd.concat([long[['ComplexId', 'Evidence']], parts], axis=1)
long['Stoichiometry'] = long['Stoichiometry'].astype(int)

print(f"Parsed rows: {len(long)}")

# %% 3. Clean protein IDs
# Two kinds of suffix, both collapsed to the base UniProt ID (labels are per gene):
#   Isoforms (O60706-1): different versions of the protein made from the same gene.
#   Chains (P01308-PRO_0000015819): pieces cut from one protein that stay together,
#   e.g. insulin's A and B chains.
long['ProteinId'] = long['ProteinId'].str.strip()
long['Kind'] = 'plain'
long.loc[long['ProteinId'].str.contains('-'), 'Kind'] = 'isoform'
long.loc[long['ProteinId'].str.contains('-PRO_'), 'Kind'] = 'chain'

raw_ids = long[['ProteinId', 'Kind']].drop_duplicates()
print("Protein IDs with suffixes (unique IDs, and rows):")
for kind in ['isoform', 'chain']:
    print(f"  {kind}: {(raw_ids['Kind'] == kind).sum()} IDs, {(long['Kind'] == kind).sum()} rows")

long['ProteinId'] = long['ProteinId'].str.split('-').str[0]

assert (long['ProteinId'].str.len() <= 10).all(), "Unexpected protein ID format after cleaning"
print(f"Rows after cleaning IDs: {len(long)}")

# %% 4. Merge repeated complex-protein pairs
# Chains of the same protein: take the LARGEST chain count, not the total. Each copy
# of the protein gives one of each chain, so insulin A chain (1) + B chain (1) is one
# insulin, not two. Anything else (isoforms, plain IDs) is a separate molecule, so
# counts are added. Evidence is recorded per complex, so it is the same in every row.
n_before = len(long)
keys = ['ComplexId', 'ProteinId']
chains = long[long['Kind'] == 'chain'].groupby(keys, as_index=False).agg(
    Stoichiometry=('Stoichiometry', 'max'), Evidence=('Evidence', 'first'))
others = long[long['Kind'] != 'chain'][keys + ['Stoichiometry', 'Evidence']]
lookup = pd.concat([chains, others]).groupby(keys, as_index=False).agg(
    Stoichiometry=('Stoichiometry', 'sum'),
    Evidence=('Evidence', 'first'),
)
print(f"Rows merged: {n_before - len(lookup)}  (now {len(lookup)})")

# %% 5. Complexes kept whole have unknown stoichiometry
# Stoichiometry values are otherwise left exactly as the Complex Portal gives them
# (0 = unknown). Partly known complexes (some members known, some 0) are NOT changed
# here: the features script must leave them out of any total or share, because their
# totals are too small (e.g. VCP = 6, UBXN2B = 0 would give VCP a share of 6/6 = 1).
# Complexes kept whole (NO_EXPAND_SETS, empty by default) are set to 0, because we
# cannot say which set member fills each position.
lookup.loc[lookup['ComplexId'].isin(NO_EXPAND_SETS), 'Stoichiometry'] = 0

# %% 6. Drop complexes with identical composition
def sort_key(ids):
    """Numeric order: CPX-929 before CPX-1062, and CPX-102 before CPX-102_v1."""
    parts = ids.str.extract(r'CPX-(\d+)(?:_v(\d+))?').fillna(0).astype(int)
    return parts[0] * 10_000 + parts[1]


signatures = (
    lookup.groupby('ComplexId')[['ProteinId', 'Stoichiometry']]
    .apply(lambda g: frozenset(zip(g['ProteinId'], g['Stoichiometry'])))
    .rename('Signature')
    .reset_index()
)
evidence = lookup.drop_duplicates('ComplexId').set_index('ComplexId')['Evidence']
signatures['EvidenceRank'] = signatures['ComplexId'].map(evidence).map(EVIDENCE_RANK.index)
signatures['Order'] = sort_key(signatures['ComplexId'])

# Best evidence first, then lowest complex number; keep the first of each signature.
signatures = signatures.sort_values(['EvidenceRank', 'Order'])
signatures['KeptAs'] = signatures.groupby('Signature')['ComplexId'].transform('first')
dropped = signatures[signatures['ComplexId'] != signatures['KeptAs']].sort_values('Order')

print(f"Complexes dropped as duplicates: {len(dropped)}")
for _, row in dropped.iterrows():
    print(f"  {row['ComplexId']} duplicate of {row['KeptAs']}")

lookup = lookup[~lookup['ComplexId'].isin(dropped['ComplexId'])]

# %% Checks and summary
assert not lookup.duplicated(['ComplexId', 'ProteinId']).any()
per_complex = lookup.groupby('ComplexId')['Stoichiometry']

n_complexes = lookup['ComplexId'].nunique()
n_known = (per_complex.min() > 0).sum()
n_partly = ((per_complex.min() == 0) & (per_complex.max() > 0)).sum()
n_variants = lookup.loc[lookup['ComplexId'].str.contains('_v'), 'ComplexId'].nunique()
print(f"\nFinal rows: {len(lookup)}")
print(f"Complexes: {n_complexes}  (of which set variants: {n_variants})")
print(f"  stoichiometry all known: {n_known}, partly known: {n_partly}, "
      f"all unknown: {n_complexes - n_known - n_partly}")
print(f"Unique proteins: {lookup['ProteinId'].nunique()}")
print(f"\nStoichiometry value counts:\n{lookup['Stoichiometry'].value_counts().sort_index()}")

# %% Write outputs
for path in [OUTPUT_LOOKUP, OUTPUT_PROTEINS]:
    Path(path).parent.mkdir(parents=True, exist_ok=True)

lookup = lookup.assign(Order=sort_key(lookup['ComplexId']))
lookup = lookup.sort_values(['Order', 'ProteinId']).drop(columns='Order')
lookup.to_csv(OUTPUT_LOOKUP, columns=['ComplexId', 'ProteinId', 'Stoichiometry', 'Evidence'], index=False)
print(f"Wrote {len(lookup)} rows to {OUTPUT_LOOKUP}")

proteins = pd.DataFrame({'ProteinId': sorted(lookup['ProteinId'].unique())})
proteins.to_csv(OUTPUT_PROTEINS, index=False)
print(f"Wrote {len(proteins)} proteins to {OUTPUT_PROTEINS}")