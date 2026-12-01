# %% [markdown]
# # Essentiality labels for the Complex Portal protein set
#
# Input:  cp/master_protein_list.csv (from cp_clean.py) and two files downloaded by hand:
#           gene_essentiality/CRISPRGeneEffect.csv    DepMap CRISPR gene effect scores
#                                                    (cell lines x genes; columns 'SYMBOL (EntrezID)')
#           gene_essentiality/OGEE_CSEGs_CEGs.txt    OGEE core (CEGs) and cancer-specific (CSEGs)
#                                                    essential genes, with NCBI (Entrez) gene IDs
#           gene_essentiality/HUMAN_9606_idmapping_selected.tab.gz
#                                                    UniProt ID mapping for human, from
#             https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/idmapping/by_organism/
#         DepMap release and download date: 25q3 The file itself does not record them.
#         UniProt release and download date: 2026_04 (see relnotes.txt in current_release).
#         OGEE version: 3.09 (read from the file's first line).
#
# Matching is by Entrez gene ID, not by gene symbol, so renamed genes (e.g. VARS -> VARS1)
# still match. Each UniProt ID is mapped to its Entrez gene ID(s) with the UniProt file, so
# no web service is used and the result is fixed by the downloaded files.
#
# Steps:
#   1. Map master-list UniProt IDs to Entrez gene IDs (UniProt ID mapping file).
#   2. DepMap: a gene is core essential (CEG) if its score is below ESSENTIAL_SCORE in at
#      least PERCENT_LIMIT % of the cell lines it was tested in.
#   3. OGEE: CEGs and CSEGs, by Entrez ID (by symbol for the few rows with no Entrez ID).
#   4. Gene category (same decision table as protein_essentiality.ipynb):
#        Core           CEG in DepMap or CEGs in OGEE
#        Cancer         CSEGs in OGEE and not Core
#        Non-essential  in DepMap, not Core, not in OGEE
#        No data        in neither source
#   5. Protein category: the highest category of its genes (Core > Cancer > Non-essential).
#      target = 1 for Core, 0 for Cancer and Non-essential, empty for No data.
#   6. Optional: compare with the old lookup table (lu_essentiality_protein.csv).
#
# Output:
#   cp/essentiality.csv   ProteinId, target, category

# %% Config
MASTER_PROTEIN_LIST = '../../data/lookup_tables/cp/master_protein_list.csv'
DEPMAP_CSV = '../../data/gene_essentiality/CRISPRGeneEffect.csv'
OGEE_TXT = '../../data/gene_essentiality/OGEE_CSEGs_CEGs.txt'
UNIPROT_IDMAPPING = '../../data/gene_essentiality/HUMAN_9606_idmapping_selected.tab.gz'
OUTPUT_DIR = '../../data/lookup_tables/cp'

# Old genome-wide table, for the comparison in step 6; set to None to skip
OLD_LOOKUP = '../../data/lookup_tables/lu_essentiality_protein.csv'

ESSENTIAL_SCORE = -0.5     # DepMap gene effect below this counts as essential in a cell line
PERCENT_LIMIT = 80         # ... in at least this % of tested cell lines -> CEG

# %% Imports
from pathlib import Path

import pandas as pd

output_path = Path(OUTPUT_DIR) / 'essentiality.csv'
RANK = {'No data': 0, 'Non-essential': 1, 'Cancer': 2, 'Core': 3}

proteins = pd.read_csv(MASTER_PROTEIN_LIST)['ProteinId'].dropna().drop_duplicates()
print(f"Master protein list: {len(proteins)} proteins")

# %% 1. UniProt -> Entrez gene IDs (UniProt ID mapping file)
# Tab-separated, no header; column 1 is the UniProt accession, column 3 the Entrez
# gene ID(s), several separated by '; '
idmap = pd.read_csv(UNIPROT_IDMAPPING, sep='\t', header=None, usecols=[0, 2],
                    names=['ProteinId', 'entrez'], dtype=str)
idmap = idmap[idmap['ProteinId'].isin(set(proteins))]
print(f"UniProt ID mapping: {len(idmap)} of {len(proteins)} master-list IDs found")

prot_gene = idmap.dropna(subset=['entrez']).copy()
prot_gene['entrez'] = prot_gene['entrez'].str.split(';')
prot_gene = prot_gene.explode('entrez')
prot_gene['entrez'] = prot_gene['entrez'].str.strip()
prot_gene = prot_gene[prot_gene['entrez'] != ''].drop_duplicates(['ProteinId', 'entrez'])

not_found = sorted(set(proteins) - set(idmap['ProteinId']))
if not_found:
    print(f"  not in the file (e.g. merged or retired accessions): {len(not_found)}")
    print('    ' + ' '.join(not_found))

n_genes = prot_gene.groupby('ProteinId')['entrez'].nunique()
print(f"  proteins with a gene: {len(n_genes)}, with no gene: {len(proteins) - len(n_genes)}, "
      f"with more than one gene: {(n_genes > 1).sum()}")

# %% 2. DepMap core essential genes
depmap = pd.read_csv(DEPMAP_CSV, index_col=0)
ids = depmap.columns.str.extract(r'^(?P<symbol>.+) \((?P<entrez>\d+)\)$')
assert ids.notna().all().all(), "Some DepMap columns are not in the 'SYMBOL (EntrezID)' format"

below = (depmap < ESSENTIAL_SCORE).sum()
tested = depmap.notna().sum()
dep = pd.DataFrame({
    'entrez': ids['entrez'].values,
    'symbol': ids['symbol'].values,
    'pct_essential': (100 * below / tested).values,
})
dep['depmap_ceg'] = dep['pct_essential'] >= PERCENT_LIMIT

# The notebook divided by all cell lines, so untested lines counted as 'not essential'
old_ceg = (100 * below / len(depmap)).values > PERCENT_LIMIT
print(f"\nDepMap: {depmap.shape[0]} cell lines, {len(dep)} genes, {dep['depmap_ceg'].sum()} CEG")
print(f"  genes whose class changes by counting tested lines only: {(old_ceg != dep['depmap_ceg']).sum()}")

# %% 3. OGEE
with open(OGEE_TXT) as f:
    print(f"\nOGEE file: {f.readline().strip()}")
ogee = pd.read_csv(OGEE_TXT, sep='\t', skiprows=11, dtype=str)
print(f"  rows: {len(ogee)}  {ogee['essentiality'].value_counts().to_dict()}")

# A few rows list two Entrez IDs ('84939; 3662'); a few have none and are matched by symbol
ogee['entrez'] = ogee['ncbi_id'].str.split(';')
ogee = ogee.explode('entrez')
ogee['entrez'] = ogee['entrez'].str.strip()

no_id = ogee['entrez'].isna()
symbol_to_entrez = dict(zip(dep['symbol'], dep['entrez']))
ogee.loc[no_id, 'entrez'] = ogee.loc[no_id, 'gene'].map(symbol_to_entrez)
print(f"  rows with no Entrez ID: {no_id.sum()} (matched by symbol: "
      f"{ogee.loc[no_id, 'entrez'].notna().sum()})")
ogee = ogee.dropna(subset=['entrez'])

# One class per gene; CEGs wins if a gene appears twice
ogee['ogee'] = ogee['essentiality']
ogee = ogee.sort_values('ogee').drop_duplicates('entrez')[['entrez', 'ogee']]

# %% 4. Gene categories
genes = pd.merge(dep[['entrez', 'depmap_ceg']], ogee, on='entrez', how='outer')
in_depmap = genes['depmap_ceg'].notna()
is_ceg = genes['depmap_ceg'].fillna(False).astype(bool)

genes['category'] = 'No data'
genes.loc[in_depmap, 'category'] = 'Non-essential'
genes.loc[genes['ogee'] == 'CSEGs', 'category'] = 'Cancer'
genes.loc[is_ceg | (genes['ogee'] == 'CEGs'), 'category'] = 'Core'

# Guard against an Entrez ID appearing twice (e.g. twice in DepMap): keep its highest category
n_dup = genes['entrez'].duplicated().sum()
if n_dup:
    print(f"  WARNING: {n_dup} repeated Entrez IDs; keeping the highest category for each")
    genes = (genes.assign(rank=genes['category'].map(RANK))
             .sort_values('rank', ascending=False).drop_duplicates('entrez').drop(columns='rank'))

print("\nGenes by source (DepMap CEG, OGEE class):")
print(genes.assign(depmap=genes['depmap_ceg'].map({True: 'CEG', False: 'NON'}))
      .groupby(['depmap', 'ogee', 'category'], dropna=False).size().to_string())

# %% 5. Protein categories and labels
pg = prot_gene.merge(genes[['entrez', 'category']], on='entrez', how='left')
pg['symbol'] = pg['entrez'].map(dict(zip(dep['entrez'], dep['symbol']))).fillna('Entrez ' + pg['entrez'])
pg['category'] = pg['category'].fillna('No data')
pg['rank'] = pg['category'].map(RANK)

best = pg.groupby('ProteinId')['rank'].max()
out = pd.DataFrame({'ProteinId': proteins.values})
out['rank'] = out['ProteinId'].map(best).fillna(0)
inv = {v: k for k, v in RANK.items()}
out['category'] = out['rank'].map(inv)
out['target'] = out['category'].map({'Core': 1, 'Cancer': 0, 'Non-essential': 0}).astype('Int64')
out = out[['ProteinId', 'target', 'category']]

print(f"\nProteins by category:\n{out['category'].value_counts().to_string()}")
k = int((out['target'] == 1).sum())
n = int(out['target'].notna().sum())
print(f"  n+ = {k}, n- = {n - k}  ({100 * k / n:.1f}% positive); no data: {len(out) - n}")

mixed = pg.groupby('ProteinId')['category'].nunique()
mixed = mixed[mixed > 1].index
if len(mixed):
    print(f"\nProteins whose genes disagree ({len(mixed)}); the highest category is used:")
    for p, g in pg[pg['ProteinId'].isin(mixed)].groupby('ProteinId'):
        print(f"  {p}: " + ', '.join(f"{s} {c}" for s, c in zip(g['symbol'], g['category'])))

print(f"\nProteins with no data:\n  " + ' '.join(out.loc[out['category'] == 'No data', 'ProteinId']))

# %% 6. Compare with the old lookup table
if OLD_LOOKUP:
    old = pd.read_csv(OLD_LOOKUP).rename(columns={'Protein': 'ProteinId', 'essential_category': 'old'})
    cmp = out.merge(old[['ProteinId', 'old']], on='ProteinId', how='left')
    cmp['old'] = cmp['old'].fillna('Not in old table')
    print("\nOld category (rows) against new category (columns):")
    print(pd.crosstab(cmp['old'], cmp['category']).to_string())
    old_t = cmp['old'].map({'Core': 1, 'Cancer': 0, 'Non-essential': 0})
    changed = cmp[(old_t != cmp['target'].astype('float')) & old_t.notna() & cmp['target'].notna()]
    print(f"\nLabel changed (old table to new): {len(changed)}")
    for _, r in changed.iterrows():
        print(f"  {r['ProteinId']}: {r['old']} -> {r['category']}")

# %% Write output
output_path.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(output_path, index=False)
print(f"\nWrote {len(out)} proteins to {output_path}")