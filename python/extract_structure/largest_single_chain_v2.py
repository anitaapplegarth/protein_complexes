# %%
"""
How many v2 PDB proteins are affected by measuring coverage on the largest
single chain instead of all chains combined? Reads the v2 reports only.
"""
import re
import pandas as pd

# ============================================================================
# CONFIGURATION
# ============================================================================
OUT = '../../data/lookup_tables/cp_v2/'
CONFIG = {
    'coverage_report': OUT + 'structure_coverage_report.csv',
    'trim_report':     OUT + 'trim_report.csv',
    'min_coverage':    0.5,
    'output':          OUT + 'single_chain_coverage_check.csv',
}

# ============================================================================
def chain_residues(chains):
    """'A=1-300, B=301-600' -> {'A': {1..300}, 'B': {301..600}}"""
    out = {}
    for seg in str(chains or '').split(','):
        ids, _, rng = seg.partition('=')
        res = set()
        for a, b in re.findall(r'(\d+)-(\d+)', rng):
            res.update(range(int(a), int(b) + 1))
        for c in ids.split('/'):
            if c.strip():
                out.setdefault(c.strip(), set()).update(res)
    return out

# %%
rep = pd.read_csv(CONFIG['coverage_report'])
pdb = rep[rep['source'] == 'pdb'].copy()

rows = []
for r in pdb.itertuples(index=False):
    per_chain = chain_residues(r.chains)
    if not per_chain or pd.isna(r.protein_length):
        continue
    largest = max(len(s) for s in per_chain.values())
    combined = len(set().union(*per_chain.values()))
    rows.append({'uniprot_id': r.uniprot_id, 'structure_id': r.structure_id,
                 'chains': r.chains, 'protein_length': r.protein_length,
                 'coverage_combined': combined / r.protein_length,
                 'coverage_largest_chain': largest / r.protein_length,
                 'reason': r.reason})
df = pd.DataFrame(rows)

trim = pd.read_csv(CONFIG['trim_report'])[['uniprot_id', 'residues_kept']]
df = df.merge(trim, on='uniprot_id', how='left')
df['coverage_after_trim'] = df['residues_kept'] / df['protein_length']

t = CONFIG['min_coverage']
split = df[df['coverage_largest_chain'] < df['coverage_combined'] - 1e-9]
crosses = split[(split['coverage_combined'] >= t) & (split['coverage_largest_chain'] < t)]

print(f"PDB proteins checked:                                  {len(df)}")
print(f"Protein split across chains in its entry:              {len(split)}")
print(f"  ...passed {t:.0%} combined but below {t:.0%} on one chain:  {len(crosses)}"
      "   <- would change PDB -> AlphaFold")
print(f"  ...below {t:.0%} after trimming (what Foldseek saw):     "
      f"{(split['coverage_after_trim'] < t).sum()}")
print()
cols = ['uniprot_id', 'structure_id', 'chains', 'protein_length',
        'coverage_combined', 'coverage_largest_chain', 'coverage_after_trim']
print(crosses[cols].round(2).to_string(index=False))

split.to_csv(CONFIG['output'], index=False)
print(f"\nSaved: {CONFIG['output']}")