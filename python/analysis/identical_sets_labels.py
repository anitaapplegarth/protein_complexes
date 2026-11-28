"""
Identical-feature sets per tier, with labels.

For each tier (pairwise, hypergraph, hb-graph), proteins with exactly the same
feature values form one set. Each set of 2 or more proteins is classed as:
  all positive  -- every member has the positive label
  all negative  -- every member has the negative label
  mixed         -- both labels present

'Minority proteins in mixed sets' counts, for each mixed set, the members on
the smaller side (e.g. 3 in a set of 7 E and 3 N). Every member of a set gets
the same score, so these proteins can never be ranked correctly, whatever the
model. It is the part of the data each tier's features cannot resolve.

Labels and population come from split 1 of the splits file (labels are the
same in every split).
"""

from pathlib import Path

import pandas as pd

# ============================================================================
# CONFIGURATION
# ============================================================================

CP = Path('/home/reub0580/github/protein_complexes/data/lookup_tables/cp')

CONFIG = {
    'splits':   CP / 'ess_protein_splits_ownchains.csv',
    'positive': 'Essential',          # 'Essential' | 'Drug_target'
    'features': [CP / 'hypergraph_features.csv', CP / 'pairwise_features.csv'],
}

PAIRWISE = ['pair_Degree', 'pair_LocalClustCoeff', 'pair_TriangleCount', 'pair_AvgNeighborDegree']
HYPERGRAPH = ['base_Degree', 'base_LocalClustCoeff', 'base_TriangleCount',
              'base_UniquePartners', 'base_AvgNeighbourDegree',
              'protein_RangeUniqueRatio', 'protein_MedComplexNodes', 'protein_RangeComplexNodes']
STOICH = ['stoich_Recorded', 'stoich_WeightedTriangles', 'stoich_AvgNeighbourDegreeStoich',
          'stoich_RangeComplexSize', 'stoich_MedComplexSize', 'stoich_MedianRatio',
          'stoich_RangeRatio']
TIERS = {'pairwise': PAIRWISE, 'hypergraph': HYPERGRAPH, 'hb_graph': HYPERGRAPH + STOICH}

BINS = [(2, 2), (3, 3), (4, 5), (6, 10), (11, 20), (21, 50), (51, 10**6)]
BIN_LABELS = ['2', '3', '4-5', '6-10', '11-20', '21-50', '51+']

# ============================================================================
# LOAD
# ============================================================================

f1, f2 = (pd.read_csv(p) for p in CONFIG['features'])
feats = f1.merge(f2, on='ProteinId')
all_cols = PAIRWISE + HYPERGRAPH + STOICH
feats[all_cols] = feats[all_cols].fillna(0)          # as in the sweep

sp = pd.read_csv(CONFIG['splits'])
pop = sp.loc[(sp['split_index'] == 1) & sp['label_mask'], ['UniProt_AC', 'protein_label']]
f = feats.merge(pop, left_on='ProteinId', right_on='UniProt_AC')
f['pos'] = (f['protein_label'] == CONFIG['positive']).astype(int)

print(f"Splits file: {CONFIG['splits'].name}")
print(f"Proteins: {len(f)}   positive ({CONFIG['positive']}): {f['pos'].sum()}  "
      f"({100 * f['pos'].mean():.1f}%)\n")

# ============================================================================
# COUNT
# ============================================================================

summary, mixed_sets, mixed_prots = {}, {}, {}
for tier, cols in TIERS.items():
    s = f.groupby(cols)['pos'].agg(n='size', n_pos='sum').reset_index(drop=True)
    s['n_neg'] = s['n'] - s['n_pos']
    shared = s[s['n'] > 1]
    all_pos = shared[shared['n_neg'] == 0]
    all_neg = shared[shared['n_pos'] == 0]
    mixed = shared[(shared['n_pos'] > 0) & (shared['n_neg'] > 0)]
    minority = mixed[['n_pos', 'n_neg']].min(axis=1)

    summary[tier] = {
        'distinct vectors':              len(s),
        'unique proteins':               int((s['n'] == 1).sum()),
        'shared sets':                   len(shared),
        '  all positive (sets)':         len(all_pos),
        '  all negative (sets)':         len(all_neg),
        '  mixed (sets)':                len(mixed),
        'proteins in all-positive sets': int(all_pos['n'].sum()),
        'proteins in all-negative sets': int(all_neg['n'].sum()),
        'proteins in mixed sets':        int(mixed['n'].sum()),
        '  positives in mixed sets':     int(mixed['n_pos'].sum()),
        'minority proteins in mixed sets': int(minority.sum()),
    }
    mixed_sets[tier] = [int(((mixed['n'] >= lo) & (mixed['n'] <= hi)).sum()) for lo, hi in BINS]
    mixed_prots[tier] = [int(mixed.loc[(mixed['n'] >= lo) & (mixed['n'] <= hi), 'n'].sum())
                         for lo, hi in BINS]

# ============================================================================
# PRINT
# ============================================================================

print(pd.DataFrame(summary).to_string())
print("\nMixed sets, by set size")
print(pd.DataFrame(mixed_sets, index=BIN_LABELS).to_string())
print("\nProteins in mixed sets, by set size")
print(pd.DataFrame(mixed_prots, index=BIN_LABELS).to_string())