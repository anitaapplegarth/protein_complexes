# %% [markdown]
# # Explore molecule sets ([A,B,C] entries) and the effect of the cleaning
#
# Reproduces every figure in the "Complex Portal cleaning: decisions log" slides.
#
# 1. Which complexes contain sets, and how many versions each makes when split
# 2. Whether any split version already exists as its own complex
# 3. Variants the curators already record (names containing "variant")
# 4. Partly known complexes (some counts known, some 0), before and after splitting
# 5. Which V-ATPase complexes have unknown counts
# 6. Stoichiometry coverage: old cleaning vs new cleaning
# 7. Complexes per protein (degree): old cleaning vs new cleaning
# 8. The newer Complex Portal file vs the one in use

# %% Config
INPUT_TSV = '../../../data/complexes/cp_9606_0825.tsv'                # file in use
INPUT_TSV_NEW = '../../../data/complexes/cp_9606_1126.tsv'            # newer release (tab-separated)
LOOKUP_CSV = '../../../data/lookup_tables/cp/stoich_protein.csv'      # new cleaning output
OLD_LOOKUP_CSV = '../../../data/lookup_tables/cp_old/stoich_protein.csv'  # old cleaning output

VATPASE = ['CPX-2470', 'CPX-6904', 'CPX-6905', 'CPX-6912']
NAMED_PROTEINS = {   # UniProt ID -> short note shown beside it in section 7
    'P0DP23': 'calmodulin', 'Q08209': 'calcineurin', 'P53355': 'CPX-102',
    'P62877': 'most complexes before split', 'P46776': '60S ribosome',
    'P27449': 'V-ATPase', 'O15342': 'V-ATPase',
}

# %% Imports
import itertools
import re

import pandas as pd

pd.set_option('display.width', 200, 'display.max_colwidth', 60)

# %% Helpers
def parse(participants):
    """'A(1)|[B,C](2)' -> [('A', 1), ('[B,C]', 2)]"""
    out = []
    for p in participants.split('|'):
        m = re.match(r'^(.+)\((\d+)\)$', p.strip())
        out.append((m.group(1), int(m.group(2))))
    return out


def signature(parts):
    """Set of (base protein ID, summed stoichiometry), matching the cleaning script."""
    counts = {}
    for pid, n in parts:
        base = pid.split('-')[0]
        counts[base] = counts.get(base, 0) + n
    return frozenset(counts.items())


def versions(parts):
    """Every combination when each set is replaced by one of its members."""
    sets = [(p.strip('[]').split(','), n) for p, n in parts if p.startswith('[')]
    fixed = [(p, n) for p, n in parts if not p.startswith('[')]
    out = set()
    for choice in itertools.product(*[members for members, _ in sets]):
        out.add(signature(fixed + [(pid.strip(), n) for pid, (_, n) in zip(choice, sets)]))
    return out


def whole(parts):
    """Keep each complex whole: every set member listed as a member."""
    flat = []
    for p, n in parts:
        flat += [(m.strip(), n) for m in p.strip('[]').split(',')] if p.startswith('[') else [(p, n)]
    return signature(flat)


def partly_known_table(sigs):
    """Partly known complexes, grouped by share of members with unknown counts."""
    rows = []
    for sig in sigs:
        counts = [n for _, n in sig]
        unknown = sum(n == 0 for n in counts)
        if 0 < unknown < len(counts):
            rows.append({'members': len(counts), 'unknown': unknown})
    df = pd.DataFrame(rows)
    df['share'] = pd.cut(df['unknown'] / df['members'], [0, 0.1, 0.25, 0.5, 1],
                         labels=['under 10%', '10-25%', '25-50%', 'over 50%'])
    print(f"  partly known complexes: {len(df)}")
    print(df['share'].value_counts().sort_index().to_string())
    one = df['unknown'] == 1
    print(f"  one unknown member: {one.sum()}   (of these, 5+ members: {(one & (df['members'] >= 5)).sum()})")


# %% Load
raw = pd.read_csv(INPUT_TSV, sep='\t').rename(columns={'#Complex ac': 'ComplexId'})
raw['Parts'] = raw['Expanded participant list'].apply(parse)
has_set = raw['Expanded participant list'].str.contains(r'\[')
print(f"Complexes: {len(raw)}   with at least one set: {has_set.sum()}")

# %% 1 and 2. Versions per set complex, and overlap with existing complexes
existing = {signature(p) for p in raw.loc[~has_set, 'Parts']}

rows = []
for _, r in raw[has_set].iterrows():
    v = versions(r['Parts'])
    rows.append({
        'ComplexId': r['ComplexId'],
        'Name': r['Recommended name'],
        'NumSets': sum(p.startswith('[') for p, _ in r['Parts']),
        'NumVersions': len(v),
        'AlreadyExist': len(v & existing),
    })
sets_df = pd.DataFrame(rows)
print(sets_df.to_string(index=False))

sets_df['Group'] = pd.cut(sets_df['NumSets'], [0, 1, 3, 99], labels=['1 set', '2-3 sets', '6 sets'])
print(sets_df.groupby('Group', observed=True).agg(
    Complexes=('ComplexId', 'size'),
    Versions=('NumVersions', 'sum'),
    AlreadyExist=('AlreadyExist', 'sum'),
))
print(f"Total versions when all are split: {sets_df['NumVersions'].sum()}")

# %% 3. Variants the curators already record
# Rough grouping: the name up to the first comma, so
# 'Calcineurin-Calmodulin complex, alpha-R1 variant' -> 'Calcineurin-Calmodulin complex'.
def variant_families(names):
    is_variant = names.str.contains('variant', case=False)
    family = names[is_variant].str.split(',').str[0].str.strip()
    return is_variant, family.value_counts()


is_variant, families = variant_families(raw['Recommended name'])
print(f"Complexes with 'variant' in name: {is_variant.sum()} ({is_variant.mean() * 100:.0f}%)")
print(f"Families: {len(families)}")
print(pd.cut(families, [0, 1, 3, 9, 10_000], labels=['1', '2-3', '4-9', '10+'])
      .value_counts().sort_index().rename('families').to_string())
print(f"Complexes in families of 10+: {families[families >= 10].sum()}")
print(f"\nLargest families:\n{families.head(15).to_string()}")

# %% 4. Partly known complexes, before and after splitting sets
print("Sets kept whole (every set member listed):")
partly_known_table(raw['Parts'].apply(whole))

print("\nAll sets split:")
partly_known_table([v for parts in raw['Parts'] for v in versions(parts)])

# %% 5. V-ATPase: which complexes have unknown counts
for cid in VATPASE:
    parts = raw.loc[raw['ComplexId'] == cid, 'Parts'].iloc[0]
    unknown = [p for p, n in parts if n == 0]
    print(f"{cid}: {len(parts)} entries, unknown: {unknown if unknown else 'none'}")

# %% 6. Stoichiometry coverage: old vs new cleaning
old = pd.read_csv(OLD_LOOKUP_CSV)
new = pd.read_csv(LOOKUP_CSV)


def coverage(df, label):
    per_complex = df.groupby('ComplexId')['Stoichiometry']
    per_protein = df.groupby('ProteinId')['Stoichiometry'].max() > 0
    print(f"{label}: complexes {df['ComplexId'].nunique()}, "
          f"all known {(per_complex.min() > 0).sum()} ({(per_complex.min() > 0).mean():.1%}) | "
          f"proteins {len(per_protein)}, with a known count {per_protein.sum()} ({per_protein.mean():.1%}) | "
          f"rows known {(df['Stoichiometry'] > 0).mean():.1%}")


coverage(old, 'Old cleaning')
coverage(new, 'New cleaning')

# %% 7. Complexes per protein: old vs new cleaning
degree = pd.DataFrame({
    'old': old.groupby('ProteinId').size(),
    'new': new.groupby('ProteinId').size(),
}).fillna(0).astype(int)
degree['change'] = degree['new'] - degree['old']

print(f"New: median {degree['new'].median():.0f}, 90th pct {degree['new'].quantile(0.9):.0f}, "
      f"99th pct {degree['new'].quantile(0.99):.0f}, max {degree['new'].max()} ({degree['new'].idxmax()})")
print(f"Proteins whose count changed: {(degree['change'] != 0).sum()}")
print(f"Proteins in more complexes than P62877 ({degree.loc['P62877', 'new']}): "
      f"{(degree['new'] > degree.loc['P62877', 'new']).sum()}")

named = degree.loc[degree.index.intersection(list(NAMED_PROTEINS))]
named.index = [f'{pid} ({NAMED_PROTEINS[pid]})' for pid in named.index]
print(f"\n{named.to_string()}")
print(f"\nLargest increases:\n{degree.sort_values('change', ascending=False).head(15).to_string()}")

# %% 8. Newer Complex Portal file vs the one in use
raw_new = pd.read_csv(INPUT_TSV_NEW, sep='\t').rename(columns={'#Complex ac': 'ComplexId'})
a = raw.set_index('ComplexId')['Expanded participant list']
b = raw_new.set_index('ComplexId')['Expanded participant list']
both = a.index.intersection(b.index)
print(f"Complexes: {len(a)} -> {len(b)}   new {len(b.index.difference(a.index))}, "
      f"removed {len(a.index.difference(b.index))}, make-up changed {(a[both] != b[both]).sum()}")

new_has_set = b.str.contains(r'\[')
print(f"Complexes with sets: {has_set.sum()} -> {new_has_set.sum()} "
      f"(same IDs: {set(a[a.str.contains(r'\[')].index) == set(b[new_has_set].index)})")

is_variant_new, families_new = variant_families(raw_new['Recommended name'])
print(f"'variant' complexes: {is_variant.sum()} -> {is_variant_new.sum()}   "
      f"families: {len(families)} -> {len(families_new)}")
print(f"New families: {sorted(set(families_new.index) - set(families.index))}")