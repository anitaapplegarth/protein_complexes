# %% [markdown]
# # Hypergraph and hb-graph node features (Complex Portal)
#
# Input: stoich_protein.csv from cp_clean (ComplexId, ProteinId, Stoichiometry, Evidence)
#        and master_protein_list.csv.
# Output: one row per protein with hypergraph (membership) and hb-graph
#         (stoichiometry) features.
#
# Hypergraph: nodes = proteins, hyperedges = complexes.
#
# Rules
# - Stoichiometry 0 means unknown. Counts are left exactly as given.
# - A complex is "fully known" when every member has a count > 0.
#   Stoichiometry features (stoich_*) use fully known complexes only.
#   A protein with no fully known complex gets NaN for these features.
# - stoich_MedOwnCount is the median of the protein's own count over every
#   complex where that count is known (> 0), fully known or not. It needs no
#   complex total. NaN if the protein has no known count anywhere.
# - stoich_Recorded is separate: 1 if the protein has a count > 0 in any
#   complex (fully known or not), else 0. It is used to check annotation bias.
# - Membership features (base_*, protein_*) use every complex.
# - No global features (component, centrality or subgroup features).

# %%
# ============================== CONFIG ==============================
from pathlib import Path

LOOKUP_DIR = Path("../../data/lookup_tables/cp")
STOICH_FILE = LOOKUP_DIR / "stoich_protein.csv"
MASTER_FILE = LOOKUP_DIR / "master_protein_list.csv"

OUTPUT_FILE = LOOKUP_DIR / "hypergraph_new_features.csv"

# Old features file for the comparison at the end (set to None to skip)
OLD_FEATURES_FILE = Path("../../data/lookup_tables/cp/hypergraph_features.csv")
# ====================================================================

# %%
import numpy as np
import pandas as pd
import xgi

# %% [markdown]
# ## 1. Load and check

# %%
df = pd.read_csv(STOICH_FILE)
master = pd.read_csv(MASTER_FILE)

print(f"Rows: {len(df):,}  Complexes: {df.ComplexId.nunique():,}  "
      f"Proteins: {df.ProteinId.nunique():,}")

assert df[["ComplexId", "ProteinId", "Stoichiometry"]].notna().all().all(), "missing values"
assert not df.duplicated(["ComplexId", "ProteinId"]).any(), "repeated complex-protein pairs"
assert (df.Stoichiometry >= 0).all(), "negative counts"
assert set(df.ProteinId) == set(master.ProteinId), "stoich file and master list differ"

# %% [markdown]
# ## 2. Complex table

# %%
cx = df.groupby("ComplexId").agg(
    n_proteins=("ProteinId", "size"),
    stoich_total=("Stoichiometry", "sum"),
    fully_known=("Stoichiometry", lambda s: bool((s > 0).all())),
)

df = df.join(cx, on="ComplexId")

print(f"Fully known complexes: {cx.fully_known.sum():,} of {len(cx):,}")

# %% [markdown]
# ## 3. Build hypergraph

# %%
H = xgi.Hypergraph()
H.add_nodes_from(master.ProteinId)
members = df.groupby("ComplexId").ProteinId.apply(list)
H.add_edges_from({cid: m for cid, m in members.items()})
print(H)

degree = df.groupby("ProteinId").size()          # number of complexes per protein
df["nbr_degree_sum"] = df.ComplexId.map(
    df.assign(d=df.ProteinId.map(degree)).groupby("ComplexId").d.sum()
)

# %% [markdown]
# ## 4a. Membership features (all complexes)

# %%
feat = pd.DataFrame(index=pd.Index(master.ProteinId, name="ProteinId"))

feat["base_Degree"] = degree
def local_clustering_coefficient(H):
    """Same formula as xgi.local_clustering_coefficient (Klimm et al. 2021),
    with the result for each pair of complexes cached. xgi recomputes it for
    every protein, which is too slow now that V-ATPase subunits are in up to
    384 complexes."""
    from itertools import combinations
    edge_members = {e: frozenset(H.edges.members(e)) for e in H.edges}
    nbrs = {n: frozenset(H.nodes.neighbors(n)) for n in H.nodes}
    pair_cache = {}

    def extra_overlap(e1, e2):
        key = (e1, e2) if e1 <= e2 else (e2, e1)
        if key not in pair_cache:
            D1 = edge_members[e1] - edge_members[e2]
            D2 = edge_members[e2] - edge_members[e1]
            if not (D1 or D2):
                pair_cache[key] = 0.0
            else:
                nD1 = frozenset().union(*(nbrs[d] for d in D1))
                nD2 = frozenset().union(*(nbrs[d] for d in D2))
                pair_cache[key] = (len(nD1 & D2) + len(nD2 & D1)) / len(D1 | D2)
        return pair_cache[key]

    result = {}
    for n in H.nodes:
        ev = H.nodes.memberships(n)
        dv = len(ev)
        if dv <= 1:
            result[n] = 0.0
        else:
            total = sum(extra_overlap(e1, e2) for e1, e2 in combinations(sorted(ev), 2))
            result[n] = 2 * total / (dv * (dv - 1))
    return result


feat["base_LocalClustCoeff"] = pd.Series(local_clustering_coefficient(H))

# Triangles: pairs of other members in each complex
k_other = df.n_proteins - 1
df["triangles"] = k_other * (k_other - 1) // 2
feat["base_TriangleCount"] = df.groupby("ProteinId").triangles.sum()

partners = df[["ComplexId", "ProteinId"]].merge(
    df[["ComplexId", "ProteinId"]], on="ComplexId", suffixes=("", "_p"))
partners = partners[partners.ProteinId != partners.ProteinId_p]
feat["base_UniquePartners"] = (
    partners.groupby("ProteinId").ProteinId_p.nunique().reindex(feat.index, fill_value=0)
)

# Average neighbour degree: per complex, mean degree of the other members;
# then the mean over the protein's complexes that have other members.
has_nbrs = df.n_proteins > 1
df["nbr_mean_degree"] = np.where(
    has_nbrs,
    (df.nbr_degree_sum - df.ProteinId.map(degree)) / k_other.where(has_nbrs),
    np.nan,
)
feat["base_AvgNeighbourDegree"] = (
    df.groupby("ProteinId").nbr_mean_degree.mean().fillna(0)
)

print("✓ Membership features")

# %% [markdown]
# ## 4b. Complex size by number of proteins (all complexes)

# %%
g = df.groupby("ProteinId").n_proteins
feat["protein_MinComplexNodes"] = g.min()
feat["protein_MaxComplexNodes"] = g.max()
feat["protein_AvgComplexNodes"] = g.mean()
feat["protein_MedComplexNodes"] = g.median()
feat["protein_RangeComplexNodes"] = g.max() - g.min()

df["unique_ratio"] = 1 / df.n_proteins
g = df.groupby("ProteinId").unique_ratio
feat["protein_NormUniqueSum"] = g.sum()
feat["protein_AvgUniqueRatio"] = g.mean()
feat["protein_MaxUniqueRatio"] = g.max()
feat["protein_RangeUniqueRatio"] = g.max() - g.min()
feat["protein_MedianUniqueRatio"] = g.median()

print("✓ Complex size features")

# %% [markdown]
# ## 4c. Stoichiometry features (fully known complexes only)

# %%
fk = df[df.fully_known].copy()

fk["weighted_tri"] = fk.triangles * np.log1p(fk.stoich_total)
feat["stoich_WeightedTriangles"] = fk.groupby("ProteinId").weighted_tri.sum()

# Share of the complex total
fk["ratio"] = fk.Stoichiometry / fk.stoich_total
g = fk.groupby("ProteinId").ratio
feat["stoich_ProtStoichSum"] = g.sum()
feat["stoich_ProtAvgStoich"] = g.mean()
feat["stoich_ProtMaxStoich"] = g.max()
feat["stoich_MedianRatio"] = g.median()
feat["stoich_RangeRatio"] = g.max() - g.min()

# Complex size by total count
g = fk.groupby("ProteinId").stoich_total
feat["stoich_MinComplexSize"] = g.min()
feat["stoich_MaxComplexSize"] = g.max()
feat["stoich_AvgComplexSize"] = g.mean()
feat["stoich_MedComplexSize"] = g.median()
feat["stoich_RangeComplexSize"] = g.max() - g.min()

# Neighbour degree weighted by the neighbours' counts
fk["d"] = fk.ProteinId.map(degree)
fk["d_x_s"] = fk.d * fk.Stoichiometry
sums = fk.groupby("ComplexId")[["d_x_s", "Stoichiometry"]].sum()
fk = fk.join(sums, on="ComplexId", rsuffix="_cx")
nbr_weight = fk.Stoichiometry_cx - fk.Stoichiometry
fk["nbr_wmean_degree"] = np.where(
    fk.n_proteins > 1,
    (fk.d_x_s_cx - fk.d_x_s) / nbr_weight.where(fk.n_proteins > 1),
    np.nan,
)
avg_w = fk.groupby("ProteinId").nbr_wmean_degree.mean()
# Protein with fully known complexes but no neighbours in them: 0, as in
# base_AvgNeighbourDegree. No fully known complex at all: stays NaN.
feat["stoich_AvgNeighbourDegreeStoich"] = avg_w.fillna(0)

# Own count: median over every complex where the protein's own count is known
# (fully known or not; no complex total needed)
own = df[df.Stoichiometry > 0].groupby("ProteinId").Stoichiometry
feat["stoich_MedOwnCount"] = own.median()
print(f"  stoich_MedOwnCount: {feat.stoich_MedOwnCount.notna().sum():,} proteins")

# Annotation flag: any recorded count, in any complex
feat["stoich_Recorded"] = (df.groupby("ProteinId").Stoichiometry.max() > 0).astype(int)

n_stoich = feat.stoich_MedianRatio.notna().sum()
print(f"✓ Stoichiometry features: {n_stoich:,} proteins "
      f"({n_stoich / len(feat):.1%}); NaN for {len(feat) - n_stoich:,}")
print(f"  stoich_Recorded = 1: {feat.stoich_Recorded.sum():,} proteins")

# %% [markdown]
# ## 5. Assemble and save

# %%
COLUMN_ORDER = [
    "base_Degree", "base_LocalClustCoeff", "base_TriangleCount",
    "base_UniquePartners", "base_AvgNeighbourDegree",
    "protein_MinComplexNodes", "protein_MaxComplexNodes", "protein_AvgComplexNodes",
    "protein_MedComplexNodes", "protein_RangeComplexNodes",
    "protein_NormUniqueSum", "protein_AvgUniqueRatio", "protein_MaxUniqueRatio",
    "protein_RangeUniqueRatio", "protein_MedianUniqueRatio",
    "stoich_Recorded", "stoich_MedOwnCount",
    "stoich_WeightedTriangles", "stoich_AvgNeighbourDegreeStoich",
    "stoich_ProtStoichSum", "stoich_ProtAvgStoich", "stoich_ProtMaxStoich",
    "stoich_MedianRatio", "stoich_RangeRatio",
    "stoich_MinComplexSize", "stoich_MaxComplexSize", "stoich_AvgComplexSize",
    "stoich_MedComplexSize", "stoich_RangeComplexSize",
]
assert set(COLUMN_ORDER) == set(feat.columns)
features_df = feat[COLUMN_ORDER].reset_index()

# Every non-stoich feature must be filled; stoich features NaN only for
# proteins without a fully known complex
# Features that follow the fully known rule (not the flag or the own count)
stoich_cols = [c for c in COLUMN_ORDER if c.startswith("stoich_")
               and c not in ("stoich_Recorded", "stoich_MedOwnCount")]
assert features_df.drop(columns=stoich_cols + ["stoich_MedOwnCount"]).notna().all().all()
assert (features_df[stoich_cols].isna().nunique(axis=1) == 1).all()
# Own count is known exactly where the flag is 1
assert (features_df.stoich_MedOwnCount.notna() == (features_df.stoich_Recorded == 1)).all()

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
features_df.to_csv(OUTPUT_FILE, index=False)
print(f"Saved {features_df.shape} to {OUTPUT_FILE}")
features_df.describe().T

# %% [markdown]
# ## 6. Comparison with the old features
#
# Each protein is put in one group, by the reason its stoich features changed.
# A protein that is NaN now and was 0 before had no stoich data in either
# version, so it counts as unchanged.

# %%
if OLD_FEATURES_FILE is not None:
    old = pd.read_csv(OLD_FEATURES_FILE).set_index("ProteinId").loc[features_df.ProteinId]
    new = features_df.set_index("ProteinId")
    mem_cols = [c for c in new.columns if c in old.columns
                and not c.startswith("stoich_")]
    o, n = old[stoich_cols], new[stoich_cols]

    # Per feature
    per_feature = pd.DataFrame({
        "same": (n.notna() & np.isclose(o, n)).sum(),
        "NaN now, 0 before": (n.isna() & (o == 0)).sum(),
        "NaN now, value before": (n.isna() & (o != 0)).sum(),
        "value changed": (n.notna() & ~np.isclose(o, n)).sum(),
    })
    print(per_feature.to_string())

    # Per protein
    same = np.isclose(o, n) | (n.isna() & (o == 0))
    stoich_changed = ~same.all(axis=1)
    lost = n.isna().all(axis=1) & (o != 0).any(axis=1)
    membership_changed = ~np.isclose(old[mem_cols], new[mem_cols]).all(axis=1)
    in_partly = (
        df[~df.fully_known].groupby("ProteinId").size().reindex(new.index, fill_value=0) > 0
    )
    own_count_partly = (
        df[~df.fully_known & (df.Stoichiometry > 0)].groupby("ProteinId").size()
        .reindex(new.index, fill_value=0) > 0
    )

    group = pd.Series("1. unchanged", index=new.index)
    group[stoich_changed & lost & own_count_partly] = \
        "2a. now NaN: own counts only in partly known complexes"
    group[stoich_changed & lost & ~own_count_partly] = \
        "2b. now NaN: no own count, old values came from partners in partly known complexes"
    rest = stoich_changed & ~lost
    group[rest & in_partly] = "3. values changed: partly known complexes now left out"
    group[rest & ~in_partly & membership_changed] = "4. values changed: sets split"
    group[rest & ~in_partly & ~membership_changed] = \
        "5. values changed: counts changed in cleaning (chain fix)"
    print()
    print(group.value_counts().sort_index().to_string())
    print(f"\nMembership features changed for {membership_changed.sum():,} proteins")