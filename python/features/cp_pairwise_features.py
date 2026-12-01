# %% [markdown]
# # Pairwise node features (Complex Portal)
#
# Input: stoich_protein.csv from cp_clean (only ComplexId and ProteinId are
#        used) and master_protein_list.csv.
# Output: one row per protein with the pairwise features.
#
# Pairwise graph (clique expansion): nodes = proteins; every pair of proteins
# that share a complex is joined by one unweighted edge.
#
# Rules
# - Stoichiometry is not used, so the unknown-count rule does not apply.
# - No global features (component or centrality features).
# - Proteins only in single-protein complexes have no partners: all four
#   features are 0, which is their true value.

# %%
# ============================== CONFIG ==============================
from pathlib import Path

LOOKUP_DIR = Path("../../data/lookup_tables/cp")
STOICH_FILE = LOOKUP_DIR / "stoich_protein.csv"
MASTER_FILE = LOOKUP_DIR / "master_protein_list.csv"

OUTPUT_FILE = LOOKUP_DIR / "pairwise_features.csv"

# Old features file for the comparison at the end (set to None to skip)
OLD_FEATURES_FILE = Path("../../data/lookup_tables/cp_old/pairwise_features.csv")
# ====================================================================

# %%
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

# %% [markdown]
# ## 1. Load and check

# %%
df = pd.read_csv(STOICH_FILE)
master = pd.read_csv(MASTER_FILE)

print(f"Rows: {len(df):,}  Complexes: {df.ComplexId.nunique():,}  "
      f"Proteins: {df.ProteinId.nunique():,}")

assert df[["ComplexId", "ProteinId"]].notna().all().all(), "missing values"
assert not df.duplicated(["ComplexId", "ProteinId"]).any(), "repeated complex-protein pairs"
assert set(df.ProteinId) == set(master.ProteinId), "stoich file and master list differ"

# %% [markdown]
# ## 2. Build pairwise graph

# %%
G = nx.Graph()
G.add_nodes_from(sorted(master.ProteinId))
for _, proteins in df.groupby("ComplexId").ProteinId:
    G.add_edges_from(combinations(sorted(proteins), 2))

single = (df.groupby("ComplexId").size() == 1).sum()
print(f"Nodes: {G.number_of_nodes():,}  Edges: {G.number_of_edges():,}")
print(f"Isolated proteins: {nx.number_of_isolates(G):,} "
      f"(single-protein complexes: {single:,})")

# %% [markdown]
# ## 3. Node features

# %%
feat = pd.DataFrame(index=pd.Index(sorted(master.ProteinId), name="ProteinId"))
feat["pair_Degree"] = pd.Series(dict(G.degree()))
feat["pair_LocalClustCoeff"] = pd.Series(nx.clustering(G))
feat["pair_TriangleCount"] = pd.Series(nx.triangles(G))
feat["pair_AvgNeighborDegree"] = pd.Series(nx.average_neighbor_degree(G))

assert feat.notna().all().all()
isolated = feat.pair_Degree == 0
assert (feat[isolated] == 0).all().all(), "isolated proteins should be 0"
print("✓ Pairwise features")

# %% [markdown]
# ## 4. Save

# %%
features_df = feat.reset_index()
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
features_df.to_csv(OUTPUT_FILE, index=False)
print(f"Saved {features_df.shape} to {OUTPUT_FILE}")
features_df.describe().T

# %% [markdown]
# ## 5. Comparison with the old features
#
# The pairwise graph only changes where the cleaning changed membership:
# split sets, merged chains and dropped duplicate complexes.

# %%
if OLD_FEATURES_FILE is not None:
    old = pd.read_csv(OLD_FEATURES_FILE).set_index("ProteinId").loc[feat.index]
    cols = list(feat.columns)
    same = pd.DataFrame(np.isclose(old[cols], feat[cols]), index=feat.index, columns=cols)
    print(pd.DataFrame({"proteins_same": same.sum(), "proteins_differ": (~same).sum()})
          .to_string())

    # Per protein: did the number of partners change, or only other features?
    partners_changed = ~same.pair_Degree
    group = pd.Series("1. unchanged", index=feat.index)
    group[~same.all(axis=1) & partners_changed] = "2. number of partners changed"
    group[~same.all(axis=1) & ~partners_changed] = \
        "3. same number of partners; other features changed"
    print()
    print(group.value_counts().sort_index().to_string())