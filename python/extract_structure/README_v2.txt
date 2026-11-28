cp_v2: structure retrieval and structural groups, version 2
============================================================

Earlier version (used for the submitted paper) is in ../cp/ and
../cp_protein_structures/. Nothing in those folders is changed by v2.

Run in this order (from the same folder as before, so the ../../data paths work):
  1. cp_pdb_structures_v2.py      -> structure_coverage_report.csv,
                                     missing_structures.csv, structures/
  2. cp_trim_structures_v2.py     -> structures_trimmed/, trim_report.csv
                                     (one chain per protein, only its own residues)
  3. cp_foldseek_clustering_v2.py -> foldseek_work/, mapping_struct.csv,
                                     mapping_struct_diagnostics.csv

What changed from the earlier version
  Retrieval
    - PDB entry chosen by coverage of the whole protein first, then resolution
      (entries within 5 percentage points of the best coverage count as equal).
      Previously: best resolution first, so small fragments were often chosen.
    - If the best PDB entry covers less than 50% of the protein, the AlphaFold
      model is used instead (setting: min_pdb_coverage).
    - NMR still used only if no X-ray/EM entry qualifies.
    - Report records the best PDB entry for every protein, and why each
      source was chosen (column 'reason').
  Trimming (new step)
    - Before Foldseek, each PDB file is cut down to ONE chain: the protein's
      own chain with the most residues, keeping only the residues the file
      maps to that UniProt ID (e.g. A0A5B9 = 4udt chain B, residues 115-243).
      Partner chains, extra copies, waters and ligands are removed.
      Originals in structures/ are not changed.
  Grouping
    - Only a protein's own chains vote (from the report's 'chains' column).
      Previously: every chain in the file, so proteins sharing a PDB entry
      were grouped together.
    - Cluster names keep their chain letter, so different Foldseek clusters
      are never merged because they come from the same file.
    - Ties still settled alphabetically; counted and saved in the diagnostics.
  Foldseek settings unchanged: --min-seq-id 0, -c 0.8, --cov-mode 1,
  --cluster-mode 0.

Notes from the run
  (add date, counts and anything odd here)