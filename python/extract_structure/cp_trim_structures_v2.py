# %%
"""
Trim structures to the protein itself, v2
=========================================
Run this AFTER cp_pdb_structures_v2.py and BEFORE cp_foldseek_clustering_v2.py.

Why
    A downloaded PDB file is the whole entry: partner proteins, extra copies,
    and sometimes other proteins joined into the same chain (e.g. 4udt chain B
    is TRBV7-9 + TRBC2, but only TRBC2 is A0A5B9). Foldseek compares every
    chain it is given, so without trimming it compares partners too.

What it does, for each protein with a PDB structure
    1. Keeps only the first model (NMR files have many).
    2. Keeps only the protein's own chains (report 'chains' column).
    3. Within each own chain, keeps only the residues the file itself maps to
       this UniProt ID (_struct_ref_seq table). If the file has no mapping for
       that chain, or the mapping's numbering matches none of its residues,
       the whole chain is kept.
    4. Keeps ONE chain: the own chain with the most residues left.
       So copies, ties and voting disappear: one protein, one chain.
    5. Removes waters and small molecules.
    6. Writes structures_trimmed/{uid}.cif (original files are not touched).
AlphaFold files are copied unchanged (one chain, the protein itself).

Output
    structures_trimmed/          one file per protein, one chain each
    trim_report.csv              what was kept for every protein, and why

Then set 'structures_dir' in cp_foldseek_clustering_v2.py to
OUT + 'structures_trimmed/'. That script works unchanged: every file now has
one chain, so every chain is the protein's own.

Requirements: pip install gemmi pandas tqdm
"""

import shutil
from pathlib import Path

import gemmi
import pandas as pd
from tqdm import tqdm

# ============================================================================
# CONFIGURATION
# ============================================================================

OUT = '../../data/lookup_tables/cp_v2/'

CONFIG = {
    'coverage_report': OUT + 'structure_coverage_report.csv',
    'structures_dir': OUT + 'structures/',            # read only
    'trimmed_dir': OUT + 'structures_trimmed/',       # written
    'trim_report': OUT + 'trim_report.csv',

    'trim_to_protein_residues': True,   # step 3; False keeps whole own chains
    'overwrite': False,                 # False: skip proteins already trimmed

    'trace_ids': ['A0A5B9', 'P01848', 'P01308', 'Q15061', 'O00187'],
}

# ============================================================================
# HELPERS
# ============================================================================

def parse_chains(s):
    """'B/D=1-129, F=5-20' -> {'B', 'D', 'F'}"""
    if pd.isna(s) or not str(s).strip():
        return set()
    out = set()
    for seg in str(s).split(','):
        out.update(c.strip() for c in seg.split('=')[0].split('/') if c.strip())
    return out


def mapped_ranges(block, uid):
    """
    From the file's _struct_ref_seq table: residue ranges (author numbering)
    that belong to this UniProt ID, per chain.
    4udt, A0A5B9 -> {'B': [(115, 243)]}
    """
    out = {}
    t = block.find('_struct_ref_seq.', ['pdbx_strand_id', 'pdbx_db_accession',
                                        'pdbx_auth_seq_align_beg',
                                        'pdbx_auth_seq_align_end'])
    for row in t:
        chain, acc, beg, end = (row[i] for i in range(4))
        if acc.split('-')[0] != uid:          # ignore isoform suffix, e.g. P12345-2
            continue
        try:
            out.setdefault(chain, []).append((int(beg), int(end)))
        except ValueError:                    # '?' or '.'
            continue
    return out


def trim_one(uid, src_path, own_chains, entry_id):
    """Returns (structure or None, info dict)."""
    info = {'own_chains_listed': ';'.join(sorted(own_chains)),
            'own_chains_found': '', 'chain_kept': None,
            'residues_in_chain': None, 'residues_kept': None,
            'used_file_mapping': False, 'status': None}

    doc = gemmi.cif.read(str(src_path))
    block = doc.sole_block()
    st = gemmi.make_structure_from_block(block)
    while len(st) > 1:                         # keep first model only
        del st[len(st) - 1]
    st.remove_ligands_and_waters()
    st.remove_empty_chains()                   # waters/ligands sit in separate
    st.setup_entities()                        # parts with the same chain letter
    model = st[0]

    found = [ch.name for ch in model if ch.name in own_chains]
    info['own_chains_found'] = ';'.join(sorted(found))
    if not found:
        info['status'] = 'no_own_chain_in_file'
        return None, info

    ranges = mapped_ranges(block, uid) if CONFIG['trim_to_protein_residues'] else {}

    # Residues to keep in each own chain
    keep = {}
    for ch in model:
        if ch.name not in own_chains:
            continue
        poly = [i for i, r in enumerate(ch) if r.entity_type == gemmi.EntityType.Polymer]
        rr = ranges.get(ch.name)
        idx = [i for i in poly if any(a <= ch[i].seqid.num <= b for a, b in rr)] if rr else []
        used = bool(idx)
        if not idx:
            # No mapping, or the mapping's numbering doesn't match the
            # residues in the file: keep the whole own chain instead.
            idx = poly
        keep[ch.name] = (len(poly), idx, used)

    # One chain: most residues kept; ties -> alphabetical chain name
    best = sorted(keep, key=lambda c: (-len(keep[c][1]), c))[0]
    n_poly, idx, used_map = keep[best]
    if not idx:
        info['status'] = 'own_chain_empty_after_trim'
        return None, info

    # Remove every other chain
    for name in [ch.name for ch in model if ch.name != best]:
        model.remove_chain(name)
    # Remove residues outside the protein
    chain = model[best]
    idx_set = set(idx)
    for i in reversed(range(len(chain))):
        if i not in idx_set:
            del chain[i]

    st.setup_entities()
    info.update({'chain_kept': best, 'residues_in_chain': n_poly,
                 'residues_kept': len(idx), 'used_file_mapping': used_map,
                 'mapping_in_file': bool(ranges.get(best)),
                 'status': 'trimmed'})
    return st, info


def write_structure(st, path, entry_id):
    doc = st.make_mmcif_document()
    doc[0].name = str(entry_id).upper()        # keeps 'data_4UDT' as the first line
    doc.write_file(str(path))

# ============================================================================
# MAIN
# ============================================================================

# %%
report = pd.read_csv(CONFIG['coverage_report'])
report['available'] = report['available'].astype(bool)
src_dir = Path(CONFIG['structures_dir'])
dst_dir = Path(CONFIG['trimmed_dir'])
dst_dir.mkdir(parents=True, exist_ok=True)

rows = []
for r in tqdm(report[report['available']].itertuples(index=False),
              total=int(report['available'].sum()), desc="Trimming"):
    uid, src, sid = r.uniprot_id, r.source, r.structure_id
    src_path, dst_path = src_dir / f"{uid}.cif", dst_dir / f"{uid}.cif"
    row = {'uniprot_id': uid, 'source': src, 'structure_id': sid}

    if dst_path.exists() and not CONFIG['overwrite']:
        row['status'] = 'already_done'
        rows.append(row)
        continue
    if not src_path.exists():
        row['status'] = 'source_file_missing'
        rows.append(row)
        continue

    if src != 'pdb':
        shutil.copyfile(src_path, dst_path)
        row['status'] = 'copied_alphafold'
        rows.append(row)
        continue

    try:
        st, info = trim_one(uid, src_path, parse_chains(r.chains), sid)
    except Exception as e:
        st, info = None, {'status': f'error: {e}'}
    row.update(info)
    if st is not None:
        write_structure(st, dst_path, sid)
    rows.append(row)

trim = pd.DataFrame(rows)
trim.to_csv(CONFIG['trim_report'], index=False)
print(f"Saved: {CONFIG['trim_report']}")

# %%
pdb = trim[trim['source'] == 'pdb']
print()
print("=" * 60)
print("Status:")
print(trim['status'].value_counts().to_string())
done = pdb[pdb['status'] == 'trimmed']
if len(done):
    print()
    print(f"PDB proteins trimmed:                   {len(done)}")
    print(f"  Own chains listed > 1 (one kept):     "
          f"{(done['own_chains_listed'].str.count(';') > 0).sum()}")
    print(f"  Trimmed using the file's mapping:     {done['used_file_mapping'].sum()}")
    bad_map = done['mapping_in_file'] & ~done['used_file_mapping']
    print(f"  Mapping didn't match, whole chain:    {bad_map.sum()}  "
          f"{done.loc[bad_map, 'uniprot_id'].tolist()[:10]}")
    cut = done['residues_in_chain'] - done['residues_kept']
    print(f"  Chains with residues removed:         {(cut > 0).sum()}  "
          f"(other protein in the same chain, tags, linkers)")
    print(f"  Residues kept, median [min-max]:      {done['residues_kept'].median():.0f} "
          f"[{done['residues_kept'].min():.0f}-{done['residues_kept'].max():.0f}]")
    print(f"  Fewer than 30 residues kept:          {(done['residues_kept'] < 30).sum()}"
          "  (Foldseek may leave these out)")
problems = trim[~trim['status'].isin(['trimmed', 'copied_alphafold', 'already_done'])]
print(f"Problems (no file written):             {len(problems)}")
if len(problems):
    print(problems[['uniprot_id', 'structure_id', 'own_chains_listed', 'status']]
          .head(20).to_string(index=False))
print("=" * 60)

sub = trim[trim['uniprot_id'].isin(CONFIG['trace_ids'])]
if len(sub):
    print("\nProteins of interest:")
    print(sub.to_string(index=False))