# %%
"""
Protein structure retrieval, v2: PDB first, AlphaFold fallback
===============================================================
Run this FIRST. Then run cp_foldseek_clustering_v2.py.

What it does
    For each protein, ask UniProt which PDB entries contain it, choose one,
    and download the whole entry as {uid}.cif. If no PDB entry qualifies, use
    the AlphaFold model instead.

Changes from the previous version (v3 script, used for the submitted paper)
    1. Choice of PDB entry: coverage first, then resolution.
       Coverage = fraction of the protein's full length present in the entry
       (all of its chains combined). Among entries within COVERAGE_TOLERANCE of
       the best coverage, the best resolution wins. NMR entries are still used
       only when no X-ray or EM entry qualifies.
    2. Minimum coverage: if the best PDB entry covers less than
       MIN_PDB_COVERAGE of the protein, the AlphaFold model is used instead
       (if one exists; otherwise the PDB entry is kept).
    3. Ties are settled by PDB ID, so reruns give the same answer.
    4. The report records the best PDB entry for every protein, even when
       AlphaFold was used, so the coverage cut-off can be reviewed later.
    5. Existing files are only reused if they are the structure the report
       says they are; otherwise they are downloaded again.
    6. More counts are printed at the end.

Cells at the end (run after the download)
    - Re-check proteins with no structure (timeouts, retired UniProt IDs).
    - Compare minimum-coverage thresholds without re-querying.

Everything is written to a NEW folder (cp_v2), so nothing from the earlier
run is touched.

Requirements: pip install pandas requests tqdm
"""

import json
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

# ============================================================================
# CONFIGURATION
# ============================================================================

OUT = '../../data/lookup_tables/cp_v2/'

CONFIG = {
    # Input (read only)
    'input_file': '../../data/lookup_tables/cp/master_protein_list.csv',
    'uniprot_column': 'ProteinId',

    # Outputs (all inside cp_v2)
    'output_report': OUT + 'structure_coverage_report.csv',
    'missing_file': OUT + 'missing_structures.csv',
    'structures_dir': OUT + 'structures/',
    'download_structures': True,

    # PDB choice
    'pdb_resolution_cutoff': 3.5,   # Angstroms; X-ray and EM entries above this are dropped
    'accept_nmr': True,             # NMR entries used only if no X-ray/EM entry qualifies
    'coverage_tolerance': 0.05,     # entries within 5 percentage points of the best coverage
                                    # are treated as equal, then best resolution wins
    'min_pdb_coverage': 0.5,        # below this, use AlphaFold instead (if available)

    # Performance
    'max_workers': 5,
    'timeout': 30,
    'retry_attempts': 3,
    'retry_delay': 2,

    # Proteins to print in detail at the end
    'trace_ids': [
        'A0A5B9',  # TCR beta constant: was 4udt chain B
        'P01848',  # TCR alpha constant: shares 4udt with A0A5B9
        'P07766',  # CD3 epsilon: was a 9-residue peptide (5qu2)
        'P01308',  # insulin: two chains
        'O15392', 'Q53HL2', 'Q96GD4', 'Q9NQS7', 'P07333', 'P09603', 'Q6ZMJ4',
    ],
}

# ============================================================================
# API HELPER
# ============================================================================

def api_get(url, headers=None, retries=None):
    """GET request with retries. Returns the response, or None."""
    retries = retries or CONFIG['retry_attempts']
    delay = CONFIG['retry_delay']
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=CONFIG['timeout'], headers=headers or {})
            if r.status_code == 429:
                time.sleep(int(r.headers.get('Retry-After', delay * (attempt + 1))))
                continue
            return r
        except requests.exceptions.RequestException:
            if attempt < retries - 1:
                time.sleep(delay * (attempt + 1))
    return None

# ============================================================================
# PDB LOOKUP via UniProt cross-references
# ============================================================================

def parse_resolution(res_str):
    """'1.50 A' -> 1.50; '-' or empty -> None."""
    if not res_str or res_str == '-':
        return None
    m = re.search(r'([\d.]+)', res_str)
    return float(m.group(1)) if m else None


def residues_covered(chains):
    """
    Number of protein residues present in the entry, counting every chain.
    'B/D=1-129'               -> 129
    'A=363-444, B=445-686'    -> 324   (protein in two pieces)
    Overlapping ranges are only counted once.
    """
    ranges = [(int(a), int(b)) for a, b in re.findall(r'(\d+)-(\d+)', chains or '')]
    covered = set()
    for a, b in ranges:
        covered.update(range(a, b + 1))
    return len(covered)


def choose_pdb(xrefs, length):
    """
    Pick one PDB entry from UniProt's list. Returns (best, n_candidates).

    1. Drop X-ray/EM entries worse than the resolution cut-off.
    2. If any X-ray/EM entries are left, ignore NMR entries.
    3. Find the best coverage; keep entries within the tolerance of it.
    4. Of those, best resolution wins; then higher coverage; then PDB ID.
    """
    candidates = []
    for x in xrefs:
        props = {p['key']: p['value'] for p in x.get('properties', [])}
        method = props.get('Method', 'Unknown')
        resolution = parse_resolution(props.get('Resolution', '-'))
        chains = props.get('Chains', '')
        is_nmr = 'NMR' in method.upper()

        if is_nmr and not CONFIG['accept_nmr']:
            continue
        if not is_nmr and (resolution is None or resolution > CONFIG['pdb_resolution_cutoff']):
            continue

        n_res = residues_covered(chains)
        candidates.append({
            'pdb_id': x.get('id', '').lower(),
            'method': method,
            'resolution': resolution,
            'chains': chains,
            'residues_covered': n_res,
            'coverage': n_res / length if length else None,
            'is_nmr': is_nmr,
        })

    if not candidates:
        return None, 0

    pool = [c for c in candidates if not c['is_nmr']] or candidates

    # Use fraction of full length if known, otherwise residue count
    key = 'coverage' if length else 'residues_covered'
    best_cov = max(c[key] for c in pool)
    tol = CONFIG['coverage_tolerance'] if length else 0
    pool = [c for c in pool if c[key] >= best_cov - tol]

    pool.sort(key=lambda c: (c['resolution'] if c['resolution'] is not None else 99,
                             -c[key], c['pdb_id']))
    return pool[0], len(candidates)

# ============================================================================
# ALPHAFOLD LOOKUP (fallback now tries model versions v6, v5, v4)
# ============================================================================

def check_alphafold(uniprot_id):
    api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}"
    r = api_get(api_url)
    if r is not None and r.status_code == 200:
        try:
            data = r.json()
            if isinstance(data, list) and data:
                entry = data[0]
                entry_id = entry.get('modelEntityId') or entry.get('entryId', f'AF-{uniprot_id}-F1')
                url = (entry.get('cifUrl') or entry.get('pdbUrl')
                       or f"https://alphafold.ebi.ac.uk/files/{entry_id}-model_v4.cif")
                return {'structure_id': entry_id, 'url': url}
        except (json.JSONDecodeError, ValueError, KeyError, IndexError):
            pass

    # Fallback if the API call fails. The database is now on v6 (v4/v2 files
    # no longer exist), so try the newest versions first.
    for version in ['v6', 'v5', 'v4']:
        file_url = f"https://alphafold.ebi.ac.uk/files/AF-{uniprot_id}-F1-model_{version}.cif"
        r = api_get(file_url, retries=1)
        if r is not None and r.status_code == 200:
            return {'structure_id': f'AF-{uniprot_id}-F1', 'url': file_url}
    return None

# ============================================================================
# ONE PROTEIN
# ============================================================================

def process_protein(uniprot_id):
    """PDB first (subject to minimum coverage), then AlphaFold."""
    result = {
        'uniprot_id': uniprot_id,
        'source': None, 'structure_id': None, 'resolution': None,
        'exp_method': None, 'chains': None, 'url': None, 'available': False,
        'protein_length': None,
        'n_pdb_structures': 0,        # all PDB entries UniProt lists
        'n_pdb_candidates': 0,        # entries that passed the resolution filter
        'best_pdb_id': None,          # best PDB entry, recorded even if AlphaFold used
        'best_pdb_coverage': None,
        'best_pdb_residues': None,
        'reason': None,               # why this source was chosen
    }

    url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}?fields=xref_pdb,length&format=json"
    r = api_get(url, headers={'Accept': 'application/json'})
    xrefs, length = [], None
    if r is not None and r.status_code == 200:
        try:
            data = r.json()
            length = data.get('sequence', {}).get('length')
            xrefs = [x for x in data.get('uniProtKBCrossReferences', [])
                     if x.get('database') == 'PDB']
        except (json.JSONDecodeError, ValueError):
            result['reason'] = 'uniprot_error'

    result['protein_length'] = length
    result['n_pdb_structures'] = len(xrefs)
    best, n_cand = choose_pdb(xrefs, length)
    result['n_pdb_candidates'] = n_cand

    if best:
        result['best_pdb_id'] = best['pdb_id']
        result['best_pdb_coverage'] = best['coverage']
        result['best_pdb_residues'] = best['residues_covered']

    pdb_ok = best is not None and (
        best['coverage'] is None or best['coverage'] >= CONFIG['min_pdb_coverage'])

    def use_pdb(reason):
        result.update({
            'source': 'pdb', 'structure_id': best['pdb_id'],
            'resolution': best['resolution'], 'exp_method': best['method'],
            'chains': best['chains'], 'available': True, 'reason': reason,
            'url': f"https://files.rcsb.org/download/{best['pdb_id']}.cif",
        })

    if pdb_ok:
        use_pdb('pdb')
        return result

    af = check_alphafold(uniprot_id)
    if af:
        result.update({
            'source': 'alphafold', 'structure_id': af['structure_id'],
            'exp_method': 'AlphaFold prediction', 'url': af['url'], 'available': True,
            'reason': 'pdb_below_min_coverage' if best else 'no_pdb',
        })
        return result

    if best:  # low coverage PDB, but nothing better available
        use_pdb('pdb_below_min_coverage_no_alphafold')
        return result

    result['reason'] = result['reason'] or 'none_found'
    return result

# ============================================================================
# DOWNLOAD
# ============================================================================

def file_matches(path, row):
    """True if an existing file is the structure the report says it is."""
    try:
        with open(path) as f:
            first = f.readline().strip().lower()
    except OSError:
        return False
    if not first.startswith('data_'):
        return False
    if row['source'] == 'pdb':
        return first[5:] == str(row['structure_id']).lower()
    return row['uniprot_id'].lower() in first   # AlphaFold: data_af-<uid>-f1...


def download_all(results_df):
    structures_dir = Path(CONFIG['structures_dir'])
    structures_dir.mkdir(parents=True, exist_ok=True)

    n_new = n_reused = n_replaced = n_failed = 0
    rows = results_df[results_df['available']].to_dict('records')
    for row in tqdm(rows, desc="Downloading"):
        path = structures_dir / f"{row['uniprot_id']}.cif"
        if path.exists():
            if file_matches(path, row):
                n_reused += 1
                continue
            n_replaced += 1
        r = api_get(row['url'])
        if r is not None and r.status_code == 200:
            path.write_bytes(r.content)
            n_new += 1
        else:
            n_failed += 1
        time.sleep(0.2)

    print(f"Downloaded: {n_new}  (of which replaced a wrong file: {n_replaced})")
    print(f"Reused existing correct files: {n_reused}")
    print(f"Failed: {n_failed}")

    # Final check: every available protein has the right file
    bad = [row['uniprot_id'] for row in rows
           if not file_matches(structures_dir / f"{row['uniprot_id']}.cif", row)]
    print(f"Files that still don't match the report: {len(bad)}  {bad[:10]}")

# ============================================================================
# SUMMARY
# ============================================================================

def summarise(df):
    total = len(df)
    pdb = df[df['source'] == 'pdb']
    print()
    print("=" * 60)
    print(f"Proteins:                    {total}")
    print(f"  PDB:                       {len(pdb)}")
    print(f"  AlphaFold:                 {(df['source'] == 'alphafold').sum()}")
    print(f"  No structure:              {(~df['available']).sum()}")
    print()
    print("Why each source was chosen:")
    print(df['reason'].value_counts(dropna=False).to_string())

    print()
    print("PDB entries chosen:")
    print(f"  NMR:                       {pdb['exp_method'].str.upper().str.contains('NMR').sum()}")
    print(pdb['exp_method'].value_counts().to_string())
    res = pdb['resolution'].dropna()
    if len(res):
        print(f"  Resolution median / worst: {res.median():.2f} / {res.max():.2f} A")

    cov = pdb['best_pdb_coverage'].dropna()
    print()
    print("Coverage of the chosen PDB entry (fraction of full protein):")
    bins = [0, 0.2, 0.5, 0.8, 1.0001]
    labels = ['< 20%', '20-50%', '50-80%', '>= 80%']
    print(pd.cut(cov, bins=bins, labels=labels, right=False).value_counts()
          .reindex(labels).to_string())
    print(f"  Covering fewer than 50 residues: {(pdb['best_pdb_residues'] < 50).sum()}")

    # Best PDB coverage for every protein that has a PDB entry, whatever was used.
    # Use this to judge the min_pdb_coverage cut-off.
    allb = df['best_pdb_coverage'].dropna()
    print()
    print("Best PDB coverage, all proteins with any qualifying entry "
          f"(n={len(allb)}):")
    for t in [0.2, 0.3, 0.5, 0.7, 0.8]:
        print(f"  below {int(t*100)}%: {(allb < t).sum()}")

    shared = pdb['structure_id'].value_counts()
    print()
    print("Shared PDB files:")
    print(f"  Distinct files:            {len(shared)}")
    print(f"  Files used by >1 protein:  {(shared > 1).sum()}  "
          f"(covering {shared[shared > 1].sum()} proteins)")
    if len(shared):
        print(f"  Most proteins on one file: {shared.iloc[0]} ({shared.index[0]})")
    print("=" * 60)


def trace(df):
    cols = ['uniprot_id', 'source', 'structure_id', 'resolution', 'chains',
            'protein_length', 'best_pdb_coverage', 'n_pdb_structures', 'reason']
    sub = df[df['uniprot_id'].isin(CONFIG['trace_ids'])]
    print("\nProteins of interest:")
    print(sub[cols].to_string(index=False))

# ============================================================================
# MAIN
# ============================================================================

# %%
Path(OUT).mkdir(parents=True, exist_ok=True)

df_in = pd.read_csv(CONFIG['input_file'])
if CONFIG['uniprot_column'] not in df_in.columns:
    sys.exit(f"Column '{CONFIG['uniprot_column']}' not found: {list(df_in.columns)}")
uniprot_ids = sorted(df_in[CONFIG['uniprot_column']].dropna().astype(str).str.strip().unique())
print(f"Loaded {len(uniprot_ids)} proteins")
print(f"Resolution cut-off {CONFIG['pdb_resolution_cutoff']} A, "
      f"coverage tolerance {CONFIG['coverage_tolerance']:.0%}, "
      f"minimum PDB coverage {CONFIG['min_pdb_coverage']:.0%}")

# %%
results = []
with ThreadPoolExecutor(max_workers=CONFIG['max_workers']) as ex:
    futures = {ex.submit(process_protein, uid): uid for uid in uniprot_ids}
    for fut in tqdm(as_completed(futures), total=len(futures), desc="Querying"):
        try:
            results.append(fut.result(timeout=120))
        except Exception as e:
            results.append({'uniprot_id': futures[fut], 'available': False,
                            'reason': f'error: {e}'})

report = (pd.DataFrame(results)
          .sort_values('uniprot_id')
          .reset_index(drop=True))
report['available'] = report['available'].fillna(False).astype(bool)
report.to_csv(CONFIG['output_report'], index=False)
print(f"Saved: {CONFIG['output_report']}")

missing = report.loc[~report['available'], ['uniprot_id', 'reason']]
missing.to_csv(CONFIG['missing_file'], index=False)
print(f"Saved: {CONFIG['missing_file']}  ({len(missing)} proteins)")

summarise(report)
trace(report)

# %%
if CONFIG['download_structures']:
    download_all(report)

# ============================================================================
# RE-CHECK PROTEINS WITH NO STRUCTURE
# ============================================================================
# For each protein in missing_structures.csv:
#   1. Ask UniProt again and record whether the entry is still active. An
#      inactive entry (merged, demerged or deleted) has no structures under
#      its old ID, so retrying can't fix it ('now_part_of' gives the new ID).
#   2. Run the full PDB/AlphaFold choice again with a longer wait.
# Saves missing_recheck.csv. Changes nothing else unless UPDATE_REPORT = True,
# which backs up the report first, adds recovered proteins and downloads
# only their files.

# %%
UPDATE_REPORT = False
CONFIG['timeout'] = 90          # longer wait than the first run (30 s)
CONFIG['retry_attempts'] = 5

missing_ids = pd.read_csv(CONFIG['missing_file'])['uniprot_id'].tolist()
print(f"Re-checking {len(missing_ids)} proteins")

rows, new_results = [], []
for uid in tqdm(missing_ids, desc="Re-checking"):
    row = {'uniprot_id': uid}

    # 1. Is the UniProt entry still active?
    r = api_get(f"https://rest.uniprot.org/uniprotkb/{uid}?format=json",
                headers={'Accept': 'application/json'})
    row['uniprot_http'] = r.status_code if r is not None else 'no response'
    if r is not None and r.status_code == 200:
        d = r.json()
        inactive = d.get('inactiveReason') or {}
        row['entry_type'] = d.get('entryType')
        row['inactive_reason'] = inactive.get('inactiveReasonType')
        row['now_part_of'] = ';'.join(inactive.get('mergeDemergeTo', []))
        row['protein_name'] = (d.get('proteinDescription', {})
                                .get('recommendedName', {})
                                .get('fullName', {}).get('value'))
        row['length'] = d.get('sequence', {}).get('length')
        row['n_pdb_xrefs'] = sum(x.get('database') == 'PDB'
                                 for x in d.get('uniProtKBCrossReferences', []))

    # 2. Full choice again
    res = process_protein(uid)
    row.update({'recheck_source': res['source'],
                'recheck_structure': res['structure_id'],
                'recheck_reason': res['reason']})
    rows.append(row)
    if res['available']:
        new_results.append(res)

recheck = pd.DataFrame(rows)
recheck.to_csv(OUT + 'missing_recheck.csv', index=False)
print(f"Saved: {OUT}missing_recheck.csv\n")
print(recheck.to_string(index=False))

n_inactive = recheck['entry_type'].astype(str).str.lower().str.contains('inactive').sum()
print()
print(f"Recovered on retry:          {len(new_results)}")
print(f"Inactive UniProt entries:    {n_inactive}  (need the new ID, see 'now_part_of')")
print(f"Still none, entry active:    {len(recheck) - len(new_results) - n_inactive}")

# %%
if UPDATE_REPORT and new_results:
    report_path = Path(CONFIG['output_report'])
    stamp = time.strftime('%Y%m%d_%H%M%S')      # new backup each run, never overwritten
    backup = report_path.with_name(f"{report_path.stem}_before_recheck_{stamp}.csv")
    shutil.copyfile(report_path, backup)
    print(f"Backup: {backup}")

    rep = pd.read_csv(report_path)
    new = pd.DataFrame(new_results)
    rep = (pd.concat([rep[~rep['uniprot_id'].isin(new['uniprot_id'])], new])
           .sort_values('uniprot_id').reset_index(drop=True))
    rep['available'] = rep['available'].astype(bool)
    rep.to_csv(report_path, index=False)
    rep.loc[~rep['available'], ['uniprot_id', 'reason']].to_csv(CONFIG['missing_file'], index=False)
    print(f"Updated: {report_path}  ({len(new)} proteins recovered)")

    download_all(rep)      # only the new files are downloaded; correct ones are reused


# ============================================================================
# COMPARE MINIMUM-COVERAGE THRESHOLDS (no re-querying)
# ============================================================================
# Uses best_pdb_coverage and 'reason' from the report. AlphaFold availability
# was only checked for proteins below min_pdb_coverage; for proteins that kept
# their PDB entry it is assumed to exist (matters only for thresholds above
# the one used in the run).

# %%
rep = pd.read_csv(CONFIG['output_report'])
cov = rep['best_pdb_coverage']
has_pdb = rep['best_pdb_id'].notna()
no_af = rep['reason'] == 'pdb_below_min_coverage_no_alphafold'
af_known = rep['reason'].isin(['no_pdb', 'pdb_below_min_coverage'])

rows = []
for t in [0, 0.2, 0.3, 0.5, 0.7, 0.8]:
    pdb = has_pdb & ((cov >= t) | cov.isna() | no_af)
    af = ~pdb & (af_known | (has_pdb & ~no_af))
    rows.append({'min coverage': f"{t:.0%}",
                 'PDB': pdb.sum(),
                 'AlphaFold': af.sum(),
                 'none': (~pdb & ~af).sum(),
                 'PDB below 50% coverage': (pdb & (cov < 0.5)).sum()})
print(f"Threshold used in this run: {CONFIG['min_pdb_coverage']:.0%}")
print(pd.DataFrame(rows).to_string(index=False))