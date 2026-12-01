# %%
"""
Observed-coverage check, v2
===========================
Run this AFTER cp_trim_structures_v2.py and BEFORE cp_foldseek_clustering_v2.py.

Why
    cp_pdb_structures_v2.py judges PDB coverage from UniProt's chain ranges.
    Those ranges count the deposited sequence, including residues that were
    never modelled. Large EM entries can therefore pass the 50% cut-off while
    the file holds only a few residues of the protein (e.g. Q01831: 6
    residues; P00740: 29 of ~460).

What it does
    1. Observed coverage = residues kept after trimming / full protein length.
    2. For PDB proteins below 'min_observed_coverage', look up the AlphaFold
       model. If one exists, download it to structures/ AND
       structures_trimmed/ (replacing the PDB file), and record the switch in
       both reports. If none exists, the trimmed PDB chain is kept and flagged.
    3. Backs up both reports first (timestamped, never overwritten).

Safe to rerun: proteins already switched are not touched again.
If cp_pdb_structures_v2.py or the trim is rerun, run this again afterwards
(the structure choice there does not know about observed coverage).

Requirements: pip install pandas requests tqdm
"""

import shutil
import time
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

# ============================================================================
# CONFIGURATION
# ============================================================================

OUT = '../../data/lookup_tables/cp_v2/'

CONFIG = {
    'coverage_report': OUT + 'structure_coverage_report.csv',   # updated
    'trim_report': OUT + 'trim_report.csv',                     # updated
    'structures_dir': OUT + 'structures/',                      # AF file written
    'trimmed_dir': OUT + 'structures_trimmed/',                 # AF file written

    'min_observed_coverage': 0.5,   # same cut-off as min_pdb_coverage
    'apply_changes': True,          # False: report what would change, write nothing

    'timeout': 60,
    'retry_attempts': 3,
    'retry_delay': 2,

    'trace_ids': ['P01308', 'Q01831', 'P00740', 'P62945', 'P51587'],
}

# ============================================================================
# HELPERS
# ============================================================================

def api_get(url):
    """GET with retries. Returns the response, or None."""
    for attempt in range(CONFIG['retry_attempts']):
        try:
            r = requests.get(url, timeout=CONFIG['timeout'])
            if r.status_code == 429:
                time.sleep(int(r.headers.get('Retry-After',
                                             CONFIG['retry_delay'] * (attempt + 1))))
                continue
            return r
        except requests.exceptions.RequestException:
            time.sleep(CONFIG['retry_delay'] * (attempt + 1))
    return None


def check_alphafold(uid):
    """AlphaFold entry for this accession: {'structure_id', 'url'} or None."""
    r = api_get(f"https://alphafold.ebi.ac.uk/api/prediction/{uid}")
    if r is not None and r.status_code == 200:
        try:
            data = r.json()
        except ValueError:
            data = []
        if isinstance(data, list) and data:
            # The API can return more than one entry: take the one for this accession
            entries = [e for e in data if e.get('uniprotAccession') == uid] or data
            e = entries[0]
            url = e.get('cifUrl')
            if url:
                return {'structure_id': e.get('entryId', f'AF-{uid}-F1'), 'url': url}
    for version in ['v6', 'v5', 'v4']:
        url = f"https://alphafold.ebi.ac.uk/files/AF-{uid}-F1-model_{version}.cif"
        r = api_get(url)
        if r is not None and r.status_code == 200:
            return {'structure_id': f'AF-{uid}-F1', 'url': url}
    return None

# ============================================================================
# STEP 1: OBSERVED COVERAGE
# ============================================================================

# %%
rep = pd.read_csv(CONFIG['coverage_report'])
trim = pd.read_csv(CONFIG['trim_report'])

length = dict(zip(rep['uniprot_id'], rep['protein_length']))
trim['protein_length'] = trim['uniprot_id'].map(length)
trim['observed_coverage'] = trim['residues_kept'] / trim['protein_length']

thr = CONFIG['min_observed_coverage']
pdb_trimmed = trim[(trim['source'] == 'pdb') & (trim['status'] == 'trimmed')]
low = pdb_trimmed[pdb_trimmed['observed_coverage'] < thr]

print(f"PDB proteins trimmed:                  {len(pdb_trimmed)}")
for c in [0.2, 0.3, 0.5]:
    print(f"  observed coverage below {c:.0%}:        "
          f"{(pdb_trimmed['observed_coverage'] < c).sum()}")
print(f"To check against AlphaFold (< {thr:.0%}):  {len(low)}")

# ============================================================================
# STEP 2: LOOK UP ALPHAFOLD, DOWNLOAD
# ============================================================================

# %%
sdir, tdir = Path(CONFIG['structures_dir']), Path(CONFIG['trimmed_dir'])
switched, no_af, failed = {}, [], []

for r in tqdm(low.itertuples(index=False), total=len(low), desc="AlphaFold"):
    af = check_alphafold(r.uniprot_id)
    if af is None:
        no_af.append(r.uniprot_id)
        continue
    if not CONFIG['apply_changes']:
        switched[r.uniprot_id] = af
        continue
    resp = api_get(af['url'])
    if resp is None or resp.status_code != 200:
        failed.append(r.uniprot_id)
        continue
    (sdir / f"{r.uniprot_id}.cif").write_bytes(resp.content)
    shutil.copyfile(sdir / f"{r.uniprot_id}.cif", tdir / f"{r.uniprot_id}.cif")
    switched[r.uniprot_id] = af
    time.sleep(0.2)

print(f"Switched to AlphaFold:      {len(switched)}"
      + ("  (dry run, nothing written)" if not CONFIG['apply_changes'] else ""))
print(f"No AlphaFold model (kept):  {len(no_af)}  {no_af[:10]}")
print(f"Download failed (kept):     {len(failed)}  {failed[:10]}")

# ============================================================================
# STEP 3: UPDATE BOTH REPORTS (backed up first)
# ============================================================================

# %%
if CONFIG['apply_changes'] and switched:
    stamp = time.strftime('%Y%m%d_%H%M%S')
    for key in ('coverage_report', 'trim_report'):
        p = Path(CONFIG[key])
        backup = p.with_name(f"{p.stem}_before_obscov_{stamp}.csv")
        shutil.copyfile(p, backup)
        print(f"Backup: {backup}")

    # Coverage report: keep best_pdb_* so the PDB entry is still on record
    # Observed coverage of the trimmed PDB chain (kept for switched proteins
    # too, because the trim report keeps their PDB residue counts)
    obs = dict(zip(trim['uniprot_id'], trim['observed_coverage']))
    rep['observed_pdb_coverage'] = rep['uniprot_id'].map(obs)
    m = rep['uniprot_id'].isin(switched)
    rep.loc[m, 'source'] = 'alphafold'
    rep.loc[m, 'structure_id'] = rep.loc[m, 'uniprot_id'].map(lambda u: switched[u]['structure_id'])
    rep.loc[m, 'url'] = rep.loc[m, 'uniprot_id'].map(lambda u: switched[u]['url'])
    rep.loc[m, 'exp_method'] = 'AlphaFold prediction'
    rep.loc[m, ['resolution', 'chains']] = None
    rep.loc[m, 'reason'] = 'pdb_observed_below_min_coverage'
    rep.to_csv(CONFIG['coverage_report'], index=False)
    print(f"Updated: {CONFIG['coverage_report']}")

    # Trim report
    m = trim['uniprot_id'].isin(switched)
    trim.loc[m, 'source'] = 'alphafold'
    trim.loc[m, 'structure_id'] = trim.loc[m, 'uniprot_id'].map(
        lambda u: switched[u]['structure_id'])
    trim.loc[m, 'status'] = 'replaced_by_alphafold'
    trim['low_observed_no_alphafold'] = (trim['source'] == 'pdb') & \
        (trim['observed_coverage'] < thr)
    trim.to_csv(CONFIG['trim_report'], index=False)
    print(f"Updated: {CONFIG['trim_report']}")

# ============================================================================
# STEP 4: COUNTS
# ============================================================================

# %%
rep_now = pd.read_csv(CONFIG['coverage_report'])
print()
print("=" * 60)
print(f"Proteins:                    {len(rep_now)}")
print(f"  PDB:                       {(rep_now['source'] == 'pdb').sum()}")
print(f"  AlphaFold:                 {(rep_now['source'] == 'alphafold').sum()}")
print(f"  No structure:              {(~rep_now['available'].astype(bool)).sum()}")
print()
print("Why each source was chosen:")
print(rep_now['reason'].value_counts(dropna=False).to_string())
still_low = trim[(trim['source'] == 'pdb') & (trim['observed_coverage'] < thr)]
print()
print(f"PDB kept below {thr:.0%} observed coverage (no AlphaFold): {len(still_low)}")
print(f"  of which fewer than 30 residues: {(still_low['residues_kept'] < 30).sum()}")
print("=" * 60)

sub = trim[trim['uniprot_id'].isin(CONFIG['trace_ids'])]
print("\nProteins of interest:")
print(sub[['uniprot_id', 'source', 'structure_id', 'residues_kept',
           'protein_length', 'observed_coverage', 'status']].to_string(index=False))