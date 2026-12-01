"""
Repeated random structural-group-level splits -- essentiality labels.

All logic lives in split_common.py; this file is configuration only.

LABELS: OGEE v3 + DepMap, from cp/essentiality.csv (columns ProteinId,
target, category). target is already binarised upstream:
    Core                    -> 1  -> Essential
    Cancer, Non-essential   -> 0  -> Non-essential
    No data (empty target)  ->       dropped to Unknown, excluded
782 essential, 2,538 non-essential, 74 no data (3,394 proteins).
"""

from split_common import run_splits

BASE = '/home/reub0580/github/protein_complexes/data/lookup_tables'


def binarise_essentiality(raw):
    """1 -> Essential; 0 -> Non-essential; empty (read as NaN) -> dropped."""
    if raw == 1:
        return 'Essential'
    if raw == 0:
        return 'Non-essential'
    return None


CONFIG = {
    'task_description': 'Essentiality Labels (OGEE v3 + DepMap)',

    # ---- Input files -------------------------------------------------------
    'group_mapping':      f'{BASE}/cp_v2/mapping_struct.csv',   # v2: trimmed, one chain per protein
    'complex_membership': f'{BASE}/cp/stoich_protein.csv',
    'label_file':         f'{BASE}/cp/essentiality.csv',

    # ---- Input column names ------------------------------------------------
    'col_group_protein':   'uniprot_id',
    'col_group_id':        'group_id',
    'col_complex_id':      'ComplexId',
    'col_complex_protein': 'ProteinId',
    'col_label_protein':   'ProteinId',
    'col_label_value':     'target',

    # ---- Label scheme ------------------------------------------------------
    'label_scheme': {
        'positive': 'Essential',
        'negative': 'Non-essential',
        'noun':     'essential',
        'binarise': binarise_essentiality,
    },

    # ---- Output files ------------------------------------------------------
    'output_all_splits':   f'{BASE}/cp_v2/ess_protein_splits.csv',
    'output_balance':      f'{BASE}/cp_v2/ess_split_balance.csv',
    'output_summary':      f'{BASE}/cp_v2/ess_split_summary.txt',
    'output_rate_by_size': f'{BASE}/cp_v2/avg_essentiality_by_group_size.csv',

    # ---- Split parameters --------------------------------------------------
    'n_splits':    50,
    'train_ratio': 0.80,
    'test_ratio':  0.20,
    'base_seed':   42,

    'max_size_deviation': 5.0,   # pp -- acceptable range [15%, 25%]

    # Looser than the drug-target tasks (4.5pp vs 1.5pp) because the global
    # essential rate (~24%) is far higher, so the same absolute pp tolerance
    # would be proportionally much tighter.
    'max_label_rate_deviation': 4.5,

    'max_attempts': 25,

    # False: stop before splitting if any output file already exists
    'overwrite': False,

    # ---- Validation tuning -------------------------------------------------
    'validate_abs_tol':            0.15,
    'validate_min_groups':         3,
    'min_test_groups_per_bucket':  1,
    'strict_duplicate_check':      False,
    'require_full_n_splits':       True,

    # ---- Bucket ablation ---------------------------------------------------
    'stratify_by_bucket': True,
    'unstrat_suffix':     '_unstrat',
}


# %%
if __name__ == '__main__':
    run_splits(CONFIG)