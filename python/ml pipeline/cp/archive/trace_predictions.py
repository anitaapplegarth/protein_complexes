# %%
"""
Average prediction for the trace proteins, per model and tier, old vs new.

For each task, reads the old and new sweep predictions.csv and reports, for
each trace protein:
  - n_test : number of splits in which the protein was in the test set
  - score  : mean raw prediction (probabilities, except RBF-SVM, which is a
             decision value on a different scale)
  - pct    : mean percentile rank within that split's test set
             (1.0 = ranked top). Comparable across models and old vs new.

A task whose files are not found yet is skipped, so this can be run before
all the new sweeps have finished.
"""

from pathlib import Path

import pandas as pd

# ============================================================================
# CONFIGURATION
# ============================================================================

SWEEP = Path('/home/reub0580/github/protein_complexes/python/ml pipeline/cp/archive')   # folder holding the sweep outputs

CONFIG = {
    'files': {
        # task: (old predictions, new predictions)
        'ess':    (SWEEP / 'model_sweep_ownchains_old/cp_ess/predictions.csv',
                   SWEEP / 'model_sweep_ownchains/cp_ess/predictions.csv'),
        'hpa':    (SWEEP / 'model_sweep_ownchains_old/cp_hpa/predictions.csv',
                   SWEEP / 'model_sweep_ownchains/cp_hpa/predictions.csv'),
        'chembl': (SWEEP / 'model_sweep_ownchains_old/cp_chembl/predictions.csv',
                   SWEEP / 'model_sweep_ownchains/cp_chembl/predictions.csv'),
    },
    'trace_ids': {
        'O15392': 'survivin',
        'Q53HL2': 'borealin',
        'Q96GD4': 'Aurora B',
        'Q9NQS7': 'INCENP',
        'P07333': 'CSF1R',
        'P09603': 'CSF1',
        'Q6ZMJ4': 'IL34',
    },
    'tiers': ['pairwise', 'hypergraph', 'hb_graph'],
    'output_csv': Path('trace_predictions_old_vs_new.csv'),
}

pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 20)

# ============================================================================
# HELPERS
# ============================================================================

def summarise(path, version):
    """Mean score and mean percentile rank per (protein, model, tier)."""
    d = pd.read_csv(path)
    # Percentile rank within each (model, tier, split) test set, before filtering
    d['pct'] = d.groupby(['model', 'tier', 'split_index'])['pred_proba'].rank(pct=True)
    d = d[d['ProteinId'].isin(CONFIG['trace_ids'])]
    out = (d.groupby(['ProteinId', 'model', 'tier'])
             .agg(true_label=('true_label', 'first'),
                  n_test=('split_index', 'nunique'),
                  score=('pred_proba', 'mean'),
                  pct=('pct', 'mean'))
             .reset_index())
    out['version'] = version
    return out

# ============================================================================
# RUN
# ============================================================================

# %%
results = []
for task, (old_path, new_path) in CONFIG['files'].items():
    parts = [summarise(p, v) for p, v in ((old_path, 'old'), (new_path, 'new'))
             if Path(p).exists()]
    if not parts:
        print(f"[skip] {task}: no predictions files found")
        continue
    t = pd.concat(parts)
    t['task'] = task
    results.append(t)

    print('=' * 90)
    print(f"{task.upper()}  (mean percentile rank in test set; 1.0 = top)")
    print('=' * 90)
    for pid, name in CONFIG['trace_ids'].items():
        sub = t[t['ProteinId'] == pid]
        if sub.empty:
            print(f"\n{pid} ({name}): not in any test set")
            continue
        n = sub.groupby('version')['n_test'].max().to_dict()
        print(f"\n{pid} ({name})  label={int(sub['true_label'].iloc[0])}  "
              f"test splits: " + ', '.join(f"{k} {v}" for k, v in sorted(n.items(), reverse=True)))
        wide = (sub.pivot_table(index='model', columns=['tier', 'version'], values='pct')
                   .reindex(columns=CONFIG['tiers'], level=0))
        wide = wide[[c for t_ in CONFIG['tiers'] for c in wide.columns if c[0] == t_]]
        print(wide.round(2).to_string())

# %%
if results:
    allres = pd.concat(results, ignore_index=True)
    allres.to_csv(CONFIG['output_csv'], index=False)
    print(f"\nSaved: {CONFIG['output_csv'].resolve()}")