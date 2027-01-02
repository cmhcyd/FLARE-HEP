"""Rebuild the 180-row table and the paired comparison figure."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import sys

datasets = ['MAGIC', 'HIGGS', 'SUSY']
reference = pd.read_csv(Path(__file__).with_name('reference.csv'))
if len(sys.argv) == 1:
    r = reference
else:
    root = Path(sys.argv[1])
    r = pd.concat([pd.read_csv(root/f'{ds}-{split}'/'scores.csv').assign(split=split)
                   for ds in datasets for split in range(3686, 3691)], ignore_index=True)
    r = r[reference.columns]
keys = ['dataset', 'model', 'split', 'seed']
assert not r.duplicated(keys).any()
assert set(r[keys].itertuples(index=False, name=None)) == set(
    pd.MultiIndex.from_product([datasets, ['standard', 'bdt', 'ple', 'tree_ple'],
                                range(3686, 3691), range(709, 712)]))
assert len(r) == 180 and np.isfinite(r[['auc', 'signal', 'background']]).all().all()
metrics = ['auc', 'signal', 'background']
by = r.groupby(['dataset', 'model', 'split'])[metrics]
means = by.mean()
summary = means.groupby(level=[0, 1]).mean()
summary = summary.join(means.groupby(level=[0, 1]).std().add_suffix('_sd_splits'))
summary = summary.join(by.std().groupby(level=[0, 1]).mean().add_suffix('_mean_sd_seeds'))
summary.to_csv('summary.csv')
print(summary.round(5).to_string())
fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharey=True)
for ax, metric, title in zip(
    axes, ['auc', 'background'], ['AUC difference', 'Background efficiency difference']
):
    matrix = means[metric].unstack('model')
    diff = matrix.sub(matrix.standard, axis=0) * 100
    ax.axvline(0, color='#5e6977', lw=1, ls='--')
    for i, ds in enumerate(datasets):
        for offset, model, label, c in [
            (.22, 'bdt', 'BDT', '#576982'),
            (0, 'ple', 'Quantile PLE', '#007969'),
            (-.22, 'tree_ple', 'Tree PLE', '#c15118'),
        ]:
            v = diff.loc[ds, model].values
            ax.scatter(v, np.full(5, 2-i+offset), s=23, facecolor='none', edgecolor=c, alpha=.85)
            ax.scatter(v.mean(), 2-i+offset, marker='D', color=c, s=28,
                       label=label if i == 0 else None)
            print(ds, metric, model, round(v.mean(), 4), int((v > 0).sum()), int((v < 0).sum()))
    ax.set_title(title, fontsize=12)
    ax.set_yticks([2, 1, 0], datasets)
    ax.set_xlabel('Percentage points vs. standard MLP')
    ax.spines[['right', 'top']].set_visible(False)
    ax.grid(axis='x', alpha=.15)
    ax.set_ylim(-.48, 2.48)
fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=3, frameon=False)
fig.text(.5, .03, 'Open circles: five split means (three seeds each). Diamonds: mean of the five paired differences.',
         ha='center', fontsize=9)
fig.tight_layout(rect=(0, .07, 1, .91))
fig.savefig('comparison.pdf')
fig.savefig('comparison.png', dpi=180)
