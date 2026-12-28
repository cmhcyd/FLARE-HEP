"""Run from the checkout: python -m examples.composition_cpu_demo OUTPUT"""
import argparse
import json
from pathlib import Path

import numpy as np
import uproot

from utils.evaluate import run_evaluation


def demo(out):
    out.mkdir(parents=True, exist_ok=False)
    # Equal background totals in both bins. Only the process mixture changes.
    x, process, rank = np.indices((2, 3, 100))
    counts = np.array([[20, 80, 50], [80, 20, 50]])
    keep = rank < counts[x, process]
    score = (rank + .5) / counts[x, process] + np.array([.3, -.3, .4])[process]
    with uproot.recreate(out/'sample.root') as f:
        f.mktree('Records', dict(x=x[keep]+.5, process=process[keep],
                                  label=(process[keep]==2).astype(int), score=score[keep]))
    cfg = dict(tree_name='Records', target='label', samples={'toy':[str(out/'sample.root')]},
               run_dir=str(out/'results'), observables={'position':dict(column='x', bins=[0,1,2])},
               composition=dict(category='process', observable='position'),
               models={'fixed':dict(score='score', working_point=dict(objective='fixed', threshold=.5))})
    (out/'config.json').write_text(json.dumps(cfg, indent=2))
    rows = run_evaluation(cfg)['composition']
    assert len(rows)==4
    for b, expected in enumerate((-36, 36)):
        parts = [r for r in rows if r['low']==b]
        accepted = sum(r['count_after'] for r in parts)
        assert accepted == [32,68][b]
        delta = sum(r['contribution_pp'] for r in parts)
        np.testing.assert_allclose(delta, expected)
        np.testing.assert_allclose([r['retention'] for r in parts], [.8,.2])
        print(f'Bin {b+1}: {accepted}/100 background rows retained, deviation {delta:+.1f}%')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    demo(parser.parse_args().output)
