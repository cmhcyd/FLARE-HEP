"""Run `python examples/supervised_wp_cpu_demo.py` from the project root.

The demo creates temporary labeled inputs and a feature-only replay sample.
Use --workdir NEW_PATH to keep outputs. Inside that directory, training is
`python /path/to/main.py --config config.json`; replay from the project root:
`python -m utils.supervised --run_dir DIR/run --files DIR/blind.root --output DIR/new.root`.
For an external labeled reference set working_point.files to a file list;
otherwise the validation targets define the inclusive threshold. For a fixed
cut replace working_point with threshold (default 0.5).
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import uproot

PROJECT = Path(__file__).resolve().parents[1]


def sample(start=0, n=256):
    rng = np.random.default_rng(17+start)
    group = np.arange(n)//2
    label = group%2
    return dict(x=rng.normal(size=n)+label, y=rng.normal(size=n), label=label, event=2**55+start+group,
                period=(group//2)%2, mass=rng.random(n), weight=np.where(group%5==0,-.5,1.), scale=np.ones(n))


def write_root(path, fields):
    with uproot.create(path) as out:
        out.mktree('Events', fields)
    return str(path)


def demo(base, weighted=False, physics=False):
    write_root(base/'training.root', sample())
    test = sample(500,128)
    write_root(base/'test.root', test)
    write_root(base/'blind.root', {k:test[k] for k in ('x','y')})
    config = json.loads((PROJECT/'examples/supervised_wp.example.json').read_text())
    if physics:
        config['disco'] = {'protected':['mass'], 'lambda':.1, 'subset':0}
        config['physics_losses'] = {'Mass moment':dict(strategy='background_moment',
                                                     auxiliary_columns=['mass'], coefficient=5.)}
        config['epochs'] = 6
    if weighted:
        config['event_weights'] = dict(train=dict(expression='1 + period'),
            validation=dict(expression='1 + period'), calibration=dict(expression='scale'),
            evaluation=dict(nominal='scale', signed='weight * scale'), evaluation_unit='event',
            weight_distribution='divide_by_candidate_count', bootstrap_reps=100, seed=23)
    (base/'config.json').write_text(json.dumps(config, indent=2))
    subprocess.run([sys.executable,str(PROJECT/'main.py'),'--config','config.json'],cwd=base,check=True)
    subprocess.run([sys.executable,'-m','utils.supervised','--run_dir',str(base/'run'),
                    '--files',str(base/'blind.root'),'--output',str(base/'replay.root')],cwd=PROJECT,check=True)
    with np.load(base/'run/predictions.npz') as pred, uproot.open(base/'replay.root') as replay:
        for key in ('score','selected'):
            np.testing.assert_array_equal(pred[key][-128:],replay['Events']['supervised_'+key].array(library='np'))
        test['score'] = replay['Events']['supervised_score'].array(library='np')
    manifest = json.loads((base/'run/manifest.json').read_text())
    threshold = manifest['working_point']['threshold']
    write_root(base/'scored.root', test)
    evaluation = {k: config[k] for k in ('tree_name', 'target', 'pos_class', 'group_by')}
    evaluation.update(samples={'test':['scored.root']}, run_dir='results',
                      models={'ensemble':dict(score='score', working_point=dict(objective='fixed', threshold=threshold))},
                      observables={'mass':dict(column='mass', bins=[0, .25, .5, .75, 1])},
                      composition=dict(category='period', observable='mass'))
    (base/'evaluation.json').write_text(json.dumps(evaluation, indent=2))
    subprocess.run([sys.executable, '-m', 'utils.evaluate', '--config', str(base/'evaluation.json')],
                   cwd=base, env=dict(os.environ, PYTHONPATH=str(PROJECT)), check=True)
    parts = json.loads((base/'results/report.json').read_text())['composition']
    assert sum(r['count_before'] for r in parts) == 64
    assert sum(r['count_after'] for r in parts) == np.count_nonzero((test['label']==0) & (test['score']>=threshold))
    report = json.loads((base/'run/diagnostics.json').read_text())
    assert len(report['rows'])==4
    if physics:
        assert manifest['raw_features']==['x','y']
        for member in manifest['members']:
            for row in member['history']:
                expected = row['classification_loss'] + .1*row['penalty_loss'] + 5*row['physics_losses']['Mass moment']
                np.testing.assert_allclose(row['loss'], expected, rtol=1e-6)
        print('PASS: classification + DisCo + background moment, feature-only replay')
    if weighted:
        metrics = json.loads((base/'run/weights.json').read_text())['evaluation']
        assert metrics['signed']['auc'] is None and metrics['nominal']['auc'] is not None
        print('Weighted evaluation: 64 independent events, nominal AUC', metrics['nominal']['auc'])
    print('PASS: 2 seeds, validation WP, 128 unlabeled replay rows, 64 background candidates before selection')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workdir',type=Path)
    parser.add_argument('--weighted', action='store_true')
    parser.add_argument('--physics', action='store_true')
    args = parser.parse_args()
    if args.workdir:
        args.workdir.mkdir(parents=True)
        demo(args.workdir.resolve(), args.weighted, args.physics)
    else:
        with TemporaryDirectory() as d: demo(Path(d), args.weighted, args.physics)
