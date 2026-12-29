"""Run against an installed wheel: python check_installed.py NEW_CLIENT_DIR."""
import json
from importlib.metadata import version
import shutil
from pathlib import Path
import subprocess
import sys

import numpy as np
import uproot


client = Path(sys.argv[1]).resolve()
client.mkdir(parents=True)
for name in ('main.py', 'utils/__init__.py', 'model/__init__.py'):
    path = client / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('raise RuntimeError("foreign module imported")\n')

def run(*args):
    result = subprocess.run(args, cwd=client, text=True, capture_output=True)
    assert result.returncode == 0, (args, result.stdout, result.stderr)
    return result.stdout

python = sys.executable
entry = shutil.which('flare-hep')
assert run(entry, '--version').strip() == version('flare-hep')
assert run(python, '-m', 'flare_hep', '--version').strip() == version('flare-hep')
run(python, '-c', "import sys; before = sys.path[:]; import flare_hep.main as m; "
    "assert sys.path == before; assert not {'main', 'utils', 'model'} & sys.modules.keys(); "
    "assert m.import_class('model.MLP.MLP').__module__ == 'flare_hep.model.MLP'")

i = np.arange(160)
fields = dict(label=i % 2, quality=np.ones(160), momentum=i * 1., mass=i * .2,
              energy=i * .3, event=2**55 + i, tag=np.where(i < 10, 2, np.where(i < 15, -1, 1)), source=i % 3)
with uproot.recreate(client / 'train.root') as root:
    root.mktree('Events', fields)
config = dict(data={'train': ['train.root']}, tree_name='Events', features=['quality', 'momentum'],
              target='label', pos_class=1, group_by=['source', 'event'], split_seed=17, val_ratio=.2,
              selection={'train': 'quality > 0', 'eval_only': 'tag == 2', 'exclude': 'tag < 0'},
              audit={'group_by': ['source', 'tag']}, model_class='model.MLP.MLP',
              model_args={'hidden_dim': 16}, loss_class='torch.nn.CrossEntropyLoss',
              batch_size=64, epochs=1, lr=.001, device='cpu', run_dir='run')
(client / 'train.json').write_text(json.dumps(config))
run(entry, '--config', 'train.json')
assert (client / 'run/manifest.json').exists()
run(python, '-m', 'flare_hep.utils.supervised', '--run_dir', 'run', '--files', 'train.root', '--output', 'scored.root')
run(python, '-m', 'flare_hep.utils.supervised', '--run_dir', 'run', '--files', 'train.root', '--output', 'stream.root', '--step_size', '32')
run(python, '-c', "from flare_hep.utils.model_provenance import verify_sidecar; "
    "from flare_hep.utils import modeling_bias, distribution_audit; "
    "assert verify_sidecar('stream.root',run_dir='run')['status']=='artifact_consistent'")
with uproot.open(client/'scored.root') as full, uproot.open(client/'stream.root') as streamed:
    for key in ('event','supervised_selected','supervised_score'):
        a,b = [f['Events'][key].array(library='np') for f in (full,streamed)]
        np.testing.assert_allclose(a,b,rtol=0,atol=1e-6 if key=='supervised_score' else 0)
with uproot.open(client / 'scored.root') as root:
    assert len(root['Events']['supervised_score'].array()) == 160

evaluation = dict(target='label', group_by=['event'], evaluation_unit='event', development=[],
                  samples={'test': ['scored.root']}, cuts={}, weights={'nominal': '1'},
                  models={'NN': {'score': 'supervised_score', 'working_point': {'objective': 'fixed', 'threshold': .5}}},
                  bootstrap_reps=0, seed=7, run_dir='evaluation')
(client / 'evaluation.json').write_text(json.dumps(evaluation))
run(python, '-m', 'flare_hep.utils.evaluate', '--config', 'evaluation.json')
assert (client / 'evaluation/report.json').exists()

# A second schema: nested tree, zero as signal and repeated event numbers across sources.
for source in (0, 1):
    with uproot.recreate(client / f'source{source}.root') as root:
        root.mktree('Reco/Candidates', dict(batch=np.full(len(i), source), record=2**60+i,
                    kind=i % 2, angle=np.cos(i), duration=i*.1, process=i % 5))
config.update(data={'train':['source0.root','source1.root']}, tree_name='Reco/Candidates',
              target='kind', pos_class=0, features=['angle','duration'], group_by=['batch','record'],
              split={'method':'source'}, val_ratio=.5, audit={}, selection={}, run_dir='alt')
(client / 'alt.json').write_text(json.dumps(config))
run(entry, '--config', 'alt.json')
run(python, '-m', 'flare_hep.utils.supervised', '--run_dir', 'alt', '--files',
    'source0.root', 'source1.root', '--output', 'alt.root')
with uproot.open(client / 'alt.root') as root:
    tree = root['Reco/Candidates']
    np.testing.assert_array_equal(tree['record'].array(library='np'), np.tile(2**60+i, 2))
    np.testing.assert_array_equal(tree['batch'].array(library='np'), np.repeat([0,1], len(i)))
    background = tree['kind'].array(library='np') != 0
    accepted = tree['supervised_score'].array(library='np') >= .5
evaluation.update(tree_name='Reco/Candidates', target='kind', pos_class=0, group_by=['batch','record'],
                  samples={'replay':['alt.root']}, run_dir='alt_eval',
                  observables={'time':dict(column='duration', bins=[0,8,16])},
                  composition={'observable':'time','category':'process'})
(client / 'alt_eval.json').write_text(json.dumps(evaluation))
run(python, '-m', 'flare_hep.utils.evaluate', '--config', 'alt_eval.json')
parts = json.loads((client / 'alt_eval/report.json').read_text())['composition']
assert sum(r['count_before'] for r in parts) == len(i)
assert sum(r['count_after'] for r in parts) == np.count_nonzero(background & accepted)
print('isolated wheel: version, training, inference and evaluation passed')
