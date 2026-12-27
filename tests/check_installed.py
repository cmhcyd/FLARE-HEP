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
with uproot.open(client / 'scored.root') as root:
    assert len(root['Events']['supervised_score'].array()) == 160

evaluation = dict(target='label', group_by=['event'], evaluation_unit='event', development=[],
                  samples={'test': ['scored.root']}, cuts={}, weights={'nominal': '1'},
                  models={'NN': {'score': 'supervised_score', 'working_point': {'objective': 'fixed', 'threshold': .5}}},
                  bootstrap_reps=0, seed=7, run_dir='evaluation')
(client / 'evaluation.json').write_text(json.dumps(evaluation))
run(python, '-m', 'flare_hep.utils.evaluate', '--config', 'evaluation.json')
assert (client / 'evaluation/report.json').exists()
print('isolated wheel: version, training, inference and evaluation passed')
