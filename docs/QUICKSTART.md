# From ROOT input to an acceptance report

Use Python 3.11+ in a fresh environment. Run these commands from the source
checkout or extracted source package, not from a wheel-only directory. The
example creates its own inputs. Uproot handles ROOT I/O.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6'
python -m pip install .
flare-hep --version
python examples/supervised_wp_cpu_demo.py --workdir demo-train
```

Choose a new directory each time. Look for `PASS` and open
`demo-train/results/report.pdf`. No expected AUC is prescribed. Instead, the
example checks that both inference paths agree and that selected counts match
the scores. There are 128 evaluation candidates, 64 of them background.
There are two candidates per event; the final report counts candidates.

## What happens

1. `config.json` trains two classifiers. Events stay together using `period`
   and `event`. The validation signal scores set a 90% retention target; the
   resulting threshold is recorded in `run/manifest.json`. A target does not
   guarantee the same retention on another sample.
2. `blind.root` contains only `x` and `y` from the synthetic test sample.
   FLARE reconstructs `abs_y` and writes `replay.root`. The example compares
   every score and decision with the labeled version, in original row order.
3. `scored.root` combines those scores with the corresponding labeled rows.
   `evaluation.json` uses the frozen threshold, not a second optimization.
   `results/cutflow.csv` gives total yields. `results/composition.csv` splits
   background by period in each mass bin. This last comparison is unweighted,
   including when `--weighted` is used for the separate training diagnostics.

## Replay with the installed commands

From the generated `demo-train` directory, use a new output name:

```bash
python -m flare_hep.utils.supervised --run_dir run --files test.root --output replay-labeled.root
python - <<'PY'
import json
from pathlib import Path
cfg = json.loads(Path('evaluation.json').read_text())
cfg['samples'] = {'test': ['replay-labeled.root']}
cfg['models']['ensemble']['score'] = 'supervised_score'
cfg['run_dir'] = 'replay-results'
Path('replay-evaluation.json').write_text(json.dumps(cfg, indent=2))
PY
python -m flare_hep.utils.evaluate --config replay-evaluation.json
```

Compare the two cutflows. They describe the same sample, not two independent
measurements. Use trusted checkpoints only. For your data, change `tree_name`,
`features`, `target`, `pos_class` and `group_by` together with the corresponding
evaluation settings. Keep evaluation files separate from training and threshold
calibration. Remove `composition` if no category column is available. The
[evaluation guide](EVALUATION.md) defines the weight and bin conventions.
