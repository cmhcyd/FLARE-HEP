# Upgrading FLARE

## 0.9.1 to 1.0 development

Install the new wheel in its own environment. Do not run the migration check
inside an old checkout: its local modules may hide packaging mistakes.
`flare-hep --version` must agree with `python -m flare_hep --version`.

| 0.9 installed interface | 1.0 candidate interface |
|---|---|
| `flare-hep --config train.json` | unchanged |
| `python -m main` | `python -m flare_hep` |
| `python -m utils.supervised` | `python -m flare_hep.utils.supervised` |
| `python -m utils.evaluate` | `python -m flare_hep.utils.evaluate` |
| `python -m cwola.cli` | `python -m flare_hep.cwola.cli` |
| `from main import train_supervised` | `from flare_hep.main import train_supervised` |
| `from utils.supervised import predict_supervised` | `from flare_hep.utils.supervised import predict_supervised` |
| `from utils.evaluate import run_evaluation` | `from flare_hep.utils.evaluate import run_evaluation` |

These are the proposed stable entry points, not a promise to support every
internal helper. Source-only short commands in older examples are not wheel
entry points. For other imports, prefix `model`, `utils`, `strategy` and
`cwola` with `flare_hep.`. Functions starting with `_` are private.

In JSON, keep built-in class paths such as `model.MLP.MLP`. The `model.` prefix
is reserved for built-ins. Install custom classes under a distinct importable
package in both training and replay environments. Keep the original environment
for historical checkpoints with external classes. Verify both probability
columns and row order on a fixed input before migrating a production analysis.

For a historical result, cite the actual run version, not the latest release.
The original DeepLPA benchmark used 0.8.0; new packaging tests do not update
that provenance.

## DeepLPA to FLARE 0.9

FLARE 0.9.0 is the first version under the new name. For a fresh checkout:

```bash
git clone https://github.com/cmhcyd/FLARE-HEP.git
cd FLARE-HEP
```

From the checkout, use `python -m pip install -e .` in a dedicated environment,
or `python -m pip install -e '.[hpo]'` for Optuna. `import flare_hep` exposes
the installed version. Training and inference still use the original CLI flags,
JSON workflows and Python class paths. Do not edit checkpoint keys, scaler files,
or historical output directories. Keep input order and preprocessing unchanged.

To resume a journal, append `--hpo_storage PATH --hpo_study_name NAME --hpo_resume`
to the original Optuna command. For a study created using the default, NAME is
`deeplpa`. Use a different name for a new study, for example `flare_hep_auc`.

Existing HTTPS clones of `Project_DeepLPA` can run
`git remote set-url origin https://github.com/cmhcyd/FLARE-HEP.git`.
For SSH clones retain the SSH transport. A new clone is unnecessary.
