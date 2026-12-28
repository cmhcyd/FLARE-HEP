# Release history

## FLARE v1.0.0-rc.1 (Python 1.0.0rc1)

- Audit declared event keys and support predefined or file-level supervised holdouts.
- Report background composition and additive acceptance deviations by category.
- Reject overlapping event keys during grouped CLI training with external inputs.
- Honor probability output for labeled inference and distinguish undefined rates from zero.
- Separate CLI training and split seeds. Add a synthetic workflow from training to evaluation.

## FLARE v1.0.0-beta.1 (Python 1.0.0b1)

- The wheel installs only `flare_hep`. See [migration](docs/MIGRATION.md)
  for changed Python imports and preserved built-in model paths in JSON.
- `flare-hep --version` identifies the installed distribution. The source
  distribution includes the examples, documentation and citation metadata.
- Signal-efficiency scans also report the strict development efficiency to
  expose score ties. The decision remains inclusive.

## FLARE 0.9.1

- Run CPU regression and installed-package checks on Python 3.11 and 3.14.
- Show JSON training, ROOT inference and standalone evaluation in CLI help.
- Report unreadable or malformed training JSON without a Python traceback.
- Supervised training rejects byte-identical input files, including renamed
  copies. Input fingerprints include the ROOT tree cycle and entry count.
  `constant_group_keys` in the audit lists event key columns constant across
  all input rows. Neither check proves generator-level independence.

- `model.CE.CE()` keeps its scalar mean. Explicit `reduction='none'` now
  returns per-candidate losses. Use `mean` for the previous scalar behavior.
- Both focal loss import paths share one implementation and support event
  weights. The capitalized path retains its alpha-first signature.
- Isolate the short training plot check and skip rendering in tick-only tests.

## FLARE 0.9.0

- New project name, documentation, artwork and local `flare-hep` entry point.
- Preserved model paths, data schemas, training settings and Optuna study names.

## DeepLPA v0.8.0

The [benchmark source](https://github.com/cmhcyd/FLARE-HEP/tree/1300e4ed0bab7bc02ea92b56f8fc58820954cb4e)
predates the rename. All prior tags retain their original names and contents.
