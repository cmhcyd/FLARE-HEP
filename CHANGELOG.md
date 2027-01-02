# Release history

## FLARE v1.2.0

- Add `flare_hep.ple` for adaptive tree PLE and learnable tree boundaries with optional periodic/ReLU features. Existing training configurations are unchanged.
- Include [UCI reproduction scripts and aggregate metrics](benchmarks/public/README.md) in the source distribution. The reported runs used FLARE v1.0.0.

## FLARE v1.1.0

Includes the changes listed under both candidates below. No runtime changes
since RC2. Existing supervised training configurations and the default
whole-file inference path are unchanged. The optional PyROOT example is
not a runtime dependency.

## FLARE v1.1.0-rc.2 (Python 1.1.0rc2, local candidate)

- Read scalar TTree string candidate IDs, including object arrays of strings.
  Add a disk-backed `summary_only=True` comparison for large archives.
- Warn on invalid scores by default; add strict mode and explicit interval endpoints.
- Report constant keys, repeated-row fraction and mean rows per group in external audits.
- Provide an optional unbinned PyROOT adapter example, without new core dependencies.

## FLARE v1.1.0-rc.1 (Python 1.1.0rc1, local candidate)

- Stream supervised ROOT inference with `--step_size`; whole-file replay remains the default.
- Write a provenance sidecar with supervised predictions. Check model artifacts,
  compare scores by candidate identity, and audit overlap against stored splits.
- Add grouped distribution probes and optional variable-pair diagnostics to reports.
- Propagate control weights and signal efficiency factors through frozen selections.
  Export correlated MC templates and paired bootstrap covariance for external fits.
- Include CPU examples for conditional scans and closure. The analysis owns the
  likelihood, background functions, control assumptions and systematic assignments.

## FLARE v1.0.0 (changes since beta.1)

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
