# Release history

## FLARE 0.9.1rc1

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
