# Physics closure: initial synthetic audit

Run `python -m examples.physics_closure closure.json --seed 3686 --toys 1000`
from the checkout. Two runs produced byte-identical JSON. No experiment data.

## Findings

- A flat template on curved background produced 216.1 +/- 1.0 spurious signal
  counts at zero injection. The correct shape gave 2.0 +/- 1.1. Changing the
  normalization alone cannot repair this misspecification.
- Sparse controls: 2D weighting failed in 182/1000 experiments; even among
  the remaining 818 the bias was -136.2 +/- 13.0. Conditional 95% coverage of
  93.2% hides that only about 76% of all attempts returned a covering interval.
  Do not discard unsupported fits silently or select binning on the test set.
- With a pure correlation shift, 1D weighting leaves +100.4 +/- 1.5 bias;
  2D weighting gives +0.4 +/- 1.7. A signal efficiency mismatch survives both.

| Scenario | Nominal bias | 1D bias | 2D bias | 2D coverage (95%) |
|---|---:|---:|---:|---:|
| Agreement | -2.2 | -2.0 | -2.2 | 94.7% |
| Marginal shift | 108.3 | 1.7 | 1.4 | 93.6% |
| Correlation only | 100.1 | 100.4 | 0.4 | 94.9% |
| Cell mixture | 192.0 | 85.2 | -2.2 | 95.8% |
| Efficiency mismatch | -52.5 | -52.9 | -53.2 | 77.2% |
| Sparse control | -0.8 | -125.4 | -136.2 | 93.2% |
| Duplicated controls | -1.2 | -0.9 | -1.4 | 94.8% |

## Design and limits

Seven counting scenarios use 400 expected signal events and 1000 expected
background events before selection. Four cells have fixed passing probabilities.
Independent Poisson control data and MC each have expected size 4000 (12 in
the sparse study). Duplicate controls share an event key and split unit weight.
Efficiency is assumed 0.75, generated at 0.65 only in the mismatch test.
The yield is (observed - estimated background)/0.75. The first-order variance
uses independent Poisson counts and control ratio errors; 1D factors are shared
across y cells. These are Gaussian intervals, not bootstrap coverage tests.
The two-template fit uses a signed least-squares projection with Poisson plug-in
errors, known templates and identical random draws across model choices.
Coverage counts only valid trials. Its approximate binomial Monte Carlo error
near 95% is 0.69 percentage points for 1000 trials. Bias errors are standard
errors of the mean. These tests do not establish experimental closure.

## Code audit

Two reproduced failures are now regression tests: a same-length reordering of
event keys before split export, and a truncated key array incorrectly clearing
an independent sample. Save splits with the ordered key digest from a fresh
read; archived supervised runs still use their own manifest digest. Swapping
candidates within one event cannot be detected with event keys alone. Keep
candidate-level identifiers for score reconciliation. Conditional scan coverage,
cross-bin correlations for shared candidates, and real fit adapters remain open.
