# Modeling bias propagation (CPU)

RC2: `score_window(scores, low, high, closed='left', nonfinite='raise')`
implements `[low, high)` and rejects invalid scores inside the region. Defaults
are `closed='both'` and `nonfinite='warn'` (exclude with a count). Also supports
`right` and `neither`. In `read_samples` and `audit_sources`, `repeated_fraction`
is `(rows-groups)/rows`, not a duplicate-event probability. `review_keys` flags
constant fields or at least ten rows per group on average, not automatic rejection.

Optional: `python -m examples.roofit_unbinned_demo` uses PyROOT and synthetic
unbinned data. Replace `fit(values)` with your own fit. It must return a signal
yield or `None` on failure. This example assumes one candidate per event and
recomputes signal efficiency inside the paired bootstrap.

FLARE prepares frozen selections, templates and correlated statistics. The
analysis defines the fit range, background and signal PDFs, constraints,
likelihood and convergence criteria in RooFit or another external fitter.
Models in synthetic examples are test fixtures only. No fitting is required
to obtain MC templates.

```python
from flare_hep.utils import modeling_bias as mb

templates = mb.mc_templates(event_ids, {
    'left': (mass, selected & (x < 0), weight),
    'right': (mass, selected & (x >= 0), weight),
    'left_up': (mass, selected & (x < 0), weight_up),
}, edges=mass_edges)
```

All views share row order and event IDs. `sumw` and `error` are indexed by
view then bin. The dense `covariance` follows the same flattened order. For
each event, sum its candidate weights per cell to a vector v, then sum v vT
over events (Poisson event counts, fixed weights, no shape normalization).
This includes MC statistical correlations across views, not the size or
prior of the systematic variation. Signed weights are supported; negative
bins are not Poisson expectations. Supply an analysis-specific likelihood.

Run from the checkout with its dependencies installed:

```sh
python -m examples.modeling_bias_cpu_demo bias-demo --seed 3686
python -m unittest tests.test_modeling_bias tests.test_bias_samples tests.test_bias_closure
```

Use a new output directory. The example writes eight synthetic ROOT trees and
`report.json`. It never trains the classifier. The generated data contain 400
signal entries before selection. The example deliberately shifts the background
inputs in data, and uses finite bins, not the generating density ratio. Numerical
results repeat for the same seed; file paths, ROOT metadata and digests can vary.

## Interface

Import `from flare_hep.utils import modeling_bias as mb`. The example contains
the complete adapters for the following functions.

- `read_samples(samples, tree=..., event_keys=..., columns=...)` reads local
  ROOT files with scalar branches. Supply every split, including training and
  validation (keys alone suffice), as `role: [paths]`. Use stable, globally
  meaningful integer identifiers, including production and shard when needed.
  Never include a split label or candidate index to manufacture disjointness.
  Overlapping events across roles and duplicate files are rejected. The report
  records file and group SHA-256 digests, not a proof about omitted samples,
  reused generator seeds or events assigned new identifiers. Keep it private.
- `score_window(score, low, high, region=mask)` selects both endpoints and
  intersects the selection with a Boolean mask. Use disjoint control and
  inference events. These are candidate decisions; event grouping for errors
  does not implement a best-candidate rule. Apply that rule before counting.
- `control_weights(data, background, edges=[x_edges, y_edges], contamination=...)`
  takes independent `(x, weight, group_id)` tuples. Use one edge array for 1D,
  or an N by 2 input for 2D. Nonnegative row weights must already account for
  exposure, contamination normalization and candidate sharing. In each bin
  `r=(D-C)/B`, `var(r)=(V_D+V_C+r^2 V_B)/B^2`, `neff=B^2/V_B`, with V the
  sum of squared **event** weight totals in that bin (independent Poisson
  errors). Bins are left closed with the final edge included, last axis fastest.
  Empty MC or negative numerators raise `InsufficientControl`; merge bins or
  revise the model rather than clipping. `apply_weights(table, x)` returns
  multiplicative factors and rejects extrapolation. This transfers both shape
  and rate; validate transferability to the measurement region separately.
- `paired_bootstrap(groups, measure, reps=..., seed=...)` samples complete
  events with replacement independently in each role and passes row-aligned
  multiplicities to one callback for **all** variations. Rebuild the control
  weights, repeat any fit and recompute efficiencies inside it. Return a mapping
  from `nominal` and each alternative to `(raw_yield, efficiency)`; use `None`
  for a failed fit. An unsupported control replica also drops the entire pair.
  Shared samples must be one role, not independently resampled copies. The
  reported delta is alternative minus nominal after efficiency correction. Its
  error is the sample SD of paired differences, not an error on their mean.
  Intervals are percentile ranges conditional on valid pairs. Inspect failure
  rates; fewer than two valid replicas yield no uncertainty. Do not add the
  control counting error twice. External scale systematics are not sampled.
- `background_diagnostics` uses the existing composition decomposition and
  shape probe for background-only tuples `(columns, decision, weights)`.
  Supply integer `category` constant within each group; `axes[0]` defines the
  composition histogram. The auxiliary pass/fail probe trains on control MC
  and scores evaluation MC, without touching the frozen classifier.
- `injection_closure(background, varied_background, signal, fit, injected=...,
  toys=..., seed=...)` takes selected background bin expectations and a signal
  template. Supply `fit(counts) -> (fitted_yield, positive_error)` or `None`.
  Map experiment-specific nonconvergence to `None`; unexpected exceptions
  propagate. Fit both arms with the same model. Common Poisson counts use
  the binwise minimum, plus independent residuals and one shared Poisson
  signal. This is an explicit toy coupling, not a detector migration model.
  Each arm reports signed absolute yield bias (fit minus injected expectation),
  mean pull, pull width and failure rate. Paired bias is the additional shift
  (varied minus nominal); bias errors are Monte Carlo standard errors. The
  zero-injection branch measures spurious signal. The demo uses an unconstrained
  two-template linear fit, independent of the counting example above.

## Frozen analyses and independent checks

Supervised training already persists `splits.npz` (input paths, file indices,
original entries, source and final roles, labels and `group_*` keys) plus the
split digest and input fingerprints in `manifest.json`. Keep both and the
original checkpoints. With a trusted run directory, `mb.audit_split(run, cols)`
rejects any overlap with non-excluded roles; `require_independent=False` counts
matching **unique event keys** per role, so a known test sample can be checked
against its recorded assignment. Call it for each relevant parent run. For
external samples use `mb.save_split(path, samples, provenance)` immediately
after `read_samples` on the unfiltered trees. It records original entries in
those trees, not an invented mapping to upstream files. A standalone NPZ needs
a trusted origin. Neither a seed nor an archive missing its original keys can
establish event independence. See [model identity](MODEL_PROVENANCE.md) for
checkpoint consistency and matching individual candidates across predictions.

`mb.sculpting(values, scores, selections, edges=..., score_edges=..., weights=...,
fit=...)` takes background rows and named Boolean selections. It reports
weighted score fractions and the curvature of the unit-area observable density
at interior bin centers (second divided difference times two), including the
change from before selection. Supply `fit(edges, counts)` returning the model's
expected bin counts or `None` for nonconvergence. Residuals and total variation
distance `shape_tv` diagnose shape mismatch; neither is a goodness-of-fit
p-value. Use the same bins across selections. The example fits a fixed shape
with a floating normalization as a diagnostic, not a universal physics fit.

The `fit_yields` example rebuilds both signal and background templates and
refits the same observed events for each paired replica. Replace `fitted` with
your estimator, keeping shared nuisance draws paired. `narrow` tests selection
dependence, `weighted` tests the postulated background variation, and
`closure` measures estimator response to a fixed template change. The latter
is in selected-yield units, not efficiency-corrected units. None of these
alone measures a true Data–MC modeling error or defines a systematic uncertainty.

## Conditional simultaneous fit validation

After the CPU demo, run `python -m examples.conditional_fit_cpu_demo bias-demo`.
It reads the stored scores, fixes one score and observable window, and writes
`conditional.json`. No classifier, background reweighting or refitting of the
selection is involved. Only the example uses a Bernstein background.

`mb.conditional_fit(data, signal, observable=..., score=..., edges=...,
score_edges=..., partitions=..., models=..., reps=..., seed=...)` expects two
independent `(columns, Boolean mask)` samples with `__group__` event IDs.
Use one row per event for event efficiencies, including the entire reference
signal denominator **before** the frozen selection. A selected-only signal
sample instead measures a conditional yield. Inputs here are unweighted counts.
All selected fit and score values must fall inside the supplied histogram ranges.

Each named scan is `(expression, sorted internal boundaries)`, for example
`{'low': ('x', [0]), 'high': ('x', [1]), 'joint': ('x - 0.5*y', [0,1])}`.
Intervals cover both tails, with ties assigned to the region on the right.
Invalid selected values raise an error. Every scan retains exactly the same
selected rows. An inclusive reference is always added.

Each `models` value is an external callback `fit(edges, observed, response)`.
Run **one** joint fit over the region-by-bin matrices with means
`mu[r,j] = N * response[r,j] + background[r,j]`. The response is selected
signal MC in that cell divided by the full signal denominator, so its row sums
are regional acceptances. Return `(N, fitted_background_matrix)` or `None` for
nonconvergence. Choose regional normalizations, shapes and constraints in the
callback. The example uses independent regional coefficients and a single
preselection signal yield in an extended binned Poisson likelihood.

The report includes regional score counts for data and signal, observations,
acceptances, predicted signal and background, and regional Poisson deviance
(not a calibrated p-value). `partition_shift` subtracts the inclusive fit for
the same model; `model_shift` subtracts the first model in that partition.
Event bootstrap draws are shared across all fits, independently for data and
signal MC, including recalculation of the response. Errors are paired sample
standard deviations, using only jointly successful replicas for each contrast.
Check valid counts and failure rates. Do not interpret scan extrema as tests
corrected for multiple comparisons, or shifts as automatic systematic errors.

## Paired covariance and efficiency transfer

`control_weights(..., min_neff=...)` optionally rejects bins with insufficient
effective counts on either side. `net_neff` is the squared subtracted sum
divided by its grouped variance. The default records diagnostics without a cut.
Predeclare the cut and count rejected replicas, not just successful trials.

`calibrated_efficiency(signal, control_data, control_mc)` takes three pairs of
aligned `(passed_by_bin, total_by_bin)` vectors. It multiplies each signal MC
pass count by the control data/MC efficiency ratio, then divides their sum by
the full signal denominator. Recompute inside the paired callback to propagate
control and signal statistics. This requires transportable factors; it does not
infer migration corrections. Unsupported transfer raises `InsufficientControl`.

`paired_bootstrap` and `conditional_fit` return `joint.order`, `valid`,
`covariance` and `simultaneous95` for absolute estimates. Only complete common
draws enter the matrix; per-pair errors can have a larger denominator. The
last field gives approximate symmetric half-widths, using the 95th percentile
of the maximum absolute centered bootstrap deviation in bootstrap SD units.
These are not intervals for contrasts, or corrections for bias in the model.
