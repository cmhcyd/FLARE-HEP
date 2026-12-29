# FLARE physics validation roadmap

Local development plan, not a release announcement. Preserve the v1.0.0 archive.

## Current cycle: CPU only, synthetic inputs

1. Audit frozen analysis code: overlap and provenance, bin support, failed fits,
   correlated resampling, numerical stability and efficiency denominators.
   Reproduce issues with tests before accepting fixes. Record residual risks.
2. Physics Closure Benchmark: generate independent samples at known truth.
   Compare nominal and control-weighted estimates on the same observations;
   include agreement, marginal shifts, correlation-only shifts, mixture changes,
   signal acceptance mismatch, sparse controls and repeated candidates.
   Test a shape-misspecified fit against a correctly specified reference,
   including zero injection. Report bias, relative bias, RMSE, pull mean/width,
   68/95% coverage, spurious signal and failure rate with fixed seeds.
   Record denominators and Monte Carlo precision. Do not tune on these toys.
3. Check the full CPU suite and repeat the benchmark. Keep results separate
   from method claims. Failed closure is a finding, not a reason to hide a case.

## Paired coverage pilot

`python -m examples.paired_coverage paired.json` uses 300 independent trials,
149 group resamples per trial, seed 3686 and expected signal 300. Fixed-size
mixtures use a two-bin peak/sideband estimator with free regional background
rates and finite signal MC. This tests the scan interface, not likelihood
convergence or extended-Poisson coverage. Efficiency calibration uses separate
fixed-size trials, independent signal MC and two control samples.

| Estimator | Bias +/- MC error | Pull width | 95% coverage |
|---|---:|---:|---:|
| Inclusive, matched | -0.12 +/- 1.78 | 1.046 | 94.7% |
| Partitioned, matched | 0.62 +/- 1.85 | 1.041 | 94.0% |
| Shared wrong peak fraction, either | 51.80 +/- 1.67 | 0.992 | 52.0% |
| Uncalibrated | -38.40 +/- 1.00 | 1.069 | 44.0% |
| Calibrated | 1.77 +/- 1.28 | 0.944 | 98.0% |

With a common wrong fraction the two fits agree algebraically: splitting
alone does not fix bias. Matched scans jointly covered truth in 93.0% of
trials with pointwise intervals and 94.3% with simultaneous widths built
over all four fits. Binomial MC error near 95% is 1.26 percentage points.
The 98% calibration result merits a higher-statistics coverage check.

## Next gates, in order

4. Scan covariance and simultaneous bands have a pilot above. Validate the
   finite-MC template handoff with analysis-owned fitters. FLARE provides
   aligned variations and event covariance, not background functions,
   likelihood choices, nuisance priors or model selection.
5. Signal control calibration, efficiency maps and migrations; propagate to
   user-defined estimators. Stress-test millions of rows and restartability.
6. Independent physics-team validation on authorized frozen historical MC:
   check all parent splits, candidate identity, artifacts, score disagreements
   and native fit convergence. No real data or publication without approval.
7. Consider v1.1.0 only after statistical review, integration and packaging
   checks. No release is triggered by passing unit tests alone.

## Scope and independent distribution checks

Keep event identity, frozen scores, sample comparison, weighted templates,
joint resampling and reproducible records in FLARE. Keep injection toys and
conditional fit callbacks optional. Analysis teams own control purity and
transfer, event identity definitions, toy-generating assumptions, fit models,
blinding, systematic assignments and release decisions. Never choose a
systematic from a scan maximum or a working point on the evaluation sample.

Run `python -m examples.distribution_audit_cpu_demo report.json` in the checkout.
`utils.distribution_audit.audit_sources` streams integer event keys into a
temporary SQLite index, rejecting duplicate files and cross-role reuse. Disk
space scales with distinct keys. One local trial: 1,000,000 synthetic rows,
500,000 groups, 1.48 s for hashing and audit, not training or ROOT generation.
The check is only as good as the global event identifiers supplied.

`distribution_probe` takes two roles from ONE `read_samples` call. Supply only
physics inputs, never identifiers, labels or file metadata. This in-memory
auxiliary classifier uses equal event weights split over candidates and keeps
each event in one fold. The KS distances are unweighted candidate diagnostics.
On 8,000 independent synthetic events with eight inputs, mean fold AUC was
0.504 under agreement and 0.961 after reversing a strong correlation; the
largest shifted marginal KS distance was 0.028. These are descriptive checks,
not p-values, domain corrections or evidence of bias in a physical estimator.

Pass a second argument (a new directory) to the demo to export PDF, PNG,
CSV and JSON. Set `locate=True` in `distribution_probe` to rank all feature
pairs by the absolute difference of group-balanced Pearson correlations.
Constant features have undefined correlations and are omitted from the chart,
not the CSV. The chart shows up to eight entries. Supply the results under
`report['distribution']` keyed by display name in `evaluation_report.write_report`.
Pearson correlations do not identify general nonlinear interactions or attribute
causal importance to variables. The full pair table uses quadratic feature space.

## Longer term (tentative)

- v1.2: covariance and efficiency APIs, cross-fitted high-dimensional weights.
- v1.3: integrated reports, optional fit adapters and large-sample performance.
- v2: modular public interfaces after independent consumers establish requirements.
- Keep the existing paper focused; assess literature and novelty before planning
  a separate frozen-classifier measurement study.
