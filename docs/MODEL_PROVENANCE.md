# Supervised model provenance

RC2 accepts a single globally unique candidate ID or a composite key. Scalar
text IDs preserve leading zeros. `summary_only=True` streams 50,000 entries
at a time into temporary SQLite tables and returns matched and unmatched counts,
mean and maximum absolute differences (null without matches). Duplicate keys
still fail. Allow temporary disk space for both sets of identifiers and scores.

`infer_supervised` writes `<output>.provenance.json` after the ROOT file. It records
the output SHA-256, ordered checkpoint SHA-256 values, scaler SHA-256, feature
order, training configuration and recorded environment. It also records input
ROOT paths and SHA-256 hashes, plus inference Python, NumPy, Uproot and PyTorch
versions. Its model ID is the
SHA-256 of the canonical JSON model record. `verify_sidecar(root, run_dir=run)`
checks the output, manifest and artifact hashes and reports `artifact_consistent`;
without a run it reports `recorded`. A missing sidecar is `unknown` and any
fingerprint mismatch raises `ValueError`.

For local ROOT inputs, `infer_supervised(..., step_size=32768)` or the
`--step_size 32768` CLI option streams entries and retains the ensemble in
memory. Keep input schemas identical. Omitting the option keeps the original
whole-sample path. New records include the frozen threshold when available;
verification against a run also checks it. Earlier records cannot verify cuts.
Chunk boundaries may change numerical rounding near a threshold.

CPU pilot: one million synthetic entries (14 float branches and an integer
event key), two MLP members, separate processes. Whole vs streamed peak RSS
was 606.4 vs 548.8 MiB and wall time 5.71 vs 5.77 seconds. Event IDs, scores
and selections matched exactly in this trial. RSS includes the Python runtime.

For an existing frozen-model archive, call
`register_external(root, tree_name, model_claim='description')`. Registration
creates a new sidecar without overwriting one, fingerprints the archive and
records the claim as `declared`, never verified. A claim cannot establish which
model produced an archive. Preserve original inference sidecars when available.

Use `compare_scores(left, right, tree_name='events',
key_branches=['run', 'event', 'candidate'], left_run=run_a, right_run=run_b)`.
Supply the complete global event and candidate identity, including dataset or
run identifiers where necessary. Keys must be scalar integers or strings and
unique within each file; duplicates fail. The report contains matched keys and
right-minus-left score differences, plus left-only and right-only keys. It
reports `same`, `different`, or `unknown` for the recorded model identity;
`same`/`different` require both original sidecars and matching run artifacts.
Missing sidecars and external declarations produce `unknown`. `score_branch`,
`left_sidecar` and `right_sidecar` are optional overrides.

Hashes establish integrity and consistency, not authenticity or proof of
execution: anyone able to replace a ROOT file and its sidecar can fabricate a
matching record. Keep trusted sidecars and run artifacts separately; independent
attestation would be needed to prove the model actually produced the scores.
