# DeepLPA to FLARE

This is a local preview of FLARE 0.9.0. The planned repository name is
`cmhcyd/FLARE-HEP`. Until the repository is renamed, the public source is
[Project_DeepLPA](https://github.com/cmhcyd/Project_DeepLPA). Use the preview
checkout for the new CLI; no public package installation is required.

From the checkout, use `python -m pip install -e .` in a dedicated environment,
or `python -m pip install -e '.[hpo]'` for Optuna. `import flare_hep` exposes
the installed version. Training and inference still use the original CLI flags,
JSON workflows and Python class paths. Do not edit checkpoint keys, scaler files,
or historical output directories. Keep input order and preprocessing unchanged.

To resume a journal, append `--hpo_storage PATH --hpo_study_name NAME --hpo_resume`
to the original Optuna command. For a study created using the default, NAME is
`deeplpa`. Use a different name for a new study, for example `flare_hep_auc`.

After the repository rename is confirmed, existing HTTPS clones can run
`git remote set-url origin https://github.com/cmhcyd/FLARE-HEP.git`.
For SSH clones retain the SSH transport. A new clone is unnecessary.
