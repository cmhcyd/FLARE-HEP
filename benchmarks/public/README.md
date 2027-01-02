# Reproduce the public working-point comparison

Run these commands from `benchmarks/public` in a clean environment. Only UCI
benchmarks are included. `reference.csv` contains one evaluation per dataset,
model, split and training seed, not event records. `signal` and `background`
are selection efficiencies expressed as fractions.

## Rebuild Table VI and Figure 6 without training

```sh
python -m pip install numpy==2.2.6 pandas==2.3.0 matplotlib==3.10.3
python summarize.py
```

`summary.csv` averages three training seeds within each split, then five
overlapping splits. Multiply efficiencies by 100 for the table. The plot
(`comparison.pdf` and `comparison.png`) shows 100 times the paired differences
from the standardized MLP. The 70% signal target applies to calibration only.

## Train from the original UCI files

In a separate environment, install the **1.0.0** tag used for the
measurements, not the checkout. Use Python 3.11 with CUDA-enabled PyTorch.
The original runs used Python 3.10.18 with the file digest shim in `run.py`,
PyTorch 2.9.1+cu130 and an RTX 5090. Results may vary across platforms.

```sh
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install scikit-learn==1.7.0 uproot==5.7.9 'flare-hep @ git+https://github.com/cmhcyd/FLARE-HEP.git@v1.0.0'
mkdir inputs runs
```

Place the [MAGIC](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope)
ZIP containing `magic04.data` in `inputs/magic.zip`. Place the gzip files from
[HIGGS](https://archive.ics.uci.edu/dataset/280/higgs) and
[SUSY](https://archive.ics.uci.edu/dataset/279/susy) in `inputs/HIGGS.gz` and
`inputs/SUSY.gz`. The runner checks the decompressed bytes for all 19,020
MAGIC rows and the first 50,000 rows of each other dataset.

```sh
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for ds in MAGIC HIGGS SUSY; do
  for split in 3686 3687 3688 3689 3690; do
    python run.py "$ds" "runs/$ds-$split" "$split"
  done
done
python summarize.py runs
```

Use fresh run directories. The last command replaces the local summary and
plots with results from all 15 runs. The reference metrics remain unchanged.

## Standalone tree encoders

With **FLARE 1.2.0** installed (not the 1.0.0 training environment),
`python encoders.py` tests adaptive tree splits and learnable tree boundaries
with and without the periodic/ReLU block on synthetic inputs. These are
separate examples, not additional models in the UCI comparison. Fit on
training rows only. For learnable boundaries call `set_epoch` starting at 1
and use a separate parameter group for `boundary_parameters()` with 1/30
of the main learning rate and zero weight decay.
