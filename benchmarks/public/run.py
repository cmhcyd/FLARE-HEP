"""Train and evaluate one public dataset split with FLARE 1.0.0."""
import csv
import gzip
import hashlib
import io
import json
import os
import platform
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import uproot
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

# FLARE 1.0.0 declares Python >=3.11 and uses hashlib.file_digest for input
# identity.  The project's RTX 5090 environment is Python 3.10.18; this
# compatibility implementation is used only when the standard function is
# absent.  It produces the same SHA-256 digest as hashlib.sha256.
if not hasattr(hashlib, 'file_digest'):
    def _file_digest(fileobj, digest, /, *, _bufsize=2**18):
        if isinstance(digest, str):
            digest = hashlib.new(digest)
        while chunk := fileobj.read(_bufsize):
            digest.update(chunk)
        return digest
    hashlib.file_digest = _file_digest
    HASHLIB_FILE_DIGEST_SHIM = True
else:
    HASHLIB_FILE_DIGEST_SHIM = False

import flare_hep

if flare_hep.__version__ != '1.0.0':
    raise RuntimeError('Install flare-hep==1.0.0 for this benchmark')
from flare_hep.main import train_supervised
from flare_hep.utils.supervised import verify_supervised_run, predict_supervised
from flare_hep.utils.evaluate import run_evaluation

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)

DEVICE = 'cuda'
if not torch.cuda.is_available():
    raise RuntimeError('the RTX 5090 public benchmark requires CUDA')

name = sys.argv[1]
base = Path('inputs')
out = Path(sys.argv[2]).resolve()
split_seed = int(sys.argv[3])
hashes = dict(MAGIC='e9314b7ebd4b4b59a3b3d65f7316663963777b16a46786877651dbbaa640b36a',
              HIGGS='6b53f936f5901e1fcf47e0c2f884d0fb89936fe2fcdb168c4d0b9ae5a61c2a68',
              SUSY='a7f0447f19caf726700c79b702c39560aa319f1bef2c05697faa23b599752e2a')
if name not in hashes:
    raise ValueError('Expected MAGIC, HIGGS or SUSY')
if name == 'MAGIC':
    raw = zipfile.ZipFile(base/'magic.zip').read('magic04.data')
    x = np.loadtxt(io.BytesIO(raw), delimiter=',', usecols=range(10))
    y = np.array([int(row.endswith(b',g')) for row in raw.splitlines()])
else:
    with gzip.open(base/(name+'.gz')) as stream:
        raw = b''.join(next(stream) for _ in range(50000))
    arr = np.loadtxt(io.BytesIO(raw), delimiter=',')
    x, y = arr[:, 1:], arr[:, 0].astype(int)
if hashlib.sha256(raw).hexdigest() != hashes[name] or not np.isfinite(x).all():
    raise ValueError('Unexpected UCI input data')
out.mkdir()
features = [f'x{i}' for i in range(x.shape[1])]
unique, g = np.unique(x, axis=0, return_inverse=True)
g = g.ravel()
role = np.searchsorted(
    [.6, .7, .8],
    np.random.default_rng(split_seed).permutation(len(unique))[g]/len(unique),
    side='right',
)
provenance = dict(
    dataset=name,
    split_seed=split_seed,
    output=str(out),
    rows=len(x),
    groups=len(unique),
    role_counts=np.bincount(role).tolist(),
    role_signal_counts=np.bincount(role[y == 1]).tolist(),
    device=DEVICE,
    gpu=torch.cuda.get_device_name(0),
    gpu_total_mib=torch.cuda.get_device_properties(0).total_memory // (1024**2),
    python=platform.python_version(),
    torch=torch.__version__,
    cuda=torch.version.cuda,
    flare=flare_hep.__version__,
    numpy=np.__version__,
    sklearn=__import__('sklearn').__version__,
    uproot=uproot.__version__,
    deterministic_algorithms=True,
    tf32=False,
    cpu_threads=torch.get_num_threads(),
    hashlib_file_digest_shim=HASHLIB_FILE_DIGEST_SHIM,
)
(out/'hardware.json').write_text(json.dumps(provenance, indent=2) + '\n')
print(json.dumps(provenance, sort_keys=True), flush=True)
data, files = [], []
for i in range(4):
    mask = role == i
    cols = dict(zip(features, x[mask].T), label=y[mask], group=g[mask])
    data.append(cols)
    files.append(str(out/f'{i}.root'))
    if i < 2:
        with uproot.create(files[i]) as f:
            f.mktree('Events', cols)
print(name, len(unique), np.bincount(role), np.bincount(role[y == 1]), flush=True)
models = {}
timings = []
for seed in (709, 710, 711):
    for mode in ('bdt', 'standard', 'ple', 'tree_ple'):
        key = f'{mode}_{seed}'
        start = time.perf_counter()
        if mode == 'bdt':
            tree = GradientBoostingClassifier(n_estimators=80, max_depth=3, random_state=seed)
            tree.fit(x[role == 0], y[role == 0])
            for i in (2, 3):
                data[i][key] = tree.predict_proba(x[role == i])[:, 1]
            device_used = 'cpu'
        else:
            run = out/key
            train_supervised(dict(
                run_dir=str(run), tree_name='Events', target='label', features=features,
                group_by=['group'], data=dict(train=[files[0]], validation=[files[1]]),
                epochs=12, seed=seed, batch_size=128,
                encoding=dict(mode=mode, bins=12), device=DEVICE,
            ))
            verify_supervised_run(run)
            for i in (2, 3):
                data[i][key] = predict_supervised(
                    run, {k: data[i][k] for k in features}, device=DEVICE
                )[:, 1]
            device_used = DEVICE
        timings.append(dict(
            model=mode, seed=seed, device=device_used,
            seconds=time.perf_counter() - start,
        ))
        models[key] = dict(score=key, working_point=dict(objective='signal_efficiency', target=.7))
        print(key, flush=True)
for i in (2, 3):
    with uproot.create(files[i]) as f:
        f.mktree('Events', data[i])
r = run_evaluation(dict(
    run_dir=str(out/'report'), target='label', group_by=['group'],
    development=[files[2]], samples={'heldout': [files[3]]}, models=models,
))
with (out/'scores.csv').open('w', newline='') as f:
    wr = csv.writer(f)
    wr.writerow('dataset model seed cut auc signal background s_pass b_pass'.split())
    for row in r['rows']:
        key = row['selection']
        if key not in models:
            continue
        mode, seed = key.rsplit('_', 1)
        s = data[2][key][data[2]['label'] == 1]
        cut = np.sort(s)[-((len(s)*7+9)//10)]
        a = data[3][key]
        label = data[3]['label']
        passed = a >= cut
        assert row['threshold'] == cut
        np.testing.assert_allclose(row['auc'], roc_auc_score(label, a), rtol=1e-12)
        for j, k in [(1, 'signal'), (0, 'background')]:
            assert passed[label == j].sum() == row[k+'_count']
            np.testing.assert_allclose(passed[label == j].mean(), row[k+'_efficiency'])
        wr.writerow([name, mode, seed, cut, row['auc'], row['signal_efficiency'],
                     row['background_efficiency'], row['signal_count'], row['background_count']])
with (out/'timings.csv').open('w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=['model', 'seed', 'device', 'seconds'])
    wr.writeheader()
    wr.writerows(timings)
done = dict(
    dataset=name,
    split_seed=split_seed,
    rows=len(x),
    models=len(models),
    gpu=torch.cuda.get_device_name(0),
    scores_sha256=hashlib.sha256((out/'scores.csv').read_bytes()).hexdigest(),
)
(out/'done.json').write_text(json.dumps(done, indent=2) + '\n')
print(json.dumps(done, sort_keys=True), flush=True)
