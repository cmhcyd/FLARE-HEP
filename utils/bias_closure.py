"""Paired Poisson signal-injection and background-only closure toys."""
import numpy as np


def _mean_error(values):
    if not values:
        return None, None
    return float(np.mean(values)), (float(np.std(values, ddof=1) / np.sqrt(len(values)))
                                    if len(values) > 1 else None)


def injection_closure(background, varied_background, signal, fit, *, injected, toys, seed):
    """Run paired toys; biases are fitted yield minus injected expectation.

    ``paired.bias`` is varied minus nominal, with a paired standard error.
    Pulls are (fitted yield - injected) / fit error. Zero-injection biases
    are spurious signals. Each arm's statistics use all its successful fits;
    paired statistics use only toys where both fits succeed. Invalid or
    nonpositive fit errors count as failures. Fit exceptions propagate.
    """
    background = np.asarray(background, dtype=float)
    varied_background = np.asarray(varied_background, dtype=float)
    signal = np.asarray(signal, dtype=float)
    arrays = (background, varied_background, signal)
    if (background.ndim != 1 or not background.size or
            any(a.shape != background.shape or not np.isfinite(a).all() or
                (a < 0).any() for a in arrays)):
        raise ValueError('expectations and signal must be finite nonnegative 1D arrays of equal size')
    total = signal.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError('signal must have positive finite sum')
    if not np.isscalar(injected) or not np.isfinite(injected) or injected < 0:
        raise ValueError('injected must be finite and nonnegative')
    if isinstance(toys, (bool, np.bool_)) or not isinstance(toys, (int, np.integer)) or toys <= 0:
        raise ValueError('toys must be a positive integer')
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    rng = np.random.default_rng(seed)
    common = np.minimum(background, varied_background)
    shape = signal / total
    results = {name: {'nominal': [], 'varied': [], 'paired': []}
               for name in ('injection', 'zero_injection')}
    for _ in range(toys):
        shared = rng.poisson(common)
        nominal = shared + rng.poisson(background - common)
        varied = shared + rng.poisson(varied_background - common)
        added = rng.poisson(float(injected) * shape)
        for name, addition, truth in (('injection', added, float(injected)),
                                      ('zero_injection', 0, 0.0)):
            values = []
            for arm, counts in (('nominal', nominal), ('varied', varied)):
                result = fit((counts + addition).copy())
                if result is None:
                    values.append(None)
                    continue
                y, error = result
                if not np.isfinite(y) or not np.isfinite(error) or error <= 0:
                    values.append(None)
                    continue
                y, error = float(y), float(error)
                results[name][arm].append((y - truth, (y - truth) / error))
                values.append(y)
            if None not in values:
                results[name]['paired'].append(values[1] - values[0])
    output = {'injected': float(injected), 'toys': int(toys), 'seed': int(seed)}
    for name, data in results.items():
        summary = {}
        for arm in ('nominal', 'varied'):
            rows = data[arm]
            bias, bias_error = _mean_error([x[0] for x in rows])
            pull, pull_error = _mean_error([x[1] for x in rows])
            summary[arm] = dict(valid=len(rows), failure_rate=1 - len(rows) / toys,
                                bias=bias, bias_error=bias_error,
                                 pull=pull, pull_error=pull_error,
                                 pull_width=float(np.std([x[1] for x in rows], ddof=1)) if len(rows)>1 else None)
        pairs = data['paired']
        bias, bias_error = _mean_error(pairs)
        summary['paired'] = dict(valid=len(pairs), failure_rate=1 - len(pairs) / toys,
                                 bias=bias, bias_error=bias_error)
        output[name] = summary
    return output
