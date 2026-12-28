"""Lossless storage of sparse MMTPL loadings and a Parkinsons round-trip benchmark."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path

import numpy as np

from audit_tuning import check, read
from fast_models import native_predict, parameters, queries
from repeated import load, partition
from tune import save
from voice13 import BASES, NAME, VERSIONS, grid, models, voice9, voice_prior


def pack(a, b):
    """Keep shared rows dense. Preserve negative zero and float64 values exactly."""
    if (a.ndim != 2 or b.ndim != 2 or a.dtype != np.float64 or b.dtype != np.float64
            or not min(a.shape) or b.shape[0] <= len(a) or a.shape[1] != b.shape[1]
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError('Expected finite double MMTPL factors and loadings')
    local = b[len(a):]
    mask = (local != 0.) | np.signbit(local)
    return dict(factors=a.copy(), shared=b[:len(a)].copy(),
                mask=np.packbits(mask, axis=1), values=local[mask])


def unpack(data):
    """Restore the factor pair from a pack dictionary or np.load archive."""
    if set(data) != {'factors', 'shared', 'mask', 'values'}:
        raise ValueError('Wrong parameter fields')
    a, task, bits, entries = (data[k] for k in ('factors', 'shared', 'mask', 'values'))
    if (a.ndim != 2 or task.shape != a.shape or not min(a.shape)
            or bits.ndim != 2 or not len(bits) or bits.dtype != np.uint8
            or bits.shape[1] != (a.shape[1]+7)//8 or entries.ndim != 1
            or any(x.dtype != np.float64 or not np.isfinite(x).all() for x in (a, task, entries))):
        raise ValueError('Invalid packed parameter arrays')
    dense = np.unpackbits(bits, axis=1).view(bool)
    mask = dense[:, :a.shape[1]]
    if dense[:, a.shape[1]:].any() or np.count_nonzero(mask) != len(entries):
        raise ValueError('Invalid padding or loading count')
    b = np.zeros((len(a)+len(bits), a.shape[1]))
    b[:len(a)] = task
    b[len(a):][mask] = entries
    return a, b


def serialize(**arrays):
    f = BytesIO()
    np.savez(f, **arrays)
    return f.getvalue()


def verify(a, b):
    dense = serialize(factors=a, loadings=b)
    packed = serialize(**pack(a, b))
    with np.load(BytesIO(packed), allow_pickle=False) as data:
        u, z = unpack(data)
    check(a.tobytes() == u.tobytes() and b.tobytes() == z.tobytes(), 'Pair changed')
    return u, z, len(dense), len(packed)


def check_format():
    rng = np.random.default_rng(13)
    for d in (1, 8, 16, 17):
        a = rng.normal(size=(3, d))
        b = rng.normal(size=(14, d))
        b[3::2] = 0.
        b[4, 0] = -0.
        verify(a, b)
        if d == 17:
            data = pack(a, b)
            bits = data['mask'].copy()
            bits[:, -1] |= 1
            for invalid in (dict(data, mask=bits), dict(data, values=data['values'][1:]),
                            dict(data, factors=a.astype(np.float32))):
                try:
                    unpack(invalid)
                except ValueError:
                    continue
                raise AssertionError('Invalid archive accepted')
        b.fill(0.)
        verify(a, b)
    print('Sparse parameter round trips and malformed archive checks passed.')


def benchmark(folder, cache):
    data = voice_prior.transform(load(NAME, cache))
    options = list(grid(NAME))
    for version in VERSIONS:
        mod = voice9 if version == 'metric' else voice_prior
        for seed in BASES:
            # Audit the first held-out split per batch at its preselected profile.
            row, = [r for r in read(folder/f'{version}_{seed}.csv') if int(r['seed']) == seed
                    and r['arm'] == 'full' and r['policy'] == 'independent']
            x, y = partition(*data, NAME, 'MMTPL', seed)
            study, val = mod.prepare(x[0], y[0], x[1])
            capture = {}
            theta, log = models(study, options[int(row['trial'])], {}, version,
                                full_only=True, capture=capture)['full']
            check(log['kept'] == int(row['kept']) and np.isclose(
                study.score(theta, queries(study.g, val), y[1])['rmse'],
                float(row['validation']), rtol=1e-10, atol=1e-12), 'Unexpected model')
            u, z, dense, packed = verify(*capture['full'])
            restored = parameters(study.g, u, z)
            extra = (y[0],) if version == 'metric' else ()
            _, test = mod.acoustic_coordinates(x[0], x[2], *extra)
            q = queries(study.g, test)
            pred = native_predict(theta, q)
            check(theta.tobytes() == restored.tobytes() and
                  pred.tobytes() == native_predict(restored, q).tobytes(), 'Prediction changed')
            yield dict(version=version, seed=seed, trial=row['trial'], dense_bytes=dense,
                       packed_bytes=packed, prediction_count=len(pred), identical=1)


def audit(folder):
    rows = read(folder/'packed.csv')
    expected = [(v, s) for v in VERSIONS for s in BASES]
    for (v, seed), r in zip(expected, rows, strict=True):
        source, = [x for x in read(folder/f'{v}_{seed}.csv') if int(x['seed']) == seed
                   and x['arm'] == 'full' and x['policy'] == 'independent']
        # Rebuild the NPZ header sizes on this NumPy version. The local
        # intercepts can include zeros. Masked slopes are positive zeros.
        n, d, t = int(source['n_train']), 17, 42
        a = np.zeros((t, d))
        b = np.zeros((n+t, d))
        dense = len(serialize(factors=a, loadings=b))
        empty = len(serialize(**pack(a, b)))
        extra = int(r['packed_bytes'])-empty
        kept, removed = int(source['kept']), int(source['limit'])
        check((v, seed, source['trial']) == (r['version'], int(r['seed']), r['trial'])
              and int(r['prediction_count']) == 590 and int(r['identical']) == 1
              and int(r['dense_bytes']) == dense and extra % 8 == 0
              and kept <= extra//8 <= n*d-removed, 'Invalid round-trip report')
    print(f'Checked storage records for {len(rows)} preselected voice models.')


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--cache', default='.cache')
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument('--check', action='store_true')
    action.add_argument('--audit', type=Path)
    action.add_argument('--measure', type=Path)
    args = ap.parse_args()
    if args.check:
        check_format()
    elif args.audit:
        audit(args.audit)
    else:
        path = args.measure/'packed.csv'
        if path.exists():
            raise FileExistsError('Choose a fresh output path')
        save(path, list(benchmark(args.measure, args.cache)))
        audit(args.measure)
