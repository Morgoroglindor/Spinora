"""Benchmark of the automatic phase methods on real spectra (development tool, not part of the program).

    .venv\\Scripts\\python tools\\bench_phase.py <folder> [<folder> ...] [--methods auto,regions,apkm,entropy] [--n 3]

Each 1D spectrum TopSpin phased (1r + 1i) is taken as correct, spoiled with a random known phase (ph0 within
+-180, ph1 within +-120 degrees), and every method must find it again. The error is the magnitude-weighted RMS of
the phase left over across the spectrum (degrees; a spectrum left upside down counts as 180)."""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import nmrdata  # noqa: E402
import phasing  # noqa: E402
import processing  # noqa: E402


def residual(z, d0, d1, p0, p1, skip=None):
    """Weighted RMS of the phase left over; the weights are the magnitudes above 10 noise SD, capped at the 98th
    percentile of those (one big line must not decide) and without the solvent line (skip: index range)."""
    x = np.arange(z.size) / z.size
    e = np.deg2rad(d0 - p0 + (d1 - p1) * x)
    e = np.angle(np.exp(1j * e))
    w = np.abs(z)
    w = w * (w > 10 * processing.noise_sd(z.real))
    if w.any():
        w = np.minimum(w, np.percentile(w[w > 0], 98))
    if skip:
        w[skip[0]:skip[1]] = 0
    return float(np.degrees(np.sqrt(np.sum(w * e ** 2) / max(np.sum(w), 1e-30))))


def main():
    args = sys.argv[1:]
    methods = ['auto', 'regions', 'apkm', 'entropy']
    n_trials = 3
    if '--methods' in args:
        i = args.index('--methods'); methods = args[i + 1].split(','); del args[i:i + 2]
    if '--n' in args:
        i = args.index('--n'); n_trials = int(args[i + 1]); del args[i:i + 2]
    rng = np.random.default_rng(7)
    seen = set()
    rows = []
    for folder in args:
        for e in nmrdata.scan(folder):
            if e.kind != '1d':
                continue
            s = nmrdata.load(e.path)
            if s.imag is None or s.proc.get('source') != 'topspin':
                continue
            key = (round(float(s.real[::997].sum()), 3), s.real.size)
            if key in seen:                                 # the same data copied in two folders
                continue
            seen.add(key)
            z = s.real + 1j * s.imag
            sw = float(s.proc['sw_p'])
            sol = processing.solvent_shift(processing.solvent_name(s.info.get('solvent')), s.nucleus,
                                           s.info.get('temperature'))
            pp = str(s.params.get('PULPROG', ''))
            sidx = int(np.argmin(np.abs(s.ppm - sol))) if sol is not None and ('pr' in pp or 'es' in pp) else None
            skip = None
            if sol is not None:
                w = int(0.2 * s.sf / (sw / z.size))
                j = int(np.argmin(np.abs(s.ppm - sol)))
                skip = (max(0, j - w), j + w)
            for t in range(n_trials):
                d0, d1 = rng.uniform(-180, 180), rng.uniform(-120, 120)
                zs = phasing.rotate(z, -d0, -d1)
                row = dict(name=f'{s.name} [{s.nucleus} {pp}]')
                for m in methods:
                    t0 = time.time()
                    p0, p1 = phasing.auto(zs.real, zs.imag, m, sw_hz=sw, sf=s.sf, solvent_idx=sidx)
                    row[m] = residual(z, d0, d1, p0, p1, skip)
                    row[m + '_t'] = time.time() - t0
                rows.append(row)
                print(row['name'][:58].ljust(58), '  '.join(f'{m}={row[m]:6.1f}' for m in methods), flush=True)
    print()
    for m in methods:
        err = np.array([r[m] for r in rows]); tt = np.array([r[m + '_t'] for r in rows])
        print(f'{m:8s} median {np.median(err):6.2f}  mean {err.mean():6.2f}  <5 deg {np.mean(err < 5) * 100:5.1f}%  '
              f'>30 deg {np.mean(err > 30) * 100:5.1f}%   {tt.mean():.2f} s')


if __name__ == '__main__':
    main()
