"""Benchmark of the baseline methods (development tool).

    .venv\\Scripts\\python tools\\bench_baseline.py [--real <folder> ...] [--n 12]

Synthetic: 1H-like spectra (multiplets with lines 0.5-3 Hz wide, a few broad 20-40 Hz lines, noise SD 1) on known
baselines (polynomial roll, ripple, broad hump, edge smile, and mixtures). Scores: RMS of (estimated - true baseline)
in noise SD, over all points, and the mean absolute integral error (%) of the multiplets.
Real (--real): TopSpin-processed 1H spectra plus a known added baseline; score = RMS of (b(y + added) - b(y)) - added,
in noise SD (how well the method sees the added part, whatever the spectrum had already)."""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import baseline  # noqa: E402
import processing  # noqa: E402

N = 32768
PPM = np.linspace(12.0, -2.0, N)
SF = 500.0

CANDIDATES = {
    'whittaker (default)': dict(method='whittaker'),
    'whittaker/cwt': dict(method='whittaker', detector='cwt'),
    'whittaker/abs': dict(method='whittaker', detector='abs'),
    'poly5/abs (TopSpin)': dict(method='poly', detector='abs', order=5),
    'bernstein6': dict(method='bernstein'),
    'asls': dict(method='asls'),
    'arpls': dict(method='arpls'),
    'ablative': dict(method='ablative'),
    'multipoint/spline': dict(method='multipoint', point_kind='spline'),
}


def lorentz(x0, fwhm_hz, height):
    g = fwhm_hz / SF / 2
    return height / (1 + ((PPM - x0) / g) ** 2)


def synth(rng):
    y = np.zeros(N)
    regions = []
    for _ in range(rng.integers(15, 30)):
        c = rng.uniform(0.5, 10.5)
        nlines = rng.choice([1, 2, 3, 4])
        j = rng.uniform(2, 16) / SF
        w = rng.uniform(0.5, 3.0)
        h = 10 ** rng.uniform(1.3, 3.5)
        sub = np.zeros(N)
        pos = c + (np.arange(nlines) - (nlines - 1) / 2) * j
        weights = [1, 1] if nlines == 2 else ([1, 2, 1] if nlines == 3 else ([1, 3, 3, 1] if nlines == 4 else [1]))
        for p_, wt in zip(pos, weights):
            sub += lorentz(p_, w, h * wt / max(weights))
        y += sub
        regions.append((pos.max() + 0.03, pos.min() - 0.03))
    for _ in range(rng.integers(0, 3)):                     # broad exchangeable lines
        y += lorentz(rng.uniform(1, 11), rng.uniform(20, 40), 10 ** rng.uniform(1.0, 2.0))
    return y, regions


def true_baseline(rng, kind):
    x = np.linspace(-1, 1, N)
    if kind == 'roll':
        c = rng.normal(0, 1, 5) * np.array([30, 40, 30, 20, 15])
        return np.polynomial.polynomial.polyval(x, c)
    if kind == 'ripple':
        return 20 * np.sin(2 * np.pi * x * rng.uniform(3, 8) + rng.uniform(0, 6)) + rng.normal(0, 10)
    if kind == 'hump':
        return 40 * np.exp(-((PPM - rng.uniform(2, 8)) / rng.uniform(0.6, 1.5)) ** 2)
    if kind == 'smile':
        return 60 * (np.exp(-(x + 1) / 0.03) + np.exp((x - 1) / 0.03)) - 10
    if kind == 'mixed':
        return true_baseline(rng, 'roll') + true_baseline(rng, 'ripple') * 0.5 + true_baseline(rng, 'hump') * 0.5
    return np.zeros(N)


def integral_error(y_corr, y_true_signal, regions):
    errs = []
    for a, b in regions:
        m = (PPM <= a) & (PPM >= b)
        t = y_true_signal[m].sum()
        if t > 0:
            errs.append(abs(y_corr[m].sum() - t) / t * 100)
    return float(np.mean(errs)) if errs else 0.0


def run_synth(n, names):
    rng = np.random.default_rng(3)
    kinds = ['roll', 'ripple', 'hump', 'smile', 'mixed']
    res = {k: {nm: [] for nm in names} for k in kinds}
    ints = {nm: [] for nm in names}
    times = {nm: [] for nm in names}
    for t in range(n):
        sig, regions = synth(rng)
        for kind in kinds:
            bl = true_baseline(rng, kind)
            y = sig + bl + rng.normal(0, 1, N)
            for nm in names:
                t0 = time.time()
                b, _m = baseline.estimate(y, ppm=PPM, **CANDIDATES[nm])
                times[nm].append(time.time() - t0)
                res[kind][nm].append(float(np.sqrt(np.mean((b - bl) ** 2))))
                ints[nm].append(integral_error(y - b, sig, regions))
    print(f"{'method':22s}" + ''.join(f'{k:>9s}' for k in kinds) + '   integral %   time s')
    for nm in names:
        print(f'{nm:22s}' + ''.join(f'{np.median(res[k][nm]):9.2f}' for k in kinds) +
              f'   {np.median(ints[nm]):9.2f}   {np.mean(times[nm]):6.2f}')


def run_real(folders, names):
    import nmrdata
    rng = np.random.default_rng(5)
    out = {nm: [] for nm in names}
    seen = set()
    for folder in folders:
        for e in nmrdata.scan(folder):
            if e.kind != '1d' or e.nucleus != '1H':
                continue
            s = nmrdata.load(e.path)
            key = (round(float(s.real[::997].sum()), 3), s.real.size)
            if key in seen or s.proc.get('source') != 'topspin':
                continue
            seen.add(key)
            y = s.real / processing.noise_sd(s.real)
            x = np.linspace(-1, 1, y.size)
            add = np.polynomial.polynomial.polyval(x, rng.normal(0, 1, 4) * 40) + 15 * np.sin(2 * np.pi * 4 * x)
            line = [s.name[:40]]
            keep = np.ones(y.size, bool)                    # the solvent line (+-0.3 ppm) is nobody's baseline
            sol = processing.solvent_shift(processing.solvent_name(s.info.get('solvent')), '1H',
                                           s.info.get('temperature'))
            if sol is not None:
                keep &= ~((s.ppm > sol - 0.3) & (s.ppm < sol + 0.3))
            for nm in names:
                b0, _ = baseline.estimate(y, ppm=s.ppm, **CANDIDATES[nm])
                b1, _ = baseline.estimate(y + add, ppm=s.ppm, **CANDIDATES[nm])
                err = float(np.sqrt(np.mean((((b1 - b0) - add)[keep]) ** 2)))
                out[nm].append(err)
                line.append(f'{err:7.1f}')
            print('  '.join(line), flush=True)
    print()
    for nm in names:
        print(f'{nm:22s} median {np.median(out[nm]):7.2f}  90% {np.percentile(out[nm], 90):7.2f}')


def main():
    args = sys.argv[1:]
    n = 6
    names = list(CANDIDATES)
    if '--n' in args:
        i = args.index('--n'); n = int(args[i + 1]); del args[i:i + 2]
    if '--methods' in args:
        i = args.index('--methods'); names = args[i + 1].split(','); del args[i:i + 2]
    real = []
    if '--real' in args:
        i = args.index('--real'); real = args[i + 1:]; args = args[:i]
    run_synth(n, names)
    if real:
        run_real(real, names)


if __name__ == '__main__':
    main()
