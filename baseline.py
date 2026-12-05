"""
baseline.py - baseline correction of 1D spectra: which points are baseline, and a smooth curve through them.

    estimate(y, method, **opts) -> baseline array          (subtract it from y)
    baseline_points(y, detector) -> bool mask              (True = no signal there)

Point detection (which points carry no signal); the default 'either' takes a point as baseline when either
detector does - on synthetic tests (tools/bench_baseline.py) the wavelet catches ripples, the abs rule the steep
edges ("smiles"), and together they stayed within about 1 noise SD of the true baseline for every shape tried:
    'cwt'       MestReNova's Whittaker-smoother method, first step (Cobas, Bernstein, Martin-Pastor & Garcia
                Tahoces, J. Magn. Reson. 2006, 183, 145): a continuous wavelet transform with the derivative of a
                Haar-like wavelet removes the baseline's slow trend; its power is thresholded iteratively (mean + k SD
                of what is still called baseline, until nothing changes). Signals of every width are found because
                several scales are combined.
    'abs'       TopSpin's abs rule: a point is signal when it is more than ABSL noise SD from the running median;
                signal regions closer than AZFW are joined and widened by AZFE on both sides.

Curves (the methods offered):
    'poly'          polynomial of order n (TopSpin abs: ABSG = 5 by default) fitted to the baseline points
    'bernstein'     Bernstein polynomial of order n (MestReNova) - the same curve family, better conditioned at high
                    order, so orders of 10-20 work
    'whittaker'     Whittaker smoother through the baseline points (MestReNova's default; Eilers, Anal. Chem. 2003,
                    75, 3631): minimises sum w (y - z)^2 + lambda sum (second difference of z)^2
    'asls'          asymmetric least squares (Eilers & Boelens 2005; MestReNova's AsLS): no point detection; points
                    above the curve get weight p, points below 1 - p, iterated
    'arpls'         asymmetrically reweighted penalised least squares (Baek et al., Analyst 2015, 140, 250): like AsLS
                    with weights from the noise of the points below the curve - copes with negative noise
    'ablative'      peak clipping in sweeps of growing then shrinking width (in the manner of MestReNova's ablative
                    method; the SNIP algorithm of Ryan et al. 1988): no point detection; for spectra with positive
                    peaks only
    'multipoint'    through given points (ppm list): 'segments', 'spline' (cubic), 'poly' or 'whittaker', each point's
                    height averaged over +-span points (MestReNova's RMS calculation span)
"""
import numpy as np

import processing

# ------------------------------------------------------------------------------------------- point detection


def _haar_derivative(y, scale):
    """CWT with the derivative of a box (Haar) wavelet at one scale: the difference of the means of the scale points
    to the right and to the left. Constant and linear trends give (nearly) nothing; peaks give a strong +/- pair."""
    c = np.cumsum(np.concatenate([[0.0], y]))
    n = y.size
    i = np.arange(n)
    lo = np.clip(i - scale, 0, n); hi = np.clip(i + scale, 0, n)
    left = (c[i] - c[lo]) / np.maximum(i - lo, 1)
    right = (c[hi] - c[np.minimum(i + 1, n)]) / np.maximum(hi - i - 1, 1)
    return right - left


def _iterative_threshold(p, k=3.0, max_iter=50):
    """Points whose power stays under mean + k SD of the points still taken as baseline (iterated)."""
    base = np.ones(p.size, bool)
    for _ in range(max_iter):
        m, s = p[base].mean(), p[base].std()
        new = p < m + k * s
        if (new == base).all():
            break
        base = new
        if base.sum() < 10:
            break
    return base


def detect_cwt(y, scales=None, k=3.0, widen=None):
    """Baseline points by the CWT-derivative power with an iterative threshold (Cobas et al. 2006)."""
    y = np.asarray(y, float)
    n = y.size
    scales = scales or [s for s in (2, 4, 8, 16, 32) if s < n // 20]
    from scipy.ndimage import maximum_filter1d
    base = np.ones(n, bool)
    for sc in scales:
        d = _haar_derivative(y, sc)
        # the derivative is zero on a peak's top: spread the power over the wavelet's reach first
        pw = maximum_filter1d(d * d, size=4 * sc + 1)
        base &= _iterative_threshold(pw, k)
    # a point is signal if its neighbourhood is: widen the signal parts a little
    w = widen if widen is not None else max(2, n // 2000)
    from scipy.ndimage import binary_erosion
    base = binary_erosion(base, structure=np.ones(2 * w + 1), border_value=1)
    return base


def detect_abs(y, ppm=None, absl=3.5, azfw_ppm=0.1, azfe_ppm=0.1):
    """TopSpin's abs rule: signal = more than absl noise SD from the running median; regions closer than azfw are
    joined, each widened by azfe."""
    from scipy.ndimage import median_filter, binary_closing, binary_dilation
    y = np.asarray(y, float)
    n = y.size
    sd = processing.noise_sd(y)
    med = median_filter(y, size=max(5, n // 64) | 1, mode='nearest')
    sig = np.abs(y - med) > absl * sd
    ppm_pt = abs(ppm[1] - ppm[0]) if ppm is not None and len(ppm) > 1 else 10.0 / n
    joinp = max(1, int(azfw_ppm / ppm_pt)); ext = max(1, int(azfe_ppm / ppm_pt))
    sig = binary_closing(sig, structure=np.ones(joinp | 1))
    sig = binary_dilation(sig, structure=np.ones(2 * ext + 1))
    return ~sig


def baseline_points(y, detector='both', ppm=None, **kw):
    if detector in ('both', 'either'):
        a = detect_abs(y, ppm, **{k: v for k, v in kw.items() if k in ('absl', 'azfw_ppm', 'azfe_ppm')})
        c = detect_cwt(y, **{k: v for k, v in kw.items() if k in ('scales', 'k', 'widen')})
        return (a & c) if detector == 'both' else (a | c)
    if detector == 'abs':
        return detect_abs(y, ppm, **{k: v for k, v in kw.items() if k in ('absl', 'azfw_ppm', 'azfe_ppm')})
    return detect_cwt(y, **{k: v for k, v in kw.items() if k in ('scales', 'k', 'widen')})


# ------------------------------------------------------------------------------------------- curves
def _x(n):
    return np.linspace(0.0, 1.0, n)


def fit_poly(y, mask, order=5):
    x = _x(y.size)
    if mask.sum() <= order:
        return np.zeros_like(y)
    c = np.polynomial.polynomial.polyfit(2 * x[mask] - 1, y[mask], int(order))
    return np.polynomial.polynomial.polyval(2 * x - 1, c)


def bernstein_basis(x, order):
    from scipy.special import comb
    k = np.arange(order + 1)
    return comb(order, k)[None, :] * x[:, None] ** k[None, :] * (1 - x[:, None]) ** (order - k)[None, :]


def fit_bernstein(y, mask, order=6):
    x = _x(y.size)
    if mask.sum() <= order:
        return np.zeros_like(y)
    B = bernstein_basis(x, int(order))
    c, *_ = np.linalg.lstsq(B[mask], y[mask], rcond=None)
    return B @ c


def _whittaker_solve(y, w, lam):
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    m = y.size
    D = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(m - 2, m), dtype=float)
    W = sparse.diags(w)
    return spsolve((W + lam * (D.T @ D)).tocsc(), w * y)


def _on_grid(fn, y, *arrays, max_pts=8192):
    """Run fn on a coarser grid (at most max_pts points, block means) and interpolate back: the smooth curves need
    no more detail and the solve stays fast for 64-256 k point spectra."""
    n = y.size
    step = max(1, int(np.ceil(n / max_pts)))
    if step == 1:
        return fn(y, *arrays, 1)
    m = n // step
    ys = y[:m * step].reshape(m, step).mean(axis=1)
    arrs = [a[:m * step].reshape(m, step).min(axis=1) if a.dtype == bool else
            a[:m * step].reshape(m, step).mean(axis=1) for a in arrays]
    z = fn(ys, *arrs, step)
    xc = np.arange(m) * step + (step - 1) / 2.0
    return np.interp(np.arange(n), xc, z)


def fit_whittaker(y, mask, log_lambda=None):
    """Whittaker smoother through the baseline points. log_lambda is per 1024 points of the spectrum width, so the
    same number gives the same stiffness whatever the number of points (MestReNova's scale is similar)."""
    log_lambda = 2.0 if log_lambda is None else float(log_lambda)

    def run(yy, mm, step):
        lam = 10.0 ** log_lambda * (yy.size / 1024.0) ** 4
        w = mm.astype(float)
        if w.sum() < 3:
            return np.zeros_like(yy)
        return _whittaker_solve(yy, w, lam)
    return _on_grid(run, np.asarray(y, float), mask)


def fit_asls(y, log_lambda=None, p=0.001, iters=30):
    """Asymmetric least squares (Eilers & Boelens)."""
    log_lambda = 2.0 if log_lambda is None else float(log_lambda)

    def run(yy, step):
        lam = 10.0 ** log_lambda * (yy.size / 1024.0) ** 4
        w = np.ones(yy.size)
        z = yy
        for _ in range(iters):
            z = _whittaker_solve(yy, w, lam)
            nw = np.where(yy > z, p, 1 - p)
            if np.array_equal(nw, w):
                break
            w = nw
        return z
    return _on_grid(run, np.asarray(y, float))


def fit_arpls(y, log_lambda=None, ratio=1e-4, iters=50):
    """arPLS (Baek et al. 2015): weights from a logistic of the residual against the noise of the points below."""
    log_lambda = 2.0 if log_lambda is None else float(log_lambda)

    def run(yy, step):
        lam = 10.0 ** log_lambda * (yy.size / 1024.0) ** 4
        w = np.ones(yy.size)
        z = yy
        for _ in range(iters):
            z = _whittaker_solve(yy, w, lam)
            d = yy - z
            dn = d[d < 0]
            if dn.size < 2:
                break
            m, s = dn.mean(), dn.std() or 1e-30
            arg = np.clip(2 * (d - (2 * s - m)) / s, -50, 50)
            nw = 1.0 / (1.0 + np.exp(arg))
            if np.linalg.norm(w - nw) / max(np.linalg.norm(w), 1e-30) < ratio:
                w = nw
                break
            w = nw
        return z
    return _on_grid(run, np.asarray(y, float))


def fit_ablative(y, max_width=None, smooth=None):
    """Peak clipping: for widths 1..W then back down, each point becomes the smaller of itself and the mean of its
    neighbours that far away (positive peaks are shaved off, the baseline stays). Then a light smoothing."""
    y = np.asarray(y, float)

    def run(yy, step):
        n = yy.size
        W = max_width or max(4, n // 40)
        sd = processing.noise_sd(yy)
        # work on a version lifted by the noise so noise points are not clipped down
        b = yy.copy()
        for wdt in list(range(1, W + 1)) + list(range(W, 0, -1)):
            left = np.concatenate([np.full(wdt, b[0]), b[:-wdt]])
            right = np.concatenate([b[wdt:], np.full(wdt, b[-1])])
            b = np.minimum(b, (left + right) / 2.0)
        k = smooth or max(3, n // 200)
        b = np.convolve(np.pad(b, k, mode='edge'), np.ones(2 * k + 1) / (2 * k + 1), mode='same')[k:-k]
        return b + 0.8 * sd                                  # clipping sits under the noise: lift to its middle
    return _on_grid(run, y)


def fit_multipoint(y, ppm, points, kind='spline', span=5, order=3, log_lambda=None):
    """Baseline through points (ppm values): each point's height is the mean of the spectrum over +-span points."""
    y = np.asarray(y, float)
    n = y.size
    idx = sorted({int(np.argmin(np.abs(ppm - p))) for p in points})
    if len(idx) < 2:
        return np.full_like(y, np.mean([y[max(0, i - span):i + span + 1].mean() for i in idx]) if idx else 0.0)
    hy = np.array([y[max(0, i - span):i + span + 1].mean() for i in idx])
    xi = np.array(idx, float)
    xs = np.arange(n, dtype=float)
    if kind == 'segments':
        return np.interp(xs, xi, hy)
    if kind == 'spline' and len(idx) >= 3:
        from scipy.interpolate import CubicSpline
        cs = CubicSpline(xi, hy, bc_type='natural')
        out = cs(xs)
        out[xs < xi[0]] = hy[0]; out[xs > xi[-1]] = hy[-1]
        return out
    if kind == 'poly':
        o = min(int(order), len(idx) - 1)
        c = np.polynomial.polynomial.polyfit(2 * xi / n - 1, hy, o)
        return np.polynomial.polynomial.polyval(2 * xs / n - 1, c)
    if kind == 'whittaker':
        mask = np.zeros(n, bool); mask[idx] = True
        yy = np.interp(xs, xi, hy)
        return fit_whittaker(yy, mask, log_lambda)
    return np.interp(xs, xi, hy)


def auto_points(y, mask, n_points=24):
    """Evenly spread points that fall on the baseline (for the multipoint method's Automatic button): the middle of
    each run of baseline points, at most n_points of them, always including both ends."""
    from scipy.ndimage import label
    lab, nr = label(mask)
    pts = []
    for r in range(1, nr + 1):
        idx = np.flatnonzero(lab == r)
        if idx.size >= 3:
            pts.append(int(idx[idx.size // 2]))
    if not pts:
        return [0, y.size - 1]
    if len(pts) > n_points:
        keep = np.linspace(0, len(pts) - 1, n_points).round().astype(int)
        pts = [pts[i] for i in keep]
    return sorted(set([int(np.flatnonzero(mask)[0]), int(np.flatnonzero(mask)[-1])] + pts))


# ------------------------------------------------------------------------------------------- front door
METHODS = ('whittaker', 'poly', 'bernstein', 'asls', 'arpls', 'ablative', 'multipoint', 'offset')
LABELS = {'whittaker': 'Whittaker smoother', 'poly': 'Polynomial (TopSpin abs)', 'bernstein': 'Bernstein polynomial',
          'asls': 'Asymmetric least squares', 'arpls': 'arPLS', 'ablative': 'Ablative (peak clipping)',
          'multipoint': 'Multipoint', 'offset': 'Offset'}


def estimate(y, method='whittaker', ppm=None, detector='either', order=None, log_lambda=None, points=None,
             point_kind='spline', span=5, p=0.001, mask=None):
    """The baseline of y by method (see the module notes). Returns (baseline, mask of the baseline points used, or
    None for the methods that need none)."""
    y = np.asarray(y, float)
    if method in ('asls',):
        return fit_asls(y, log_lambda, p), None
    if method == 'arpls':
        return fit_arpls(y, log_lambda), None
    if method == 'ablative':
        return fit_ablative(y), None
    if method == 'multipoint':
        if not points:
            m = mask if mask is not None else baseline_points(y, detector, ppm)
            idx = auto_points(y, m)
            points = [float(ppm[i]) for i in idx] if ppm is not None else idx
        pp = ppm if ppm is not None else np.arange(y.size, dtype=float)
        return fit_multipoint(y, pp, points, point_kind, span, order or 3, log_lambda), None
    m = mask if mask is not None else baseline_points(y, detector, ppm)
    if m.sum() < 10:
        return np.zeros_like(y), m
    if method == 'offset':
        return np.full_like(y, np.median(y[m])), m
    if method == 'poly':
        return fit_poly(y, m, order if order is not None else 5), m
    if method == 'bernstein':
        return fit_bernstein(y, m, order if order is not None else 6), m
    return fit_whittaker(y, m, log_lambda), m
