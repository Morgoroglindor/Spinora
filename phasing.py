"""
phasing.py - automatic phase correction of 1D spectra.

All methods return (ph0, ph1) in degrees in TopSpin's convention (processing.phase): the corrected spectrum is
(re + i im) * exp(-i (ph0 + ph1 k / N)), k = 0 at the left edge. They take the real and imaginary parts as they are now.

    auto(re, im, method='auto')     'apkm', 'entropy', 'regions', or 'auto' (= APKM). Tested against TopSpin's phases
                                    on 36 real spectra x 2 random spoils (tools/bench_phase.py): APKM median error
                                    2.0 degrees, 81 % within 5, 3 % over 30; entropy 8.8 degrees, 11 % over 30;
                                    regions unreliable on lines a poor shim has made asymmetric (experiments only).
                                    Two changes from the manual: peak phases are read at full resolution (block
                                    averaging biased narrow lines by ~9 degrees), and a PHC1 grid is seeded when
                                    there are fewer than two symmetric peaks.

    regions   Phase of the complex area of each signal region (an absorptive line's area is real, its dispersive part
              integrates to about zero), then a weighted circular fit of the phases against position: ph0 + ph1 x.
              The fit uses doubled angles, so negative peaks (DEPT, APT, NOE, presaturated water) do not disturb it;
              the sign is then chosen so most of the area is positive. In the spirit of MestReNova's "Regions
              analysis" (a complex fit with phase on the peak regions).
    apkm      TopSpin's apkm, implemented from its manual (M. A. Dubinnyi, APKM User manual, Bruker): a penalty with
              four terms - symmetric isolated peaks (local symmetry in a 20 Hz window), signal regions (a robust
              penalty that is 5 times harder on negative points), flat baseline regions, and large PHC1 - minimised
              from a grid of seeds in three stages. Default constants as in the manual.
    entropy   Minimum entropy of the first derivative with a negative-point penalty (Chen et al., J. Magn. Reson.
              2002, 158, 164 - "ACME"; MestReNova's "Min. entropy").
"""
import math

import numpy as np
from scipy.optimize import minimize

import processing

# ------------------------------------------------------------------------------------------- shared helpers


def rotate(z, ph0, ph1, x=None):
    """z * exp(-i(ph0 + ph1 x)); x = position as a fraction of the width (0 = left edge)."""
    if x is None:
        x = np.arange(z.size) / z.size
    return z * np.exp(-1j * np.deg2rad(ph0 + ph1 * x))


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def _decimate(z, factor):
    """Block-average a complex spectrum by an integer factor (keeps the phase of lines broader than a block)."""
    if factor <= 1:
        return z
    n = z.size // factor * factor
    return z[:n].reshape(-1, factor).mean(axis=1)


def baseline_mask(z, sd=None, smooth_pts=None):
    """True where the spectrum is baseline whatever its phase: the magnitude (phase independent) stays within a
    few noise SD of its quiet level. Used by the region method to find signal regions."""
    mag = np.abs(z)
    k = smooth_pts or max(3, z.size // 4096) | 1
    m = np.convolve(mag, np.ones(k) / k, mode='same')
    level = np.median(m)
    sd = sd or processing.noise_sd(z.real)
    return m < level + 6.0 * sd


def signal_regions(z, min_pts=3, gap_frac=0.0015, pad_frac=0.0008):
    """[(i0, i1)] index ranges holding signals, from the magnitude (so before phasing)."""
    n = z.size
    base = baseline_mask(z)
    sig = ~base
    if not sig.any():
        return []
    pad = max(1, int(n * pad_frac))
    from scipy.ndimage import binary_dilation, binary_closing, label
    sig = binary_closing(sig, structure=np.ones(max(1, int(n * gap_frac)) | 1))
    sig = binary_dilation(sig, structure=np.ones(2 * pad + 1))
    lab, nreg = label(sig)
    out = []
    for r in range(1, nreg + 1):
        idx = np.flatnonzero(lab == r)
        if idx.size >= min_pts:
            out.append((int(idx[0]), int(idx[-1]) + 1))
    return out


# ------------------------------------------------------------------------------------------- regions method
def peak_phases(z, exclude=None, snr=20.0, max_peaks=200):
    """[(position fraction, phase radians, weight)] of the sharp lines: the phase of the complex sum over a window
    symmetric about each magnitude maximum (the dispersive part, odd about the centre, cancels; the absorptive part
    adds up). The window is the line's half width at half height on each side."""
    from scipy.signal import find_peaks, peak_widths
    n = z.size
    mag = np.abs(z)
    sd = processing.noise_sd(z.real)
    idx, props = find_peaks(mag, prominence=snr * sd)
    if idx.size == 0:
        return []
    if exclude:
        keep = np.ones(idx.size, bool)
        for a, b in exclude:
            keep &= ~((idx >= a) & (idx < b))
        idx = idx[keep]
    if idx.size == 0:
        return []
    order = np.argsort(mag[idx])[::-1][:max_peaks]
    idx = idx[order]
    hw = peak_widths(mag, idx, rel_height=0.5)[0] / 2.0
    out = []
    for i, h in zip(idx, hw):
        k = int(max(1, round(h)))
        if i - k < 0 or i + k >= n:
            continue
        c = z[i - k:i + k + 1].sum()
        out.append((i / n, float(np.angle(c)), float(mag[i])))
    return out


def regions(re, im, max_ph1=720.0, exclude=None):
    """Phase from the sharp lines (see peak_phases and the module notes), fitted as ph0 + ph1 x with a weighted
    circular fit of doubled angles (negative lines do not disturb it). exclude: [(i0, i1)] index ranges left out
    (a presaturated water line). Returns (ph0, ph1, info)."""
    z = np.asarray(re, float) + 1j * np.asarray(im, float)
    pk = peak_phases(z, exclude)
    if not pk:
        return 0.0, 0.0, dict(n=0)
    x = np.array([p[0] for p in pk]); ang = np.array([p[1] for p in pk]); w = np.array([p[2] for p in pk])
    w = np.sqrt(w / w.max())                                # a huge line must not decide alone
    c = w * np.exp(1j * ang)
    if len(pk) == 1:
        return _wrap(np.degrees(ang[0])), 0.0, dict(n=1)

    def fit0(p1):
        r = ang - p1 * x
        s_ = np.sum(w * np.exp(2j * r))
        p0 = np.angle(s_) / 2.0
        return float(np.sum(w * (1 - np.cos(2 * (r - p0))))), p0

    grid = np.deg2rad(np.arange(-max_ph1, max_ph1 + 0.1, 2.0))
    g0 = grid[int(np.argmin([fit0(g)[0] for g in grid]))]
    res = minimize(lambda p: fit0(p[0])[0], [g0], method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-12))
    p1 = float(res.x[0])
    _c, p0 = fit0(p1)
    if np.sum(np.real(c * np.exp(-1j * (p0 + p1 * x)))) < 0:   # the 180 degree choice: mostly positive lines
        p0 += math.pi
    return _wrap(np.degrees(p0)), float(np.degrees(p1)), dict(n=len(pk), x=x, angles=np.degrees(ang), w=w)


def coherence(z, p0, p1, negative_ok=False, _cache={}):
    """How well the sharp peaks' phases agree after the correction (p0, p1): |sum w e^(i m a)| / sum w, 0..1."""
    key = (id(z), z.size)
    if key not in _cache:
        _cache.clear()
        _cache[key] = peak_phases(z, snr=30, max_peaks=150)
    pk = _cache[key]
    if not pk:
        return 0.0
    x = np.array([p[0] for p in pk]); a = np.array([p[1] for p in pk]); w = np.sqrt(np.array([p[2] for p in pk]))
    m = 2.0 if negative_ok else 1.0
    r = a - np.deg2rad(p0 + p1 * x)
    return float(abs(np.sum(w * np.exp(1j * m * r))) / np.sum(w))


def coherent_seed(z, negative_ok=False, max_ph1=720.0):
    """(ph0, ph1) that line the sharp peaks' phases up best (the coherent sum of their unit phasors, weighted by
    the square root of their size; doubled angles when negative lines are expected). A starting point for APKM's
    PHC1, which may be large (e.g. -290 degrees on a 13C with a long pre-scan delay)."""
    pk = peak_phases(z, snr=30, max_peaks=150)
    if len(pk) < 3:
        return None
    x = np.array([p[0] for p in pk]); a = np.array([p[1] for p in pk]); w = np.sqrt(np.array([p[2] for p in pk]))
    m = 2.0 if negative_ok else 1.0
    best = None
    for p1 in np.arange(-max_ph1, max_ph1 + 0.1, 2.0):
        sm = np.sum(w * np.exp(1j * m * (a - np.deg2rad(p1) * x)))
        if best is None or abs(sm) > best[0]:
            best = (abs(sm), np.angle(sm) / m, p1)
    p0 = np.degrees(best[1])
    if negative_ok:                                         # the 180 degree choice: mostly positive
        zz = rotate(z, p0, best[2])
        if np.sum(zz.real) < 0:
            p0 += 180.0
    return _wrap(p0), float(best[2])


# ------------------------------------------------------------------------------------------- APKM
APKM = dict(window_hz=20.0, window_max_pts=24, rho='1-t2', sep_ul=0.2, ratio_l=4.0, ratio_u=4.0, sep_l=0.5,
            sep_u=0.5, w_peaks=1.0, y_pi=0.5, dphi=20.0, w_base=1.0, base_np=1024, cut1=1.2, cut2=7.0,
            gap_ppm=0.05, regn_ppm=0.1, margin_ppm=0.1, centre_ppm=1.0, w_signal=1.0, u0=5.0, w_ph1=10.0,
            ph1_limit=360.0, ph0_seeds=(-120.0, 0.0, 120.0), ph1_seeds=(0.0,))


def _rho(t, kind):
    return {'1': np.ones_like(t), '1-t2': 1 - t ** 2, '1-t4': 1 - t ** 4, 'cos': np.cos(np.pi * t / 2)}[kind]


def symmetry_limits(z, half, step=1):
    """LowLim, UppLim (eq. 2.9) and the best local phase (radians, my convention) at every point, for a window of
    +-half points. P(phi) = A + |Q| cos(2 phi - arg Q) with A = 1/2 sum rho |d|^2, Q = 1/2 sum rho d^2,
    d = z(x - t) - z(x + t)."""
    n = z.size
    t = np.arange(1, half + 1) / half
    rho = _rho(t, APKM['rho'])
    A = np.zeros(n); Q = np.zeros(n, complex)
    pad = half * step
    zp = np.concatenate([np.full(pad, z[0]), z, np.full(pad, z[-1])])
    for j, r in zip(range(1, half + 1), rho):
        o = j * step
        d = zp[pad - o:pad - o + n] - zp[pad + o:pad + o + n]
        A += 0.5 * r * np.abs(d) ** 2
        Q += 0.5 * r * d * d
    q = np.abs(Q)
    low = np.sqrt(np.maximum(A - q, 0)); upp = np.sqrt(A + q)
    phi = (np.angle(Q) + np.pi) / 2.0                       # minimum of P: 2 phi - arg Q = pi
    return low, upp, phi


def _extrema(y):
    """Alternating list of (index, kind) with kind -1 = minimum, +1 = maximum."""
    d = np.sign(np.diff(y))
    d[d == 0] = 1
    turns = np.flatnonzero(np.diff(d)) + 1
    out = []
    for i in turns:
        out.append((int(i), 1 if d[i - 1] > 0 else -1))
    return out


def symmetric_peaks(z, half, step=1):
    """[(position fraction, phase radians)] of symmetric isolated peaks (criteria 2.10a-e of the manual). With
    step > 1 the window's points are step apart (at most window_max_pts of them, as the manual's scaling down) but
    the measure is worked out at every point; the extrema are then searched on blocks of step points (minimum of
    LowLim, maximum of UppLim), so no peak top is missed and the phase is read at the exact best centre."""
    lowf, uppf, phif = symmetry_limits(z, half, step)
    n = z.size
    if step > 1:
        m = n // step
        lb = lowf[:m * step].reshape(m, step)
        ub = uppf[:m * step].reshape(m, step)
        arg = lb.argmin(axis=1) + np.arange(m) * step
        low, upp = lb.min(axis=1), ub.max(axis=1)
        phi = phif[arg]
        zc = z[arg]
    else:
        low, upp, phi, zc, arg = lowf, uppf, phif, z, np.arange(n)
    nc = low.size
    W = half
    el = _extrema(low); eu = _extrema(upp)
    umax = [i for i, k in eu if k == 1]
    upos = {i: j for j, (i, _k) in enumerate(eu)}
    out = []
    for j, (i, kind) in enumerate(el):
        if kind != -1 or j == 0 or j >= len(el) - 1:
            continue
        cand = [u for u in umax if abs(u - i) <= APKM['sep_ul'] * W]
        if not cand:                                        # (2.10a)
            continue
        u = min(cand, key=lambda v: abs(v - i))
        li = max(low[i], 1e-30)
        if min(low[el[j - 1][0]], low[el[j + 1][0]]) / li < APKM['ratio_l']:      # (2.10b)
            continue
        k = upos[u]
        if k == 0 or k >= len(eu) - 1:
            continue
        if upp[u] / max(upp[eu[k - 1][0]], upp[eu[k + 1][0]], 1e-30) < APKM['ratio_u']:   # (2.10c)
            continue
        far_l = max(abs(i - el[j - 2][0]) if j >= 2 else 0, abs(i - el[j + 2][0]) if j + 2 < len(el) else 0)
        if far_l < APKM['sep_l'] * W:                       # (2.10d)
            continue
        far_u = max(abs(u - eu[k - 1][0]), abs(u - eu[k + 1][0]))
        if far_u < APKM['sep_u'] * W:                       # (2.10e)
            continue
        p = phi[i]
        if np.real(zc[i] * np.exp(-1j * p)) < np.real(zc[i] * np.exp(-1j * (p + np.pi))):
            p += np.pi                                      # (2.11): the choice with the positive peak
        out.append((arg[i] / n, p))
    return out


def refine_peak(z, i, step, half):
    """(position fraction, phase) of a symmetric peak found on the subsampled spectrum: the symmetry window (points
    step apart, as on the coarse grid) is moved point by point within +-step of i, and the most symmetric
    centre (lowest LowLim) gives the phase."""
    n = z.size
    best = None
    t = np.arange(1, half + 1) / half
    rho = _rho(t, APKM['rho'])
    js = np.arange(1, half + 1) * step
    for c in range(max(js[-1], i - step), min(n - js[-1] - 1, i + step) + 1):
        d = z[c - js] - z[c + js]
        A = 0.5 * np.sum(rho * np.abs(d) ** 2)
        Q = 0.5 * np.sum(rho * d * d)
        low = A - abs(Q)
        if best is None or low < best[0]:
            best = (low, c, Q)
    if best is None:
        return i / n, 0.0
    _low, c, Q = best
    p = (np.angle(Q) + np.pi) / 2.0
    if np.real(z[c] * np.exp(-1j * p)) < 0:
        p += np.pi
    return c / n, float(p)


def _D(dphi_rad):
    """Angular penalty (2.13): 0 at 0, y_pi at pi, about 1 elsewhere."""
    dp = np.deg2rad(APKM['dphi'])
    a = APKM['y_pi'] / (1 - APKM['y_pi']) * (1 + dp ** 2 / 4)
    b = 2 / dp ** 2
    c = np.cos(dphi_rad)
    with np.errstate(divide='ignore'):
        return 1.0 / (1.0 + 1.0 / np.maximum(b * (1 - c), 1e-300) + 1.0 / (a + b * (1 + c)))


def _logp(a, y):
    with np.errstate(divide='ignore', invalid='ignore'):
        return 1.0 / (1.0 / np.maximum(y, 1e-300) + 1.0 / np.maximum(a * np.log1p(y), 1e-300))


def _U(y):
    y2 = y * y
    return np.where(y >= 0, _logp(1.0, y2), _logp(APKM['u0'], y2))


class ApkmProblem:
    """Everything that does not depend on the phase, worked out once."""

    def __init__(self, re, im, sw_hz, sf, solvent_idx=None):
        z = np.asarray(re, float) + 1j * np.asarray(im, float)
        n = z.size
        hz_pt = sw_hz / n
        # symmetry search: the window must not hold more than window_max_pts points
        win_pts = APKM['window_hz'] / hz_pt
        f = max(1, int(math.ceil(win_pts / APKM['window_max_pts'])))
        half = max(2, int(round(win_pts / f)))
        # subsample (every f-th point - averaging would mix dispersion into narrow lines and bias their phase),
        # then refine each peak's phase at full resolution about its best centre
        # found on the block-averaged spectrum (as the manual scales it down), but each peak's phase is read at full
        # resolution about its most symmetric centre: block averages mix dispersion into narrow lines (a bias of
        # about 9 degrees on 0.8 Hz lines was measured before this)
        coarse = symmetric_peaks(_decimate(z, f), half)
        self.peaks = []
        for xf, pc in coarse:
            x2, pr = refine_peak(z, int(round(xf * (n // f) * f + (f - 1) / 2.0)), f, half)
            # the refined angle only fine-tunes: it is taken modulo 180 degrees next to the coarse one (whose sign
            # choice, eq. 2.11, is the robust one), and ignored if it disagrees by more than 30 degrees
            d = (pr - pc + np.pi / 2) % np.pi - np.pi / 2
            self.peaks.append((x2, pc + d) if abs(d) < np.deg2rad(30) else (xf, pc))
        # baseline and signal regions on base_np points
        g = max(1, n // APKM['base_np'])
        zb = _decimate(z, g)
        self.zb = zb
        self.xb = (np.arange(zb.size) + 0.5) * g / n
        low, _upp, _phi = symmetry_limits(zb, 2)
        ln = float(np.median(low)) or 1e-30
        ppm_pt = sw_hz / sf / zb.size if sf else 0.01
        base = low <= APKM['cut1'] * ln
        base = self._fill_gaps(base, low > APKM['cut2'] * ln, int(APKM['gap_ppm'] / ppm_pt))
        base = self._drop_short(base, int(APKM['regn_ppm'] / ppm_pt))
        excl = np.zeros(zb.size, bool)
        mb = int(APKM['margin_ppm'] / ppm_pt)
        excl[:mb] = True; excl[zb.size - mb:] = True
        mc = int(APKM['centre_ppm'] / ppm_pt / 2)
        excl[zb.size // 2 - mc:zb.size // 2 + mc] = True
        if solvent_idx is not None:                         # a presaturated solvent line: no use for phasing
            sj = solvent_idx // g
            excl[max(0, sj - mc):sj + mc] = True
        self.signal = ~base & ~excl
        base = base & ~excl
        from scipy.ndimage import label
        lab, nr = label(base)
        self.base_regions = [np.flatnonzero(lab == r) for r in range(1, nr + 1)]
        self.yn = processing.noise_sd(zb.real) or 1.0
        ymax = np.max(np.abs(zb)) / self.yn
        self.pmax = float(max(_U(np.array([2 * ymax]))[0], _U(np.array([-2 * ymax]))[0])) or 1.0

    @staticmethod
    def _fill_gaps(base, high, gap):
        """Join baseline intervals across short gaps that hold no strong point."""
        b = base.copy()
        idx = np.flatnonzero(np.diff(b.astype(int)) != 0) + 1
        edges = np.concatenate([[0], idx, [b.size]])
        for s, e in zip(edges[:-1], edges[1:]):
            if not b[s] and s > 0 and e < b.size and e - s < gap and not high[s:e].any():
                b[s:e] = True
        return b

    @staticmethod
    def _drop_short(base, minlen):
        b = base.copy()
        idx = np.flatnonzero(np.diff(b.astype(int)) != 0) + 1
        edges = np.concatenate([[0], idx, [b.size]])
        for s, e in zip(edges[:-1], edges[1:]):
            if b[s] and e - s < minlen:
                b[s:e] = False
        return b

    # ---- terms
    def p_peaks(self, p0, p1):
        if not self.peaks:
            return 0.0
        x = np.array([p[0] for p in self.peaks]); ph = np.array([p[1] for p in self.peaks])
        return APKM['w_peaks'] * float(np.mean(_D(np.deg2rad(p0 + p1 * x) - ph)))

    def p_base(self, p0, p1):
        regs = self.base_regions
        if len(regs) < 2:
            return 0.0
        r = np.real(rotate(self.zb, p0, p1, self.xb)) / self.yn
        tot = 0.0
        for a, b in zip(regs[:-1], regs[1:]):
            y = np.concatenate([r[a], r[b]])
            tot += _logp(1.0, np.array([np.var(y)]))[0]
        return APKM['w_base'] / self.pmax * tot / (len(regs) - 1)

    def p_signal(self, p0, p1, y0):
        r = np.real(rotate(self.zb, p0, p1, self.xb))[self.signal]
        if r.size == 0:
            return 0.0
        return APKM['w_signal'] / self.pmax * float(np.sum(_U((r - y0) / self.yn))) / self.zb.size

    @staticmethod
    def p_ph1(p1):
        over = abs(p1) - APKM['ph1_limit']
        return APKM['w_ph1'] * over ** 2 if over > 0 else 0.0

    def total(self, p0, p1, y0):
        return self.p_peaks(p0, p1) + self.p_base(p0, p1) + self.p_signal(p0, p1, y0) + self.p_ph1(p1)


def apkm(re, im, sw_hz, sf, first_order=True, seeds=None, solvent_idx=None, problem=None):
    """TopSpin's apkm (see the module notes). Returns (ph0, ph1, penalty)."""
    pb = problem or ApkmProblem(re, im, sw_hz, sf, solvent_idx)
    yn = pb.yn
    opts = dict(xatol=0.01, fatol=1e-9, maxiter=600)
    best = None
    starts = list(seeds or [])
    # without two symmetric peaks nothing steers PHC1 away from its seed: then a PHC1 grid (APKM's "phc1grid")
    xs = [x for x, _p in pb.peaks]
    spread = (max(xs) - min(xs)) if len(xs) >= 2 else 0.0
    ph1_from_peaks = spread >= 0.15                         # peaks bunched together say nothing about PHC1
    grid = [v for v in (-120.0, -60.0, 0.0, 60.0, 120.0) if abs(v) <= APKM['ph1_limit']]
    ph1_seeds = APKM['ph1_seeds'] if ph1_from_peaks or not first_order else grid
    starts += [(s0, s1) for s0 in APKM['ph0_seeds'] for s1 in ph1_seeds]
    for s0, s1 in starts:
        p0, p1, y0 = s0, (s1 if first_order else 0.0), 0.0
        # 1. ph1 frozen, signal term only: ph0 and the zero level
        r = minimize(lambda v: pb.p_signal(v[0], p1, v[1] * yn), [p0, 0.0], method='Nelder-Mead', options=opts)
        p0, y0 = r.x[0], r.x[1] * yn
        # 2. symmetric peaks (+ ph1 lock): ph0 and ph1 (only ph0 with fewer than two peaks)
        if pb.peaks:
            if first_order and ph1_from_peaks:
                r = minimize(lambda v: pb.p_peaks(v[0], v[1]) + pb.p_ph1(v[1]), [p0, p1], method='Nelder-Mead',
                             options=opts)
                p0, p1 = r.x
            else:
                r = minimize(lambda v: pb.p_peaks(v[0], p1), [p0], method='Nelder-Mead', options=opts)
                p0 = r.x[0]
        # 3. everything
        if first_order:
            r = minimize(lambda v: pb.total(v[0], v[1], v[2] * yn), [p0, p1, y0 / yn], method='Nelder-Mead',
                         options=opts)
            p0, p1, y0 = r.x[0], r.x[1], r.x[2] * yn
        else:
            r = minimize(lambda v: pb.total(v[0], 0.0, v[1] * yn), [p0, y0 / yn], method='Nelder-Mead',
                         options=opts)
            p0, y0 = r.x[0], r.x[1] * yn
        val = pb.total(p0, p1, y0)
        if best is None or val < best[2]:
            best = (_wrap(p0), float(p1), float(val))
    return best


# ------------------------------------------------------------------------------------------- entropy (ACME)
def entropy(re, im, first_order=True):
    p0, p1 = processing.auto_phase(re, im, first_order)
    return p0, p1


# ------------------------------------------------------------------------------------------- front door
METHODS = ('auto', 'regions', 'apkm', 'entropy')


def auto(re, im, method='auto', sw_hz=None, sf=None, first_order=True, solvent_idx=None, negative_ok=False,
         ph1_limit=None):
    """See _auto. negative_ok: negative lines are as normal as positive ones (DEPT, APT, phase-sensitive 2D):
    APKM's y_pi = 0 and u0 = 1. ph1_limit: PHC1 beyond this many degrees is penalised (APKM's PHC1 lock; data whose
    digital filter delay was removed need only a small PHC1)."""
    saved = dict(APKM)
    try:
        if negative_ok:
            APKM.update(y_pi=0.0, u0=1.0)
        if ph1_limit is not None:
            APKM.update(ph1_limit=float(ph1_limit))
        return _auto(re, im, method, sw_hz, sf, first_order, solvent_idx)
    finally:
        APKM.clear()
        APKM.update(saved)


def _auto(re, im, method='auto', sw_hz=None, sf=None, first_order=True, solvent_idx=None):
    """(ph0, ph1) for the current spectrum; see the module notes. sw_hz / sf: the spectral width in Hz and the
    spectrometer frequency (APKM's windows are in Hz and ppm; 10 kHz / 500 MHz assumed without them).
    solvent_idx: the point of a presaturated solvent line, left out."""
    re = np.asarray(re, float); im = np.asarray(im, float)
    sw_hz = sw_hz or 10000.0
    sf = sf or 500.0
    excl = None
    if solvent_idx is not None:
        w = max(3, int(0.15 * sf / (sw_hz / re.size)))    # +-0.15 ppm
        excl = [(max(0, solvent_idx - w), solvent_idx + w)]
    if method == 'entropy':
        return entropy(re, im, first_order)
    if method == 'regions':
        p0, p1, _ = regions(re, im, exclude=excl)
        return (p0, p1) if first_order else (_wrap(p0 + p1 * 0.5), 0.0)
    if method == 'apkm':
        p0, p1, _ = apkm(re, im, sw_hz, sf, first_order, solvent_idx=solvent_idx)
        return p0, p1
    # auto = APKM from its own seeds and from the coherent-peaks estimate (finds large PHC1); its penalty decides
    seed = coherent_seed(re + 1j * im, APKM['y_pi'] == 0.0, max_ph1=min(720.0, APKM['ph1_limit'] * 2))         if first_order else None
    p0, p1, _val = apkm(re, im, sw_hz, sf, first_order, seeds=[seed] if seed else None, solvent_idx=solvent_idx)
    return p0, p1
