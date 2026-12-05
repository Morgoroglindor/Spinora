"""
processing.py - what is done to a spectrum: FID -> spectrum, phase, baseline, referencing, peaks, integrals, multiplets.

    reprocess(s, opts)           FID -> spectrum (digital filter, window, zero filling, FT, phase, baseline) into s
    phased(s, ph0, ph1)          the real part after an extra phase correction (degrees; ph1 across the whole width)
    auto_phase(re, im)           (ph0, ph1) that make the spectrum absorptive (entropy minimum, ACME)
    baseline(ppm, y, ...)        a smooth baseline under the peaks (Whittaker or polynomial on peak-free points)
    noise_sd(y)                  the noise level (from the quietest part of the spectrum)
    pick_peaks(ppm, y, ...)      peak positions (sub-point, by a parabola through the top three points)
    integrate(ppm, y, a, b)      the area between two shifts
    analyse_multiplet(...)       first-order multiplicity (s, d, t, dd, td ...) and J values from the peaks of a region
    report(...)                  the multiplet list as journals print it: 1H NMR (500 MHz, D2O) delta 7.26 (d, J = 8.0 Hz, 2H) ...
"""
import math

import numpy as np

DEFAULTS = dict(window='em', lb=0.3, gb=0.0, ssb=2.0, zf=2, si=0, ph0=0.0, ph1=0.0, auto_phase=False, baseline='none',
                bl_order=3, bl_smooth=5.0, tdeff=0, fcor=0.5, dc=False, lp_back=0, lp_fwd=0.0, lp_order=32, suppress_ppm=None,
                suppress_hz=30.0)
# dc: drift correction; lp_back: first points rebuilt by backward linear prediction; lp_fwd: the FID extended by
# forward linear prediction by this fraction of its length; suppress_ppm / suppress_hz: solvent signal suppression

# residual solvent signals (Gottlieb, Kotlyar & Nudelman, J. Org. Chem. 1997, 62, 7512; Fulmer et al.,
# Organometallics 2010, 29, 2176): name -> (1H, 13C); None where there is no signal.
SOLVENTS = {
    'CDCl3': (7.26, 77.16), 'DMSO-d6': (2.50, 39.52), 'CD3OD': (3.31, 49.00), 'D2O': (4.79, None),
    'Acetone-d6': (2.05, 29.84), 'CD3CN': (1.94, 1.32), 'C6D6': (7.16, 128.06), 'CD2Cl2': (5.32, 53.84),
    'THF-d8': (3.58, 67.21), 'Toluene-d8': (2.08, 20.43), 'Pyridine-d5': (8.74, 150.35), 'TFA-d': (11.50, 164.20),
    'TMS': (0.00, 0.00), 'DSS': (0.00, 0.00),
}
# residual water (H2O / HOD) in each solvent, 1H (Gottlieb et al. 1997; Fulmer et al. 2010)
WATER = {'CDCl3': 1.56, 'DMSO-d6': 3.33, 'CD3OD': 4.87, 'D2O': None, 'Acetone-d6': 2.84, 'CD3CN': 2.13, 'C6D6': 0.40,
         'CD2Cl2': 1.52, 'THF-d8': 2.46, 'Toluene-d8': 0.43, 'Pyridine-d5': 4.96}
# what Bruker / Varian write in SOLVENT, mapped onto the names above
SOLVENT_ALIASES = {'cdcl3': 'CDCl3', 'chloroform-d': 'CDCl3', 'dmso': 'DMSO-d6', 'dmso-d6': 'DMSO-d6', 'meod': 'CD3OD',
                   'cd3od': 'CD3OD', 'methanol-d4': 'CD3OD', 'd2o': 'D2O', 'h2o+d2o': 'D2O', 'acetone': 'Acetone-d6',
                   'acetone-d6': 'Acetone-d6', 'cd3cn': 'CD3CN', 'acn': 'CD3CN', 'c6d6': 'C6D6', 'benzene-d6': 'C6D6',
                   'cd2cl2': 'CD2Cl2', 'thf': 'THF-d8', 'thf-d8': 'THF-d8', 'tol': 'Toluene-d8',
                   'toluene-d8': 'Toluene-d8', 'pyr': 'Pyridine-d5', 'pyridine-d5': 'Pyridine-d5', 'tfa': 'TFA-d'}


def solvent_name(raw):
    return SOLVENT_ALIASES.get((raw or '').strip().lower(), raw if raw in SOLVENTS else None)


def solvent_shift(name, nucleus, temperature=None):
    """The residual signal of a solvent for 1H / 13C. HDO in D2O moves with temperature (Gottlieb 1997:
    delta = 5.060 - 0.0122 T + 2.11e-5 T^2, T in deg C), used when the temperature is known."""
    name = solvent_name(name)
    if name is None:
        return None
    h, c = SOLVENTS[name]
    if nucleus == '13C':
        return c
    if nucleus != '1H':
        return None
    if name == 'D2O' and temperature is not None and -10 < temperature < 100:
        return round(5.060 - 0.0122 * temperature + 2.11e-5 * temperature ** 2, 3)
    return h


# --------------------------------------------------------------------------------------------- FID -> spectrum
def apodize(fid, sw_h, window='em', lb=0.0, gb=0.0, ssb=2.0):
    n = fid.size
    t = np.arange(n) / sw_h
    if window == 'em' and lb:
        return fid * np.exp(-math.pi * lb * t)
    if window == 'gm' and gb:
        aq = n / sw_h
        a = math.pi * lb
        b = -a / (2.0 * gb * aq)
        return fid * np.exp(-a * t - b * t ** 2)
    if window in ('traf', 'hann', 'trap', 'lg'):
        import fidproc
        return fid * fidproc.window(n, sw_h, window, lb=lb, gb=gb or 0.1)
    if window in ('sine', 'qsine'):
        ssb = ssb or 1.0
        ph = math.pi / ssb if ssb >= 2 else 0.0
        w = np.sin(ph + (math.pi - ph) * np.arange(n) / max(n - 1, 1))
        return fid * (w ** 2 if window == 'qsine' else w)
    return fid


def fft_spectrum(fid, si, fcor=0.5):
    """Spectrum of a Bruker-ordered FID, index 0 at the high-frequency (left) end. fcor: first point factor
    (0.5 removes the baseline offset of the discrete FT; TopSpin FCOR, MestReNova "first point")."""
    f = np.zeros(si, complex)
    m = min(si, fid.size)
    f[:m] = fid[:m]
    f[0] *= fcor                                            # first-point correction: no baseline offset
    spec = np.fft.fftshift(np.fft.fft(f))
    return np.roll(spec[::-1], 1)                           # point k at +SW/2 - k SW/SI from the carrier (as TopSpin)


def phase(spec, ph0, ph1):
    """spec * exp(-i (ph0 + ph1 * k / N)), degrees, k = 0 at the left edge: TopSpin's PHC0 / PHC1 (checked against
    TopSpin's own 1r on real data)."""
    k = np.arange(spec.size) / spec.size
    return spec * np.exp(-1j * np.deg2rad(ph0 + ph1 * k))


def reprocess(s, opts):
    """Make s.real / s.imag / s.ppm again from s.fid with the options opts (DEFAULTS keys)."""
    import nmrdata
    o = dict(DEFAULTS); o.update(opts or {})
    acq = s.params
    fid = np.asarray(s.fid, complex)
    g = nmrdata.group_delay(acq) if 'GRPDLY' in acq or 'DECIM' in acq else 0.0
    gi = int(math.floor(g))
    fid = fid[gi:]
    sw_h = float(acq['SW_h'])
    import fidproc
    if o.get('tdeff') and 0 < int(o['tdeff']) < fid.size:   # TopSpin TDeff / MestReNova truncation
        fid = fid[:int(o['tdeff'])]
    if o.get('dc'):
        fid = fidproc.drift_correct(fid)
    if o.get('lp_back'):
        fid = fidproc.backward_lp(fid, int(o['lp_back']), order=min(int(o.get('lp_order') or 16), 32))
    if o.get('suppress_ppm') is not None:
        sf_ = float(acq.get('_SF') or acq.get('BF1') or acq['SFO1'])
        carrier_ppm = (float(acq['SFO1']) - sf_) * 1e6 / sf_
        fid = fidproc.suppress(fid, sw_h, (float(o['suppress_ppm']) - carrier_ppm) * sf_,
                               float(o.get('suppress_hz') or 30.0))
    if o.get('lp_fwd'):
        fid = fidproc.forward_lp(fid, int(fid.size * float(o['lp_fwd'])), order=int(o.get('lp_order') or 32))
    fid = apodize(fid, sw_h, o['window'], o['lb'], o['gb'], o['ssb'])
    td = fid.size
    si = 1 << max(int(math.ceil(math.log2(max(td, 2)))), 4)
    si <<= max(int(o['zf']) - 1, 0)
    if o.get('si'):                                         # a fixed size (TopSpin's SI) wins over zf
        si = int(o['si'])
    spec = fft_spectrum(fid, si, float(o.get('fcor', 0.5)))
    fr = g - gi                                             # the rest of the filter delay: a linear phase about the
    # new firmware (GRPDLY in acqus): about the centre; old (delay from the DECIM / DSPFVS table): no constant term -
    # both checked against Bruker's own phases (ParentBeet 13C, TopSpin example DNMR series)
    centre = isinstance(acq.get('GRPDLY'), (int, float)) and acq.get('GRPDLY') >= 0
    spec = phase(spec, -180.0 * fr if centre else 0.0, 360.0 * fr)
    if '_varian' in acq:
        s.ppm = nmrdata.varian_axis(acq, si)
    else:
        s.ppm = nmrdata.bruker_fid_axis(acq, si, s.proc.get('sf_ref') or acq.get('_SF'))
        s.sf = float(acq.get('_SF') or acq.get('BF1') or acq['SFO1'])
    ph0, ph1 = o['ph0'], o['ph1']
    if o.get('auto_phase'):
        import phasing                                      # TopSpin's APKM (phasing.py)
        ph0, ph1 = phasing.auto(spec.real, spec.imag, 'auto', sw_hz=sw_h, sf=s.sf or None,
                                negative_ok=negative_lines(acq.get('PULPROG')),
                                ph1_limit=120.0 if str(acq.get('NUC1', '1H')) == '1H' else None)
    spec = phase(spec, ph0, ph1)
    real = spec.real
    if o['baseline'] != 'none':
        real = real - baseline(s.ppm, real, o['baseline'], o['bl_order'], o['bl_smooth'])
    s.real, s.imag = real, spec.imag
    o['ph0'], o['ph1'], o['si'] = ph0, ph1, si
    o['source'] = 'fid'
    o['auto_phase'] = False
    s.proc = o
    return s


def negative_lines(pulprog):
    """Experiments whose spectra have negative lines by design (DEPT, APT, J-modulated, INEPT)."""
    pp = str(pulprog or '').lower()
    return any(k in pp for k in ('dept', 'apt', 'jmod', 'inept', 'uds'))


def phased(real, imag, ph0, ph1, pivot=0.0):
    """The real part after a further phase correction; pivot is the fraction of the width (0 = left edge) that ph1
    leaves alone."""
    if imag is None:
        return real
    k = np.arange(real.size) / real.size - pivot
    a = np.deg2rad(ph0 + ph1 * k)
    return real * np.cos(a) + imag * np.sin(a)


def auto_phase(real, imag, first_order=True):
    """(ph0, ph1) in degrees by minimising the entropy of the first derivative with a penalty on negative points
    (Chen et al., J. Magn. Reson. 2002, 158, 164 - ACME)."""
    from scipy.optimize import minimize
    n = real.size
    step = max(1, n // 16384)                               # work on at most 16 k points: fast, same answer
    re_, im_ = real[::step], imag[::step]
    k = np.arange(re_.size) / re_.size
    scale = np.max(np.abs(re_ + 1j * im_)) or 1.0
    re_, im_ = re_ / scale, im_ / scale

    def cost(p):
        a = np.deg2rad(p[0] + (p[1] * k if len(p) > 1 else 0))
        r = re_ * np.cos(a) + im_ * np.sin(a)
        d = np.abs(np.diff(r))
        h = d / (d.sum() or 1)
        ent = -np.sum(h * np.log(h + 1e-30))
        neg = np.where(r < 0, r, 0)
        return ent + 1000.0 * np.sum(neg ** 2) / max(r.size, 1) * 1e2

    best = None
    for p0 in range(-180, 180, 30):                         # coarse search on ph0, then refine both
        c = cost([p0, 0.0])
        if best is None or c < best[0]:
            best = (c, p0)
    x0 = [best[1], 0.0] if first_order else [best[1]]
    res = minimize(cost, x0, method='Nelder-Mead', options=dict(xatol=0.01, fatol=1e-10, maxiter=2000))
    p = list(res.x) + ([0.0] if not first_order else [])
    # an upside-down result is as flat as the right one: keep the one with positive peaks
    a = np.deg2rad(p[0] + p[1] * k)
    r = re_ * np.cos(a) + im_ * np.sin(a)
    if abs(r.min()) > abs(r.max()):
        p[0] += 180.0
    return ((p[0] + 180.0) % 360.0) - 180.0, p[1]


# --------------------------------------------------------------------------------------------- baseline / noise
def noise_sd(y, parts=32):
    """Standard deviation of the noise: the smallest standard deviation (after removing a straight line) among
    `parts` equal pieces of the spectrum."""
    y = np.asarray(y, float)
    n = y.size // parts
    if n < 8:
        return float(np.std(y)) or 1.0
    sds = []
    x = np.arange(n)
    for i in range(parts):
        seg = y[i * n:(i + 1) * n]
        c = np.polyfit(x, seg, 1)
        sds.append(np.std(seg - np.polyval(c, x)))
    sds.sort()
    return float(np.median(sds[:max(1, parts // 8)])) or 1.0


def _peak_free(y, sd, grow=0.004):
    """Points that belong to the baseline: away from anything more than 5 noise SD from a running median, or
    with a slope steeper than 5 x the slope noise (5 SD: a false alarm is rare, as the marks are widened)."""
    from scipy.ndimage import median_filter, maximum_filter1d
    n = y.size
    w = max(5, n // 200) | 1
    med = median_filter(y, size=w, mode='nearest')
    d = np.gradient(y)
    dsd = noise_sd(d)
    signal = (np.abs(y - med) > 5 * sd) | (np.abs(d) > 5 * dsd)
    signal = maximum_filter1d(signal.astype(np.uint8), size=max(3, int(n * grow)) | 1).astype(bool)
    return ~signal


def _peak_free_loose(y, sd, grow=0.004):
    """Looser baseline-point rule (3 noise SD from the running median, or a slope 4 x its noise): broad humps under
    crowded signals end up as baseline. Used only to find signal regions for multiplets (workspace.signal_regions),
    where such humps are not multiplets; the baseline correction itself uses baseline.py."""
    from scipy.ndimage import median_filter, maximum_filter1d
    n = y.size
    w = max(5, n // 200) | 1
    med = median_filter(y, size=w, mode='nearest')
    d = np.abs(np.gradient(y))
    dsd = noise_sd(d)
    signal = (np.abs(y - med) > 3 * sd) | (d > 4 * dsd)
    signal = maximum_filter1d(signal.astype(np.uint8), size=max(3, int(n * grow)) | 1).astype(bool)
    return ~signal


def baseline(ppm, y, method='whittaker', order=3, smooth=5.0, loose=False):
    """The baseline under y. 'poly': a polynomial of `order` through the peak-free points; 'whittaker': a smooth
    curve (Whittaker smoother, stiffness 10^smooth) through them - follows broader rolls than a polynomial."""
    y = np.asarray(y, float)
    sd = noise_sd(y)
    free = (_peak_free_loose if loose else _peak_free)(y, sd)
    if free.sum() < 10:
        return np.zeros_like(y)
    x = np.linspace(-1, 1, y.size)
    if method == 'poly':
        c = np.polynomial.polynomial.polyfit(x[free], y[free], int(order))
        return np.polynomial.polynomial.polyval(x, c)
    if method == 'offset':
        return np.full_like(y, np.median(y[free]))
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    step = max(1, y.size // 8192)                           # solve on a coarser grid, then interpolate
    yy, ww = y[::step], free[::step].astype(float)
    m = yy.size
    D = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(m - 2, m), dtype=float)
    lam = 10.0 ** float(smooth) / step ** 4 * 1.0
    W = sparse.diags(ww)
    z = spsolve((W + lam * (D.T @ D)).tocsc(), ww * yy)
    if step > 1:
        z = np.interp(np.arange(y.size), np.arange(0, y.size, step)[:m], z)
    return z


# --------------------------------------------------------------------------------------------- peaks / integrals
def pick_peaks(ppm, y, threshold=None, snr=6.0, region=None, min_sep_hz=0.0, sf=0.0, negative=False):
    """[(ppm, height)] of the peaks above threshold (or snr x the noise SD) inside region (hi, lo) ppm, by a parabola
    through the top three points; sorted from left to right."""
    from scipy.signal import find_peaks
    y = np.asarray(y, float)
    sd = noise_sd(y)
    thr = threshold if threshold is not None else snr * sd
    lo_i, hi_i = 0, y.size
    if region:
        a, b = sorted(region)
        idx = np.where((ppm >= a) & (ppm <= b))[0]
        if idx.size < 3:
            return []
        lo_i, hi_i = idx.min(), idx.max() + 1
    seg = y[lo_i:hi_i]
    dist = 1
    if min_sep_hz and sf:
        hz_pt = abs(ppm[1] - ppm[0]) * sf
        dist = max(1, int(min_sep_hz / hz_pt))
    out = []
    for sign in ((1, -1) if negative else (1,)):
        idx, _ = find_peaks(sign * seg, height=thr, prominence=thr * 0.5, distance=dist)
        for i in idx:
            j = i + lo_i
            if 0 < j < y.size - 1:
                a, b, c = y[j - 1], y[j], y[j + 1]
                den = a - 2 * b + c
                off = 0.5 * (a - c) / den if den else 0.0
                off = max(-0.5, min(0.5, off))
                step = ppm[j + 1] - ppm[j]
                out.append((float(ppm[j] + off * step), float(b - 0.25 * (a - c) * off)))
            else:
                out.append((float(ppm[j]), float(y[j])))
    return sorted(out, key=lambda p: -p[0])


def integrate(ppm, y, a, b):
    """Area of y between shifts a and b (in intensity x ppm; only ratios matter)."""
    lo, hi = sorted((a, b))
    m = (ppm >= lo) & (ppm <= hi)
    if m.sum() < 2:
        return 0.0
    return float(abs(np.trapezoid(y[m], ppm[m])))


def integral_curve(ppm, y, a, b):
    """(ppm, running integral) across a region, for the integral line drawn over the peaks."""
    lo, hi = sorted((a, b))
    m = (ppm >= lo) & (ppm <= hi)
    x, v = ppm[m], y[m]
    if x.size < 2:
        return x, np.zeros_like(x)
    step = abs(x[1] - x[0])
    return x, np.cumsum(v[::-1])[::-1] * step


# --------------------------------------------------------------------------------------------- multiplets
NAMES = {1: 'd', 2: 't', 3: 'q', 4: 'p', 5: 'sext', 6: 'sept', 7: 'oct'}  # n equal couplings -> name


def _pattern(js):
    """Line positions (Hz, relative to the centre) and relative intensities of a first-order multiplet with
    couplings js (each J to one proton)."""
    pos = {0.0: 1.0}
    for j in js:
        nxt = {}
        for p, w in pos.items():
            for q in (p - j / 2, p + j / 2):
                k = round(q, 6)
                nxt[k] = nxt.get(k, 0) + w / 2
        pos = nxt
    return pos


def _merge(pos, tol):
    pts = sorted(pos.items())
    out = []
    for p, w in pts:
        if out and abs(p - out[-1][0]) <= tol:
            tw = out[-1][1] + w
            out[-1] = ((out[-1][0] * out[-1][1] + p * w) / tw, tw)
        else:
            out.append((p, w))
    return out


def multiplet_name(js, tol=0.5):
    """'dd', 'td', 't' ... for the couplings js (Hz), equal ones (within tol) grouped; largest first."""
    js = sorted(js, reverse=True)
    groups = []
    for j in js:
        if groups and abs(groups[-1][0] - j) <= tol:
            groups[-1][1] += 1
        else:
            groups.append([j, 1])
    name = ''.join(NAMES.get(n, 'm') for _, n in groups)
    return name, [round(g[0], 1) for g in groups]


def fit_first_order(hz, heights, max_j=6, tol_hz=None, res_hz=0.5, max_coupling_hz=20.0):
    """The simplest set of up to max_j couplings (a J tree, as MestReNova's multiplet analysis) whose first-order
    pattern explains the peaks: every peak lies on a line of the pattern, every clear line of the pattern (at least
    12 % of the tallest) has a peak, and the heights roughly agree. Lines closer than the resolution merge, so
    overlapping lines (t, q, pd, ddt, qd ...) are allowed. hz: peak positions in Hz, heights: their heights.
    The couplings are searched largest first under the condition that they add up to the multiplet's width.
    Returns (name, J list) or None."""
    order = np.argsort(np.asarray(hz, float))
    hz = np.asarray(hz, float)[order]
    h = np.asarray(heights, float)[order]
    n = hz.size
    if n == 1:
        return 's', []
    tol = tol_hz if tol_hz is not None else max(0.35, 2.5 * res_hz)
    span = hz[-1] - hz[0]
    rel = hz - (hz[0] + hz[-1]) / 2
    hn = h / h.max()
    diffs = sorted({round(abs(b_ - a_), 2) for i, a_ in enumerate(hz) for b_ in hz[i + 1:]})
    cands = []
    for d in diffs:                                         # spacings closer than tol/2 are one candidate
        if tol * 0.5 < d <= max_coupling_hz and (not cands or d - cands[-1] > tol * 0.4):
            cands.append(d)
    cands = cands[::-1]                                     # largest first

    def score(js):
        pat = _merge(_pattern(js), tol * 0.6)
        pp = np.array([p for p, _ in pat]); ww = np.array([w for _, w in pat])
        ww = ww / ww.max()
        # every observed peak on a pattern line
        d_obs = np.abs(rel[:, None] - pp[None, :])
        j_near = np.argmin(d_obs, axis=1)
        if np.max(d_obs[np.arange(n), j_near]) > tol:
            return None
        if len(set(j_near.tolist())) < n:                    # resolved peaks need lines of their own
            return None
        # every clear pattern line seen
        clear = ww >= 0.12
        d_pat = np.min(np.abs(pp[clear][:, None] - rel[None, :]), axis=1)
        if np.max(d_pat) > tol:
            return None
        return float(np.mean(np.abs(ww[j_near] - hn)))

    best = [None]
    limit = [0]

    def search(js, total, start):
        if limit[0] > 60000:
            return
        if abs(total - span) <= tol and js:
            limit[0] += 1
            sc = score(js)
            if sc is not None and sc < 0.45:
                sc += 0.06 * len(js)                        # fewer couplings win a close call
                if best[0] is None or sc < best[0][0] - 1e-9:
                    best[0] = (sc, list(js))
        if len(js) >= max_j:
            return
        for i in range(start, len(cands)):
            j = cands[i]
            if total + j > span + tol:
                continue
            search(js + [j], total + j, i)

    search([], 0.0, 0)
    if not best[0]:
        return None
    js = sorted(best[0][1], reverse=True)
    name, _ = multiplet_name(js, tol=max(0.3, tol * 0.5))
    out = [round(float(np.mean(g)), 1) for g in _groups(js, max(0.3, tol * 0.5))]
    return name, out


def _groups(js, tol):
    gs = []
    for j in sorted(js, reverse=True):
        if gs and abs(gs[-1][-1] - j) <= tol:
            gs[-1].append(j)
        else:
            gs.append([j])
    return gs


def analyse_multiplet(ppm, y, a, b, sf, sd=None, snr=5.0, peaks=None):
    """A multiplet in the region a..b: its shift (centre), lines, multiplicity and J (Hz), area. peaks: the lines
    to use [(ppm, height)] (e.g. from line fitting) instead of picking them."""
    lo, hi = sorted((a, b))
    sd = sd if sd is not None else noise_sd(y)
    m = (ppm >= lo) & (ppm <= hi)
    if m.sum() < 3:
        return None
    seg = y[m]
    thr = max(snr * sd, 0.05 * seg.max())
    if peaks is None:
        peaks = pick_peaks(ppm, y, threshold=thr, region=(lo, hi))
    else:
        peaks = [(float(q), float(h)) for q, h in peaks if h >= 0.05 * max(h_ for _q, h_ in peaks)]
    area = integrate(ppm, y, lo, hi)
    res_hz = abs(ppm[1] - ppm[0]) * sf if sf else 0.5
    out = dict(lo=lo, hi=hi, area=area, peaks=peaks, name='m', js=[])
    if not peaks:
        idx = np.argmax(seg)
        out['shift'] = float(ppm[m][idx])
        return out
    pos = np.array([p for p, _ in peaks]); hts = np.array([h for _, h in peaks])
    if sf and len(peaks) <= 16:
        fit = fit_first_order(pos * sf, hts, res_hz=res_hz)
        if fit:
            out['name'], out['js'] = fit
    if out['name'] in ('m',):
        # a range, as journals give it for multiplets
        out['shift'] = float(np.sum(pos * hts) / np.sum(hts))
    else:
        out['shift'] = float((pos.max() + pos.min()) / 2)
    return out


def format_multiplet(mt, nh=None, digits=2, label=''):
    if mt['name'] == 'm':
        a, b = mt['hi'], mt['lo']
        if mt.get('peaks'):
            ps = [p for p, _ in mt['peaks']]
            a, b = max(ps), min(ps)
        txt = f'{a:.{digits}f}–{b:.{digits}f} (m' if abs(a - b) >= 10 ** -digits else f'{mt["shift"]:.{digits}f} (m'
    else:
        txt = f'{mt["shift"]:.{digits}f} ({mt["name"]}'
        if mt['js']:
            txt += ', J = ' + ', '.join(f'{j:.1f}' for j in mt['js']) + ' Hz'
    if nh is not None:
        txt += f', {format_nh(nh)}H'
    if label:
        txt += f', {label}'
    return txt + ')'


def format_nh(nh):
    r = round(nh)
    return str(int(r)) if abs(nh - r) < 0.15 else f'{nh:.1f}'


def report(nucleus, mhz, solvent, items, digits=None):
    """The journal-style line. items: [(shift or multiplet dict, nH or None)], printed from high to low shift."""
    digits = digits if digits is not None else (1 if nucleus == '13C' else 2)
    nuc = nucleus or '1H'
    head = f'{_sup(nuc)} NMR ({mhz:.0f} MHz, {solvent})' if solvent else f'{_sup(nuc)} NMR ({mhz:.0f} MHz)'
    parts = []
    for row in sorted(items, key=lambda t: -(t[0]['shift'] if isinstance(t[0], dict) else t[0])):
        it, nh = row[0], row[1]
        label = row[2] if len(row) > 2 else ''
        if isinstance(it, dict):
            parts.append(format_multiplet(it, nh, digits, label))
        else:
            inner = ', '.join(x for x in ((f'{format_nh(nh)}H' if nh is not None else ''), label) if x)
            parts.append(f'{it:.{digits}f}' + (f' ({inner})' if inner else ''))
    return f'{head} δ ' + ', '.join(parts) + '.'


def _sup(nuc):
    sup = str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹')
    m = __import__('re').match(r'(\d+)(\w+)', nuc)
    return m.group(1).translate(sup) + m.group(2) if m else nuc
