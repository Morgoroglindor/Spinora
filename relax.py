"""T1 / T2 relaxation from a Bruker pseudo-2D run (t1ir, t1sr, cpmg ...): one FID per delay in the ser file, the
delays in vdlist (T1) or vclist x echo time (T2).

Every FID is transformed the same way (window, size, the phase found on the most relaxed spectrum, a baseline fitted
to the same signal-free points), then each signal is measured on every spectrum (integral over its region, or the
height at its top) and fitted to

    I(t) = A - B exp(-t / T1)          inversion recovery (B = 2A for a perfect 180 pulse), saturation recovery (B = A)
    I(t) = A exp(-t / T2) (+ C)        CPMG / spin echo

which is what TopSpin's T1/T2 module fits ('invrec' / 'satrec' / 'expdec'), with the errors from the covariance.
"""
import math
import os
import re

import numpy as np

import nmrdata
import processing

T1_PROGS = ('t1ir', 't1sr', 't1rho', 'invrec', 't1irpr', 't1ir_', 'satrec', 't1')
T2_PROGS = ('cpmg', 't2', 'hahn', 'spinecho')
UNITS = {'s': 1.0, 'm': 1e-3, 'u': 1e-6, 'n': 1e-9}


def _pulprog(acq):
    return str(acq.get('PULPROG', '')).strip('<>').lower()


def kind_of(acq):
    """'T1', 'T2' or None (not a relaxation run) from the pulse program name."""
    pp = _pulprog(acq)
    if any(pp.startswith(p) for p in T2_PROGS):
        return 'T2'
    if any(pp.startswith(p) for p in T1_PROGS) or 'invrec' in pp or 'satrec' in pp:
        return 'T1'
    return None


def is_relaxation(expt):
    """A Bruker experiment folder holding a T1 / T2 series (a ser file and a relaxation pulse program)."""
    try:
        acq = nmrdata.read_jcamp_params(os.path.join(expt, 'acqus'))
    except OSError:
        return False
    return kind_of(acq) is not None and os.path.isfile(os.path.join(expt, 'acqu2s')) and \
        any(os.path.isfile(os.path.join(expt, f)) for f in ('ser', 'ser.ser'))


def read_list(path):
    """The numbers of a Bruker vdlist / vclist / vplist ('10m', '0.5s', '200u' or plain seconds)."""
    out = []
    with open(path, encoding='latin-1') as f:
        for line in f:
            line = line.split('#')[0].split(';')[0].strip()
            if not line:
                continue
            m = re.match(r'^([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*([a-zA-Z]*)', line)
            if not m:
                continue
            v = float(m.group(1)); u = m.group(2)[:1].lower()
            out.append(v * UNITS.get(u, 1.0))
    return out


def _find_list(expt, acq, key, name_key):
    """The list file of the run: the copy TopSpin puts in the experiment folder (vdlist / vclist)."""
    for f in (key, key + '.txt'):
        p = os.path.join(expt, f)
        if os.path.isfile(p):
            return p
    name = str(acq.get(name_key, '')).strip('<>')
    if name:
        for root in (r'C:\Bruker', os.path.expanduser('~')):
            for ver in sorted(os.listdir(root)) if os.path.isdir(root) else []:
                p = os.path.join(root, ver, 'exp', 'stan', 'nmr', 'lists', key[:2], name)
                if os.path.isfile(p):
                    return p
    return None


def delays(expt, acq, acq2, n):
    """(delays in seconds for the n FIDs, kind, note)."""
    kind = kind_of(acq)
    note = ''
    if kind == 'T2':
        p = _find_list(expt, acq, 'vclist', 'VCLIST')
        D = acq.get('D') or []
        P = acq.get('P') or []
        d20 = float(D[20]) if len(D) > 20 else 0.0
        p2 = float(P[2]) * 1e-6 if len(P) > 2 else 0.0
        echo = 2 * d20 + p2                                 # one loop of the Bruker cpmg program: d20 - p2 - d20
        if p:
            loops = read_list(p)
        else:
            loops = list(range(1, n + 1)); note = 'no vclist: loop counts 1, 2, 3 ... assumed'
        if echo <= 0:
            echo = 1.0; note = 'echo time (D20) not found: the delays are the loop counts'
        t = [c * echo for c in loops]
    else:
        p = _find_list(expt, acq, 'vdlist', 'VDLIST')
        if p:
            t = read_list(p)
        else:
            t = []
            note = 'no vdlist found: delays unknown'
    if len(t) < n:
        t = t + [np.nan] * (n - len(t))
    return np.asarray(t[:n], float), kind, note


# ------------------------------------------------------------------------------------------------ the series
class Series:
    """The spectra of a relaxation run and the fits of its signals."""

    def __init__(self, expt, opts=None):
        import nmr2d
        self.path = expt
        self.acq = acq = nmrdata.read_jcamp_params(os.path.join(expt, 'acqus'))
        self.acq2 = acq2 = nmrdata.read_jcamp_params(os.path.join(expt, 'acqu2s'))
        fids = nmr2d.read_ser(expt, acq, acq2)
        live = np.abs(fids).max(axis=1) > 0                 # a run stopped early leaves empty rows
        fids = fids[:int(np.max(np.nonzero(live)[0])) + 1] if live.any() else fids[:0]
        self.t, self.kind, self.note = delays(expt, acq, acq2, len(fids))
        self.name = os.path.basename(os.path.dirname(expt)) + ' / ' + os.path.basename(expt)
        self.nucleus = nmrdata._nucleus(acq)
        procs = {}
        pp = os.path.join(expt, 'pdata', '1', 'procs')
        if os.path.isfile(pp):
            procs = nmrdata.read_jcamp_params(pp)
        if procs.get('SF'):
            acq['_SF'] = float(procs['SF'])
        o = dict(processing.DEFAULTS, lb=1.0 if self.nucleus != '1H' else 0.3)
        o.update(opts or {})
        self.opts = o
        self.temperature = float(acq['TE']) - 273.15 if acq.get('TE') else None
        self.solvent = processing.solvent_name(acq.get('SOLVENT', ''))
        self.d1 = float((acq.get('D') or [0, 0])[1])
        self._make_spectra(fids)
        self.regions = []                                   # [(hi, lo) ppm]
        self.results = []                                   # per region: dict (see fit_all)
        self.excluded = set()                               # FID indices left out of every fit (whole spectra)
        self.local_baseline = False                         # integrals over a straight line between the edges
        self.removed = []                                   # regions the user removed (to bring back)
        self.point_excl = {}                                # region -> FID indices left out for that signal only

    def _make_spectra(self, fids):
        acq = self.acq
        order = np.argsort(np.nan_to_num(self.t, nan=-1))
        ref = int(order[-1])                                # the most relaxed (longest delay / first echo for T2)
        if self.kind == 'T2':
            ref = int(order[0])

        def one(fid, ph0=None, ph1=None):
            s = nmrdata.Spectrum1D(ppm=np.zeros(0), real=np.zeros(0), name='', path=self.path, nucleus=self.nucleus,
                                   sf=float(acq.get('_SF') or acq.get('BF1') or acq['SFO1']), params=acq, info={},
                                   fid=fid)
            o = dict(self.opts)
            if ph0 is None:
                o['auto_phase'] = True
            else:
                o.update(auto_phase=False, ph0=ph0, ph1=ph1)
            processing.reprocess(s, o)
            return s
        s_ref = one(fids[ref])
        self.ph0, self.ph1 = s_ref.proc['ph0'], s_ref.proc['ph1']
        self.ppm = s_ref.ppm
        self.sf = s_ref.sf
        # the complex spectra at that phase: any later phase change is applied to these, no new FT
        rows = [s_ref if i == ref else one(f, self.ph0, self.ph1) for i, f in enumerate(fids)]
        self.C0 = np.array([r.real + 1j * r.imag for r in rows])
        self.ph0_0, self.ph1_0 = self.ph0, self.ph1
        self.ref = ref
        self.first = int(order[0])
        self._free = None
        self._apply_phase()
        if self.nucleus == '1H' and self.water() is not None:   # phased again with the water line left out
            self.auto_phase()

    def _apply_phase(self):
        """self.Y from self.C0 at the phase self.ph0 / self.ph1 (TopSpin's PHC0 / PHC1, the same for every
        spectrum), each with a cubic baseline fitted to the points free of signal in every spectrum."""
        C = self.C0
        d0, d1 = self.ph0 - self.ph0_0, self.ph1 - self.ph1_0
        if d0 or d1:
            k = np.arange(C.shape[1]) / C.shape[1]
            C = C * np.exp(-1j * np.deg2rad(d0 + d1 * k))[None, :]
        Y = C.real.copy()
        if self._free is None:                              # the signal-free points (found once)
            free = processing._peak_free(np.abs(Y[self.ref]), processing.noise_sd(Y[self.ref]))
            free &= processing._peak_free(np.abs(Y[self.first]), processing.noise_sd(Y[self.first]))
            self._free = free
        free = self._free
        x = np.linspace(-1, 1, Y.shape[1])
        if free.sum() > 50:
            V = np.vander(x[free], 4)
            coef, *_ = np.linalg.lstsq(V, Y[:, free].T, rcond=None)
            Y -= (np.vander(x, 4) @ coef).T
        self.Y = Y
        self.noise = np.array([processing.noise_sd(y) for y in Y])

    def set_phase(self, ph0, ph1):
        self.ph0, self.ph1 = float(ph0), float(ph1)
        self._apply_phase()

    def auto_phase(self):
        """APKM on the most relaxed spectrum with the water line left out (its radiation-damped shape would pull
        the phase), negative lines allowed."""
        import phasing
        z = self.C0[self.ref]
        d0, d1 = self.ph0 - self.ph0_0, self.ph1 - self.ph1_0
        widx = None
        w = self.water() if hasattr(self, 'Y') else None
        if w is not None:
            widx = int(np.argmin(np.abs(self.ppm - (w[0] + w[1]) / 2)))
        try:
            p0, p1 = phasing.auto(z.real, z.imag, 'auto', sw_hz=float(self.acq['SW_h']), sf=self.sf,
                                  solvent_idx=widx, negative_ok=True,
                                  ph1_limit=120.0 if self.nucleus == '1H' else None)
        except Exception:
            return self.ph0, self.ph1
        self.set_phase(self.ph0_0 + p0, self.ph1_0 + p1)
        return self.ph0, self.ph1

    # ------------------------------------------------------------------------------------------- signals
    def auto_regions(self, snr=20.0, max_regions=24):
        """Signal regions found on the most relaxed spectrum (solvent / water left out)."""
        import workspace
        # on |intensity| of the most relaxed and the most inverted spectra: a long-T1 signal may still be negative
        first = int(np.nanargmin(self.t)) if np.isfinite(self.t).any() else 0
        env = np.maximum(np.abs(self.Y[self.ref]), np.abs(self.Y[first]))
        s = nmrdata.Spectrum1D(ppm=self.ppm, real=env, name=self.name, path=self.path,
                               nucleus=self.nucleus, sf=self.sf, params=self.acq,
                               info=dict(solvent=self.solvent, temperature=self.temperature))
        it = workspace.Item1D(s)
        regs = it.signal_regions(snr=snr)
        self.labels = {}
        w = self.water()
        if w is not None:                                   # HDO: one region of its own, its tails not taken as signals
            whi, wlo = w
            regs = [r for r in regs if min(r) > whi + 0.03 or max(r) < wlo - 0.03]
        if len(regs) > max_regions:                         # the strongest ones
            area = [abs(processing.integrate(self.ppm, self.Y[self.ref], a, b)) for a, b in regs]
            keep = sorted(np.argsort(area)[::-1][:max_regions])
            regs = [regs[i] for i in keep]
        self.regions = [(max(a, b), min(a, b)) for a, b in regs]
        if w is not None:
            self.regions.append(w)
            self.labels[w] = 'HDO' if self.solvent in ('D2O', None, '') else 'water'
            self.regions.sort(reverse=True)
        return self.regions

    def water(self):
        """(hi, lo) ppm of the residual water line in 1H runs (the tallest line within 0.3 ppm of where the solvent
        tables put it), or None."""
        if self.nucleus != '1H':
            return None
        x0 = processing.WATER.get(self.solvent or '') if self.solvent != 'D2O' else             processing.solvent_shift('D2O', '1H', self.temperature)
        if x0 is None:
            return None
        y = np.abs(self.Y[self.ref])
        m = np.abs(self.ppm - x0) < 0.3
        if not m.any():
            return None
        k = np.nonzero(m)[0][np.argmax(y[m])]
        if y[k] < 0.2 * y.max():                            # no strong water line
            return None
        lim = 0.03 * y[k]
        a = k
        while a > 0 and (y[a] > lim or abs(self.ppm[a] - self.ppm[k]) < 0.02):
            a -= 1
        b = k
        while b < y.size - 1 and (y[b] > lim or abs(self.ppm[b] - self.ppm[k]) < 0.02):
            b += 1
        return (float(max(self.ppm[a], self.ppm[b])), float(min(self.ppm[a], self.ppm[b])))

    def label(self, region):
        return self.labels.get(region, '') if hasattr(self, 'labels') else ''

    def values(self, region, how='integral'):
        """The signal of one region in every spectrum: its integral, or the height (with sign) of the point of
        largest |intensity| at the top found on the reference spectrum."""
        hi, lo = region
        m = (self.ppm <= hi) & (self.ppm >= lo)
        if not m.any():
            return np.full(len(self.Y), np.nan)
        if how == 'height':
            k = np.nonzero(m)[0][np.argmax(self.Y[self.ref, m])]
            return self.Y[:, k].copy()
        dx = abs(self.ppm[1] - self.ppm[0])
        if not self.local_baseline:
            return self.Y[:, m].sum(axis=1) * dx
        # a straight line under the region from the mean of a few points just outside each edge (TopSpin's integral
        # bias / slope): what is left of a sloping baseline or a water tail does not go into the integral
        idx = np.nonzero(m)[0]
        a, b = idx[0], idx[-1]
        w = max(3, int(round(1.0 / (dx * self.sf))))         # ~1 Hz either side
        la = self.Y[:, max(0, a - w):a].mean(axis=1) if a > 0 else self.Y[:, a]
        lb = self.Y[:, b + 1:b + 1 + w].mean(axis=1) if b + 1 < self.Y.shape[1] else self.Y[:, b]
        n = idx.size
        line = la[:, None] + (lb - la)[:, None] * (np.arange(n) + 0.5)[None, :] / n
        return (self.Y[:, m] - line).sum(axis=1) * dx

    def fit_all(self, how='integral', model=None):
        self.results = [self.fit_region(r, how, model) for r in self.regions]
        # a slow signal that never reaches its plateau within the delays leaves A and B free to trade off: fitted
        # again with the inversion factor B/A of the well-defined signals (the pulses invert every line alike)
        m = model or self.default_model()
        ks = [r['inversion'] for r in self.results if r.get('good') and not r.get('label') and 'inversion' in r]
        if m == 'invrec' and len(ks) >= 2:
            k = float(np.median(ks))
            tmax = float(np.nanmax(self.t))
            for i, r in enumerate(self.results):
                if r.get('good'):
                    continue
                use = r['used']
                r2 = fit(self.t[use], r['y'][use], 'invrec', k=k)
                if r2['ok'] and (not r['ok'] or r2['dT'] / r2['T'] < r['dT'] / max(r['T'], 1e-9) or not r['good']):
                    r2.update({x: r[x] for x in ('region', 'y', 'used', 'ppm', 'label')})
                    r2['fixed_k'] = k
                    r2['good'] = bool(r2['r2'] >= 0.98 and r2['dT'] <= 0.25 * r2['T'])
                    self.results[i] = r2
        for r in self.results:
            r['beyond'] = bool(r['ok'] and r['T'] > np.nanmax(self.t))
        return self.results

    def fit_region(self, region, how='integral', model=None):
        y = self.values(region, how)
        off = self.excluded | self.point_excl.get(region, set())
        use = np.array([i not in off and np.isfinite(self.t[i]) and np.isfinite(y[i]) for i in range(len(y))])
        res = fit(self.t[use], y[use], model or self.default_model())
        res.update(region=region, y=y, used=use, ppm=_centre(self.ppm, self.Y[self.ref], region),
                   label=self.label(region))
        res['good'] = bool(res['ok'] and res['r2'] >= 0.98 and res['dT'] <= 0.25 * res['T'])
        return res

    def default_model(self):
        if self.kind == 'T2':
            return 'T2'
        y = self.Y[int(np.nanargmin(self.t))]
        return 'invrec' if (y.min() < -5 * self.noise.mean() and abs(y.min()) > 0.2 * abs(y.max())) or \
            'ir' in _pulprog(self.acq) else 'satrec'

    def advice(self):
        """Plain notes on the run: delays out of order, a recycle delay too short for the longest T1, the D1 for
        quantitative spectra."""
        notes = []
        t = self.t[np.isfinite(self.t)]
        if t.size > 2:
            d = np.diff(t)
            odd = [i for i in range(1, len(t)) if d[i - 1] < 0 or (i < len(t) - 1 and t[i] > t[i + 1] and
                                                                 t[i - 1] < t[i + 1])]
            if odd:
                notes.append('the delay list is not in increasing order (' +
                             ', '.join(f'#{i + 1} = {fmt_time(t[i])}' for i in odd[:3]) +
                             '). That is fine - every FID is fitted with its own delay - but check the vdlist was '
                             'what you meant')
        if self.note:
            notes.append(self.note)
        slow = [r for r in self.results if r.get('ok') and r.get('beyond') and not r.get('label') and
                r['r2'] >= 0.9 and r['T'] < 100]
        if slow:
            notes.append('relaxing more slowly than the longest delay reaches (an estimate, with B/A taken from the '
                         'other signals): ' + ', '.join(f"{r['ppm']:.2f} ppm ~{r['T']:.1f} s" for r in slow[:5]) +
                         f" - to quantify these use D1 + AQ ≥ {5 * max(r['T'] for r in slow):.0f} s")
        t1s = [r['T'] for r in self.results if r.get('good') and not r.get('label')]
        if t1s and self.kind == 'T1':
            tmax = max(t1s)
            if self.d1 and self.d1 < 5 * tmax:
                notes.append(f'D1 = {self.d1:g} s is less than 5 x the longest T1 ({tmax:.2f} s): the recovery was not '
                             'complete between scans, so these T1 are a little short')
            if t.size and t.max() < 3 * tmax:
                notes.append(f'the longest delay ({fmt_time(t.max())}) is under 3 x T1 ({tmax:.2f} s): the plateau is '
                             'extrapolated; add delays up to ~5 x T1 for a better A')
            notes.append(f'for quantitative 1D spectra (90\u00b0 pulse) use D1 + AQ \u2265 5 x T1 = '
                         f'{5 * tmax:.1f} s (7 x = {7 * tmax:.1f} s for 99.9 %)')
        return notes


def _centre(ppm, y, region):
    hi, lo = region
    m = (ppm <= hi) & (ppm >= lo)
    if not m.any():
        return (hi + lo) / 2
    return float(ppm[m][np.argmax(np.abs(y[m]))])


# ------------------------------------------------------------------------------------------------- fitting
MODELS = {'invrec': 'inversion recovery  A - B exp(-t/T1)', 'satrec': 'saturation recovery  A (1 - exp(-t/T1))',
          'T2': 'decay  A exp(-t/T2)'}


def model_curve(model, p, t):
    t = np.asarray(t, float)
    if model == 'invrec':
        A, B, T = p
        return A - B * np.exp(-t / T)
    if model == 'satrec':
        A, T = p[0], p[-1]
        B = p[1] if len(p) == 3 else A
        return A - B * np.exp(-t / T)
    A, T = p[0], p[-1]
    return A * np.exp(-t / T)


def fit(t, y, model='invrec', k=None):
    """Least-squares fit of one signal. Returns dict(ok, T, dT, A, B, r2, model, p, curve(t))."""
    from scipy.optimize import curve_fit
    t = np.asarray(t, float); y = np.asarray(y, float)
    out = dict(ok=False, model=model, T=np.nan, dT=np.nan, A=np.nan, B=np.nan, r2=np.nan, p=None)
    if t.size < 3:
        return out
    order = np.argsort(t)
    ts, ys = t[order], y[order]
    span = max(ts[-1], 1e-6)
    if model == 'T2':
        A0 = ys[0] if ys[0] != 0 else ys.max()
        half = np.nonzero(ys < A0 / 2)[0]
        T0 = ts[half[0]] / math.log(2) if half.size else span
        f = lambda tt, A, T: A * np.exp(-tt / T)
        p0 = [A0, max(T0, 1e-4)]
        bounds = ([-np.inf, 1e-6], [np.inf, 1e4])
    else:
        A0 = ys[-1] if abs(ys[-1]) > 0 else ys.max()
        if model == 'invrec':
            # the zero crossing: T1 ~ t_null / ln 2
            s = np.sign(ys)
            cross = np.nonzero((s[:-1] < 0) & (s[1:] > 0))[0]
            if cross.size:
                i = cross[0]
                tn = ts[i] - ys[i] * (ts[i + 1] - ts[i]) / (ys[i + 1] - ys[i])
                T0 = tn / math.log(2)
            else:
                T0 = span / 3
            if k is not None:                               # B = k A (k from the other signals)
                ymin, ymax = ys.min(), ys.max()
                A0 = ymax if abs(ymax) > abs(ymin) / k else -ymin / k
                f = lambda tt, A, T: A * (1 - k * np.exp(-tt / T))
                p0 = [A0, max(T0, 1e-4) if cross.size else 3 * span]
                bounds = ([-np.inf, 1e-6], [np.inf, 1e3])
            else:
                f = lambda tt, A, B, T: A - B * np.exp(-tt / T)
                p0 = [A0, 2 * A0, max(T0, 1e-4)]
                bounds = ([-np.inf, -np.inf, 1e-6], [np.inf, np.inf, 1e4])
        else:
            half = np.nonzero(ys > A0 / 2)[0]
            T0 = ts[half[0]] / math.log(2) if half.size else span / 3
            f = lambda tt, A, B, T: A - B * np.exp(-tt / T)
            p0 = [A0, A0, max(T0, 1e-4)]
            bounds = ([-np.inf, -np.inf, 1e-6], [np.inf, np.inf, 1e4])
    try:
        p, cov = curve_fit(f, ts, ys, p0=p0, bounds=bounds, maxfev=20000)
    except (RuntimeError, ValueError):
        return out
    resid = ys - f(ts, *p)
    ss = float(np.sum((ys - ys.mean()) ** 2)) or 1.0
    dof = max(ts.size - len(p), 1)
    err = np.sqrt(np.clip(np.diag(cov), 0, None)) if np.all(np.isfinite(cov)) else np.full(len(p), np.nan)
    if k is not None:
        p = [p[0], k * p[0], p[1]]
        err = [err[0], k * err[0], err[1]]
    out.update(ok=bool(np.isfinite(p[-1]) and 0 < p[-1] < 1e3), T=float(p[-1]), dT=float(err[-1]), A=float(p[0]),
               B=float(p[1]) if len(p) == 3 else float('nan'), r2=1 - float(np.sum(resid ** 2)) / ss,
               rms=float(np.sqrt(np.sum(resid ** 2) / dof)), p=[float(v) for v in p])
    if model == 'invrec' and p[0]:
        out['inversion'] = float(p[1] / p[0])               # 2 = a perfect inversion
    return out


def fmt_time(t):
    if not np.isfinite(t):
        return '?'
    if t < 1e-3:
        return f'{t * 1e6:.0f} \u00b5s'
    if t < 1:
        return f'{t * 1e3:.3g} ms'
    return f'{t:.3g} s'


def table(series, how='integral'):
    """Tab-separated results (for the clipboard / a .csv)."""
    lab = series.kind
    head = ['ppm', 'region from', 'region to', f'{lab} (s)', f'{lab} error (s)', 'R2', 'A', 'B/A']
    rows = ['\t'.join(head)]
    for r in series.results:
        hi, lo = r['region']
        rows.append('\t'.join([f"{r['ppm']:.3f}", f'{hi:.3f}', f'{lo:.3f}', f"{r['T']:.4g}", f"{r['dT']:.2g}",
                               f"{r['r2']:.4f}", f"{r['A']:.4g}", f"{r.get('inversion', float('nan')):.3f}"]))
    rows.append('')
    rows.append('delay (s)\t' + '\t'.join(f"{r['ppm']:.3f}" for r in series.results))
    for i, t in enumerate(series.t):                        # a point left out of the fit is marked with *
        rows.append(f'{t:.6g}' + (' (not used)' if i in series.excluded else '') + '\t' +
                    '\t'.join(f"{r['y'][i]:.6g}" + ('' if r['used'][i] else '*') for r in series.results))
    if any(not r['used'].all() for r in series.results):
        rows.append('* left out of the fit')
    return '\n'.join(rows)
