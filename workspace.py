"""
workspace.py - the spectra the user has opened and what was done to each (independent of the window).

    Item1D(spec)     a 1D spectrum + its referencing, extra phase, baseline, peaks, integrals and multiplets
    Item2D(spec)     a 2D spectrum + its contour settings and picked cross peaks
    save_session / load_session      all of it in a .spn file (JSON; the data stay in the instrument files)
"""
import json
import os

import numpy as np

import baseline as baseline_mod
import nmrdata
import phasing
import linefit
import processing
import refdecon

SESSION_EXT = '.spn'
SESSION_FORMAT = 'spinora-session'


class Item1D:
    def __init__(self, spec):
        self.spec = spec
        self.ref_shift = 0.0                                # added to the ppm axis (referencing)
        self.ph0 = 0.0                                      # extra phase on top of the file's (degrees)
        self.ph1 = 0.0
        self.pivot = 0.5                                    # fraction of the width ph1 turns about (0 = left edge)
        self.bl_method = 'none'                             # 'none' or one of baseline.METHODS
        self.bl_opts = dict(detector='either', order=None, log_lambda=None, points=None, point_kind='spline')
        self._bl = None                                     # the baseline subtracted (array) or None
        self._bl_mask = None                                # the points the baseline was fitted to (display)
        self.rd = None                                      # the reference deconvolution applied (its settings)
        self.post = dict(mode='real', smooth=0, smooth_order=2, normalize='none', norm_value=100.0,
                         norm_range=None)                   # display: magnitude / power, smoothing, normalisation
        self._orig = None                                   # (real, imag, ph0, ph1, pivot) before it, for Undo
        self.peaks = []                                     # [(ppm, height)] in the referenced scale
        self.integrals = []                                 # [{'a', 'b', 'area'}] a > b, referenced ppm
        self.multiplets = []                                # [analyse_multiplet dicts], referenced ppm
        self.fits = []                                      # [{'lo', 'hi', 'lines', 'baseline', 'rel_rms'}] (linefit)
        self.quant = None                                   # {'area', 'nh', 'conc', 'label'}: the qNMR standard
        self.mol = None                                     # a structure pasted from Kekulex (molecule.Molecule)
        self.mol_box = [0.62, 0.45, 0.36, 0.5]              # where it sits: axes fraction x, y, width, height
        self.assignments = []                               # [{'kind': 'm' | 'p' | 'i', 'ppm', 'atoms': [numbers]}]
        self.multiplets_from_fit = False                    # multiplet lines taken from the fitted lines
        self.h_per_area = None                              # protons per unit area (from the reference integral)
        self.visible = True
        self.color = None
        self.scale = 1.0                                    # the user's own vertical factor in overlays
        self.reprocessed = None                             # the processing options, when made here from the FID
        self._cache = None

    # ---------------------------------------------------------------- data as drawn
    @property
    def name(self):
        return self.spec.name

    @property
    def nucleus(self):
        return self.spec.nucleus

    @property
    def ppm(self):
        return self.spec.ppm + self.ref_shift

    @property
    def y(self):
        if self._cache is None:
            r = processing.phased(self.spec.real, self.spec.imag, self.ph0, self.ph1, self.pivot) \
                if (self.ph0 or self.ph1) and self.spec.imag is not None else self.spec.real
            if self._bl is not None and self._bl.size == r.size:
                r = r - self._bl
            self._cache = self._post(np.asarray(r, float))
        return self._cache

    def _post(self, r):
        """Magnitude / power mode, Savitzky-Golay smoothing and normalisation (as MestReNova's)."""
        p = self.post
        if p['mode'] in ('magnitude', 'power') and self.spec.imag is not None:
            z = processing.phase(self.spec.real + 1j * self.spec.imag, 0, 0)
            m = np.abs(z)
            r = m if p['mode'] == 'magnitude' else m * m / max(float(m.max()), 1e-30)
        if p['smooth'] and int(p['smooth']) >= 3:
            from scipy.signal import savgol_filter
            w = int(p['smooth']) | 1
            r = savgol_filter(r, w, min(int(p['smooth_order']), w - 1))
        if p['normalize'] != 'none':
            if p['normalize'] == 'largest':
                ref = float(np.max(r))
            elif p['normalize'] == 'total':
                ref = float(np.sum(r) * abs(self.spec.ppm[1] - self.spec.ppm[0]))
            elif p['normalize'] == 'region' and p['norm_range']:
                ref = processing.integrate(self.ppm, r, *p['norm_range'])
            else:
                ref = 0.0
            if ref:
                r = r * float(p['norm_value']) / ref
        return r

    def changed(self):
        self._cache = None
        self._extent = None

    def signal_extent(self):
        """(high, low) ppm that frames the signals (with a margin), for the first view: MestReNova-like framing
        instead of the whole spectral width."""
        if getattr(self, '_extent', None) is None:
            ppm, y = self.ppm, self.y
            sd = self.noise
            edge = max(1, y.size // 33)                     # the filter roll-off at both ends is not signal
            core = np.abs(y[edge:-edge])
            big = np.flatnonzero(core > max(30 * sd, 0.002 * float(core.max()))) + edge
            if big.size < 3:
                self._extent = (float(ppm[0]), float(ppm[-1]))
            else:
                pad = 0.4 if self.nucleus == '1H' else 8.0
                hi = min(float(ppm[big[0]]) + pad, float(ppm[0]))
                lo = max(float(ppm[big[-1]]) - pad, float(ppm[-1]))
                if self.nucleus == '1H':                    # never narrower than 0 .. 10 ppm for 1H
                    hi, lo = max(hi, min(10.0, float(ppm[0]))), min(lo, max(-0.2, float(ppm[-1])))
                self._extent = (hi, lo)
        return self._extent

    @property
    def can_phase(self):
        return self.spec.imag is not None

    @property
    def can_reprocess(self):
        return self.spec.fid is not None and 'SW_h' in self.spec.params

    def label(self):
        e = self.spec.info
        bits = [e.get('expno') or self.spec.name, e.get('type') or self.nucleus]
        if e.get('temperature') is not None:
            bits.append(f"{e['temperature']:.0f} °C")
        return '  '.join(bits)

    def display_max(self):
        """The tallest point away from the solvent signal (what an overlay or a 2D projection is scaled to)."""
        y, ppm = self.y, self.ppm
        sol = processing.solvent_shift(self.solvent(), self.nucleus, self.spec.info.get('temperature'))
        m = np.ones(y.size, bool)
        if sol is not None:
            w = 0.25 if self.nucleus == '1H' else 2.0
            m &= ~((ppm > sol - w) & (ppm < sol + w))
        top = np.max(y[m]) if m.any() else np.max(y)
        return float(top) if top > 0 else float(np.max(np.abs(y)) or 1.0)

    # ---------------------------------------------------------------- processing
    def set_phase(self, ph0, ph1, pivot=None):
        self.ph0, self.ph1 = float(ph0), float(ph1)
        if pivot is not None:
            self.pivot = float(pivot)
        self.changed()
        if self.bl_method != 'none':
            self.apply_baseline(self.bl_method)

    def presat_index(self):
        """The point of a presaturated solvent line (pulse programs with presaturation / excitation sculpting /
        WATERGATE), or None."""
        pp = str(self.spec.info.get('pulprog') or self.spec.params.get('PULPROG', '')).lower()
        if not any(k in pp for k in ('pr', 'esgp', 'wg', 'noesy', 'cpmg')):
            return None
        sol = processing.solvent_shift(self.solvent(), self.nucleus, self.spec.info.get('temperature'))
        if sol is None:
            return None
        return int(np.argmin(np.abs(self.ppm - sol)))

    def sw_hz(self):
        n = self.spec.real.size
        return abs(self.spec.ppm[0] - self.spec.ppm[-1]) * (self.spec.sf or 500.0) * n / max(n - 1, 1)

    def auto_phase(self, method='auto', first_order=True):
        """Automatic phase (phasing.auto: TopSpin's APKM by default). The result replaces the extra phase."""
        if not self.can_phase:
            return
        bruker = 'GRPDLY' in self.spec.params or 'DECIM' in self.spec.params
        p0, p1 = phasing.auto(self.spec.real, self.spec.imag, method, sw_hz=self.sw_hz(), sf=self.spec.sf or None,
                              first_order=first_order, solvent_idx=self.presat_index(),
                              negative_ok=processing.negative_lines(self.spec.info.get('pulprog')),
                              ph1_limit=120.0 if self.nucleus == '1H' else None)
        self.pivot = 0.0
        self.set_phase(p0, p1)

    def baseline_estimate(self, method=None, **opts):
        """(baseline, mask) for the spectrum as it is without any baseline subtracted (a preview; nothing changes)."""
        method = method or self.bl_method
        o = dict(self.bl_opts)
        o.update(opts)
        saved = self._bl
        self._bl = None
        self.changed()
        y = self.y
        self._bl = saved
        self.changed()
        if method in (None, 'none'):
            return np.zeros_like(y), None
        return baseline_mod.estimate(y, method, ppm=self.ppm, detector=o['detector'], order=o['order'],
                                     log_lambda=o['log_lambda'], points=o['points'], point_kind=o['point_kind'])

    def apply_baseline(self, method, **opts):
        """Subtract a baseline (baseline.estimate with the options given; they are kept for later re-use)."""
        self.bl_method = method
        self.bl_opts.update({k: v for k, v in opts.items() if k in self.bl_opts})
        self._bl = None
        self._bl_mask = None
        self.changed()
        if method not in (None, 'none'):
            b, m = self.baseline_estimate(method)
            self._bl, self._bl_mask = b, m
            self.changed()
        self.refresh_areas()

    # ---------------------------------------------------------------- line shape (reference deconvolution)
    def find_reference(self, reference='TSP'):
        """(hi, lo) ppm around the reference singlet: TSP / DSS / TMS near 0 ppm, CHCl3 near 7.26; None if absent."""
        want = 7.26 if reference == 'CHCl3' else 0.0
        win = 0.35
        ppm, y = self.ppm, self.y
        m = (ppm > want - win) & (ppm < want + win)
        if m.sum() < 5:
            return None
        i = np.flatnonzero(m)[int(np.argmax(y[m]))]
        if y[i] < 20 * self.noise:
            return None
        c = float(ppm[i])
        half = 25.0 / (self.spec.sf or 500.0)              # +-25 Hz: the line, its shim artefacts, 29Si satellites
        return (c + half, c - half)

    def line_shape(self, region=None, reference='TSP'):
        """refdecon.line_metrics of the reference singlet (or None)."""
        region = region or (self.rd or {}).get('region') or self.find_reference(reference)
        if not region or not self.spec.sf:
            return None
        lo, hi = sorted(region)
        ppm, y = self.ppm, self.y
        m = (ppm >= lo) & (ppm <= hi)
        if m.sum() < 5:
            return None
        c = float(ppm[np.flatnonzero(m)[int(np.argmax(y[m]))]])
        return refdecon.line_metrics(y, ppm, self.spec.sf, c)

    def apply_refdecon(self, region, width_hz=None, shape='lorentz', reference='TSP'):
        """Reference deconvolution with the singlet in region (ppm pair, as shown). The extra phase is built in first
        (the correction needs the phased complex spectrum); Undo goes back to before."""
        if not self.can_phase:
            raise ValueError('reference deconvolution needs the imaginary part (a Bruker 1r/1i or an FID)')
        if not self.spec.sf:
            raise ValueError('the spectrometer frequency is unknown')
        if self._orig is None:
            self._orig = (self.spec.real.copy(), self.spec.imag.copy(), self.ph0, self.ph1, self.pivot)
        z = processing.phase(self.spec.real + 1j * self.spec.imag, 0.0, 0.0)
        if self.ph0 or self.ph1:                            # the extra phase, about its pivot, built in
            k = np.arange(z.size) / z.size - self.pivot
            z = z * np.exp(-1j * np.deg2rad(self.ph0 + self.ph1 * k))
        lo, hi = sorted(region)
        known = reference in refdecon.SATELLITES
        re2, im2, info = refdecon.correct(z.real, z.imag, self.ppm, self.spec.sf, (lo, hi), width_hz=width_hz,
                                          shape=shape, satellites='auto' if known else [],
                                          reference=reference if known else 'none')
        self.spec.real, self.spec.imag = re2, im2
        self.ph0 = self.ph1 = 0.0
        self.pivot = 0.5
        self.rd = dict(region=(hi, lo), width_hz=width_hz, shape=shape, reference=reference,
                       target_hz=float(info['target_hz']))
        self.changed()
        if self.bl_method != 'none':
            self.apply_baseline(self.bl_method)
        self.refresh_areas()
        return info

    def undo_refdecon(self):
        if self._orig is None:
            return
        self.spec.real, self.spec.imag, self.ph0, self.ph1, self.pivot = self._orig
        self._orig = None
        self.rd = None
        self.changed()
        if self.bl_method != 'none':
            self.apply_baseline(self.bl_method)
        self.refresh_areas()

    def reprocess(self, opts):
        processing.reprocess(self.spec, opts)
        self.reprocessed = dict(self.spec.proc)
        self._orig = None                                   # a new spectrum: any line-shape correction is gone
        self.rd = None
        self.ph0 = self.ph1 = 0.0
        self._bl = None
        self.changed()
        if self.bl_method != 'none':
            self.apply_baseline(self.bl_method)
        self.refresh_areas()

    def set_reference(self, observed_ppm, true_ppm):
        """Move the axis so the signal now at observed_ppm sits at true_ppm; peaks and regions move with it."""
        d = float(true_ppm) - float(observed_ppm)
        self.ref_shift += d
        self.peaks = [(p + d, h) for p, h in self.peaks]
        for g in self.integrals:
            g['a'] += d; g['b'] += d
        for a in self.assignments:
            a['ppm'] += d
        for f in self.fits:
            f['lo'] += d; f['hi'] += d
            f['baseline'] = (f['baseline'][0], f['baseline'][1], f['baseline'][2] + d)
            for ln in f['lines']:
                ln['ppm'] += d
        for m in self.multiplets:
            for k in ('lo', 'hi', 'shift'):
                if k in m:
                    m[k] += d
            m['peaks'] = [(p + d, h) for p, h in m.get('peaks', [])]

    def solvent(self):
        return processing.solvent_name(self.spec.info.get('solvent', ''))

    def solvent_reference(self, name=None):
        """Reference to the residual solvent signal: the tallest peak within 0.3 ppm (1H) / 3 ppm (13C) of where it
        should be. Returns (observed, expected) or None."""
        name = name or self.solvent()
        want = processing.solvent_shift(name, self.nucleus, self.spec.info.get('temperature'))
        if want is None:
            return None
        win = 0.3 if self.nucleus == '1H' else 3.0
        ppm, y = self.ppm, self.y
        m = (ppm > want - win) & (ppm < want + win)
        if m.sum() < 3:
            return None
        sub = processing.pick_peaks(ppm, y, region=(want - win, want + win), snr=3)
        if not sub:
            return None
        # height weighed against the distance from where the solvent should be (a Gaussian of 0.1 ppm, 1 ppm for
        # 13C): a nearby compound line taller than a small residual solvent line does not win, a huge HDO line
        # 0.25 ppm off does
        sc = 0.1 if self.nucleus == '1H' else 1.0
        obs = max(sub, key=lambda p: p[1] * np.exp(-((p[0] - want) / sc) ** 2))[0]
        self.set_reference(obs, want)
        return obs, want

    # ---------------------------------------------------------------- analysis
    @property
    def noise(self):
        return processing.noise_sd(self.y)

    def auto_peaks(self, snr=8.0, region=None):
        self.peaks = processing.pick_peaks(self.ppm, self.y, snr=snr, region=region,
                                           min_sep_hz=0.0, sf=self.spec.sf)
        return self.peaks

    def nearest_peak(self, x, window_ppm=None):
        """(ppm, height) of the local maximum nearest x (within window_ppm; the point at x if there is none)."""
        ppm, y = self.ppm, self.y
        w = window_ppm or (0.02 if self.nucleus == '1H' else 0.5)
        found = processing.pick_peaks(ppm, y, threshold=0.5 * self.noise, region=(x - w, x + w))
        if not found:
            i = int(np.argmin(np.abs(ppm - x)))
            found = [(float(ppm[i]), float(y[i]))]
        return min(found, key=lambda q: abs(q[0] - x))

    def add_peak_near(self, x, window_ppm=None):
        """The local maximum nearest x (within window_ppm) as a peak label."""
        p = self.nearest_peak(x, window_ppm)
        if not any(abs(p[0] - q[0]) < 1e-6 for q in self.peaks):
            self.peaks.append(p)
            self.peaks.sort(key=lambda q: -q[0])
        return p

    def remove_peak_near(self, x, tol):
        if not self.peaks:
            return False
        i = min(range(len(self.peaks)), key=lambda k: abs(self.peaks[k][0] - x))
        if abs(self.peaks[i][0] - x) <= tol:
            del self.peaks[i]
            return True
        return False

    def add_integral(self, a, b):
        a, b = max(a, b), min(a, b)
        area = processing.integrate(self.ppm, self.y, a, b)
        self.integrals.append(dict(a=a, b=b, area=area))
        self.integrals.sort(key=lambda g: -g['a'])
        if self.h_per_area is None and area > 0:
            self.h_per_area = 1.0 / area                    # the first integral is 1 H until the user says otherwise
        return self.integrals

    def fit_lines(self, region=None, snr=10.0):
        """Line fitting of every signal region (or of region only, which replaces the fits inside it). Returns the
        number of lines."""
        regions = [region] if region else self.signal_regions(snr=snr)
        if region:
            lo, hi = sorted(region)
            self.fits = [f for f in self.fits if f['hi'] < lo or f['lo'] > hi]
        else:
            self.fits = []
        for f in linefit.fit_spectrum(self.ppm, self.y, regions, self.spec.sf or 500.0, sd=self.noise):
            self.fits.append(dict(lo=float(f['x'].min()), hi=float(f['x'].max()), lines=f['lines'],
                                  baseline=f['baseline'], rel_rms=f['rel_rms']))
        self.fits.sort(key=lambda f: -f['hi'])
        return sum(len(f['lines']) for f in self.fits)

    def fitted_lines_in(self, lo, hi):
        """[(ppm, height)] of the fitted lines in lo..hi; lines closer than 3/4 of their width are one line (a
        shoulder that close is line shape - a poor shim - not a resolvable coupling)."""
        lines = sorted((ln for f in self.fits for ln in f['lines'] if lo <= ln['ppm'] <= hi), key=lambda q: -q['ppm'])
        sf = self.spec.sf or 500.0
        out = []
        for ln in lines:
            if out and abs(out[-1]['ppm'] - ln['ppm']) * sf < 0.75 * max(out[-1]['fwhm_hz'], ln['fwhm_hz']):
                a = out[-1]['area'] + ln['area']
                out[-1] = dict(ppm=(out[-1]['ppm'] * out[-1]['area'] + ln['ppm'] * ln['area']) / a,
                               height=out[-1]['height'] + ln['height'],
                               fwhm_hz=max(out[-1]['fwhm_hz'], ln['fwhm_hz']), area=a)
            else:
                out.append(dict(ln))
        return [(q['ppm'], q['height']) for q in out]

    def add_multiplet(self, a, b):
        peaks = None
        if self.multiplets_from_fit:
            lo, hi = sorted((a, b))
            if not any(f['lo'] <= lo + 1e-9 and f['hi'] >= hi - 1e-9 for f in self.fits):
                self.fit_lines((hi, lo))
            peaks = sorted(self.fitted_lines_in(lo, hi), key=lambda p: -p[0]) or None
        mt = processing.analyse_multiplet(self.ppm, self.y, a, b, self.spec.sf, sd=self.noise, peaks=peaks)
        if mt is None:
            return None
        self.multiplets.append(mt)
        self.multiplets.sort(key=lambda m: -m['shift'])
        if self.h_per_area is None and mt['area'] > 0:
            self.h_per_area = 1.0 / mt['area']
        return mt

    def nh(self, area):
        return area * self.h_per_area if self.h_per_area else None

    def concentration(self, area):
        """Concentration (units of the standard's) of a signal of this area: c_std x (A / n) / (A_std / n_std), n the
        signal's proton count (its H value rounded; none below 0.5 H)."""
        q = self.quant
        nh = self.nh(area)
        if not q or nh is None or q['area'] <= 0:
            return None
        n = round(nh)
        if n < 1:
            return None
        return q['conc'] * (area / n) / (q['area'] / q['nh'])

    def set_nh(self, area, n):
        if area > 0 and n > 0:
            self.h_per_area = float(n) / area

    def refresh_areas(self):
        ppm, y = self.ppm, self.y
        for g in self.integrals:
            g['area'] = processing.integrate(ppm, y, g['a'], g['b'])
        for m in self.multiplets:
            m['area'] = processing.integrate(ppm, y, m['lo'], m['hi'])

    def signal_regions(self, snr=10.0, gap_hz=3.0, exclude_solvent=True):
        """Regions (hi, lo) ppm that hold signals: points standing snr x noise above a smooth baseline (after light
        smoothing), widened to where the signal falls back to 2 x noise, joined when closer than gap_hz."""
        ppm, y = self.ppm, self.y
        y = y - local_background(y, abs(ppm[1] - ppm[0]) * (self.spec.sf or 500.0))
        sd = processing.noise_sd(y)
        sf = self.spec.sf or 500.0
        hz_pt = abs(ppm[1] - ppm[0]) * sf
        k = max(1, int(round(0.4 / hz_pt)))
        ys = np.convolve(y, np.ones(2 * k + 1) / (2 * k + 1), mode='same') if k > 1 else y
        sd_s = processing.noise_sd(ys)
        thr = snr * sd_s
        above = ys > thr
        if not above.any():
            return []
        # walk out from each run above the threshold until the signal is back in the noise
        inside = ys > 2.0 * sd_s
        from scipy.ndimage import label
        lab, n = label(inside)
        keep = np.unique(lab[above])
        keep = keep[keep > 0]
        runs = []
        for k_ in keep:
            idx = np.where(lab == k_)[0]
            runs.append((idx[0], idx[-1]))
        runs.sort()
        gap = max(1, int(gap_hz / hz_pt))
        pad = max(1, int(0.8 / hz_pt))
        out = []
        for s_, e_ in runs:
            s_, e_ = max(0, s_ - pad), min(y.size - 1, e_ + pad)
            if out and s_ - out[-1][1] <= gap:
                out[-1] = (out[-1][0], max(out[-1][1], e_))
            else:
                out.append((s_, e_))
        res = [(float(ppm[s_]), float(ppm[e_])) for s_, e_ in out if e_ - s_ >= 2]
        if exclude_solvent:
            sol = processing.solvent_shift(self.solvent(), self.nucleus, self.spec.info.get('temperature'))
            water = processing.WATER.get(self.solvent() or '') if self.nucleus == '1H' else None
            for x0, w in ((sol, 0.08 if self.nucleus == '1H' else 1.0), (water, 0.06)):
                if x0 is None:
                    continue
                cut = []
                for hi_, lo_ in res:                        # the solvent / water window is cut out; the rest stays
                    if lo_ - w <= x0 <= hi_ + w:
                        if (hi_ - (x0 + w)) * (self.spec.sf or 500) > 15:
                            cut.append((hi_, x0 + w))
                        if ((x0 - w) - lo_) * (self.spec.sf or 500) > 15:
                            cut.append((x0 - w, lo_))
                    else:
                        cut.append((hi_, lo_))
                res = cut
        return res

    def auto_multiplets(self, snr=10.0, keep_small=False):
        self.multiplets = []
        self.h_per_area = None
        for a, b in self.signal_regions(snr=snr):
            self.add_multiplet(a, b)
        self.h_per_area = self.guess_h_per_area([(m['shift'], m['area'], m['name']) for m in self.multiplets])
        if self.h_per_area and not keep_small:              # traces (under a quarter of a proton) are left out
            self.multiplets = [m for m in self.multiplets if m['area'] * self.h_per_area >= 0.25]
        return self.multiplets

    def auto_integrals(self, snr=10.0, keep_small=False):
        self.integrals = []
        self.h_per_area = None
        for a, b in self.signal_regions(snr=snr):
            self.add_integral(a, b)
        self.h_per_area = self.guess_h_per_area([((g['a'] + g['b']) / 2, g['area']) for g in self.integrals])
        if self.h_per_area and not keep_small:
            self.integrals = [g for g in self.integrals if g['area'] * self.h_per_area >= 0.25]
        return self.integrals

    def guess_h_per_area(self, signals):
        """A starting H count. signals: [(ppm, area)] or [(ppm, area, multiplicity)]. When one scaling puts the main
        signals close to whole numbers of protons (a pure compound) it is used. Otherwise a resolved doublet-type
        multiplet (d, dd, ddd, dt ...) is nearly always one CH proton, so the median area of the main ones is 1 H;
        without them, the smallest main signal (at least a quarter of the median of the eight biggest) is 1 H. Reference
        compounds at 0 ppm (TMS, TSP, DSS) are left out. The user corrects it by typing the H count of a signal they
        know."""
        rows = [(x, a, (r[0] if r else '')) for x, a, *r in signals
                if a > 0 and not (self.nucleus == '1H' and abs(x) < 0.1)]
        if not rows:
            return None
        big = sorted((a for _x, a, _n in rows), reverse=True)[:8]
        thr = 0.25 * float(np.median(big))
        # 1. a pure compound: the scaling that makes the main signals whole numbers of protons (MestReNova's
        #    "nuclides" match), when it fits well
        main = np.array([a for _x, a, _n in rows if a >= thr])
        best = None
        for a in sorted(main)[:12]:
            for k in (1, 2, 3):
                u = a / k
                x = main / u
                if x.min() < 0.7:
                    continue
                cost = float(np.mean(np.abs(x - np.round(x)))) + 0.01 * float(np.mean(x))
                if best is None or cost < best[0]:
                    best = (cost, u)
        if best is not None and best[0] < 0.12 and main.size >= 3:
            return 1.0 / best[1]
        # 2. a mixture: a resolved doublet-type multiplet is nearly always one CH proton
        doublets = [a for _x, a, n in rows if a >= thr and n.startswith('d') and set(n) <= set('dt')]
        if doublets:
            return 1.0 / float(np.median(doublets))
        return 1.0 / min(a for _x, a, _n in rows if a >= thr)

    def report(self):
        """The journal line for this spectrum: multiplets when there are any, else integrals, else peaks."""
        s = self.spec
        mhz = s.sf or 0.0
        solvent = self.solvent() or s.info.get('solvent', '')
        if self.multiplets:
            items = [(m, self.nh(m['area']), self.assignment_label('m', m['shift'])) for m in self.multiplets]
        elif self.integrals:
            items = []
            for g in self.integrals:
                inside = [p for p in self.peaks if g['b'] <= p[0] <= g['a']]
                shift = max(inside, key=lambda p: p[1])[0] if inside else (g['a'] + g['b']) / 2
                items.append((shift, self.nh(g['area']), self.assignment_label('i', (g['a'] + g['b']) / 2)))
        else:
            items = [(p, None, self.assignment_label('p', p)) for p, _h in self.peaks]
        if not items:
            return ''
        return processing.report(self.nucleus, mhz, solvent, items)

    # ---------------------------------------------------------------- structure and assignments
    def assignment(self, kind, ppm, tol=1e-4):
        for a in self.assignments:
            if a['kind'] == kind and abs(a['ppm'] - ppm) <= tol:
                return a
        return None

    def assign(self, kind, ppm, number):
        """Add atom `number` to the signal (kind 'm' multiplet, 'p' peak, 'i' integral, at ppm); again removes it."""
        a = self.assignment(kind, ppm)
        if a is None:
            self.assignments.append(dict(kind=kind, ppm=float(ppm), atoms=[int(number)]))
        elif int(number) in a['atoms']:
            a['atoms'].remove(int(number))
            if not a['atoms']:
                self.assignments.remove(a)
        else:
            a['atoms'].append(int(number))
            a['atoms'].sort()

    def renumber_atom(self, atom_id, number):
        """Change an atom's number; the assignments follow the atoms."""
        change = self.mol.renumber(atom_id, int(number))
        for a in self.assignments:
            a['atoms'] = sorted(change.get(n, n) for n in a['atoms'])

    def replace_molecule(self, new):
        """An edited structure: assignments to atoms that are gone are dropped."""
        self.mol = new
        keep = set(new.numbers.values())
        for a in list(self.assignments):
            a['atoms'] = [n for n in a['atoms'] if n in keep]
            if not a['atoms']:
                self.assignments.remove(a)

    def assignment_label(self, kind, ppm):
        a = self.assignment(kind, ppm)
        if not a:
            return ''
        pre = 'H' if self.nucleus == '1H' else (self.nucleus.lstrip('0123456789') or 'C')
        return ', '.join(f'{pre}-{n}' for n in a['atoms'])

    def assigned_numbers(self):
        return {n for a in self.assignments for n in a['atoms']}

    def signal_near(self, x, tol):
        """('m' | 'i' | 'p', ppm) of the multiplet, integral or peak at x (multiplets first), or None."""
        for m in self.multiplets:
            if m['lo'] - tol <= x <= m['hi'] + tol:
                return 'm', m['shift']
        for g in self.integrals:
            if g['b'] - tol <= x <= g['a'] + tol:
                return 'i', (g['a'] + g['b']) / 2
        if self.peaks:
            p = min(self.peaks, key=lambda q: abs(q[0] - x))
            if abs(p[0] - x) <= tol:
                return 'p', p[0]
        return None

    # ---------------------------------------------------------------- session
    def state(self):
        rd = None
        if self.rd is not None and self._orig is not None:
            rd = dict(self.rd, ph0=self._orig[2], ph1=self._orig[3], pivot=self._orig[4])
        return dict(path=self.spec.path, kind='1d', ref_shift=self.ref_shift, ph0=self.ph0, ph1=self.ph1,
                    pivot=self.pivot, bl_method=self.bl_method,
                    bl_opts={k: v for k, v in self.bl_opts.items()}, refdecon=rd,
                    peaks=self.peaks, integrals=self.integrals, h_per_area=self.h_per_area, visible=self.visible,
                    fits=self.fits, quant=self.quant, post=self.post,
                    mol=self.mol.to_dict() if self.mol else None, mol_box=self.mol_box, assignments=self.assignments,
                    color=self.color, scale=self.scale, reprocessed=self.reprocessed,
                    multiplets=[dict(m, peaks=[list(p) for p in m.get('peaks', [])]) for m in self.multiplets])

    def restore(self, st):
        if st.get('reprocessed') and self.can_reprocess:
            self.reprocess(st['reprocessed'])
        self.ref_shift = st.get('ref_shift', 0.0)
        rd = st.get('refdecon')
        if rd and self.can_phase:
            self.ph0, self.ph1, self.pivot = rd.get('ph0', 0.0), rd.get('ph1', 0.0), rd.get('pivot', 0.5)
            self.changed()
            try:
                self.apply_refdecon(tuple(rd['region']), rd.get('width_hz'), rd.get('shape', 'lorentz'),
                                    rd.get('reference', 'TSP'))
            except (ValueError, KeyError):
                pass
        self.ph0, self.ph1, self.pivot = st.get('ph0', 0.0), st.get('ph1', 0.0), st.get('pivot', 0.5)
        self.changed()
        opts = st.get('bl_opts') or {}
        if st.get('bl_method', 'none') != 'none':
            self.apply_baseline(st['bl_method'], **opts)
        self.peaks = [tuple(p) for p in st.get('peaks', [])]
        self.integrals = [dict(g) for g in st.get('integrals', [])]
        self.multiplets = [dict(m, peaks=[tuple(p) for p in m.get('peaks', [])]) for m in st.get('multiplets', [])]
        self.fits = [dict(f, baseline=tuple(f['baseline'])) for f in st.get('fits', [])]
        self.quant = st.get('quant')
        self.post.update(st.get('post') or {})
        if st.get('mol'):
            import molecule
            self.mol = molecule.Molecule.from_dict(st['mol'])
            self.mol_box = list(st.get('mol_box') or self.mol_box)
        self.assignments = [dict(a) for a in st.get('assignments', [])]
        self.changed()
        self.h_per_area = st.get('h_per_area')
        self.visible = st.get('visible', True)
        self.color = st.get('color')
        self.scale = st.get('scale', 1.0)


class Item2D:
    def __init__(self, spec):
        self.spec = spec
        self.visible = True
        self.peaks = []                                     # [(F2 ppm, F1 ppm, intensity)]
        self.ref_shift = (0.0, 0.0)                         # (F2, F1)
        self._noise = None
        lv = spec.levels
        pos = lv[lv > 0] if lv is not None else np.zeros(0)
        if pos.size:
            self.base = float(pos.min())
        else:                                               # above the noise and the t1-noise ridges of big lines
            top = float(np.percentile(np.abs(spec.data), 99.995))
            self.base = max(8.0 * self.noise, 0.03 * top)
        self.nlevels = 12
        self.factor = 1.4
        self.negative = True

    @property
    def name(self):
        return self.spec.name

    @property
    def ppm2(self):
        return self.spec.ppm2 + self.ref_shift[0]

    @property
    def ppm1(self):
        return self.spec.ppm1 + self.ref_shift[1]

    @property
    def noise(self):
        if self._noise is None:
            d = self.spec.data
            sub = d[::max(1, d.shape[0] // 256), ::max(1, d.shape[1] // 256)]
            mad = np.median(np.abs(sub - np.median(sub)))
            self._noise = float(1.4826 * mad) or float(np.std(sub)) or 1.0
        return self._noise

    def levels(self):
        pos = self.base * self.factor ** np.arange(self.nlevels)
        return pos

    def signal_extent(self):
        """((F2 high, low), (F1 high, low)) framing the cross peaks above the lowest contour, with a margin."""
        d = np.abs(self.spec.data)
        m = d > self.base
        if m.sum() < 3:
            return (self.ppm2[0], self.ppm2[-1]), (self.ppm1[0], self.ppm1[-1])
        cols = np.flatnonzero(m.any(axis=0)); rows = np.flatnonzero(m.any(axis=1))
        p2, p1 = self.ppm2, self.ppm1
        pad2 = 0.3 if self.spec.nuclei[0] == '1H' else 5.0
        pad1 = 0.3 if self.spec.nuclei[1] == '1H' else 5.0
        x = (min(p2[cols[0]] + pad2, p2[0]), max(p2[cols[-1]] - pad2, p2[-1]))
        y = (min(p1[rows[0]] + pad1, p1[0]), max(p1[rows[-1]] - pad1, p1[-1]))
        return x, y

    @property
    def can_reprocess(self):
        import nmr2d
        return bool(self.spec.path) and nmr2d.ser_path(self.spec.path) is not None

    def reprocess(self, opts):
        """Process the ser file again with opts (nmr2d.process_ser); contour levels start again from the noise."""
        import nmr2d
        data, ppm2, ppm1, sf, used = nmr2d.process_ser(self.spec.path, opts)
        used['magnitude_choice'] = opts.get('magnitude')
        self.spec.data, self.spec.ppm2, self.spec.ppm1, self.spec.sf = data, ppm2, ppm1, sf
        self.spec.proc = used
        self.spec.levels = None
        self._noise = None
        top = float(np.percentile(np.abs(data), 99.995))
        self.base = max(8.0 * self.noise, 0.03 * top)
        self.peaks = []

    def pick_peaks(self, threshold=None, max_peaks=400):
        from scipy.ndimage import maximum_filter
        d = self.spec.data
        thr = threshold if threshold is not None else self.base
        out = []
        for sign in ((1, -1) if self.negative else (1,)):
            a = sign * d
            mx = maximum_filter(a, size=5, mode='nearest')
            idx = np.argwhere((a == mx) & (a > thr))
            for i, j in idx:
                out.append((float(self.ppm2[j]), float(self.ppm1[i]), float(d[i, j])))
        out.sort(key=lambda p: -abs(p[2]))
        self.peaks = out[:max_peaks]
        return self.peaks

    def add_peak_near(self, x, y):
        """The largest point within a few points of (x, y) as a cross peak."""
        j = int(np.argmin(np.abs(self.ppm2 - x))); i = int(np.argmin(np.abs(self.ppm1 - y)))
        d = self.spec.data
        i0, i1, j0, j1 = max(0, i - 4), min(d.shape[0], i + 5), max(0, j - 6), min(d.shape[1], j + 7)
        sub = d[i0:i1, j0:j1]
        k = np.unravel_index(np.argmax(np.abs(sub)), sub.shape)
        p = (float(self.ppm2[j0 + k[1]]), float(self.ppm1[i0 + k[0]]), float(sub[k]))
        self.peaks.append(p)
        return p

    def state(self):
        return dict(path=self.spec.path, kind='2d', peaks=self.peaks, base=self.base, nlevels=self.nlevels,
                    proc=self.spec.proc if self.spec.proc.get('user') else None,
                    factor=self.factor, negative=self.negative, ref_shift=list(self.ref_shift))

    def restore(self, st):
        if st.get('proc') and self.can_reprocess:
            try:
                self.reprocess(st['proc'])
                self.spec.proc['user'] = True
            except Exception:                               # the session still opens with the default processing
                pass
        self.peaks = [tuple(p) for p in st.get('peaks', [])]
        self.base = st.get('base', self.base)
        self.nlevels = st.get('nlevels', self.nlevels)
        self.factor = st.get('factor', self.factor)
        self.negative = st.get('negative', True)
        self.ref_shift = tuple(st.get('ref_shift', (0.0, 0.0)))


# IUPAC unified scale (Harris et al., Pure Appl. Chem. 2001, 73, 1795 and 2008, 80, 59): the frequency of each
# nucleus' 0 ppm as a percentage of the 1H frequency of the reference (TMS or, in water, DSS)
XI = {'DSS': {'1H': 100.0, '2H': 15.350608, '13C': 25.145020, '15N': 10.136767, '19F': 94.094011,
              '29Si': 19.867187, '31P': 40.480742, '11B': 32.083974},
      'TMS': {'1H': 100.0, '2H': 15.350609, '13C': 25.145004, '15N': 10.136767, '19F': 94.094011,
              '29Si': 19.867187, '31P': 40.480742, '11B': 32.083974}}


def zero_frequency(item_1h):
    """Absolute frequency (MHz) of 0 ppm in a referenced 1H spectrum."""
    return float(item_1h.spec.sf) * (1.0 - item_1h.ref_shift * 1e-6)


def unified_shift(sf_x, nucleus, nu0_h, standard='DSS'):
    """The axis shift (ppm, against the file's own axis made with sf_x) that puts nucleus on the unified scale."""
    xi = XI[standard].get(nucleus)
    if xi is None or not sf_x:
        return None
    nu0_x = nu0_h * xi / 100.0
    return (float(sf_x) / nu0_x - 1.0) * 1e6


def apply_unified(item, nu0_h, standard='DSS'):
    """Reference every axis of item (1D, or both 2D axes) on the unified scale from the 1H zero frequency nu0_h.
    Returns the nuclei changed."""
    done = []
    if isinstance(item, Item1D):
        d = unified_shift(item.spec.sf, item.nucleus, nu0_h, standard)
        if d is not None:
            item.set_reference(0.0, d - item.ref_shift)
            done.append(item.nucleus)
        return done
    shifts = list(item.ref_shift)
    for dim in (0, 1):
        d = unified_shift(item.spec.sf[dim], item.spec.nuclei[dim], nu0_h, standard)
        if d is not None:
            delta = d - shifts[dim]
            shifts[dim] = d
            item.peaks = [((x + delta, y, v) if dim == 0 else (x, y + delta, v)) for x, y, v in item.peaks]
            done.append(item.spec.nuclei[dim])
    item.ref_shift = tuple(shifts)
    return done


def local_background(y, hz_pt, width_hz=40.0):
    """A background that follows anything broader than width_hz (humps, rolls, the foot of a presaturated water
    line) but no multiplet: a rolling minimum, then a rolling maximum (a morphological opening), smoothed. For finding
    signal regions only; the baseline correction itself is baseline.py."""
    from scipy.ndimage import minimum_filter1d, maximum_filter1d, uniform_filter1d
    w = max(5, int(width_hz / max(hz_pt, 1e-9))) | 1
    b = maximum_filter1d(minimum_filter1d(y, w, mode='nearest'), w, mode='nearest')
    b = uniform_filter1d(b, w, mode='nearest')
    return np.minimum(b, uniform_filter1d(y, 3, mode='nearest'))


def shift_reference(item, nucleus, delta):
    """Move item's axis (or the axes of a 2D that carry nucleus) by delta ppm."""
    if isinstance(item, Item1D):
        if item.nucleus == nucleus:
            item.set_reference(0.0, delta)
        return
    d2 = delta if item.spec.nuclei[0] == nucleus else 0.0
    d1 = delta if item.spec.nuclei[1] == nucleus else 0.0
    if d2 or d1:
        item.ref_shift = (item.ref_shift[0] + d2, item.ref_shift[1] + d1)
        item.peaks = [(x + d2, y + d1, v) for x, y, v in item.peaks]


def make_item(spec):
    return Item2D(spec) if spec.kind == '2d' else Item1D(spec)


def _plain(o):
    if isinstance(o, dict):
        return {k: _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def save_session(path, items, folders, extra=None):
    data = dict(format=SESSION_FORMAT, version=1, folders=list(folders), items=[_plain(it.state()) for it in items],
                extra=_plain(extra or {}))
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=1)


def load_session(path):
    """(folders, [(item or None, state, error)], extra). Paths are tried as saved, then next to the session file."""
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    if data.get('format') != SESSION_FORMAT:
        raise ValueError(f'{os.path.basename(path)} is not a Spinora session')
    out = []
    for st in data.get('items', []):
        p = st.get('path', '')
        if not os.path.exists(p):
            alt = os.path.join(os.path.dirname(path), os.path.basename(p))
            p = alt if os.path.exists(alt) else p
        try:
            it = make_item(nmrdata.load(p))
            it.restore(st)
            out.append((it, st, None))
        except Exception as e:                              # one missing file does not stop the rest
            out.append((None, st, str(e)))
    return data.get('folders', []), out, data.get('extra', {})
