"""
linefit.py - line fitting / spectral deconvolution, in the manner of MestReNova's GSD (Global Spectral
Deconvolution) and TopSpin's line fitting: every region is described as a sum of lines, each with its own shift,
height, width and shape, on a straight baseline.

    find_lines(ppm, y, lo, hi, sf, sd)       starting lines: minima of the smoothed second derivative (finds
                                             shoulders that are not separate maxima), kept when tall enough
    fit_region(ppm, y, lo, hi, sf, ...)      least-squares fit of pseudo-Voigt lines (shape eta: 1 = Lorentzian,
                                             0 = Gaussian) + a linear baseline; returns lines and the fitted curve
    fit_spectrum(ppm, y, regions, sf)        every region (GSD on the whole spectrum)
    synthetic(ppm, lines, width_hz=None)     the spectrum rebuilt from the lines (optionally all with one width:
                                             MestReNova's "new spectrum" from GSD, sharper than the measured one)

Line dict: ppm, height, fwhm_hz, eta, area (in intensity x ppm, comparable with processing.integrate).
"""
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

LN2 = math.log(2.0)


def pseudo_voigt(x, x0, h, fwhm, eta):
    g = fwhm / 2.0
    d = (x - x0) / g
    return h * (eta / (1.0 + d * d) + (1.0 - eta) * np.exp(-LN2 * d * d))


def pv_area(h, fwhm, eta):
    """Area of a pseudo-Voigt line (same units as fwhm)."""
    return h * fwhm / 2.0 * (eta * math.pi + (1.0 - eta) * math.sqrt(math.pi / LN2))


def _sg_window(hz_pt, n):
    win = max(5, int(round(0.6 / hz_pt)) | 1)               # about 0.6 Hz: keeps lines of ~1 Hz
    return min(win, n - 1 if n % 2 == 0 else n)


def second_derivative_noise(y, hz_pt):
    """Noise SD of the smoothed second derivative (from processing.noise_sd's quietest pieces)."""
    import processing
    win = _sg_window(hz_pt, y.size)
    return processing.noise_sd(savgol_filter(y, win, 3, deriv=2))


def find_lines(ppm, y, lo, hi, sf, sd, snr=5.0, max_lines=40, d2_noise=None):
    """[(ppm, height)] of the lines in lo..hi: minima of the smoothed second derivative deeper than 5 x its noise,
    on a smoothed spectrum taller than snr x the noise (shoulders that are not maxima are found too)."""
    m = np.flatnonzero((ppm >= lo) & (ppm <= hi))
    if m.size < 7:
        return []
    seg = y[m]
    hz_pt = abs(ppm[1] - ppm[0]) * sf
    win = _sg_window(hz_pt, seg.size)
    if win < 5:
        return [(float(ppm[m][np.argmax(seg)]), float(seg.max()))]
    d2 = savgol_filter(seg, win, 3, deriv=2)
    sm = savgol_filter(seg, win, 3)
    n2 = d2_noise if d2_noise is not None else second_derivative_noise(y, hz_pt)
    out = []
    for i in range(1, seg.size - 1):
        if d2[i] < d2[i - 1] and d2[i] <= d2[i + 1] and -d2[i] > 5 * n2 and sm[i] > snr * sd:
            out.append((float(ppm[m][i]), float(sm[i]), float(-d2[i])))
    out.sort(key=lambda p: -p[2])
    out = out[:max_lines]
    return [(p, h) for p, h, _c in sorted(out, key=lambda p: -p[0])]


def _pv_and_grad(x, x0, h, w, eta):
    """Pseudo-Voigt and its derivatives by x0, h, w, eta."""
    g = w / 2.0
    d = (x - x0) / g
    L = 1.0 / (1.0 + d * d)
    G = np.exp(-LN2 * d * d)
    f = eta * L + (1.0 - eta) * G
    dfd = eta * (-2.0 * d * L * L) + (1.0 - eta) * (-2.0 * LN2 * d * G)       # d f / d d
    return h * f, -h * dfd / g, f, -h * dfd * d / w, h * (L - G)              # value, dx0, dh, dw, deta


def fit_region(ppm, y, lo, hi, sf, sd=None, lines=None, eta=None, max_lines=40, snr=5.0, d2_noise=None,
               min_width_hz=0.3):
    """Fit pseudo-Voigt lines to y in lo..hi. eta None: fitted per line (0..1); a number: fixed for all lines.
    Lines the fit shrinks to nothing are dropped and the rest fitted again.
    Returns dict(lines=[...], fit=curve over the region, x=ppm of the region, baseline=(a, b, centre), rms, rel_rms)."""
    import processing
    lo, hi = sorted((lo, hi))
    m = np.flatnonzero((ppm >= lo) & (ppm <= hi))
    if m.size < 7:
        return None
    x = ppm[m]
    seg = y[m]
    sd = sd if sd is not None else processing.noise_sd(y)
    init = lines or find_lines(ppm, y, lo, hi, sf, sd, snr, max_lines, d2_noise)
    if not init:
        return None
    hz_pt = abs(ppm[1] - ppm[0]) * sf
    wmin = max(min_width_hz, 1.5 * hz_pt) / sf
    xc = (lo + hi) / 2
    k = 4 if eta is None else 3
    result = None
    added = 0
    for _round in range(8):
        nl = len(init)
        w0 = max(wmin * 2, 1.0 / sf)
        p0, lb, ub = [], [], []
        for pos, h in init:
            hh = max(h, 3 * sd)
            p0 += [pos, hh, w0] + ([0.7] if eta is None else [])
            lb += [pos - 2 * w0, 0.0, wmin] + ([0.0] if eta is None else [])
            ub += [pos + 2 * w0, hh * 3 + 10 * sd, max(hi - lo, 2 * wmin)] + ([1.0] if eta is None else [])
        p0 += [0.0, 0.0]; lb += [-np.inf, -np.inf]; ub += [np.inf, np.inf]
        p0 = np.clip(p0, lb, ub)

        def resid(p):
            out = p[-2] + p[-1] * (x - xc)
            for j in range(nl):
                q = p[j * k:(j + 1) * k]
                out = out + pseudo_voigt(x, q[0], q[1], q[2], q[3] if eta is None else eta)
            return (out - seg) / sd

        def jac(p):
            J = np.empty((x.size, p.size))
            for j in range(nl):
                q = p[j * k:(j + 1) * k]
                _v, dx0, dh, dw, de = _pv_and_grad(x, q[0], q[1], q[2], q[3] if eta is None else eta)
                J[:, j * k] = dx0; J[:, j * k + 1] = dh; J[:, j * k + 2] = dw
                if eta is None:
                    J[:, j * k + 3] = de
            J[:, -2] = 1.0
            J[:, -1] = x - xc
            return J / sd

        res = least_squares(resid, p0, jac=jac, bounds=(lb, ub), x_scale='jac', max_nfev=100)
        p = res.x
        lines_out = []
        for j in range(nl):
            q = p[j * k:(j + 1) * k]
            e = float(q[3]) if eta is None else float(eta)
            lines_out.append(dict(ppm=float(q[0]), height=float(q[1]), fwhm_hz=float(q[2] * sf), eta=e,
                                  area=float(pv_area(q[1], q[2], e))))
        total = sum(ln['area'] for ln in lines_out) or 1.0
        keep = [ln for ln in lines_out if ln['height'] > 3 * sd and ln['area'] > 0.003 * total]
        keep = _merge_close(keep, sf)
        fit = resid(p) * sd + seg
        result = (lines_out, keep, fit, p)
        r = seg - fit
        worst = int(np.argmax(np.abs(r)))
        need_more = (abs(r[worst]) > 6 * sd and np.sqrt(np.mean(r ** 2)) > 0.01 * np.max(np.abs(seg)) and
                     added < 4 and len(keep) < max_lines)
        if len(keep) == nl and not need_more:
            break
        init = [(ln['ppm'], ln['height']) for ln in keep]   # drop what the fit emptied ...
        if need_more and r[worst] > 0:                      # ... and add a line where the residual is largest (GSD)
            init.append((float(x[worst]), float(r[worst])))
            added += 1
        if not init:
            break
    lines_out, keep, fit, p = result
    rms = float(np.sqrt(np.mean((fit - seg) ** 2)))
    return dict(lines=sorted(keep, key=lambda ln: -ln['ppm']), fit=fit, x=x, baseline=(float(p[-2]), float(p[-1]), xc),
                rms=rms, rel_rms=rms / max(float(np.max(np.abs(seg))), 1e-30))


def _merge_close(lines, sf, min_hz=0.35):
    """Lines closer than min_hz (or a third of the narrower width) become one with their summed area."""
    out = []
    for ln in sorted(lines, key=lambda q: -q['ppm']):
        if out:
            prev = out[-1]
            sep = abs(prev['ppm'] - ln['ppm']) * sf
            if sep < max(min_hz, min(prev['fwhm_hz'], ln['fwhm_hz']) / 3):
                a = prev['area'] + ln['area']
                w = (prev['fwhm_hz'] * prev['area'] + ln['fwhm_hz'] * ln['area']) / a
                pos = (prev['ppm'] * prev['area'] + ln['ppm'] * ln['area']) / a
                e = (prev['eta'] * prev['area'] + ln['eta'] * ln['area']) / a
                out[-1] = dict(ppm=pos, fwhm_hz=w, eta=e, area=a, height=a / pv_area(1.0, w / sf, e))
                continue
        out.append(ln)
    return out


def fit_spectrum(ppm, y, regions, sf, sd=None, eta=None):
    """fit_region for every (hi, lo) region; the results in a list (regions that could not be fitted are left out)."""
    import processing
    sd = sd if sd is not None else processing.noise_sd(y)
    n2 = second_derivative_noise(y, abs(ppm[1] - ppm[0]) * sf)
    out = []
    for a, b in regions:
        r = fit_region(ppm, y, a, b, sf, sd, eta=eta, d2_noise=n2)
        if r and r['lines']:
            out.append(r)
    return out


def synthetic(ppm, lines, width_hz=None, sf=500.0):
    """The spectrum rebuilt from fitted lines; width_hz: every line made this wide (same area) - sharper multiplets."""
    y = np.zeros_like(ppm, dtype=float)
    for ln in lines:
        if width_hz:
            w = width_hz / sf
            h = ln['area'] / pv_area(1.0, w, 1.0)
            y += pseudo_voigt(ppm, ln['ppm'], h, w, 1.0)
        else:
            y += pseudo_voigt(ppm, ln['ppm'], ln['height'], ln['fwhm_hz'] / sf, ln['eta'])
    return y
