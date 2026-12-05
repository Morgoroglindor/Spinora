"""
refdecon.py - reference deconvolution: correcting the line shape of the whole spectrum with one reference singlet
(a "software shim"). Morris, J. Magn. Reson. 1988, 80, 547; Metz, Lam & Webb, Concepts Magn. Reson. 2000, 12, 21;
as in TopSpin's refdcon and MestReNova's Reference Deconvolution.

A poor shim, field drift or modulation distorts every line in the same way. The measured reference line r is the
ideal line m convolved with that distortion, so in the time domain r(t) = m(t) d(t). Dividing the whole FID s(t) by
d(t) = r(t) / m(t) removes the distortion from every line:

    s'(t) = s(t) m(t) / r(t)

    1. the reference region (a singlet and its own artefacts, nothing else) is cut out of the complex spectrum, with
       soft edges, and taken back to the time domain: r(t)
    2. the ideal line: a Lorentzian (or Gaussian) of the chosen width at the reference's position, with the same area,
       plus the satellites the reference really has (TSP / DSS / TMS: 29Si at +-3.3 Hz, 2.35 % each, and 13C at
       +-59 Hz, 0.55 % each) - otherwise they would be copied as small negative ghosts next to every line: m(t)
    3. correction c(t) = m(t) conj(r(t)) / (|r(t)|^2 + eps^2) (a regularised division: where r has decayed into the
       noise the correction does not explode), and the correction fades out where r(t) is lost in the noise
    4. s'(t) = s(t) c(t), back to the spectrum.

Works on a phased complex spectrum (real + imaginary, e.g. TopSpin's 1r / 1i); the transforms are exactly the ones
processing.fft_spectrum uses, so the axis and phase stay as they were.

    correct(re, im, ppm, sf, region, width_hz=None, shape='lorentz', satellites='auto') -> (re, im, info)
    line_metrics(y, ppm, sf, centre) -> dict of half-height, 0.55 % and 0.11 % widths (Hz) and asymmetry
"""
import math

import numpy as np

# satellites of common reference compounds: (J in Hz, fraction of the total intensity in BOTH lines of the pair)
SATELLITES = {
    'TSP': [(6.6, 0.0467), (118.9, 0.0107)],                # 29Si 4.67 % abundance, 13C 1.07 %
    'DSS': [(6.6, 0.0467), (118.6, 0.0107)],
    'TMS': [(6.6, 0.0467), (118.4, 0.0107)],
    'CHCl3': [(209.0, 0.0107)],
    'none': [],
}


def to_time(spec):
    """Inverse of processing.fft_spectrum's transform (without its first-point halving)."""
    x = np.roll(spec, -1)[::-1]
    return np.fft.ifft(np.fft.ifftshift(x))


def to_spec(t):
    x = np.fft.fftshift(np.fft.fft(t))
    return np.roll(x[::-1], 1)


def _freq_hz(n, sw_hz):
    """Frequency (Hz, against the carrier) of each spectrum point in processing.fft_spectrum's ordering."""
    k = np.arange(n)
    return (n / 2.0 - k) * sw_hz / n


def peak_centre(y, i0, i1):
    """Sub-point position of the largest point in y[i0:i1] (parabola through the top three points)."""
    j = i0 + int(np.argmax(y[i0:i1]))
    if 0 < j < y.size - 1:
        a, b, c = y[j - 1], y[j], y[j + 1]
        den = a - 2 * b + c
        if den:
            return j + max(-0.5, min(0.5, 0.5 * (a - c) / den))
    return float(j)


def half_width_hz(y, centre, hz_pt, level=0.5):
    """Full width (Hz) of the line around centre at level x its height, by linear interpolation."""
    j = int(round(centre))
    top = y[j]
    if top <= 0:
        return float('nan'), float('nan')
    lim = level * top
    i = j
    while i > 0 and y[i] > lim:
        i -= 1
    left = i + (lim - y[i]) / (y[i + 1] - y[i]) if y[i + 1] != y[i] else i
    i = j
    while i < y.size - 1 and y[i] > lim:
        i += 1
    right = i - (lim - y[i]) / (y[i - 1] - y[i]) if y[i - 1] != y[i] else i
    return (right - left) * hz_pt, ((right - centre) - (centre - left)) * hz_pt


def auto_width(y, centre, hz_pt):
    """The target width: the Lorentzian that has the line's width at 75 % of its height (a poor shim mostly spoils
    the foot of a line, so the top tells its natural width best), never wider than the half-height width."""
    w75, _ = half_width_hz(y, centre, hz_pt, 0.75)
    w50, _ = half_width_hz(y, centre, hz_pt, 0.5)
    est = w75 / math.sqrt(1 / 0.75 - 1)
    return float(min(w50, est)) if np.isfinite(est) else float(w50)


def line_metrics(y, ppm, sf, centre_ppm, window_hz=60.0):
    """Line-shape figures of a singlet (as the line-shape test reports them): widths at 50 %, 0.55 % and 0.11 % of
    the height (Hz), and the asymmetry at half height (right minus left half width, Hz; 0 = symmetric).
    The 0.55 % / 0.11 % widths are the 'hump test' of a spectrometer (13C satellites sit at 0.55 %)."""
    hz_pt = abs(ppm[1] - ppm[0]) * sf
    i0 = int(np.argmin(np.abs(ppm - centre_ppm)))
    w = int(window_hz / hz_pt)
    a, b = max(0, i0 - w), min(y.size, i0 + w)
    c = peak_centre(y, a, b)
    out = {}
    for name, lev in (('fwhm', 0.5), ('w055', 0.0055), ('w011', 0.0011)):
        width, asym = half_width_hz(y, c, hz_pt, lev)
        out[name] = width
        if name == 'fwhm':
            out['asym'] = asym
    out['height'] = float(y[int(round(c))])
    out['centre_ppm'] = float(ppm[0] + (ppm[1] - ppm[0]) * c)
    return out


def fid_end(t_signal, block=256):
    """Where the measured FID stops in a time signal that was zero-filled: the first block whose median magnitude
    falls under 50 x the quietest block's (the zero-filled part holds only rounding noise; the very end can hold
    the digital filter's wrapped-round start, so the search runs from the beginning)."""
    mag = np.abs(t_signal)
    nb = mag.size // block
    if nb < 4:
        return mag.size
    q = np.median(mag[:nb * block].reshape(nb, block), axis=1)
    floor = max(float(q.min()), 1e-300)
    idx = np.flatnonzero(q < 50 * floor)
    return int(idx[0]) * block if idx.size and idx[0] > 0 else mag.size


def _taper(n, i0, i1, edge):
    """1 inside [i0, i1), cosine edges of `edge` points outside it, 0 elsewhere."""
    w = np.zeros(n)
    w[i0:i1] = 1.0
    for k in range(1, edge + 1):
        v = 0.5 * (1 + math.cos(math.pi * k / (edge + 1)))
        if i0 - k >= 0:
            w[i0 - k] = v
        if i1 - 1 + k < n:
            w[i1 - 1 + k] = v
    return w


def correct(re, im, ppm, sf, region, width_hz=None, shape='lorentz', satellites='auto', reference='TSP',
            reg_noise=2.0, edge_frac=0.08, keep_phase=True):
    """Reference deconvolution (see the module notes). region: (ppm a, ppm b) around the reference singlet.
    width_hz: the target line width (default auto_width: the Lorentzian that fits the top of the line; TopSpin
    takes the plain half-height width, which a shim shoulder makes too wide).
    satellites: 'auto' (from `reference`: TSP / DSS / TMS / CHCl3 / none) or a list of (J Hz, total fraction).
    Returns (re, im, info)."""
    re = np.asarray(re, float); im = np.asarray(im, float)
    n = re.size
    hz_pt = abs(ppm[1] - ppm[0]) * sf
    sw_hz = hz_pt * n
    lo, hi = sorted(region)
    idx = np.flatnonzero((ppm >= lo) & (ppm <= hi))
    if idx.size < 8:
        raise ValueError('the reference region is too narrow')
    i0, i1 = int(idx[0]), int(idx[-1]) + 1
    z = re + 1j * im
    c = peak_centre(re, i0, i1)
    fwhm, _asym = half_width_hz(re, c, hz_pt, 0.5)
    target = float(width_hz) if width_hz else auto_width(re, c, hz_pt)
    # 1. the reference alone, soft edges
    edge = max(2, int((i1 - i0) * edge_frac))
    zr = z * _taper(n, i0, i1, edge)
    r_t = to_time(zr)
    area = float(np.sum(re[i0:i1]))                         # the model keeps the reference's area
    # 2. the ideal line (+ satellites) made as a time signal, so its complex shape matches the data's convention
    f0 = _freq_hz(n, sw_hz)[0] - c * sw_hz / n              # frequency of the reference's centre
    t = np.arange(n) / sw_hz
    sats = SATELLITES.get(reference, []) if satellites == 'auto' else (satellites or [])
    main_frac = 1.0 - sum(fr for _j, fr in sats)
    if shape == 'gauss':
        env = np.exp(-(math.pi * target * t) ** 2 / (4 * math.log(2)))
    else:
        env = np.exp(-math.pi * target * t)
    osc = np.exp(2j * math.pi * f0 * t) * main_frac
    for j, fr in sats:
        osc = osc + (fr / 2) * (np.exp(2j * math.pi * (f0 + j / 2) * t) + np.exp(2j * math.pi * (f0 - j / 2) * t))
    m_t = osc * env
    # the model as the data would show it: same transform pair, same area as the reference
    m_spec = to_spec(m_t)
    m_spec *= area / max(float(np.sum(m_spec.real[i0:i1])), 1e-300)
    m_t = to_time(m_spec * _taper(n, i0, i1, edge))
    # 3. regularised division (Wiener-like: eps = the reference's own time-domain noise), faded out where the
    #    reference is lost in the noise and past the end of the measured FID (zero filling)
    end = fid_end(to_time(z))
    mag = np.abs(r_t)
    noise_t = float(np.median(mag[int(end * 0.85):end])) if end > 40 else 0.0
    eps = max(reg_noise * noise_t, 1e-9 * mag.max())
    corr = m_t * np.conj(r_t) / (mag ** 2 + eps ** 2)
    sm = np.convolve(mag, np.ones(33) / 33, mode='same')
    above = np.flatnonzero(sm[:end] > 3.0 * noise_t)
    last = int(above[-1]) + 1 if above.size else end
    fade = np.ones(n)
    fl = max(1, last // 8)
    fade[last - fl:last] = 0.5 * (1 + np.cos(np.linspace(0, math.pi, fl)))
    fade[last:end] = 0.0
    corr *= fade
    # past the measured FID: the zero filling (nothing to correct) and, at the very end, the digital filter's
    # wrapped-round first points (negative times, where the distortion is still ~1): keep those as they are
    # the first point was halved before the FT (first-point correction) in the data but not in the ideal line: the
    # distortion is smooth, so it takes its neighbour's value (otherwise the whole baseline is lifted)
    corr[0] = corr[1]
    corr[end:] = corr[1]
    if keep_phase:                                         # the spectrum stays phased as it was: no net phase at t = 0
        corr *= np.exp(-1j * np.angle(corr[1]))
    # 4. correct the whole spectrum
    s_t = to_time(z) * corr
    out = to_spec(s_t)
    info = dict(centre_ppm=float(ppm[0] + (ppm[1] - ppm[0]) * c), fwhm_before=fwhm, target_hz=target,
                points_used=last, satellites=sats)
    return out.real, out.imag, info
