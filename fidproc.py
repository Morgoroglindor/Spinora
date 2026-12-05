"""
fidproc.py - time-domain operations on an FID before the Fourier transform (as MestReNova and TopSpin offer them).

    drift_correct(fid, tail=0.1)          DC offset (MestReNova "Drift correction"): the mean of the last part of the
                                          FID, where only noise is left, is subtracted (a spike at the carrier goes)
    backward_lp(fid, n_points, order)     rebuild the first points from the rest (MestReNova / TopSpin backward
                                          linear prediction): bad first points roll the whole baseline
    forward_lp(fid, n_new, order)         extend a truncated FID (forward linear prediction, TopSpin ME_mod LPfr):
                                          no truncation wiggles, better resolution than zero filling alone
    suppress(fid, sw_hz, offset_hz, width_hz)   solvent signal suppression by low-frequency filtering (Marion,
                                          Ikura & Bax, J. Magn. Reson. 1989, 84, 425; MestReNova "Signal
                                          suppression"): the slow part of the FID at the solvent frequency is
                                          removed, everything farther than about width_hz stays
    window(n, sw_hz, kind, ...)           extra windows: Traficante, Hanning, trapezoid, Lorentz-to-Gauss

The linear prediction fits an autoregressive model by least squares and, for forward prediction, reflects any root
outside the unit circle inside it (growing components would blow up the extension).
"""
import math

import numpy as np


# ------------------------------------------------------------------------------------------- drift / DC
def drift_correct(fid, tail=0.1):
    n = fid.size
    k = max(8, int(n * tail))
    return fid - fid[n - k:].mean()


# ------------------------------------------------------------------------------------------- linear prediction
def _ar_fit(x, order):
    """Forward AR coefficients a: x[n] = sum_j a[j] x[n-1-j], least squares over x."""
    m = x.size
    if m <= 2 * order:
        raise ValueError('too few points for this prediction order')
    A = np.lib.stride_tricks.sliding_window_view(x[:-1], order)[:, ::-1]   # rows: x[n-1], x[n-2] ... x[n-order]
    b = x[order:]
    a, *_ = np.linalg.lstsq(A, b, rcond=None)
    return a


def _stabilise(a):
    """Reflect the roots of the characteristic polynomial that lie outside the unit circle to 1 / conj(root)."""
    poly = np.concatenate([[1.0], -a])
    r = np.roots(poly)
    big = np.abs(r) > 1.0
    if not big.any():
        return a
    r[big] = 1.0 / np.conj(r[big])
    p = np.poly(r)
    return -p[1:]


def forward_lp(fid, n_new, order=32, fit_points=8192):
    """fid followed by n_new predicted points."""
    x = np.asarray(fid, complex)
    seg = x[:min(x.size, fit_points)]
    a = _stabilise(_ar_fit(seg, order))
    out = np.concatenate([x, np.zeros(n_new, complex)])
    n0 = x.size
    for n in range(n0, n0 + n_new):
        out[n] = np.dot(a, out[n - order:n][::-1])
    return out


def backward_lp(fid, n_points, order=16, fit_points=2048):
    """The first n_points rebuilt from the following ones (prediction backwards in time)."""
    x = np.asarray(fid, complex).copy()
    seg = x[n_points:n_points + fit_points][::-1]            # reversed: a forward model of the reversed signal
    a = _ar_fit(seg, order)
    for k in range(n_points - 1, -1, -1):
        x[k] = np.dot(a, x[k + 1:k + 1 + order])
    return x


# ------------------------------------------------------------------------------------------- solvent suppression
def suppress(fid, sw_hz, offset_hz=0.0, width_hz=30.0):
    """Remove the signal within about +-width_hz / 2 of offset_hz (Hz from the carrier): shift it to zero frequency,
    low-pass it with a Gaussian filter, subtract, shift back. The ends are extended by mirroring to avoid steps."""
    from scipy.ndimage import gaussian_filter1d
    x = np.asarray(fid, complex)
    n = x.size
    t = np.arange(n) / sw_hz
    rot = np.exp(-2j * math.pi * offset_hz * t)
    y = x * rot
    # a Gaussian of sigma s points passes frequencies below about sw / (2 pi s)
    sigma = max(1.0, sw_hz / (2 * math.pi * max(width_hz, 1e-3) / 2))
    slow = gaussian_filter1d(y.real, sigma, mode='mirror') + 1j * gaussian_filter1d(y.imag, sigma, mode='mirror')
    return (y - slow) / rot


# ------------------------------------------------------------------------------------------- windows
def window(n, sw_hz, kind, lb=1.0, gb=0.1, t1=0.1, t2=0.9):
    t = np.arange(n) / sw_hz
    aq = n / sw_hz
    if kind == 'traf':                                       # Traficante: resolution without losing much S/N
        t2c = 1.0 / (math.pi * max(lb, 1e-6))
        e = np.exp(-t / t2c)
        er = np.exp(-(aq - t) / t2c)
        w = e / (e ** 2 + er ** 2)
        return w / w[0]
    if kind == 'hann':
        return 0.5 + 0.5 * np.cos(math.pi * t / aq)
    if kind == 'trap':                                       # rises over t1, falls after t2 (fractions of aq)
        x = t / aq
        w = np.ones(n)
        if t1 > 0:
            w = np.where(x < t1, x / t1, w)
        if t2 < 1:
            w = np.where(x > t2, (1 - x) / (1 - t2), w)
        return w
    if kind == 'lg':                                         # Lorentz-to-Gauss: narrow by lb (Hz), Gaussian gb
        a = math.pi * abs(lb)
        b = a / (2.0 * max(gb, 1e-3) * aq)
        return np.exp(a * t - b * t ** 2)
    return np.ones(n)
