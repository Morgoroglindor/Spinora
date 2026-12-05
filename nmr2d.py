"""
nmr2d.py - processing raw 2D data (a Bruker ser file) into a spectrum, as TopSpin's xfb does.

    process_ser(expt, opts) -> Spectrum2D

F2 (each row): digital filter removed, window, zero filling, FT, phase.
F1 (each column), by the acquisition mode (acqu2s FnMODE, or proc2s MC2 when TopSpin processed it before):
    QF              magnitude: complex FT along t1, then the magnitude in both dimensions (COSY, HMBC)
    States          rows alternate cosine / sine: real part of each F2 spectrum, the pair made complex
    States-TPPI     as States, every second complex t1 point negated
    Echo-antiecho   rows alternate echo / antiecho: (E + A) and i (E - A) give the cosine / sine pair
    TPPI            the real interferogram, real FT
then window, zero filling, FT, phase in F1. Phase-sensitive spectra keep the real (RR) part.

Options (dict, defaults from the dataset's procs / proc2s when TopSpin processed it, else TopSpin-like defaults by
experiment): si2, si1, wdw2, wdw1 ('em', 'gm', 'sine', 'qsine', 'none'), lb2, lb1, gb2, gb1, ssb2, ssb1, ph0_2, ph1_2,
ph0_1, ph1_1, mode ('auto', 'qf', 'states', 'states-tppi', 'echo-antiecho', 'tppi'), magnitude (None = by mode),
auto_phase (True: F2 and F1 phased automatically when the dataset gives no phase).
"""
import math
import os

import numpy as np

import nmrdata
import processing

MC2_NAMES = {0: 'qf', 1: 'qseq', 2: 'tppi', 3: 'states', 4: 'states-tppi', 5: 'echo-antiecho'}
FNMODE_NAMES = {1: 'qf', 2: 'qseq', 3: 'tppi', 4: 'states', 5: 'states-tppi', 6: 'echo-antiecho'}
WDW_NAMES = {0: 'none', 1: 'em', 2: 'gm', 3: 'sine', 4: 'qsine'}


def ser_path(expt):
    for name in ('ser', 'ser.ser'):
        p = os.path.join(expt, name)
        if os.path.isfile(p):
            return p
    return None


def read_ser(expt, acq, acq2):
    """The raw 2D data: array (rows = t1 increments as stored, complex t2 points)."""
    path = ser_path(expt)
    td2 = int(acq['TD'])
    td1 = int(acq2['TD'])
    dtype = acq.get('DTYPA', 0)
    raw = nmrdata._read_binary(path, dtype, acq.get('BYTORDA', 0))
    row = td2 if dtype == 2 else int(math.ceil(td2 / 256.0)) * 256    # int32 rows are padded to 1 kB blocks
    nrows = min(td1, raw.size // row)
    raw = raw[:nrows * row].reshape(nrows, row)[:, :td2]
    return raw[:, 0::2] + 1j * raw[:, 1::2]


def default_options(expt, acq, acq2, procs=None, proc2s=None):
    """TopSpin's own processing parameters when the dataset has them; otherwise defaults by experiment type."""
    pp = str(acq.get('PULPROG', '')).lower()
    fnmode = int(acq2.get('FnMODE', 0) or 0)
    mode = FNMODE_NAMES.get(fnmode, 'qf')
    if proc2s is not None and proc2s.get('MC2') is not None and fnmode == 0:
        mode = MC2_NAMES.get(int(proc2s['MC2']), mode)
    td2c = int(acq['TD']) // 2
    td1 = int(acq2['TD'])
    o = dict(mode=mode, magnitude=None, auto_phase=True,
             si2=1 << int(math.ceil(math.log2(max(td2c, 16)))), si1=1 << int(math.ceil(math.log2(max(td1, 16)))) + 1,
             wdw2='qsine', wdw1='qsine', ssb2=2.0, ssb1=2.0, lb2=0.0, lb1=0.0, gb2=0.0, gb1=0.0,
             ph0_2=None, ph1_2=None, ph0_1=None, ph1_1=None, fcor2=1.0, fcor1=0.5,
             lp1=0 if mode == 'qf' else 2 * (td1 // 2), lp_order1=32)
    if mode == 'qf':                                        # magnitude experiments: unshifted sine bells
        o.update(wdw2='sine', wdw1='sine', ssb2=0.0, ssb1=0.0)
    if procs is not None and proc2s is not None:
        o.update(si2=int(procs.get('SI', o['si2'])), si1=int(proc2s.get('SI', o['si1'])),
                 wdw2=WDW_NAMES.get(procs.get('WDW'), o['wdw2']), wdw1=WDW_NAMES.get(proc2s.get('WDW'), o['wdw1']),
                 ssb2=float(procs.get('SSB', 0) or 0), ssb1=float(proc2s.get('SSB', 0) or 0),
                 lb2=float(procs.get('LB', 0) or 0), lb1=float(proc2s.get('LB', 0) or 0),
                 gb2=float(procs.get('GB', 0) or 0), gb1=float(proc2s.get('GB', 0) or 0),
                 ph0_2=float(procs.get('PHC0', 0) or 0), ph1_2=float(procs.get('PHC1', 0) or 0),
                 ph0_1=float(proc2s.get('PHC0', 0) or 0), ph1_1=float(proc2s.get('PHC1', 0) or 0),
                 auto_phase=False, fcor2=float(procs.get('FCOR', 1.0)), fcor1=float(proc2s.get('FCOR', 0.5)),
                 lp1=int(proc2s.get('LPBIN', 0) or 0) if int(proc2s.get('ME_mod', 0) or 0) in (1, 2) else 0,
                 lp_order1=int(proc2s.get('NCOEF', 32) or 32))
    o['experiment'] = pp
    return o


def _window(n, sw, kind, lb, gb, ssb):
    one = np.ones(n, complex)
    return processing.apodize(one, sw, kind, lb, gb, ssb).real


def _ft(x, si, axis, fcor=0.5):
    """processing.fft_spectrum along an axis (first point x fcor, zero filled to si, TopSpin's ordering)."""
    n = x.shape[axis]
    pad = [(0, 0)] * x.ndim
    pad[axis] = (0, max(0, si - n))
    y = np.pad(x[(slice(None),) * axis + (slice(0, si),)] if n > si else x, pad)
    idx = [slice(None)] * x.ndim
    idx[axis] = 0
    y[tuple(idx)] *= fcor
    s = np.fft.fftshift(np.fft.fft(y, axis=axis), axes=axis)
    s = np.flip(s, axis=axis)
    return np.roll(s, 1, axis=axis)


def _phase(x, ph0, ph1, axis):
    n = x.shape[axis]
    k = np.arange(n) / n
    p = np.exp(-1j * np.deg2rad(ph0 + ph1 * k))
    shape = [1] * x.ndim
    shape[axis] = n
    return x * p.reshape(shape)


def symmetrize(d):
    """Homonuclear 2D made symmetric about its diagonal by keeping the smaller of each mirror pair (TopSpin syma /
    MestReNova symmetrisation): t1 noise and artefacts that have no mirror image disappear. Needs equal axes."""
    b = d.T                                                 # both axes falling and equal: the mirror is the transpose
    return np.where(np.abs(d) < np.abs(b), d, b)


def lp_columns(t1, n_total, order):
    """Forward linear prediction of every column (t1 points down the rows) to n_total points: one AR model per
    column by least squares, unstable roots reflected inside the unit circle (TopSpin LPfc)."""
    import fidproc
    n0, nc = t1.shape
    order = int(min(order, max(4, n0 // 8)))            # higher orders overfit the few t1 points (checked
                                                            # against TopSpin's LPfc results: 1/8 of the points works)
    if n_total <= n0 or order < 2:
        return t1
    coefs = np.zeros((order, nc), complex)
    for c in range(nc):
        try:
            coefs[:, c] = fidproc._stabilise(fidproc._ar_fit(t1[:, c], order))
        except (ValueError, np.linalg.LinAlgError):
            pass
    out = np.zeros((n_total, nc), complex)
    out[:n0] = t1
    for n in range(n0, n_total):
        out[n] = np.einsum('jc,jc->c', coefs, out[n - order:n][::-1])
    return out


def read_nuslist(expt):
    p = os.path.join(expt, 'nuslist')
    if not os.path.isfile(p):
        return None
    with open(p) as fh:
        return [int(v) for v in fh.read().split() if v.strip().lstrip('-').isdigit()]


def ist(t1, sampled, n_full, iters=40):
    """Iterative soft thresholding (Hyberts, Milbradt, Wagner & Wagner, J. Biomol. NMR 2012, 52, 315): the
    non-uniformly sampled t1 points (rows of t1, at indices sampled of a grid of n_full) filled in so the spectrum
    of every column is as sparse as the measured points allow. Returns the full grid (n_full rows)."""
    nc = t1.shape[1]
    meas = np.zeros((n_full, nc), complex)
    idx = np.asarray(sampled[:t1.shape[0]])
    meas[idx] = t1
    mask = np.zeros(n_full, bool)
    mask[idx] = True
    recon = np.zeros((n_full, nc), complex)
    resid = meas.copy()
    top = np.max(np.abs(np.fft.fft(meas, axis=0)), axis=0) + 1e-30
    for k in range(iters):
        F = np.fft.fft(resid, axis=0)
        thr = top * (1.0 - (k + 1) / (iters + 1))           # the threshold steps down to almost nothing
        mag = np.abs(F)
        keep = mag > thr[None, :]
        C = np.where(keep, F * (1.0 - thr[None, :] / np.maximum(mag, 1e-30)), 0)
        recon += C
        back = np.fft.ifft(recon, axis=0)
        resid = np.where(mask[:, None], meas - back, 0)
    out = np.fft.ifft(recon, axis=0)
    out[mask] = meas[mask]                                  # measured points are kept as measured
    return out


def _auto_phase_1d(z, sw_hz, sf):
    import phasing
    return phasing.auto(z.real, z.imag, 'auto', sw_hz=sw_hz, sf=sf, negative_ok=True)


def process_ser(expt, opts=None):
    acq = nmrdata.read_jcamp_params(os.path.join(expt, 'acqus'))
    acq2 = nmrdata.read_jcamp_params(os.path.join(expt, 'acqu2s'))
    procs = proc2s = None
    pd = os.path.join(expt, 'pdata', '1')
    if os.path.isfile(os.path.join(pd, 'procs')) and os.path.isfile(os.path.join(pd, 'proc2s')):
        procs = nmrdata.read_jcamp_params(os.path.join(pd, 'procs'))
        proc2s = nmrdata.read_jcamp_params(os.path.join(pd, 'proc2s'))
    o = default_options(expt, acq, acq2, procs, proc2s)
    o.update({k: v for k, v in (opts or {}).items() if v is not None or k.startswith('ph')})
    data = read_ser(expt, acq, acq2)
    sw2 = float(acq['SW_h'])
    sw1 = float(acq2.get('SW_h') or float(acq2['SW']) * float(acq2['SFO1']))
    # ---- F2
    g = nmrdata.group_delay(acq)
    gi = int(math.floor(g))
    data = data[:, gi:]
    data = data * _window(data.shape[1], sw2, o['wdw2'], o['lb2'], o['gb2'], o['ssb2'])[None, :]
    spec = _ft(data, int(o['si2']), 1, o['fcor2'])
    fr = g - gi
    centre = isinstance(acq.get('GRPDLY'), (int, float)) and acq.get('GRPDLY') >= 0   # as processing.reprocess
    spec = _phase(spec, -180.0 * fr if centre else 0.0, 360.0 * fr, 1)
    sf2 = float(procs['SF']) if procs else float(acq.get('BF1') or acq['SFO1'])
    sf1 = float(proc2s['SF']) if proc2s else float(acq2.get('BF1') or acq2['SFO1'])
    mode = o['mode']
    hmbc = 'hmbc' in o.get('experiment', '')
    magnitude = o['magnitude'] if o['magnitude'] is not None else (mode in ('qf', 'qseq') or hmbc)
    # ---- the cosine / sine (or amplitude-modulated) interferograms, still complex in F2
    if mode == 'echo-antiecho':
        n = spec.shape[0] // 2
        e, a = spec[0:2 * n:2], spec[1:2 * n:2]
        cos, sin = 1j * (e + a), a - e                       # checked against TopSpin's own 2rr
    elif mode in ('states', 'states-tppi'):
        n = spec.shape[0] // 2
        cos, sin = spec[0:2 * n:2], spec[1:2 * n:2]
    else:
        cos, sin = spec, None
    # ---- F2 phase, from the first cosine increment (at t1 = 0 every signal is there, in phase)
    ph0_2, ph1_2 = o['ph0_2'], o['ph1_2']
    if not magnitude:
        if ph0_2 is None and o['auto_phase']:
            first = cos[0] + (0.5 * cos[1] if cos.shape[0] > 1 else 0)
            ph0_2, ph1_2 = _auto_phase_1d(first, sw2, sf2)
        cos = _phase(cos, ph0_2 or 0.0, ph1_2 or 0.0, 1)
        if sin is not None:
            sin = _phase(sin, ph0_2 or 0.0, ph1_2 or 0.0, 1)
    # ---- F1: complex t1 interferograms (the F2 real part; for magnitude also the F2 imaginary part)
    parts = []
    if sin is not None:
        parts.append(cos.real + 1j * sin.real)
        if magnitude:
            parts.append(cos.imag + 1j * sin.imag)
        if mode == 'states-tppi':
            for p in parts:
                p[1::2] *= -1
    elif mode in ('tppi', 'qseq'):
        parts.append(cos.real.astype(complex))
        sw1 = sw1 / 2.0                                     # real FT: half the points in the end
    else:                                                   # qf: amplitude modulated; TopSpin's F1 sense is the
        parts.append(np.conj(cos))                          # opposite (checked on its 2rr)
    nus = read_nuslist(expt) if int(acq.get('FnTYPE', 0) or 0) == 2 else None
    if nus:
        n_full = max(int(acq2.get('NusTD', 0) or 0) // 2, max(nus) + 1)
        parts = [ist(p, nus, n_full) for p in parts]
        o['lp1'] = 0                                        # NUS: the reconstruction fills the grid instead
        si1 = max(int(o['si1']), 1 << int(math.ceil(math.log2(n_full))))
    si1 = int(o['si1']) if not nus else si1
    outs = []
    for t1 in parts:
        if o.get('lp1') and mode not in ('tppi', 'qseq'):
            t1 = lp_columns(t1, int(o['lp1']), int(o.get('lp_order1') or 32))
        t1 = t1 * _window(t1.shape[0], sw1, o['wdw1'], o['lb1'], o['gb1'], o['ssb1'])[:, None]
        if mode in ('tppi', 'qseq'):
            f_ = np.fft.fft(np.pad(t1, ((0, max(0, 2 * si1 - t1.shape[0])), (0, 0))), axis=0)[:si1]
            outs.append(np.flip(f_, axis=0))
        else:
            outs.append(_ft(t1, si1, 0, o['fcor1']))
    out = outs[0]
    if magnitude and len(outs) > 1:                          # hypercomplex magnitude: no phase in either dimension
        out = np.sqrt(np.abs(outs[0]) ** 2 + np.abs(outs[1]) ** 2)
    if magnitude:
        data2 = np.abs(out)
        ph = (None, None, None, None)
    else:
        ph0_1, ph1_1 = o['ph0_1'], o['ph1_1']
        if ph0_1 is None and o['auto_phase']:
            # F1 phase from the columns that carry the strongest signals, summed
            col_power = np.max(np.abs(out), axis=0)
            top = np.argsort(col_power)[-12:]
            ph0_1, ph1_1 = _auto_phase_1d(out[:, top].sum(axis=1), sw1, sf1)
        out = _phase(out, ph0_1 or 0.0, ph1_1 or 0.0, 0)
        data2 = out.real
        ph = (ph0_2, ph1_2, ph0_1, ph1_1)
    # ---- axes
    ppm2 = nmrdata.bruker_fid_axis(acq, data2.shape[1], sf2)
    acq2_axis = dict(SFO1=acq2['SFO1'], BF1=acq2.get('BF1') or acq2['SFO1'], SW_h=sw1)
    ppm1 = nmrdata.bruker_fid_axis(acq2_axis, data2.shape[0], sf1)
    if o.get('symmetrize') and data2.shape[0] == data2.shape[1]:
        data2 = symmetrize(data2)
    used = dict(o, mode=mode, magnitude=magnitude, ph0_2=ph[0], ph1_2=ph[1], ph0_1=ph[2], ph1_1=ph[3])
    return data2, ppm2, ppm1, (sf2, sf1), used
