"""Phase, baseline and reference deconvolution on synthetic spectra with known answers."""
import math
import os

import numpy as np
import pytest

import baseline
import nmrdata
import phasing
import processing
import refdecon

SW, SF, TD, SI = 10000.0, 500.0, 32768, 65536
CARRIER = 4.7
T = np.arange(TD) / SW
PPM = CARRIER + SW / SF / 2 - np.arange(SI) * SW / SF / SI


def fid_of(lines, lw=0.8):
    f = np.zeros(TD, complex)
    for ppm, a in lines:
        f += a * np.exp(2j * np.pi * (ppm - CARRIER) * SF * T)
    return f * np.exp(-np.pi * lw * T)


TSP = [(0.0, 9 * 0.9533), (3.3 / SF, 9 * 0.0467 / 2), (-3.3 / SF, 9 * 0.0467 / 2)]
MOLECULE = [(7.5, 1), (6.8 + 4 / SF, 1), (6.8 - 4 / SF, 1), (2.4 + 8 / SF, .5), (2.4 - 8 / SF, .5),
            (1.2 - 7 / SF, 1), (1.2, 2), (1.2 + 7 / SF, 1), (3.6, -1.5)]          # one negative line


def spectrum(lines, distort=None, noise=0.002, seed=0):
    f = fid_of(lines)
    if distort is not None:
        f = f * distort
    rng = np.random.default_rng(seed)
    f = f + noise * (rng.standard_normal(TD) + 1j * rng.standard_normal(TD))
    return processing.fft_spectrum(f, SI)


# ------------------------------------------------------------------------------------------- phase
@pytest.mark.parametrize('p0, p1', [(40.0, 0.0), (-120.0, 30.0), (170.0, -60.0)])
def test_apkm_recovers_known_phase(p0, p1):
    z = spectrum(TSP + MOLECULE)
    bad = processing.phase(z, -p0, -p1)                     # spoil: the answer is (p0, p1)
    f0, f1 = phasing.auto(bad.real, bad.imag, 'apkm', sw_hz=SW, sf=SF)
    x = np.arange(SI) / SI
    err = np.angle(np.exp(1j * np.deg2rad((p0 - f0) + (p1 - f1) * x)))
    w = np.abs(z) > 0.05 * np.abs(z).max()
    assert np.degrees(np.abs(err[w])).max() < 3.0


def test_entropy_and_regions_run():
    z = processing.phase(spectrum(TSP + MOLECULE), -30.0, 0.0)
    for m in ('entropy', 'regions'):
        p0, p1 = phasing.auto(z.real, z.imag, m, sw_hz=SW, sf=SF)
        assert np.isfinite(p0) and np.isfinite(p1)


def test_symmetric_peaks_found():
    z = spectrum(TSP + MOLECULE)
    pb = phasing.ApkmProblem(z.real, z.imag, SW, SF)
    pk = pb.peaks
    assert len(pk) >= 2
    # on a correctly phased spectrum every symmetric peak reads (close to) 0 or 180 degrees
    for _x, ph in pk:
        d = abs(((math.degrees(ph) + 90) % 180) - 90)
        assert d < 3


# ------------------------------------------------------------------------------------------- baseline
@pytest.mark.parametrize('kind', ['roll', 'hump', 'smile'])
def test_whittaker_baseline_recovers_known_shape(kind):
    z = spectrum(TSP + [(l[0], abs(l[1])) for l in MOLECULE], noise=0.0005)
    sd = processing.noise_sd(z.real)
    x = np.linspace(-1, 1, SI)
    true = {'roll': 40 * sd * (x ** 3 - 0.5 * x), 'hump': 30 * sd * np.exp(-((PPM - 5) / 1.0) ** 2),
            'smile': 50 * sd * (np.exp(-(x + 1) / 0.03) + np.exp((x - 1) / 0.03))}[kind]
    y = z.real + true
    b, mask = baseline.estimate(y, 'whittaker', ppm=PPM)
    assert np.sqrt(np.mean((b - true) ** 2)) < 3 * sd
    assert mask.mean() > 0.5


@pytest.mark.parametrize('method', ['poly', 'bernstein', 'asls', 'arpls', 'ablative', 'multipoint', 'offset'])
def test_every_baseline_method_runs(method):
    z = spectrum(TSP + MOLECULE)
    y = z.real + 1000 * np.linspace(-1, 1, SI) ** 2
    b, _m = baseline.estimate(y, method, ppm=PPM)
    assert b.shape == y.shape and np.isfinite(b).all()


def test_multipoint_through_given_points():
    y = np.linspace(0, 10, 1000)
    ppm = np.linspace(10, 0, 1000)
    b = baseline.fit_multipoint(y, ppm, [9.0, 5.0, 1.0], 'segments', span=0)
    inside = (ppm <= 9.0) & (ppm >= 1.0)
    assert np.allclose(b[inside], y[inside], atol=0.02)
    assert np.allclose(b[ppm > 9.0], b[ppm > 9.0][0])     # held flat outside the points


# ------------------------------------------------------------------------------------------- reference deconvolution
def test_transform_pair_is_exact():
    rng = np.random.default_rng(1)
    s = rng.standard_normal(4096) + 1j * rng.standard_normal(4096)
    assert np.allclose(refdecon.to_spec(refdecon.to_time(s)), s)


def test_reference_deconvolution_restores_lines():
    d = 0.7 + 0.3 * np.exp(2j * np.pi * 1.8 * T) * np.exp(-np.pi * 1.5 * T)   # a shim shoulder at 1.8 Hz
    ideal = spectrum(TSP + MOLECULE)
    dist = spectrum(TSP + MOLECULE, distort=d)
    re, im, info = refdecon.correct(dist.real, dist.imag, PPM, SF, (-0.04, 0.04), width_hz=0.8)
    out = np.abs(PPM) > 0.06
    e_before = np.sqrt(np.mean((dist.real[out] - ideal.real[out]) ** 2))
    e_after = np.sqrt(np.mean((re[out] - ideal.real[out]) ** 2))
    assert e_after < e_before / 5
    m = refdecon.line_metrics(re, PPM, SF, 1.2)
    assert abs(m['fwhm'] - 0.82) < 0.05 and abs(m['asym']) < 0.05


def test_line_metrics_of_a_lorentzian():
    hz = (PPM - 1.0) * SF
    y = 1.0 / (1 + (hz / 0.5) ** 2)                         # FWHM 1 Hz
    m = refdecon.line_metrics(y, PPM, SF, 1.0)
    assert abs(m['fwhm'] - 1.0) < 0.02                       # linear interpolation between points
    assert abs(m['w055'] - 2 * 0.5 * math.sqrt(1 / 0.0055 - 1)) < 0.3


# ------------------------------------------------------------------------------------------- conventions vs TopSpin
def test_topspin_imaginary_follows_our_convention(run_folder):
    """The 1i of a TopSpin dataset is read with our sign: processing the FID here gives the same imaginary part."""
    import copy
    s = nmrdata.load(os.path.join(run_folder, '1'))
    t = copy.deepcopy(s)
    processing.reprocess(t, dict(window='em', lb=0.3, si=s.real.size, ph0=s.proc['ph0'], ph1=0))
    assert np.corrcoef(t.imag, s.imag)[0, 1] > 0.99


# ------------------------------------------------------------------------------------------- FID operations, fitting
import fidproc  # noqa: E402
import linefit  # noqa: E402


def _fid(lines, n=TD, lw=1.0):
    t = np.arange(n) / SW
    f = np.zeros(n, complex)
    for hz, a in lines:
        f += a * np.exp(2j * np.pi * hz * t)
    return f * np.exp(-np.pi * lw * t)


def test_backward_lp_rebuilds_first_points():
    f = _fid([(1000, 1), (1007, 1), (-2300, 2)])
    bad = f.copy(); bad[:4] *= np.array([3, 0.2, 1.5, 0.7])
    assert np.abs(fidproc.backward_lp(bad, 4)[:4] - f[:4]).max() < 0.01 * abs(f[0])


def test_forward_lp_beats_zero_filling():
    f = _fid([(1000, 1), (1007, 1), (-2300, 2), (3100, .5)])
    ref = processing.fft_spectrum(f[:4096], 16384).real
    zf = processing.fft_spectrum(f[:1024], 16384).real
    lp = processing.fft_spectrum(fidproc.forward_lp(f[:1024], 3072, order=16), 16384).real
    assert np.sqrt(np.mean((lp - ref) ** 2)) < 0.3 * np.sqrt(np.mean((zf - ref) ** 2))


def test_suppression_removes_only_the_solvent():
    f = _fid([(0, 500), (1000, 1), (-2300, 2)])
    s0 = processing.fft_spectrum(f, TD); s1 = processing.fft_spectrum(fidproc.suppress(f, SW, 0, 30), TD)
    fr = (TD / 2 - np.arange(TD)) * SW / TD
    for hz, keep in ((0, 0.0), (1000, 1.0), (-2300, 1.0)):
        i = int(np.argmin(np.abs(fr - hz)))
        assert abs(s1.real[i] / s0.real[i] - keep) < 0.02


def test_line_fit_finds_hidden_shoulder():
    ppm = np.linspace(2.5, 2.3, 6000)
    true = [(2.430, 1.0, 1.0), (2.4000, 1.0, 1.5), (2.4040, 0.5, 1.5)]
    y = sum(linefit.pseudo_voigt(ppm, p, h, w / SF, 1.0) for p, h, w in true)
    y = y + np.random.default_rng(0).normal(0, 0.003, ppm.size)
    r = linefit.fit_region(ppm, y, 2.45, 2.38, SF, sd=0.003)
    assert len(r['lines']) == 3
    for (p, h, w), ln in zip(sorted(true, key=lambda q: -q[0]), r['lines']):
        assert abs(ln['ppm'] - p) * SF < 0.1 and abs(ln['area'] / linefit.pv_area(h, w / SF, 1.0) - 1) < 0.03


# ------------------------------------------------------------------------------------------- series, unified scale, qNMR
import series  # noqa: E402
import workspace  # noqa: E402


def _item(lines, temp):
    z = spectrum(lines)
    s = nmrdata.Spectrum1D(ppm=PPM.copy(), real=z.real, imag=z.imag, name=f'T{temp}', nucleus='1H', sf=SF,
                           info=dict(temperature=temp))
    return workspace.make_item(s)


def test_series_tracks_moving_multiplet():
    temps = [5, 10, 15, 20, 25]
    coef = -5.0e-3                                          # -5 ppb/K for the doublet, the singlet stays
    items = [_item([(7.5, 1), (6.8 + coef * (t - 15) + 4 / SF, 1), (6.8 + coef * (t - 15) - 4 / SF, 1)], t)
             for t in temps]
    ref = items[2]
    rows = series.track(items, ref, [('s', 7.48, 7.52), ('d', 6.78, 6.82)], temps)
    s, d = rows
    assert abs(s['slope']) < 1e-5
    assert abs(d['slope'] - coef) < 2e-5 and d['r2'] > 0.999
    assert all(p is not None for p in d['shifts'])


def test_unified_scale_reference():
    h = _item([(7.5, 1)], 25)
    h.set_reference(7.5, 7.6)                               # 1H axis moved by +0.1 ppm
    nu0 = workspace.zero_frequency(h)
    assert abs(nu0 - SF * (1 - 0.1e-6)) < 1e-9
    sf_c = 125.7577
    d = workspace.unified_shift(sf_c, '13C', nu0, 'DSS')
    assert abs(d - (sf_c / (nu0 * 0.25145020) - 1) * 1e6) < 1e-9
    assert workspace.unified_shift(sf_c, 'XX', nu0) is None


def test_qnmr_concentration():
    it = _item([(0.0, 9), (7.5, 1), (2.4 + 8 / SF, .5), (2.4 - 8 / SF, .5)], 25)
    it.add_integral(0.05, -0.05); it.add_integral(7.55, 7.45); it.add_integral(2.45, 2.35)
    it.set_nh(it.integrals[0]['area'], 1)                   # first integral (7.5) = 1 H
    tsp = next(g for g in it.integrals if g['b'] < 0)
    it.quant = dict(area=tsp['area'], nh=9, conc=2.0, label='TSP')
    for g in it.integrals:
        if g is not tsp:
            assert abs(it.concentration(g['area']) - 2.0) < 0.05     # one molecule per TSP: same concentration
