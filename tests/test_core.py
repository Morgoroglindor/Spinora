"""Readers and processing on synthetic files whose answers are known."""
import os

import numpy as np
import pytest

import nmrdata
import processing
import workspace
from conftest import SF, lines_1h, make_bruker_1d, make_bruker_2d


def _peak_at(s, ppm, tol=0.01):
    m = (s.ppm > ppm - tol) & (s.ppm < ppm + tol)
    return m.any() and s.real[m].max() > 20 * processing.noise_sd(s.real)


# ------------------------------------------------------------------------------------------- params / scan
def test_jcamp_params_arrays_and_strings(tmp_path):
    p = tmp_path / 'acqus'
    p.write_text('##TITLE= x\n##$NS= 16\n##$SFO1= 500.13\n##$PULPROG= <zg30>\n##$D= (0..3)\n0 1.5 0\n2\n'
                 '##$SOLVENT= <D2O>\n##END=\n', encoding='latin-1')
    d = nmrdata.read_jcamp_params(str(p))
    assert d['NS'] == 16 and d['SFO1'] == 500.13 and d['PULPROG'] == 'zg30' and d['SOLVENT'] == 'D2O'
    assert d['D'] == [0, 1.5, 0, 2]


def test_scan_lists_run_in_expno_order(run_folder):
    exps = nmrdata.scan(run_folder)
    assert [e.expno for e in exps] == ['1', '2', '3']
    assert [e.kind for e in exps] == ['1d', '1d', '2d']
    assert exps[0].temperature == 25.0 and exps[1].temperature == 10.0
    assert nmrdata.experiment_type(exps[2].pulprog, '2d') == 'HSQC'
    assert exps[2].nucleus2 == '13C'
    assert 'Test compound' in exps[0].title


# ------------------------------------------------------------------------------------------- Bruker 1D
def test_bruker_processed_1d(run_folder):
    s = nmrdata.load(os.path.join(run_folder, '1'))
    assert s.kind == '1d' and s.nucleus == '1H' and s.proc['source'] == 'topspin'
    assert s.real.size == 65536 and s.imag is not None and s.fid is not None
    assert s.ppm[0] > s.ppm[-1]
    for ppm, _js, _nh in lines_1h():
        assert _peak_at(s, ppm), ppm


def test_bruker_fid_only_is_processed_and_phased(run_folder):
    s = nmrdata.load(os.path.join(run_folder, '2'))
    assert s.proc['source'] == 'fid'
    for ppm, _js, _nh in lines_1h():
        assert _peak_at(s, ppm), ppm
    # automatic phase: close to the right answer (the FID was made with a 30 degree error)
    import copy
    ref = copy.deepcopy(s)
    processing.reprocess(ref, dict(window='em', lb=0.3, ph0=30.0, ph1=0.0))
    assert np.corrcoef(ref.real, s.real)[0, 1] > 0.995


def test_reprocess_matches_file_spectrum(run_folder):
    s = nmrdata.load(os.path.join(run_folder, '1'))
    ref = s.real.copy()
    processing.reprocess(s, dict(window='em', lb=0.3, si=65536, ph0=s.proc['ph0'], ph1=0))
    assert np.corrcoef(ref, s.real)[0, 1] > 0.999


def test_phase_convention_round_trip():
    rng = np.random.default_rng(0)
    spec = rng.standard_normal(1024) + 1j * rng.standard_normal(1024)
    a = processing.phase(spec, 37.0, -12.0)
    back = processing.phased(a.real, a.imag, -37.0, 12.0, pivot=0.0)
    assert np.allclose(back, spec.real)


def test_auto_phase_recovers_known_error(run_folder):
    s = nmrdata.load(os.path.join(run_folder, '1'))
    spec = processing.phase(s.real + 1j * s.imag, 50.0, 0.0)          # spoil it
    p0, p1 = processing.auto_phase(spec.real, spec.imag)
    fixed = processing.phased(spec.real, spec.imag, p0, p1, pivot=0.0)
    assert np.corrcoef(fixed, s.real)[0, 1] > 0.99


# ------------------------------------------------------------------------------------------- Bruker 2D
def test_bruker_2d_tiles_and_axes(tmp_path):
    e, m, ppm2, ppm1, peaks = make_bruker_2d(str(tmp_path))
    s = nmrdata.load(e)
    assert s.kind == '2d' and s.nuclei == ('1H', '13C')
    assert s.data.shape == m.shape
    assert np.allclose(s.data, m.round(), atol=1)
    assert np.allclose(s.ppm2, ppm2) and np.allclose(s.ppm1, ppm1)
    it = workspace.make_item(s)
    found = it.pick_peaks(threshold=1e5)
    for x, y, a in peaks:
        assert any(abs(px - x) < 0.03 and abs(py - y) < 1.0 and np.sign(v) == np.sign(a) for px, py, v in found)


# ------------------------------------------------------------------------------------------- JCAMP / text
def _jcamp(tmp_path, body, name='s.jdx', npoints=None, first=10.0, last=0.0):
    head = (f'##TITLE= test\n##JCAMP-DX= 5.01\n##DATA TYPE= NMR SPECTRUM\n##.OBSERVE FREQUENCY= 400.13\n'
            f'##.OBSERVE NUCLEUS= ^1H\n##XUNITS= PPM\n##YUNITS= ARBITRARY UNITS\n##FIRSTX= {first}\n'
            f'##LASTX= {last}\n##NPOINTS= {npoints}\n##XFACTOR= 1\n##YFACTOR= 1\n##XYDATA= (X++(Y..Y))\n')
    p = tmp_path / name
    p.write_text(head + body + '\n##END=\n', encoding='latin-1')
    return str(p)


def test_jcamp_affn(tmp_path):
    y = [0, 1, 5, 20, 5, 1, 0, 0, 3, 0]
    body = '10.0 ' + ' '.join(map(str, y[:5])) + '\n5.0 ' + ' '.join(map(str, y[5:]))
    s = nmrdata.load(_jcamp(tmp_path, body, npoints=10, first=10.0, last=1.0))
    assert np.allclose(s.real, y) and s.ppm[0] == 10.0 and s.nucleus == '1H' and abs(s.sf - 400.13) < 1e-9


def test_jcamp_asdf_dif_dup():
    # SQZ / DIF / DUP: @ = 0, J = +1 (DIF), S = repeat once more (DUP 2), the next line starts with a check value
    vals, last_dif = nmrdata.decode_asdf_line('100@JJT')
    assert vals == [100, 0, 1, 2, 3, 4] and last_dif
    vals, _ = nmrdata.decode_asdf_line('1A2B3C4')
    assert vals == [1, 12, 23, 34]
    vals, _ = nmrdata.decode_asdf_line('1 j5k')
    assert vals == [1, -14, -16]                             # DIF: differences from the previous value


def test_jcamp_dif_lines_drop_check_value(tmp_path):
    y = [10, 11, 13, 16, 20, 25, 31]
    # DIF lines: the first gives 10 11 13 16; the second repeats 16 (the check value), then 20 25 31
    def dif(v):
        return '%' if v == 0 else ('JKLMNOPQR'[v - 1] if v > 0 else 'jklmnopqr'[-v - 1])
    l1 = '7A0' + ''.join(dif(b - a) for a, b in zip(y[:3], y[1:4]))
    l2 = '4A6' + ''.join(dif(b - a) for a, b in zip(y[3:6], y[4:7]))
    s = nmrdata.load(_jcamp(tmp_path, l1 + '\n' + l2, npoints=7, first=7.0, last=1.0))
    assert list(s.real) == y


def test_text_file(tmp_path):
    p = tmp_path / 'spec.csv'
    x = np.linspace(0, 10, 200)
    p.write_text('ppm,intensity\n' + '\n'.join(f'{a},{np.exp(-(a - 5) ** 2)}' for a in x))
    s = nmrdata.load(str(p))
    assert s.ppm[0] == 10 and s.real.size == 200


# ------------------------------------------------------------------------------------------- analysis
@pytest.mark.parametrize('js, name', [([], 's'), ([7.0], 'd'), ([7.0, 7.0], 't'), ([7.0] * 3, 'q'),
                                      ([16.0, 6.5], 'dd'), ([7.0, 7.0, 2.0], 'td'), ([8.0, 2.0, 2.0], 'dt')])
def test_fit_first_order(js, name):
    pat = processing._merge(processing._pattern(js), 0.2)
    hz = [p for p, _ in pat]; h = [w for _, w in pat]
    got = processing.fit_first_order(hz, h, res_hz=0.15)
    assert got is not None and got[0] == name
    assert sorted(got[1], reverse=True) == sorted({round(j, 1) for j in js}, reverse=True)


def test_multiplets_and_report(run_folder):
    it = workspace.make_item(nmrdata.load(os.path.join(run_folder, '1')))
    it.auto_multiplets(snr=10)
    found = {round(m['shift'], 2): m for m in it.multiplets}
    for ppm, js, nh in lines_1h():
        m = found.get(round(ppm, 2))
        assert m is not None, (ppm, sorted(found))
        assert m['name'] == {0: 's', 1: 'd', 2: 't', 3: 'q'}[len(js)] if len(set(js)) <= 1 else m['name'] == 'dd'
        assert all(abs(a - b) < 0.3 for a, b in zip(sorted(set(js), reverse=True), m['js']))
    # H counts follow from one known signal
    sing = found[7.5]
    it.set_nh(sing['area'], 1)
    for ppm, js, nh in lines_1h():
        assert abs(it.nh(found[round(ppm, 2)]['area']) - nh) < 0.1
    rep = it.report()
    assert rep.startswith('¹H NMR (500 MHz, CDCl3) δ 7.50 (s, 1H), 6.80 (d, J = 8.0 Hz, 2H)')
    assert '2.40 (dd, J = 16.0, 6.5 Hz, 1H)' in rep and '1.20 (q, J = 7.0 Hz, 3H)' in rep


def test_peaks_integrals_reference(run_folder):
    it = workspace.make_item(nmrdata.load(os.path.join(run_folder, '1')))
    it.set_reference(7.50, 7.60)                             # move everything by +0.1
    assert abs(it.ppm[0] - it.spec.ppm[0] - 0.1) < 1e-12
    it.auto_peaks(snr=20)
    assert any(abs(p - 7.60) < 0.002 for p, _ in it.peaks)
    it.add_integral(7.64, 7.56); it.add_integral(1.45, 1.15)
    a1, a2 = (g['area'] for g in it.integrals)
    assert abs(a2 / a1 - 3.0) < 0.1
    assert it.solvent_reference() == pytest.approx((7.36, 7.26), abs=0.002)


def test_solvent_shift_hdo_temperature():
    assert processing.solvent_shift('D2O', '1H') == 4.79
    assert processing.solvent_shift('D2O', '1H', 25.0) == pytest.approx(4.768, abs=0.002)
    assert processing.solvent_shift('dmso', '13C') == 39.52
    assert processing.solvent_shift('nothing', '1H') is None


def test_baseline_removes_roll(run_folder):
    it = workspace.make_item(nmrdata.load(os.path.join(run_folder, '1')))
    x = np.linspace(-1, 1, it.y.size)
    clean = it.y.copy()
    it.spec.real = it.spec.real + 300.0 * x ** 2 + 100.0 * x
    it.changed()
    it.apply_baseline('whittaker')
    quiet = (it.ppm > 8.5) & (it.ppm < 10)
    assert abs(np.mean(it.y[quiet])) < 5 * processing.noise_sd(clean)


def test_session_round_trip(run_folder, tmp_path):
    it = workspace.make_item(nmrdata.load(os.path.join(run_folder, '1')))
    it.set_reference(7.26, 7.30); it.auto_multiplets(); it.set_phase(3.0, 1.0)
    it2 = workspace.make_item(nmrdata.load(os.path.join(run_folder, '3')))
    it2.pick_peaks(threshold=1e5)
    path = str(tmp_path / 's.spn')
    workspace.save_session(path, [it, it2], [run_folder], dict(stack=True))
    folders, entries, extra = workspace.load_session(path)
    assert folders == [run_folder] and extra['stack'] is True
    a, b = entries[0][0], entries[1][0]
    assert a.ref_shift == pytest.approx(it.ref_shift) and a.ph0 == 3.0
    assert [m['shift'] for m in a.multiplets] == pytest.approx([m['shift'] for m in it.multiplets])
    assert len(b.peaks) == len(it2.peaks)


def test_shift_reference_moves_2d_axis(run_folder):
    it2 = workspace.make_item(nmrdata.load(os.path.join(run_folder, '3')))
    x0 = it2.ppm2[0]; y0 = it2.ppm1[0]
    workspace.shift_reference(it2, '1H', 0.05)
    assert it2.ppm2[0] == pytest.approx(x0 + 0.05) and it2.ppm1[0] == y0
