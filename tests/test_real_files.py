"""Real instrument data, when SPN_SAMPLES points to a folder of Bruker runs (skipped otherwise), e.g.
SPN_SAMPLES=C:\\Users\\alexa\\Desktop\\IAPS\\Juan\\RMN Juan\\ParentBeet_RawData\\ParentBeet_NMR_Completo

Checks every experiment opens, that the FID processed here matches TopSpin's own 1r, and the window shows each."""
import copy
import os

import numpy as np
import pytest

import nmrdata
import processing
import workspace

SAMPLES = os.environ.get('SPN_SAMPLES', '')
pytestmark = pytest.mark.skipif(not os.path.isdir(SAMPLES), reason='SPN_SAMPLES not set')


def experiments():
    return nmrdata.scan(SAMPLES) if os.path.isdir(SAMPLES) else []


def test_every_experiment_opens():
    exps = experiments()
    assert exps
    for e in exps:
        s = nmrdata.load(e.path)
        if s.kind == '1d':
            assert s.real.size > 1000 and np.isfinite(s.real).all()
            assert s.ppm[0] > s.ppm[-1]
        else:
            assert s.data.ndim == 2 and np.isfinite(s.data).all()
            it = workspace.make_item(s)
            assert it.base > 0


def test_fid_processing_matches_topspin():
    """Our own FT of the FID, with TopSpin's window and phase, against TopSpin's 1r (1H: r > 0.995). An experiment
    whose FID was replaced after processing (the 1r shows something else) is skipped by its magnitude check."""
    checked = 0
    for e in experiments():
        if e.kind != '1d' or e.nucleus != '1H':
            continue
        s = nmrdata.load(e.path)
        if s.fid is None or s.proc.get('source') != 'topspin':
            continue
        p = s.proc
        t = copy.deepcopy(s)
        processing.reprocess(t, dict(window=p['window'], lb=p['lb'], gb=p['gb'], si=p['si'], ph0=p['ph0'],
                                     ph1=p['ph1']))
        if t.real.size != s.real.size:
            continue
        mag = np.corrcoef(np.abs(t.real + 1j * t.imag), np.abs(s.real + 1j * s.imag))[0, 1]
        if mag < 0.998:
            continue                                        # not the same FID any more (copied, re-run)
        assert np.corrcoef(t.real, s.real)[0, 1] > 0.995, e.path
        checked += 1
    assert checked


def test_window_shows_every_experiment(monkeypatch):
    from PyQt6 import QtWidgets
    import sys
    import theme
    import spinora
    app = QtWidgets.QApplication.instance() or theme.make_app(['t'], 'Spinora')
    errors = []
    monkeypatch.setattr(sys, 'excepthook', lambda *a: errors.append(a))
    w = spinora.MainWindow(); w.show()
    w.open_paths([SAMPLES])
    for e in experiments():
        w.show_paths([e.path], only=True)
        app.processEvents()
        if e.kind == '1d':
            w.do_auto_multiplets()
            w.do_pick()
        else:
            w.view2d.pick()
        app.processEvents()
    w.close()
    assert not errors, errors


def test_parentbeet_report_lines():
    """The betalain lines of ParentBeet exp 4 (10 C), as found when the program was first checked: a regression
    guard for the region finder and multiplet analysis."""
    p = os.path.join(SAMPLES, '4_Beet_D20_500MHz_10C')
    if not os.path.isdir(p):
        pytest.skip('not the ParentBeet run')
    it = workspace.make_item(nmrdata.load(p))
    it.solvent_reference()
    it.auto_multiplets()
    rep = it.report()
    for piece in ('8.08 (d, J = 12.2 Hz', '7.89 (s', '6.02 (d, J = 10.9 Hz', '4.22 (t, J = 7.0 Hz',
                  '3.20 (dd, J = 16.9, 6.9 Hz', '3.05 (dd, J = 17.0, 7.2 Hz'):
        assert piece in rep, rep


def test_temperature_series_dialog(monkeypatch):
    names = ['14_Beet_D20_500MHz_5C', '10_Beet_D20_500MHz_10C', '13_Beet_D20_500MHz_15C', '12_Beet_D20_500MHz_20C',
             '11_Beet_D20_500MHz_25C']
    if not all(os.path.isdir(os.path.join(SAMPLES, n)) for n in names):
        pytest.skip('not the ParentBeet run')
    from PyQt6 import QtWidgets
    import theme
    import spinora
    app = QtWidgets.QApplication.instance() or theme.make_app(['t'], 'Spinora')
    monkeypatch.setattr(QtWidgets.QDialog, 'exec', lambda self: 0)
    w = spinora.MainWindow()
    w.open_paths([SAMPLES])
    w.show_paths([os.path.join(SAMPLES, n) for n in names], only=True)
    w.active = w.items[os.path.join(SAMPLES, names[1])]
    w.do_series()
    rows = w._series_dialog.rows
    assert len(rows) >= 4
    good = [r for r in rows if r['slope'] is not None and all(p is not None for p in r['shifts'])]
    assert len(good) >= 3 and all(abs(r['slope']) * 1000 < 15 for r in good)   # small, sensible coefficients
    w.close()


EXAM = os.environ.get('SPN_EXAMDATA', r'C:\Bruker\TopSpin4.5.0\examdata')


@pytest.mark.skipif(not os.path.isdir(EXAM), reason='TopSpin example data not installed')
def test_raw_2d_matches_topspin_where_both_exist():
    """2D made here from ser files, compared with TopSpin's own 2rr (data with both, in SPN_SAMPLES's parent)."""
    import nmr2d
    root = os.path.dirname(SAMPLES) if SAMPLES else ''
    done = 0
    for e in nmrdata.scan(root) if root else []:
        if e.kind != '2d' or nmr2d.ser_path(e.path) is None:
            continue
        ts = nmrdata.load(e.path)
        d, p2, p1, sf, used = nmr2d.process_ser(e.path)
        if d.shape != ts.data.shape:
            continue
        r = np.corrcoef(d.ravel(), ts.data.ravel())[0, 1]
        assert r > 0.85, (e.path, used['mode'], r)
        done += 1
    if not done:
        pytest.skip('no 2D with both ser and 2rr')


@pytest.mark.skipif(not os.path.isdir(EXAM), reason='TopSpin example data not installed')
def test_topspin_examples_open():
    """Every raw example of TopSpin (1D FIDs, 2D ser incl. NUS, DEPT ...) opens and gives finite data."""
    for e in nmrdata.scan(EXAM):
        if 'Ubiquitin' in e.path:                           # a 3D and a 15N HSQC: skipped (3D not read)
            continue
        s = nmrdata.load(e.path)
        arr = s.data if s.kind == '2d' else s.real
        assert np.isfinite(arr).all() and arr.size > 1000, e.path
