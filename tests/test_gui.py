"""The window, offscreen: opening a run, showing, tools, 2D page, export, session."""
import os
import sys

import pytest
from PyQt6 import QtCore, QtWidgets

import theme


@pytest.fixture(scope='module')
def app():
    a = QtWidgets.QApplication.instance() or theme.make_app(['test'], 'Spinora')
    yield a


@pytest.fixture
def win(app, monkeypatch):
    import spinora
    errors = []
    monkeypatch.setattr(sys, 'excepthook', lambda *a: errors.append(a))
    for name in ('information', 'warning', 'critical'):
        monkeypatch.setattr(QtWidgets.QMessageBox, name, lambda *a, **k: errors.append(('box', a)))
    w = spinora.MainWindow()
    w.resize(1400, 900)
    w.show()
    w._errors = errors
    yield w
    w.close()
    assert not [e for e in errors if e[0] != 'box'], errors


def test_open_run_shows_first_1d(win, run_folder, app):
    win.open_paths([run_folder])
    app.processEvents()
    nodes = win._nodes()
    assert len(nodes) == 3
    shown = win.shown_1d()
    assert len(shown) == 1 and shown[0].spec.info['expno'] == '1'
    assert win.active is shown[0]
    assert nodes[0].checkState(0) == QtCore.Qt.CheckState.Checked


def test_tick_second_1d_and_stack(win, run_folder, app):
    win.open_paths([run_folder])
    win.show_paths([os.path.join(run_folder, '2')])
    assert len(win.shown_1d()) == 2
    win.a_stack.setChecked(True)
    app.processEvents()
    assert win.cb_stack.isChecked() and win.tb_stack.isChecked()
    lines = win.canvas.ax.get_lines()
    assert len([l for l in lines if l.get_label().startswith(('1', '2'))]) == 2


def test_tools_fill_tables_and_report(win, run_folder, app):
    win.open_paths([run_folder])
    win.do_solvent_ref()
    win.do_auto_multiplets()
    app.processEvents()
    assert win.t_mult.rowCount() == 5
    assert win.report.toPlainText().startswith('¹H NMR (500 MHz, CDCl3)')
    win.do_pick()
    assert win.t_peaks.rowCount() > 5
    # editing an H count renormalises the rest
    win.t_mult.item(0, 3).setText('2')
    it = win.active
    assert abs(it.nh(it.multiplets[0]['area']) - 2.0) < 1e-6
    win.copy_report()
    assert QtWidgets.QApplication.clipboard().text() == it.report()


def test_mouse_modes(win, run_folder, app):
    win.open_paths([run_folder])
    it = win.active
    win.set_mode('peak')
    assert win._click(0, 6.80 + 0.004, 0)
    assert any(abs(p - 6.80) < 0.02 for p, _ in it.peaks)
    win.set_mode('integral')

    class E:                                                # a minimal matplotlib mouse event
        def __init__(self, x, px, button=1):
            self.xdata, self.x, self.button = x, px, button
    assert win._grab(0, E(3.75, 100))
    win._drag_move(E(3.55, 160))
    win._release(0, E(3.55, 160))
    assert len(it.integrals) == 1 and it.integrals[0]['area'] > 0
    win.set_mode('phase')
    win._click(0, 5.0, 0)
    assert 0 < it.pivot < 1
    win.sp_ph0.setValue(10.0)
    assert it.ph0 == 10.0
    win.do_reset_phase()
    assert it.ph0 == 0.0


def test_reprocess_from_fid(win, run_folder, app):
    win.open_paths([run_folder])
    it = win.active
    win.sp_lb.setValue(2.0)
    win.cmb_zf.setCurrentIndex(0)
    win.do_reprocess_now()
    assert it.spec.proc['source'] == 'fid' and it.spec.proc['lb'] == 2.0
    assert it.spec.real.size == 32768


def test_reference_whole_run(win, run_folder, app, monkeypatch):
    win.open_paths([run_folder])
    win.show_paths([os.path.join(run_folder, '3')])          # the 2D
    it1 = win.items[os.path.join(run_folder, '1')]
    it2 = win.items[os.path.join(run_folder, '3')]
    monkeypatch.setattr(QtWidgets.QInputDialog, 'getDouble', lambda *a, **k: (7.60, True))
    win.active = it1
    win._ask_reference(7.50)
    assert abs(it1.ref_shift - 0.10) < 1e-9
    assert abs(it2.ref_shift[0] - 0.10) < 1e-9 and it2.ref_shift[1] == 0.0
    # a spectrum of the run opened afterwards gets it too
    it3 = win.load(os.path.join(run_folder, '2'))
    assert abs(it3.ref_shift - 0.10) < 1e-9


def test_2d_page(win, run_folder, app):
    win.open_paths([run_folder])
    win.show_paths([os.path.join(run_folder, '3')])
    app.processEvents()
    assert win.pages.currentIndex() == 1
    v = win.view2d
    assert v.item is not None and v.item.spec.nuclei == ('1H', '13C')
    assert v.cmb_left.currentData() == 'sky'                  # no 13C 1D opened: the skyline projection
    assert v.cmb_top.currentText().endswith('1')              # the 1H of the run on top
    base = v.item.base
    v.b_up.click()
    assert abs(v.item.base - base * 1.25) < 1e-6
    v.item.base = 1e5
    v.pick()
    assert v.table.rowCount() >= 3
    v.table.selectRow(0)
    assert v.canvas.view is not None
    assert 'F2 1H (ppm)' in v.peaks_csv()


def test_export_and_session(win, run_folder, app, tmp_path, monkeypatch):
    win.open_paths([run_folder])
    win.do_auto_multiplets()
    png = str(tmp_path / 'fig.png')
    win.save_figure(win.canvas, png, win.draw)
    assert os.path.getsize(png) > 10000
    svg = str(tmp_path / 'fig.svg')
    theme.set('dark')
    try:
        win.save_figure(win.canvas, svg, win.draw)
    finally:
        theme.set('light')
    path = str(tmp_path / 'one.spn')
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getSaveFileName', lambda *a, **k: (path, ''))
    win.save_session(as_=True)
    n = len(win.active.multiplets)
    win.close_all()
    assert not win.items
    win.open_session(path)
    assert win.active is not None and len(win.active.multiplets) == n
    assert len(win._nodes()) == 3


def test_theme_switch_redraws(win, run_folder, app):
    win.open_paths([run_folder])
    theme.apply(app, 'dark')
    try:
        app.processEvents()
    finally:
        theme.apply(app, 'light')


def test_open_jcamp_file(win, tmp_path, app):
    y = ' '.join(str(v) for v in [0, 1, 5, 20, 5, 1, 0, 0, 3, 0])
    p = tmp_path / 'x.jdx'
    p.write_text('##TITLE= t\n##JCAMP-DX= 5.01\n##DATA TYPE= NMR SPECTRUM\n##.OBSERVE FREQUENCY= 400\n'
                 '##.OBSERVE NUCLEUS= ^13C\n##XUNITS= PPM\n##FIRSTX= 200\n##LASTX= 0\n##NPOINTS= 10\n'
                 f'##XYDATA= (X++(Y..Y))\n200 {y}\n##END=\n')
    win.open_paths([str(p)])
    assert win.active is not None and win.active.nucleus == '13C'


def test_phase_methods_from_the_panel(win, run_folder, app):
    win.open_paths([run_folder])
    it = win.active
    ref = it.y.copy()
    for k in range(win.cmb_phm.count()):
        win.cmb_phm.setCurrentIndex(k)
        it.set_phase(70.0, 0.0)                              # spoil it
        win.do_auto_phase()
        if win.cmb_phm.currentData() == 'auto':
            import numpy as np
            assert np.corrcoef(it.y, ref)[0, 1] > 0.99
    win.cb_ph0only.setChecked(True)
    win.do_auto_phase()
    assert it.ph1 == 0.0


def test_baseline_panel_preview_and_multipoint(win, run_folder, app):
    import numpy as np
    win.open_paths([run_folder])
    it = win.active
    for k in range(win.cmb_bl.count()):
        win.cmb_bl.setCurrentIndex(k)
        win.cb_blprev.setChecked(True)
        app.processEvents()
        win.do_baseline(None)
        assert it.bl_method == win.cmb_bl.currentData()
        assert np.isfinite(it.y).all()
    win.do_baseline('none')
    assert it._bl is None
    win.do_auto_blpoints()
    assert it.bl_opts['points'] and win.cmb_bl.currentData() == 'multipoint'
    n = len(it.bl_opts['points'])
    win.set_mode('blpoints')
    assert win.b_mp.isChecked() and win.mode == 'blpoints'
    win._click(0, 9.0, 0)
    assert len(it.bl_opts['points']) == n + 1
    win._context(0, 9.0, 0)
    assert len(it.bl_opts['points']) == n
    win.set_mode('zoom')
    assert not win.b_mp.isChecked()


def test_line_shape_correction(win, run_folder, app, tmp_path, monkeypatch):
    import numpy as np
    win.open_paths([run_folder])
    it = win.active
    win.cmb_rdref.setCurrentIndex(win.cmb_rdref.findData('other'))
    win.sec_rd.btn.setChecked(True)

    class E:
        def __init__(self, x, px, button=1):
            self.xdata, self.x, self.button = x, px, button
    win.set_mode('rdregion')
    assert win._grab(0, E(7.55, 100))
    win._release(0, E(7.45, 200))
    assert win.rd_region is not None and win.mode == 'zoom'
    before = it.y.copy()
    win.do_refdecon()
    assert it.rd is not None and np.isfinite(it.y).all()
    assert 'Before' in win.lbl_shape.text()
    path = str(tmp_path / 'rd.spn')
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getSaveFileName', lambda *a, **k: (path, ''))
    win.save_session(as_=True)
    win.close_all()
    win.open_session(path)
    it2 = win.active
    assert it2.rd is not None and it2.rd['reference'] == 'other'
    win.do_undo_refdecon()
    assert it2.rd is None
    assert np.allclose(it2.y, before)


def test_fid_options_and_line_fitting(win, run_folder, app, tmp_path, monkeypatch):
    import numpy as np
    win.open_paths([run_folder])
    it = win.active
    win.cb_dc.setChecked(True); win.sp_lpb.setValue(4); win.cmb_lpf.setCurrentIndex(2)
    win.cb_sup.setChecked(True); win.sp_supp.setValue(7.26)
    for k in range(win.cmb_win.count()):
        win.cmb_win.setCurrentIndex(k)
        win.do_reprocess_now()
        assert np.isfinite(it.y).all()
    p = it.spec.proc
    assert p['dc'] and p['lp_back'] == 4 and p['lp_fwd'] == 1.0 and p['suppress_ppm'] is not None
    win.cmb_win.setCurrentIndex(0); win.cb_sup.setChecked(False); win.cmb_lpf.setCurrentIndex(0)
    win.do_reprocess_now()
    win.do_fit_lines()
    assert it.fits and win.t_fit.rowCount() >= 7
    lines = [ln['ppm'] for f in it.fits for ln in f['lines']]
    assert any(abs(x - 7.50) < 0.002 for x in lines)
    win.cb_fitmult.setChecked(True)
    win.do_auto_multiplets()
    names = {round(m['shift'], 2): m['name'] for m in it.multiplets}
    assert names.get(2.4) == 'dd' and names.get(1.2) == 'q'
    path = str(tmp_path / 'f.spn')
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getSaveFileName', lambda *a, **k: (path, ''))
    win.save_session(as_=True)
    n = len(lines)
    win.close_all(); win.open_session(path)
    assert sum(len(f['lines']) for f in win.active.fits) == n


def test_unified_quant_series_and_all_shown(win, run_folder, app, monkeypatch):
    win.open_paths([run_folder])
    h = win.active
    monkeypatch.setattr(QtWidgets.QInputDialog, 'getDouble', lambda *a, **k: (7.60, True))
    win._ask_reference(7.50)
    win.show_paths([os.path.join(run_folder, '3')])
    hsqc = win.items[os.path.join(run_folder, '3')]
    win.pages.setCurrentIndex(0); win.active = h
    win.do_unified_ref()
    assert hsqc.ref_shift[1] != 0.0
    assert os.path.dirname(h.spec.path) in win.run_xi
    # all shown
    win.show_paths([os.path.join(run_folder, '2')])
    win.active = h
    win.do_auto_phase(every=True)
    win.do_baseline('whittaker', every=True)
    assert all(x.bl_method == 'whittaker' for x in win.shown_1d())
    # qNMR
    h.auto_multiplets()
    win.set_quant(h, 0, 1, 5.0)
    assert win.t_mult.item(0, 6).text() not in ('', None)
    # series needs three spectra: with two it explains
    win.do_series()
    assert win._errors and win._errors[-1][0] == 'box'


def test_processing_dialogs(win, run_folder, app, tmp_path, monkeypatch):
    win.open_paths([run_folder])
    it = win.active
    win.show_processing_dialog()
    dlg = win._proc_dialog
    dlg.wdw.setCurrentIndex(dlg.wdw.findData('gm')); dlg.lb.setValue(-0.5); dlg.gb.setValue(0.3)
    dlg.si.setCurrentIndex(dlg.si.findData(32768))
    dlg.ph_auto.setCurrentIndex(dlg.ph_auto.findData('auto'))
    dlg.bl.setCurrentIndex(dlg.bl.findData('whittaker'))
    dlg.smooth.setValue(5)
    dlg.norm.setCurrentIndex(dlg.norm.findData('largest')); dlg.normv.setValue(100)
    dlg._apply(False)
    assert it.spec.proc['window'] == 'gm' and it.spec.real.size == 32768
    assert abs(it.y.max() - 100) < 1e-6 and it.bl_method == 'whittaker'
    path = str(tmp_path / 't.json')
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getSaveFileName', lambda *a, **k: (path, ''))
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getOpenFileName', lambda *a, **k: (path, ''))
    dlg.save_template()
    dlg.wdw.setCurrentIndex(0)
    dlg.load_template()
    assert dlg.wdw.currentData() == 'gm'
    dlg.close()
    win.show_paths([os.path.join(run_folder, '3')])         # a 2rr without its ser: the dialog explains
    win.show_processing_dialog()
    assert win._errors[-1][0] == 'box'


def test_appearance(win, run_folder, app):
    import appearance
    win.open_paths([run_folder])
    win.do_auto_multiplets(); win.do_pick(); win.do_auto_integrals()
    win.show_appearance()
    dlg = win._appearance_dialog
    dlg.w['line_width'].setValue(2.0)
    dlg.w['peak_label_size'].setValue(11)
    dlg.w['spectrum_colour'].value = '#123456'; dlg.w['spectrum_colour'].changed.emit()
    dlg.w['grid'].setChecked(True)
    dlg.w['font_family'].setCurrentFont(__import__('PyQt6.QtGui', fromlist=['QFont']).QFont('Arial'))
    dlg.cb_deffont.setChecked(False)
    app.processEvents()
    assert appearance.LOOK['line_width'] == 2.0 and appearance.LOOK['font_family'] == 'Arial'
    line = win.canvas.ax.get_lines()[0]
    assert line.get_color().lower() == '#123456' and abs(line.get_linewidth() - 2.0) < 1e-9
    dlg.defaults()
    assert appearance.LOOK == appearance.DEFAULTS


ETHYL_ACETATE = dict(format='structure-editor', version=2, style={}, atoms=[
    dict(id=1, x=0.0, y=0.0, el='C'), dict(id=2, x=0.87, y=-0.5, el='C'), dict(id=3, x=0.87, y=-1.5, el='O'),
    dict(id=4, x=1.73, y=0.0, el='O'), dict(id=5, x=2.6, y=-0.5, el='C'), dict(id=6, x=3.46, y=0.0, el='C')],
    bonds=[dict(id=1, a=1, b=2, order=1), dict(id=2, a=2, b=3, order=2), dict(id=3, a=2, b=4, order=1),
           dict(id=4, a=4, b=5, order=1), dict(id=5, a=5, b=6, order=1)])


def test_structure_paste_assign_renumber_and_kekulex_round_trip(win, run_folder, app, monkeypatch, tmp_path):
    import json
    import sys
    from PyQt6 import QtCore
    import molecule
    win.open_paths([run_folder])
    it = win.active
    it.auto_multiplets()
    md = QtCore.QMimeData()
    md.setData(molecule.KEKULEX_MIME, json.dumps(ETHYL_ACETATE).encode())
    QtWidgets.QApplication.clipboard().setMimeData(md)
    win.paste_structure()
    assert it.mol is not None and it.mol.formula() == 'C4H8O2'
    assert sorted(it.mol.numbers.values()) == [1, 2, 3, 4, 5, 6]
    app.processEvents()
    assert win._mol_ax is not None
    # assign: atom 5 (CH2, id 5) -> the quartet at 1.20 ... any multiplet will do
    win.set_mode('assign')
    win._sel_atom = 5
    m = it.multiplets[0]
    win._click(0, m['shift'], 0)
    assert it.assignment_label('m', m['shift']) == 'H-5'
    assert 'H-5' in it.report() and win.t_mult.item(0, 7).text() == 'H-5'
    # renumber atom 5 -> 1: the atom that had 1 gets 5, the assignment follows atom id 5
    it.renumber_atom(5, 1)
    assert it.mol.number_of(5) == 1 and it.mol.number_of(1) == 5
    assert it.assignment_label('m', m['shift']) == 'H-1'
    # "Kekulex": a stand-in that adds a methyl to atom 6 and saves
    script = tmp_path / 'fake_kekulex.py'
    script.write_text('import json, sys\n'
                      'p = sys.argv[1]\n'
                      'd = json.load(open(p))\n'
                      'd["atoms"].append(dict(id=7, x=4.3, y=-0.5, el="C"))\n'
                      'd["bonds"].append(dict(id=6, a=6, b=7, order=1))\n'
                      'json.dump(d, open(p, "w"))\n')
    monkeypatch.setattr(win, 'kekulex_exe', lambda: [sys.executable, str(script)])
    win.edit_in_kekulex()
    assert win._kek_proc.waitForFinished(20000)
    for _ in range(20):
        app.processEvents()
    assert it.mol.formula() == 'C5H10O2'
    assert it.mol.number_of(5) == 1 and it.mol.number_of(7) == 7       # kept, and the new atom numbered next
    assert it.assignment_label('m', m['shift']) == 'H-1'
