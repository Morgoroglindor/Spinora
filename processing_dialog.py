"""
processing_dialog.py - the full processing settings, as MestReNova's processing template and TopSpin's edp:

    ProcessingDialog1D(item, parent)    FID / window / transform / phase / baseline / display tabs for a 1D
    ProcessingDialog2D(item, parent)    acquisition mode, size, window and phase per dimension, F1 linear prediction,
                                        symmetrisation, for a 2D made here from its ser file

Both apply to the selected spectrum or to every shown one, and save / load templates (JSON in
%APPDATA%\\Spinora\\templates) so one set of settings can be reused on other data.
"""
import json
import os

from PyQt6 import QtCore, QtWidgets

import applog
import baseline as baseline_mod
import theme

TEMPLATE_DIR = os.path.join(applog.LOG_DIR, 'templates')
WINDOWS = [('em', 'Exponential'), ('gm', 'Gaussian (Lorentz-Gauss: LB < 0, GB)'), ('sine', 'Sine bell'),
           ('qsine', 'Squared sine bell'), ('traf', 'Traficante'), ('lg', 'Lorentz-to-Gauss'), ('hann', 'Hanning'),
           ('trap', 'Trapezoid'), ('none', 'None')]


def _dspin(lo, hi, val, step, dec, suffix=''):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi); s.setDecimals(dec); s.setSingleStep(step); s.setValue(val)
    if suffix:
        s.setSuffix(suffix)
    return s


def _ispin(lo, hi, val, suffix=''):
    s = QtWidgets.QSpinBox(); s.setRange(lo, hi); s.setValue(int(val))
    if suffix:
        s.setSuffix(suffix)
    return s


def _combo(items, current):
    c = QtWidgets.QComboBox()
    for k, t in items:
        c.addItem(t, k)
    i = c.findData(current)
    c.setCurrentIndex(max(i, 0))
    return c


def _sizes(current):
    return _combo([(1 << k, f'{1 << k:,}'.replace(',', ' ')) for k in range(8, 20)], int(current or 65536))


class _Base(QtWidgets.QDialog):
    applied = QtCore.pyqtSignal(dict, bool)                 # options, every shown spectrum
    kind = '1d'

    def __init__(self, title, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.lay = QtWidgets.QVBoxLayout(self)
        self.tabs = QtWidgets.QTabWidget()
        self.lay.addWidget(self.tabs, 1)
        bb = QtWidgets.QHBoxLayout()
        b_load = QtWidgets.QPushButton('Load template…'); b_load.clicked.connect(self.load_template)
        b_save = QtWidgets.QPushButton('Save template…'); b_save.clicked.connect(self.save_template)
        b_all = QtWidgets.QPushButton('Apply to all shown'); b_all.clicked.connect(lambda: self._apply(True))
        b_ok = QtWidgets.QPushButton('Apply'); b_ok.setProperty('pdaPrimary', True)
        b_ok.clicked.connect(lambda: self._apply(False))
        b_close = QtWidgets.QPushButton('Close'); b_close.clicked.connect(self.reject)
        for b in (b_load, b_save):
            bb.addWidget(b)
        bb.addStretch(1)
        for b in (b_all, b_ok, b_close):
            bb.addWidget(b)
        self.lay.addLayout(bb)
        theme.register_window(self)

    def page(self, title):
        w = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(w)
        f.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        self.tabs.addTab(w, title)
        return f

    def _apply(self, every):
        self.applied.emit(self.options(), every)

    def save_template(self):
        os.makedirs(TEMPLATE_DIR, exist_ok=True)
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save processing template',
                                                        os.path.join(TEMPLATE_DIR, f'{self.kind}_template.json'),
                                                        'Processing template (*.json)')
        if path:
            with open(path, 'w', encoding='utf-8') as fh:
                json.dump(dict(kind=self.kind, options=self.options()), fh, indent=1)

    def load_template(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Load processing template', TEMPLATE_DIR,
                                                        'Processing template (*.json)')
        if not path:
            return
        with open(path, encoding='utf-8') as fh:
            d = json.load(fh)
        if d.get('kind') != self.kind:
            QtWidgets.QMessageBox.warning(self, 'Template', f'That is a {d.get("kind")} template.')
            return
        self.set_options(d.get('options', {}))


class ProcessingDialog1D(_Base):
    kind = '1d'

    def __init__(self, item, parent=None):
        super().__init__(f'Processing – {item.name}', parent)
        p = dict(item.spec.proc)
        can_fid = item.can_reprocess
        # ---- FID
        f = self.page('FID')
        self.tdeff = _ispin(0, 1 << 20, p.get('tdeff', 0)); self.tdeff.setSpecialValueText('all')
        self.tdeff.setToolTip('Use only the first points of the FID (TopSpin TDeff; MestReNova truncation)')
        self.dc = QtWidgets.QCheckBox('Subtract the offset (mean of the last 10 %)'); self.dc.setChecked(bool(p.get('dc')))
        self.fcor = _dspin(0, 1, float(p.get('fcor', 0.5)), 0.1, 2)
        self.fcor.setToolTip('First point multiplied by this before the FT (0.5 avoids a baseline offset)')
        self.lpb = _ispin(0, 64, p.get('lp_back', 0), ' points')
        self.lpf = _dspin(0, 4, float(p.get('lp_fwd', 0) or 0), 0.5, 1, ' × TD')
        self.lpo = _ispin(4, 128, p.get('lp_order', 32))
        self.sup = QtWidgets.QCheckBox('Solvent signal suppression')
        self.sup.setChecked(p.get('suppress_ppm') is not None)
        self.supp = _dspin(-10, 30, float(p.get('suppress_ppm') or 4.79), 0.01, 3, ' ppm')
        self.supw = _dspin(5, 500, float(p.get('suppress_hz', 30)), 5, 0, ' Hz')
        for lab, w in (('Points used', self.tdeff), ('Drift correction', self.dc), ('First point factor', self.fcor),
                       ('Backward linear prediction', self.lpb), ('Forward linear prediction', self.lpf),
                       ('Prediction order', self.lpo), ('', self.sup), ('  at', self.supp), ('  width', self.supw)):
            f.addRow(lab, w)
        # ---- window
        f = self.page('Window')
        self.wdw = _combo(WINDOWS, p.get('window', 'em'))
        self.lb = _dspin(-50, 100, float(p.get('lb', 0.3) or 0), 0.1, 2, ' Hz')
        self.gb = _dspin(0, 1, float(p.get('gb', 0.1) or 0.1), 0.05, 2)
        self.ssb = _dspin(0, 10, float(p.get('ssb', 2) or 2), 1, 1)
        self.ssb.setToolTip('Sine bells: 1 or 0 = sine (starts at 0), 2 = cosine (90 degree shift), larger = in between')
        for lab, w in (('Function', self.wdw), ('LB', self.lb), ('GB (Gaussian fraction)', self.gb),
                       ('SSB (sine shift)', self.ssb)):
            f.addRow(lab, w)
        # ---- transform
        f = self.page('Transform')
        self.si = _sizes(p.get('si') or 65536)
        f.addRow('Size after FT (SI)', self.si)
        # ---- phase
        f = self.page('Phase')
        self.ph_auto = _combo([('keep', 'Keep the current phase'), ('auto', 'Automatic (APKM)'),
                               ('entropy', 'Automatic (minimum entropy)'), ('manual', 'These values:')], 'keep')
        self.ph0 = _dspin(-360, 360, float(p.get('ph0', 0)), 1, 2, '°')
        self.ph1 = _dspin(-4000, 4000, float(p.get('ph1', 0)), 1, 2, '°')
        for lab, w in (('Phase', self.ph_auto), ('PHC0', self.ph0), ('PHC1', self.ph1)):
            f.addRow(lab, w)
        # ---- baseline
        f = self.page('Baseline')
        self.bl = _combo([('keep', 'Keep as it is'), ('none', 'None')] +
                         [(k, baseline_mod.LABELS[k]) for k in baseline_mod.METHODS if k != 'multipoint'],
                         'keep')
        self.det = _combo([('either', 'Wavelet or abs (best)'), ('cwt', 'Wavelet (MestReNova)'),
                           ('abs', 'abs rule (TopSpin)')], item.bl_opts.get('detector', 'either'))
        self.blo = _ispin(0, 20, item.bl_opts.get('order') or 5)
        self.bls = _dspin(-2, 9, float(item.bl_opts.get('log_lambda') or 2.0), 0.5, 1)
        for lab, w in (('Method', self.bl), ('Baseline points', self.det), ('Order', self.blo), ('Stiffness', self.bls)):
            f.addRow(lab, w)
        # ---- display
        f = self.page('Display')
        po = item.post
        self.mode = _combo([('real', 'Real (absorption)'), ('magnitude', 'Magnitude'), ('power', 'Power')], po['mode'])
        self.smooth = _ispin(0, 101, po['smooth'], ' points'); self.smooth.setSpecialValueText('none')
        self.smooth.setToolTip('Savitzky-Golay smoothing over this many points')
        self.smo = _ispin(1, 6, po['smooth_order'])
        self.norm = _combo([('none', 'None'), ('largest', 'Largest peak ='), ('total', 'Total area ='),
                            ('region', 'Area of a range =')], po['normalize'])
        self.normv = _dspin(0.0001, 1e9, float(po['norm_value']), 1, 3)
        rng = po.get('norm_range') or (0.0, 0.0)
        self.nr1 = _dspin(-50, 300, float(rng[0]), 0.01, 3, ' ppm'); self.nr2 = _dspin(-50, 300, float(rng[1]), 0.01, 3, ' ppm')
        for lab, w in (('Show', self.mode), ('Smoothing', self.smooth), ('Smoothing order', self.smo),
                       ('Normalise', self.norm), ('to', self.normv), ('Range from', self.nr1), ('to ', self.nr2)):
            f.addRow(lab, w)
        if not can_fid:
            for i in range(3):
                self.tabs.setTabEnabled(i, False)
            self.tabs.setCurrentIndex(3)
        self.can_fid = can_fid

    def options(self):
        return dict(
            fid=dict(tdeff=self.tdeff.value(), dc=self.dc.isChecked(), fcor=self.fcor.value(), lp_back=self.lpb.value(),
                     lp_fwd=self.lpf.value(), lp_order=self.lpo.value(),
                     suppress_ppm=self.supp.value() if self.sup.isChecked() else None, suppress_hz=self.supw.value(),
                     window=self.wdw.currentData(), lb=self.lb.value(), gb=self.gb.value(), ssb=self.ssb.value(),
                     si=self.si.currentData()) if self.can_fid else None,
            phase=dict(how=self.ph_auto.currentData(), ph0=self.ph0.value(), ph1=self.ph1.value()),
            baseline=dict(method=self.bl.currentData(), detector=self.det.currentData(), order=self.blo.value(),
                          log_lambda=self.bls.value()),
            post=dict(mode=self.mode.currentData(), smooth=self.smooth.value(), smooth_order=self.smo.value(),
                      normalize=self.norm.currentData(), norm_value=self.normv.value(),
                      norm_range=(self.nr1.value(), self.nr2.value())))

    def set_options(self, o):
        fid = o.get('fid') or {}
        for w, k in ((self.tdeff, 'tdeff'), (self.lpb, 'lp_back'), (self.lpo, 'lp_order')):
            if k in fid:
                w.setValue(int(fid[k]))
        for w, k in ((self.fcor, 'fcor'), (self.lpf, 'lp_fwd'), (self.supw, 'suppress_hz'), (self.lb, 'lb'),
                     (self.gb, 'gb'), (self.ssb, 'ssb')):
            if k in fid and fid[k] is not None:
                w.setValue(float(fid[k]))
        if 'dc' in fid:
            self.dc.setChecked(bool(fid['dc']))
        if 'suppress_ppm' in fid:
            self.sup.setChecked(fid['suppress_ppm'] is not None)
            if fid['suppress_ppm'] is not None:
                self.supp.setValue(float(fid['suppress_ppm']))
        for c, k in ((self.wdw, 'window'), (self.si, 'si')):
            if k in fid:
                c.setCurrentIndex(max(0, c.findData(fid[k])))
        ph = o.get('phase') or {}
        self.ph_auto.setCurrentIndex(max(0, self.ph_auto.findData(ph.get('how', 'keep'))))
        self.ph0.setValue(float(ph.get('ph0', 0))); self.ph1.setValue(float(ph.get('ph1', 0)))
        bl = o.get('baseline') or {}
        self.bl.setCurrentIndex(max(0, self.bl.findData(bl.get('method', 'keep'))))
        self.det.setCurrentIndex(max(0, self.det.findData(bl.get('detector', 'either'))))
        self.blo.setValue(int(bl.get('order', 5))); self.bls.setValue(float(bl.get('log_lambda', 2.0)))
        po = o.get('post') or {}
        self.mode.setCurrentIndex(max(0, self.mode.findData(po.get('mode', 'real'))))
        self.smooth.setValue(int(po.get('smooth', 0))); self.smo.setValue(int(po.get('smooth_order', 2)))
        self.norm.setCurrentIndex(max(0, self.norm.findData(po.get('normalize', 'none'))))
        self.normv.setValue(float(po.get('norm_value', 100)))
        r = po.get('norm_range') or (0, 0)
        self.nr1.setValue(float(r[0])); self.nr2.setValue(float(r[1]))


def apply_1d(item, o):
    """Apply ProcessingDialog1D options to an Item1D."""
    if o.get('fid') and item.can_reprocess:
        fo = dict(o['fid'])
        ph = o.get('phase') or {}
        if ph.get('how') == 'manual':
            fo.update(ph0=ph['ph0'], ph1=ph['ph1'])
        else:                                               # keep the phase it has (file phase + extra phase)
            fo.update(ph0=item.spec.proc.get('ph0', 0) + item.ph0 - item.ph1 * item.pivot,
                      ph1=item.spec.proc.get('ph1', 0) + item.ph1)
        item.reprocess(fo)
    ph = o.get('phase') or {}
    if ph.get('how') in ('auto', 'entropy'):
        item.auto_phase(ph['how'])
    elif ph.get('how') == 'manual' and not (o.get('fid') and item.can_reprocess):
        item.set_phase(ph['ph0'] - item.spec.proc.get('ph0', 0), ph['ph1'] - item.spec.proc.get('ph1', 0), 0.0)
    bl = o.get('baseline') or {}
    if bl.get('method') not in (None, 'keep'):
        item.apply_baseline(bl['method'], detector=bl.get('detector', 'either'),
                            order=bl.get('order') if bl['method'] in ('poly', 'bernstein') else None,
                            log_lambda=bl.get('log_lambda'))
    if o.get('post'):
        item.post.update(o['post'])
        item.changed()
        item.refresh_areas()


class ProcessingDialog2D(_Base):
    kind = '2d'

    def __init__(self, item, parent=None):
        super().__init__(f'2D processing – {item.name}', parent)
        p = dict(item.spec.proc or {})
        f = self.page('Acquisition')
        self.mode = _combo([('qf', 'QF (magnitude)'), ('states', 'States'), ('states-tppi', 'States-TPPI'),
                            ('echo-antiecho', 'Echo-antiecho'), ('tppi', 'TPPI')], p.get('mode', 'states-tppi'))
        self.mag = _combo([(None, 'By experiment'), (False, 'Phase sensitive'), (True, 'Magnitude')],
                          p.get('magnitude_choice'))
        self.sym = QtWidgets.QCheckBox('Symmetrise (homonuclear, equal axes)')
        self.sym.setChecked(bool(p.get('symmetrize')))
        for lab, w in (('F1 acquisition mode', self.mode), ('Spectrum', self.mag), ('', self.sym)):
            f.addRow(lab, w)
        self.dims = {}
        for d, name in (('2', 'F2 (direct)'), ('1', 'F1 (indirect)')):
            f = self.page(name)
            w = dict(si=_sizes(p.get('si' + d, 1024)), wdw=_combo(WINDOWS, p.get('wdw' + d, 'qsine')),
                     lb=_dspin(-50, 100, float(p.get('lb' + d, 0) or 0), 0.1, 2, ' Hz'),
                     gb=_dspin(0, 1, float(p.get('gb' + d, 0) or 0), 0.05, 2),
                     ssb=_dspin(0, 10, float(p.get('ssb' + d, 2) or 0), 1, 1),
                     auto=QtWidgets.QCheckBox('Automatic phase'),
                     ph0=_dspin(-360, 360, float(p.get('ph0_' + d) or 0), 1, 2, '°'),
                     ph1=_dspin(-4000, 4000, float(p.get('ph1_' + d) or 0), 1, 2, '°'))
            w['auto'].setChecked(p.get('ph0_' + d) is None)
            rows = [('Size (SI)', 'si'), ('Window', 'wdw'), ('LB', 'lb'), ('GB', 'gb'), ('SSB', 'ssb'), ('', 'auto'),
                    ('PHC0', 'ph0'), ('PHC1', 'ph1')]
            if d == '1':
                w['lp'] = _ispin(0, 8192, p.get('lp1', 0), ' points'); w['lp'].setSpecialValueText('none')
                w['lpo'] = _ispin(4, 128, p.get('lp_order1', 32))
                rows += [('Linear prediction to', 'lp'), ('Prediction order', 'lpo')]
            for lab, k in rows:
                f.addRow(lab, w[k])
            self.dims[d] = w

    def options(self):
        o = dict(mode=self.mode.currentData(), magnitude=self.mag.currentData(), symmetrize=self.sym.isChecked(),
                 auto_phase=True)
        for d, w in self.dims.items():
            o.update({'si' + d: w['si'].currentData(), 'wdw' + d: w['wdw'].currentData(), 'lb' + d: w['lb'].value(),
                      'gb' + d: w['gb'].value(), 'ssb' + d: w['ssb'].value(),
                      'ph0_' + d: None if w['auto'].isChecked() else w['ph0'].value(),
                      'ph1_' + d: None if w['auto'].isChecked() else w['ph1'].value()})
        o['lp1'] = self.dims['1']['lp'].value()
        o['lp_order1'] = self.dims['1']['lpo'].value()
        return o

    def set_options(self, o):
        self.mode.setCurrentIndex(max(0, self.mode.findData(o.get('mode'))))
        self.mag.setCurrentIndex(max(0, self.mag.findData(o.get('magnitude'))))
        self.sym.setChecked(bool(o.get('symmetrize')))
        for d, w in self.dims.items():
            w['si'].setCurrentIndex(max(0, w['si'].findData(o.get('si' + d))))
            w['wdw'].setCurrentIndex(max(0, w['wdw'].findData(o.get('wdw' + d))))
            for k in ('lb', 'gb', 'ssb'):
                if o.get(k + d) is not None:
                    w[k].setValue(float(o[k + d]))
            w['auto'].setChecked(o.get('ph0_' + d) is None)
            if o.get('ph0_' + d) is not None:
                w['ph0'].setValue(float(o['ph0_' + d])); w['ph1'].setValue(float(o.get('ph1_' + d) or 0))
        if 'lp1' in o:
            self.dims['1']['lp'].setValue(int(o['lp1'] or 0))
