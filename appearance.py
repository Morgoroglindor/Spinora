"""
appearance.py - how spectra are drawn: fonts, colours, line widths and what is shown (View > Appearance), kept
between sessions in the settings, and saved with a session.

    LOOK            the current settings (a dict; DEFAULTS for the keys)
    load() / save() from / to the settings
    AppearanceDialog(parent, on_change)
"""
import json

from PyQt6 import QtCore, QtGui, QtWidgets

import theme

DEFAULTS = dict(
    font_family='', axis_size=10.0, tick_size=9.0, title=True, title_size=8.5,
    line_width=0.8, spectrum_colour='', palette='default',
    peak_label_size=7.5, peak_label_colour='', peak_digits=0,
    integral_colour='', integral_label_size=7.5, integral_curve=True, integral_values=True,
    multiplet_colour='', multiplet_label_size=7.0, multiplet_labels=True,
    show_y_axis=False, grid=False, minor_ticks=True, frame='bottom',
    contour_pos='#1F4E9A', contour_neg='#C0392B', contour_width=0.6,
    background='white')
LOOK = dict(DEFAULTS)
PALETTES = {
    'default': ['#1F4E9A', '#C0392B', '#1F8A4C', '#6A3FA0', '#D35400', '#00838F', '#7F6000', '#AD1457', '#455A64'],
    'black': ['#000000', '#444444', '#888888', '#222222', '#666666'],
    'colour-blind (Okabe-Ito)': ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9', '#F0E442',
                                 '#000000'],
    'Mnova-like': ['#0000C0', '#C00000', '#008000', '#800080', '#FF8000', '#008080'],
}


def load():
    raw = theme.settings().value('appearance', '')
    LOOK.clear(); LOOK.update(DEFAULTS)
    if raw:
        try:
            d = json.loads(raw)
            if not d.get('bg2'):                            # saved before white became the default
                d.pop('background', None)
            LOOK.update({k: v for k, v in d.items() if k in DEFAULTS})
        except (ValueError, TypeError, AttributeError):
            pass
    _apply_background()
    return LOOK


def _apply_background():
    theme.plot_white = LOOK.get('background', 'white') == 'white'
    theme.set(theme.T.get('name', 'light'))


def save():
    theme.settings().setValue('appearance', json.dumps(dict(LOOK, bg2=True)))
    _apply_background()


def colour(key, fallback):
    """LOOK[key] or, when empty, the theme's colour."""
    return LOOK.get(key) or fallback


def palette():
    return PALETTES.get(LOOK.get('palette'), PALETTES['default'])


def font_kw(size_key):
    kw = dict(fontsize=float(LOOK[size_key]))
    if LOOK.get('font_family'):
        kw['fontfamily'] = LOOK['font_family']
    return kw


class _ColourButton(QtWidgets.QPushButton):
    changed = QtCore.pyqtSignal()

    def __init__(self, value, allow_auto=True):
        super().__init__()
        self.value = value
        self.allow_auto = allow_auto
        self.clicked.connect(self.pick)
        self.setFixedWidth(110)
        self.refresh()

    def refresh(self):
        if self.value:
            self.setText(self.value)
            self.setStyleSheet(f'QPushButton {{ background: {self.value}; color: white; }}')
        else:
            self.setText('theme')
            self.setStyleSheet('')

    def pick(self):
        menu_auto = self.allow_auto
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(self.value or '#000000'), self, 'Colour')
        if c.isValid():
            self.value = c.name()
        elif menu_auto:
            return
        self.refresh()
        self.changed.emit()

    def reset(self):
        self.value = ''
        self.refresh()
        self.changed.emit()


class AppearanceDialog(QtWidgets.QDialog):
    def __init__(self, parent=None, on_change=None):
        super().__init__(parent)
        self.setWindowTitle('Appearance')
        self.on_change = on_change
        lay = QtWidgets.QVBoxLayout(self)
        tabs = QtWidgets.QTabWidget(); lay.addWidget(tabs)
        self.w = {}

        def page(title):
            p = QtWidgets.QWidget(); f = QtWidgets.QFormLayout(p); tabs.addTab(p, title); return f

        f = page('Text')
        fam = QtWidgets.QFontComboBox()
        if LOOK['font_family']:
            fam.setCurrentFont(QtGui.QFont(LOOK['font_family']))
        self.cb_deffont = QtWidgets.QCheckBox('Program default font'); self.cb_deffont.setChecked(not LOOK['font_family'])
        f.addRow('Font', fam); f.addRow('', self.cb_deffont)
        self.w['font_family'] = fam
        for k, lab in (('axis_size', 'Axis title size'), ('tick_size', 'Axis numbers size'),
                       ('title_size', 'Spectrum title size'), ('peak_label_size', 'Peak labels size'),
                       ('integral_label_size', 'Integral values size'), ('multiplet_label_size', 'Multiplet labels size')):
            s = QtWidgets.QDoubleSpinBox(); s.setRange(4, 30); s.setSingleStep(0.5); s.setValue(float(LOOK[k]))
            f.addRow(lab, s); self.w[k] = s
        dig = QtWidgets.QSpinBox(); dig.setRange(0, 5); dig.setValue(int(LOOK['peak_digits']))
        dig.setSpecialValueText('auto (2 for 1H, 1 for 13C)')
        f.addRow('Peak label decimals', dig); self.w['peak_digits'] = dig

        f = page('Lines and colours')
        lw = QtWidgets.QDoubleSpinBox(); lw.setRange(0.1, 5); lw.setSingleStep(0.1); lw.setValue(float(LOOK['line_width']))
        f.addRow('Spectrum line width', lw); self.w['line_width'] = lw
        pal = QtWidgets.QComboBox()
        for k in PALETTES:
            pal.addItem(k)
        pal.setCurrentText(LOOK['palette'])
        f.addRow('Colours of new spectra', pal); self.w['palette'] = pal
        for k, lab in (('spectrum_colour', 'Single spectrum colour'), ('peak_label_colour', 'Peak labels'),
                       ('integral_colour', 'Integrals'), ('multiplet_colour', 'Multiplets'),
                       ('contour_pos', '2D positive contours'), ('contour_neg', '2D negative contours')):
            b = _ColourButton(LOOK[k]); f.addRow(lab, b); self.w[k] = b
        cw = QtWidgets.QDoubleSpinBox(); cw.setRange(0.1, 3); cw.setSingleStep(0.1); cw.setValue(float(LOOK['contour_width']))
        f.addRow('2D contour line width', cw); self.w['contour_width'] = cw
        bg = QtWidgets.QComboBox(); bg.addItem('As the theme', 'theme'); bg.addItem('Always white', 'white')
        bg.setCurrentIndex(max(0, bg.findData(LOOK['background'])))
        f.addRow('Plot background', bg); self.w['background'] = bg

        f = page('Show')
        for k, lab in (('title', 'Spectrum title above the plot'), ('show_y_axis', 'Intensity axis'),
                       ('grid', 'Grid'), ('minor_ticks', 'Minor ticks'), ('integral_curve', 'Integral curves'),
                       ('integral_values', 'Integral values'), ('multiplet_labels', 'Multiplet labels')):
            c = QtWidgets.QCheckBox(lab); c.setChecked(bool(LOOK[k])); f.addRow(c); self.w[k] = c
        fr = QtWidgets.QComboBox()
        for k, t in (('bottom', 'Axis line only (NMR style)'), ('box', 'Full frame')):
            fr.addItem(t, k)
        fr.setCurrentIndex(max(0, fr.findData(LOOK['frame'])))
        f.addRow('Frame', fr); self.w['frame'] = fr

        bb = QtWidgets.QHBoxLayout()
        b_def = QtWidgets.QPushButton('Defaults'); b_def.clicked.connect(self.defaults)
        b_ok = QtWidgets.QPushButton('Close'); b_ok.clicked.connect(self.accept)
        bb.addWidget(b_def); bb.addStretch(1); bb.addWidget(b_ok)
        lay.addLayout(bb)
        for k, w in self.w.items():
            for sig in ('valueChanged', 'toggled', 'currentIndexChanged', 'changed', 'currentFontChanged'):
                if hasattr(w, sig):
                    getattr(w, sig).connect(lambda *_a: self.apply())
        self.cb_deffont.toggled.connect(lambda *_a: self.apply())
        theme.register_window(self)

    def apply(self):
        for k, w in self.w.items():
            if isinstance(w, QtWidgets.QFontComboBox):
                LOOK[k] = '' if self.cb_deffont.isChecked() else w.currentFont().family()
            elif isinstance(w, _ColourButton):
                LOOK[k] = w.value
            elif isinstance(w, QtWidgets.QCheckBox):
                LOOK[k] = w.isChecked()
            elif isinstance(w, QtWidgets.QComboBox):
                LOOK[k] = w.currentData() if w.currentData() is not None else w.currentText()
            elif isinstance(w, QtWidgets.QSpinBox):
                LOOK[k] = w.value()
            else:
                LOOK[k] = w.value()
        save()
        if self.on_change:
            self.on_change()

    def defaults(self):
        LOOK.clear(); LOOK.update(DEFAULTS)
        save()
        self.close()
        if self.on_change:
            self.on_change()
