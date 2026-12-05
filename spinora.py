"""
Spinora - an NMR spectrum viewer and processor (sibling of Diakris and Xpectra).

Opens Bruker TopSpin experiment folders (1D and 2D, processed or raw 1D FIDs), JCAMP-DX, Varian/Agilent 1D and
ppm/intensity text files. A folder is scanned for every experiment in it (e.g. a whole NMR run: 1H, 13C, COSY,
HSQC, HMBC, NOESY, a temperature series), listed with type, pulse program, temperature and title; tick to show.

1D: overlay or stack, phase (by hand or automatic), baseline, referencing (to the solvent, TSP/DSS or any signal),
peak picking, integrals, multiplet analysis (s, d, t, dd ... with J in Hz) and the journal-style report line.
2D: contour plot with projections, contour level controls, cross peak picking.

    python spinora.py [folder or file ...]
"""
import csv
import io
import os
import sys

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

import applog
import appearance
import baseline as baseline_mod
import icons
import nmrdata
import phasing
import processing
import refdecon
import relax
import linefit
import theme
import workspace
from plotcanvas import PlotCanvas
from version import __version__
from view2d import View2D

APP_NAME = 'Spinora'
COLORS = ['#1F4E9A', '#C0392B', '#1F8A4C', '#6A3FA0', '#D35400', '#00838F', '#7F6000', '#AD1457', '#455A64',
          '#2E7D32', '#5D4037', '#283593']
MODES = [('zoom', 'zoom', 'Zoom', 'Drag a box to zoom, wheel to zoom across, Ctrl+wheel up/down, right-drag to pan,'
          ' double-click for the whole spectrum', '1'),
         ('peak', 'peak', 'Peaks', 'Click a signal to label its peak; right-click a label to remove it', '2'),
         ('integral', 'integral', 'Integrate', 'Drag across a signal to integrate it', '3'),
         ('multiplet', 'multiplet', 'Multiplet', 'Drag across a multiplet: shift, multiplicity, J and H count', '4'),
         ('reference', 'reference', 'Reference', 'Click a signal and type its shift', '5'),
         ('phase', 'phase', 'Phase', 'Phase by hand with the sliders on the right; a click sets the pivot', '6'),
         ('assign', 'assign', 'Assign', 'Click an atom of the structure, then the signal it gives (again: undo); '
          'right-click an atom to change its number; double-click the structure to edit it in Kekulex', '7')]


def heading(text):
    lab = QtWidgets.QLabel(text)
    lab.setObjectName('pdaH')
    return lab


def primary(btn):
    btn.setProperty('pdaPrimary', True)
    return btn


class Section(QtWidgets.QWidget):
    """A side-panel section that folds up: a heading button and its body."""

    def __init__(self, title, open_=True, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 4); lay.setSpacing(4)
        self.btn = QtWidgets.QToolButton(text=title, checkable=True, checked=open_)
        self.btn.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.btn.setArrowType(QtCore.Qt.ArrowType.DownArrow if open_ else QtCore.Qt.ArrowType.RightArrow)
        self.btn.setStyleSheet('QToolButton { font-weight: 600; border: none; padding: 3px 2px; }')
        self.btn.toggled.connect(self._toggle)
        lay.addWidget(self.btn)
        self.body = QtWidgets.QWidget()
        self.form = QtWidgets.QVBoxLayout(self.body); self.form.setContentsMargins(6, 0, 2, 2); self.form.setSpacing(5)
        lay.addWidget(self.body)
        self.body.setVisible(open_)

    def _toggle(self, on):
        self.body.setVisible(on)
        self.btn.setArrowType(QtCore.Qt.ArrowType.DownArrow if on else QtCore.Qt.ArrowType.RightArrow)

    def row(self, *widgets, stretch=True):
        h = QtWidgets.QHBoxLayout(); h.setSpacing(5)
        for w in widgets:
            if isinstance(w, str):
                w = QtWidgets.QLabel(w)
            h.addWidget(w)
        if stretch:
            h.addStretch(1)
        self.form.addLayout(h)
        return h

    def add(self, w):
        self.form.addWidget(w)
        return w


def dspin(lo, hi, val, step=1.0, dec=2, suffix='', width=None):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi); s.setDecimals(dec); s.setSingleStep(step); s.setValue(val)
    if suffix:
        s.setSuffix(suffix)
    s.setKeyboardTracking(False)
    if width:
        s.setFixedWidth(width)
    return s


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f'{APP_NAME} {__version__}')
        self.setAcceptDrops(True)
        self.items = {}                                     # path -> Item1D / Item2D (loaded)
        self.order = []                                     # paths in the order they were opened (colours)
        self.folders = []                                   # folders opened (the experiment list)
        self.active = None                                  # the Item1D the tools work on
        self.mode = 'zoom'
        self.session_path = None
        self.run_refs = {}                                  # (folder, nucleus) -> ppm added by referencing
        self.run_xi = {}                                    # folder -> (1H zero frequency MHz, standard): unified scale
        self.rd_region = None                               # the reference region chosen (ppm pair)
        self._drag = None                                   # (x0, span patch) while dragging a region
        self._redraw_timer = QtCore.QTimer(self, singleShot=True, interval=60, timeout=self.draw)
        self._view_timer = QtCore.QTimer(self, singleShot=True, interval=350, timeout=self.draw)
        self._build()
        theme.register_window(self)
        theme.listeners.append(self._theme_changed)
        if not theme.restore_geometry(self, 'main'):
            self.resize(1500, 900)
        self.refresh_side()
        self.draw()

    # ======================================================================================= layout
    def _build(self):
        self._build_menu()
        self._build_toolbar()
        central = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        central.setChildrenCollapsible(False)
        self.setCentralWidget(central)
        # ---- left: experiments
        left = QtWidgets.QWidget(); ll = QtWidgets.QVBoxLayout(left); ll.setContentsMargins(8, 8, 4, 8)
        ll.addWidget(heading('Experiments'))
        self.filter = QtWidgets.QLineEdit(placeholderText='Filter (name, type, title, °C)')
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(self.apply_filter)
        ll.addWidget(self.filter)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(['Experiment', 'Type', '°C', 'Title'])
        self.tree.setRootIsDecorated(True)
        self.tree.setUniformRowHeights(True)
        self.tree.setAlternatingRowColors(True)
        self.tree.itemChanged.connect(self._tree_changed)
        self.tree.currentItemChanged.connect(self._tree_current)
        self.tree.itemDoubleClicked.connect(self._tree_double)
        self.tree.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_menu)
        hdr = self.tree.header()
        hdr.setStretchLastSection(True)
        hdr.resizeSection(0, 170); hdr.resizeSection(1, 70); hdr.resizeSection(2, 40)
        ll.addWidget(self.tree, 1)
        hb = QtWidgets.QHBoxLayout()
        b1 = QtWidgets.QPushButton('Open folder…'); b1.clicked.connect(self.open_folder_dialog)
        b2 = QtWidgets.QPushButton('Open file…'); b2.clicked.connect(self.open_file_dialog)
        hb.addWidget(b1); hb.addWidget(b2)
        ll.addLayout(hb)
        hint = QtWidgets.QLabel('Tick to show. Double-click: show only that one.')
        hint.setWordWrap(True); hint.setStyleSheet(f"color: {theme.T['muted']};")
        ll.addWidget(hint)
        central.addWidget(left)
        # ---- middle: pages (1D, 2D) over the tables
        mid = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.pages = QtWidgets.QTabWidget()
        p1 = QtWidgets.QWidget(); l1 = QtWidgets.QVBoxLayout(p1); l1.setContentsMargins(0, 4, 0, 0)
        self.stack1d = QtWidgets.QStackedWidget()
        self.welcome = self._build_welcome()
        self.canvas = PlotCanvas(p1)
        self.stack1d.addWidget(self.welcome)
        self.stack1d.addWidget(self.canvas)
        l1.addWidget(self.stack1d)
        self.pages.addTab(p1, '1D spectra')
        self.view2d = View2D(lambda: [it for it in self.loaded() if it.spec.kind == '1d'])
        self.view2d.status.connect(lambda t: self.coords.setText(t))
        self.pages.addTab(self.view2d, '2D')
        mid.addWidget(self.pages)
        self.tabs = QtWidgets.QTabWidget()
        self.t_peaks = self._table(['δ (ppm)', 'Hz', 'Height', 'Atom'])
        self.t_int = self._table(['From (ppm)', 'To (ppm)', 'Area', 'H', 'mM', 'Atom'])
        self.t_mult = self._table(['\u03b4 (ppm)', 'Type', 'J (Hz)', 'H', 'Range (ppm)', 'Peaks', 'mM', 'Atom'])
        self.t_int.itemChanged.connect(self._int_edited)
        self.t_mult.itemChanged.connect(self._mult_edited)
        self.report = QtWidgets.QPlainTextEdit(); self.report.setReadOnly(True)
        rep = QtWidgets.QWidget(); rl = QtWidgets.QVBoxLayout(rep); rl.setContentsMargins(4, 4, 4, 4)
        rl.addWidget(self.report)
        rb = QtWidgets.QHBoxLayout()
        bcopy = QtWidgets.QPushButton('Copy'); bcopy.clicked.connect(self.copy_report)
        rb.addWidget(bcopy); rb.addStretch(1)
        rl.addLayout(rb)
        self.t_params = self._table(['Parameter', 'Value'])
        self.t_fit = self._table(['\u03b4 (ppm)', 'Width (Hz)', 'Height', 'Area', 'H', 'Lorentz share'])
        for t, name in ((self.t_peaks, 'Peaks'), (self.t_int, 'Integrals'), (self.t_mult, 'Multiplets'),
                        (self.t_fit, 'Fitted lines'), (rep, 'Report'), (self.t_params, 'Parameters')):
            self.tabs.addTab(t, name)
        mid.addWidget(self.tabs)
        mid.setSizes([620, 230])
        central.addWidget(mid)
        # ---- right: tools
        self.side_scroll = QtWidgets.QScrollArea(); self.side_scroll.setWidgetResizable(True)
        self.side_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        side = QtWidgets.QWidget(); self.side_scroll.setWidget(side)
        sl = QtWidgets.QVBoxLayout(side); sl.setContentsMargins(6, 8, 8, 8); sl.setSpacing(2)
        self.lbl_active = QtWidgets.QLabel('No spectrum'); self.lbl_active.setWordWrap(True)
        self.lbl_active.setStyleSheet('font-weight: 600;')
        sl.addWidget(heading('Spectrum'))
        sl.addWidget(self.lbl_active)
        self.lbl_info = QtWidgets.QLabel(''); self.lbl_info.setWordWrap(True)
        self.lbl_info.setStyleSheet(f"color: {theme.T['muted']};")
        sl.addWidget(self.lbl_info)
        self._build_display(sl)
        self._build_processing(sl)
        self._build_phase(sl)
        self._build_baseline(sl)
        self._build_lineshape(sl)
        self._build_reference(sl)
        self._build_analysis(sl)
        sl.addStretch(1)
        self.side_scroll.setMinimumWidth(290)
        central.addWidget(self.side_scroll)
        central.setSizes([360, 900, 300])
        central.setStretchFactor(1, 1)
        # ---- status bar
        self.coords = QtWidgets.QLabel('')
        self.statusBar().addPermanentWidget(self.coords)
        self.zoom_label = QtWidgets.QLabel('')
        self.statusBar().addPermanentWidget(self.zoom_label)
        QtCore.QTimer.singleShot(0, self._show_zoom_mode)
        self.pages.currentChanged.connect(lambda _i: self.refresh_side())
        # ---- canvas hooks
        c = self.canvas
        c.on_view_changed = lambda: self._view_timer.start()
        c.on_reset = self.draw
        c.on_hover = self._hover
        c.on_pre_click = self._click
        c.on_grab = self._grab
        c.on_drag = self._drag_move
        c.on_release = self._release
        c.on_context = self._context
        c.on_wheel = self._wheel_structure
        c.zoom_mode = theme.settings().value('zoom_mode', 'x') or 'x'
        c.on_autoscale_y = self._autoscale_y
        c.on_dblclick = self._dblclick

    def _build_welcome(self):
        """The first page: open buttons, the recent folders / files, a hint that folders can be dropped."""
        w = QtWidgets.QWidget()
        w.setObjectName('pdaCard')
        outer = QtWidgets.QVBoxLayout(w)
        outer.addStretch(2)
        box = QtWidgets.QWidget(); box.setMaximumWidth(620)
        lay = QtWidgets.QVBoxLayout(box); lay.setSpacing(10)
        logo = QtWidgets.QLabel()
        ico = theme.resource('spinora.ico')
        if ico:
            logo.setPixmap(QtGui.QIcon(ico).pixmap(72, 72))
        title = QtWidgets.QLabel(f'<span style="font-size:22pt; font-weight:600">{APP_NAME}</span>'
                                 f'<br><span style="color:{theme.T["muted"]}">NMR spectra: open, process, analyse'
                                 '</span>')
        head = QtWidgets.QHBoxLayout(); head.addWidget(logo); head.addSpacing(12); head.addWidget(title)
        head.addStretch(1)
        lay.addLayout(head)
        btns = QtWidgets.QHBoxLayout()
        for text, fn, prim in (('Open folder\u2026', self.open_folder_dialog, True),
                               ('Open file\u2026', self.open_file_dialog, False),
                               ('Open session\u2026', self.open_session_dialog, False)):
            b = QtWidgets.QPushButton(text); b.clicked.connect(fn); b.setMinimumHeight(34)
            if prim:
                primary(b)
            btns.addWidget(b)
        lay.addLayout(btns)
        lay.addWidget(heading('Recent'))
        self.recent_list = QtWidgets.QListWidget()
        self.recent_list.setMaximumHeight(220)
        self.recent_list.itemActivated.connect(lambda i: self.open_paths([i.data(QtCore.Qt.ItemDataRole.UserRole)]))
        lay.addWidget(self.recent_list)
        hint = QtWidgets.QLabel('Bruker TopSpin folders (processed or raw 1D / 2D, NUS included), JCAMP-DX, '
                                'Varian / Agilent and ppm-intensity text. Folders and files can also be dropped here.')
        hint.setWordWrap(True); hint.setStyleSheet(f"color: {theme.T['muted']};")
        lay.addWidget(hint)
        row = QtWidgets.QHBoxLayout(); row.addStretch(1); row.addWidget(box); row.addStretch(1)
        outer.addLayout(row)
        outer.addStretch(3)
        return w

    def _fill_welcome(self):
        self.recent_list.clear()
        rec = theme.settings().value('recent', []) or []
        if isinstance(rec, str):
            rec = [rec]
        for p in rec:
            it = QtWidgets.QListWidgetItem(f'{os.path.basename(p.rstrip(os.sep)) or p}    \u2014  {p}')
            it.setData(QtCore.Qt.ItemDataRole.UserRole, p)
            it.setIcon(icons.icon('open'))
            self.recent_list.addItem(it)

    def _table(self, headers):
        t = QtWidgets.QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.horizontalHeader().setStretchLastSection(True)
        t.verticalHeader().setVisible(False)
        t.setAlternatingRowColors(True)
        t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        t.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        t.customContextMenuRequested.connect(lambda pos, tt=t: self._table_menu(tt, pos))
        t.doubleClicked.connect(lambda idx, tt=t: self._table_jump(tt, idx.row()))
        return t

    def _build_menu(self):
        mb = self.menuBar()
        m = mb.addMenu('&File')
        self._act(m, 'Open &folder…', self.open_folder_dialog, 'Ctrl+Shift+O')
        self._act(m, '&Open file…', self.open_file_dialog, 'Ctrl+O')
        self.recent_menu = m.addMenu('Open &recent')
        self._fill_recent()
        m.addSeparator()
        self._act(m, 'Open &session…', self.open_session_dialog)
        self._act(m, '&Save session', self.save_session, 'Ctrl+S')
        self._act(m, 'Save session &as…', lambda: self.save_session(as_=True), 'Ctrl+Shift+S')
        m.addSeparator()
        self._act(m, '&Export figure…', self.export_figure, 'Ctrl+E')
        self._act(m, 'Export spectrum &data (CSV)…', self.export_data)
        self._act(m, 'Export &tables (CSV)…', self.export_tables)
        m.addSeparator()
        self._act(m, 'Close &all', self.close_all)
        self._act(m, 'E&xit', self.close, 'Ctrl+Q')
        m = mb.addMenu('&View')
        self.a_stack = self._act(m, '&Stack spectra', lambda on: self._set_stack(on), 'Ctrl+T', checkable=True)
        self.a_norm = self._act(m, '&Normalise each spectrum', lambda _on: self.draw(), checkable=True, checked=True)
        self.a_yaxis = self._act(m, 'Show the intensity &axis', lambda _on: self.draw(), checkable=True)
        self.a_labels = self._act(m, 'Peak &labels', lambda _on: self.draw(), checkable=True, checked=True)
        m.addSeparator()
        self._act(m, '&Whole spectrum', lambda: self.canvas.reset_view(), 'F')
        self._act(m, 'Zoom mode: horizontal \u2192 box \u2192 vertical', self.cycle_zoom, 'Z')
        self._act(m, 'Zoom &back', lambda: self.canvas.zoom_back(), 'Backspace')
        self.a_fullsw = self._act(m, 'Open on the whole spectral &width', lambda _on: (setattr(self.canvas, 'view', None),
                                  self.draw()), checkable=True)
        self.a_fullsw.setToolTip('Off: the first view (and F) frames the signals')
        m.addSeparator()
        self._act(m, '&Appearance (colours, fonts, lines)\u2026', self.show_appearance)
        theme.add_menu(self, m, on_change=self.draw)
        m = mb.addMenu('&Process')
        self._act(m, '&Auto phase', self.do_auto_phase, 'Ctrl+Shift+P')
        self._act(m, 'Auto &baseline (Whittaker)', lambda: self.do_baseline('whittaker'), 'Ctrl+B')
        self._act(m, '&Line shape (reference deconvolution)\u2026', self.show_lineshape)
        self._act(m, 'Reference to the &solvent', self.do_solvent_ref, 'Ctrl+R')
        self._act(m, 'Reference TSP / DSS / TMS to &0', self.do_zero_ref)
        self.a_runref = self._act(m, 'Reference the whole &run together', lambda _on: None, checkable=True,
                                  checked=True)
        self._act(m, 'Reference other &nuclei from 1H (unified scale Ξ)', self.do_unified_ref)
        self.a_runref.setToolTip('Referencing one spectrum moves the others of the same folder (same nucleus), '
                                 '2D axes included')
        m.addSeparator()
        self._act(m, '&Process the FID\u2026', self.do_reprocess)
        self._act(m, 'Processing &settings (template)\u2026', self.show_processing_dialog, 'Ctrl+Shift+E')
        m = mb.addMenu('&Structure')
        self._act(m, '&Paste structure (from Kekulex)', self.paste_structure, 'Ctrl+Shift+V')
        self._act(m, '&Edit in Kekulex\u2026', self.edit_in_kekulex)
        self._act(m, '&Assign atoms to signals', lambda: self.set_mode('assign'), '7')
        self.a_molnums = self._act(m, 'Atom &numbers', lambda _on: self.draw(), checkable=True, checked=True)
        self.a_molshifts = self._act(m, '&Shifts at the atoms', lambda _on: self.draw(), checkable=True, checked=True)
        self._act(m, '&Copy assignments (table)', self.copy_assignments)
        self._act(m, '&Remove the structure', self.remove_structure)
        m = mb.addMenu('&Analysis')
        self._act(m, 'Pick &peaks', self.do_pick, 'Ctrl+P')
        self._act(m, 'Auto &integrate', self.do_auto_integrals, 'Ctrl+I')
        self._act(m, 'Auto &multiplets', self.do_auto_multiplets, 'Ctrl+M')
        self._act(m, '&Fit lines (deconvolution)', self.do_fit_lines, 'Ctrl+Shift+F')
        m.addSeparator()
        self._act(m, '&Shifts across the series (temperature ...)\u2026', self.do_series)
        self._act(m, '&Concentrations from a standard (qNMR)…', self.do_quant)
        self._act(m, 'T&1 / T2 relaxation…', self.do_relax, 'Ctrl+Shift+T')
        m.addSeparator()
        self._act(m, '&Copy the report line', self.copy_report, 'Ctrl+Shift+C')
        self._act(m, 'Clear peaks', lambda: self._clear('peaks'))
        self._act(m, 'Clear integrals', lambda: self._clear('integrals'))
        self._act(m, 'Clear multiplets', lambda: self._clear('multiplets'))
        self._act(m, 'Clear fitted lines', lambda: self._clear('fits'))
        m = mb.addMenu('&Help')
        self._act(m, '&Mouse and keys', self.show_help, 'F1')
        self._act(m, '&About', self.show_about)

    def _act(self, menu, text, fn, shortcut=None, checkable=False, checked=False):
        a = QtGui.QAction(text, self, checkable=checkable)
        if checkable:
            a.setChecked(checked)
            a.toggled.connect(fn)
        else:
            a.triggered.connect(lambda _c=False: fn())
        if shortcut:
            a.setShortcut(QtGui.QKeySequence(shortcut))
        menu.addAction(a)
        return a

    def _build_toolbar(self):
        tb = self.addToolBar('Tools'); tb.setObjectName('tools'); tb.setMovable(False)
        tb.setIconSize(QtCore.QSize(18, 18))
        tb.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.tb = tb
        self.tb_actions = {}
        a = tb.addAction(icons.icon('open'), 'Open'); a.triggered.connect(self.open_folder_dialog)
        a.setToolTip('Open a folder of NMR experiments (Ctrl+Shift+O)')
        self.tb_actions['open'] = a
        tb.addSeparator()
        grp = QtGui.QActionGroup(self)
        grp.setExclusionPolicy(QtGui.QActionGroup.ExclusionPolicy.ExclusiveOptional)   # none checked while picking
        self.mode_actions = {}
        for key, ic, text, tip, sc in MODES:
            a = QtGui.QAction(icons.icon(ic), text, self, checkable=True)
            a.setToolTip(f'{tip}  ({sc})'); a.setShortcut(QtGui.QKeySequence(sc))
            a.triggered.connect(lambda _c=False, k=key: self.set_mode(k))
            grp.addAction(a); tb.addAction(a)
            self.mode_actions[key] = a
            self.tb_actions[key] = a
        self.mode_actions['zoom'].setChecked(True)
        tb.addSeparator()
        a = tb.addAction(icons.icon('stack'), 'Stack'); a.setCheckable(True)
        a.toggled.connect(lambda on: self.a_stack.setChecked(on))
        a.setToolTip('Stack the shown spectra one above the other (Ctrl+T)')
        self.tb_stack = a; self.tb_actions['stack'] = a
        a = tb.addAction(icons.icon('report'), 'Report'); a.triggered.connect(self.show_report)
        a.setToolTip('The journal-style line for the selected spectrum'); self.tb_actions['report'] = a
        a = tb.addAction(icons.icon('export'), 'Export'); a.triggered.connect(self.export_figure)
        a.setToolTip('Save the figure (PNG, SVG, PDF, TIFF)  (Ctrl+E)'); self.tb_actions['export'] = a

    def _build_display(self, sl):
        s = Section('Display', open_=False)
        self.cb_stack = QtWidgets.QCheckBox('Stack'); self.cb_stack.toggled.connect(lambda on: self.a_stack.setChecked(on))
        self.sl_offset = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal); self.sl_offset.setRange(0, 150)
        self.sl_offset.setValue(60); self.sl_offset.valueChanged.connect(lambda _v: self.draw())
        self.sl_offset.setToolTip('Distance between stacked spectra')
        s.row(self.cb_stack, self.sl_offset, stretch=False)
        self.sl_skew = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal); self.sl_skew.setRange(0, 60)
        self.sl_skew.setValue(0); self.sl_skew.valueChanged.connect(lambda _v: self.draw())
        self.sl_skew.setToolTip('Shift each stacked spectrum sideways (a 3D-like stack)')
        s.row('Sideways', self.sl_skew, stretch=False)
        self.sp_lw = dspin(0.2, 3.0, 0.8, 0.1, 1, width=60)
        self.sp_lw.valueChanged.connect(lambda _v: self.draw())
        s.row('Line width', self.sp_lw)
        sl.addWidget(s)

    def _build_processing(self, sl):
        s = Section('Processing', open_=False)
        self.sec_proc = s
        self.lbl_proc = QtWidgets.QLabel(''); self.lbl_proc.setWordWrap(True)
        s.add(self.lbl_proc)
        self.cmb_win = QtWidgets.QComboBox()
        for k, t in (('em', 'Exponential (LB)'), ('gm', 'Gaussian (LB < 0, GB)'), ('sine', 'Sine bell'),
                     ('qsine', 'Squared sine bell'), ('traf', 'Traficante (LB)'), ('lg', 'Lorentz-to-Gauss (LB, GB)'),
                     ('hann', 'Hanning'), ('trap', 'Trapezoid'), ('none', 'None')):
            self.cmb_win.addItem(t, k)
        s.row('Window', self.cmb_win)
        self.sp_lb = dspin(-20, 50, 0.3, 0.1, 2, ' Hz', 90)
        self.sp_gb = dspin(0, 1, 0.1, 0.05, 2, width=70)
        s.row('LB', self.sp_lb, 'GB', self.sp_gb)
        self.cmb_zf = QtWidgets.QComboBox()
        for k in (1, 2, 4, 8):
            self.cmb_zf.addItem(f'×{k}', k)
        self.cmb_zf.setCurrentIndex(1)
        self.cmb_zf.setToolTip('Zero filling: points after FT = (FID points rounded up to a power of 2) x this')
        s.row('Zero filling', self.cmb_zf)
        self.cb_dc = QtWidgets.QCheckBox('Drift correction')
        self.cb_dc.setToolTip('Subtract the FID\'s offset (the mean of its last 10 %): removes a spike at the carrier')
        s.row(self.cb_dc)
        self.sp_lpb = QtWidgets.QSpinBox(); self.sp_lpb.setRange(0, 64); self.sp_lpb.setFixedWidth(60)
        self.sp_lpb.setToolTip('Backward linear prediction: rebuild this many first FID points (bad first points '
                               'roll the baseline)')
        self.cmb_lpf = QtWidgets.QComboBox()
        for k, t in ((0.0, 'none'), (0.5, '+50 %'), (1.0, '\u00d72'), (3.0, '\u00d74')):
            self.cmb_lpf.addItem(t, k)
        self.cmb_lpf.setToolTip('Forward linear prediction: extend a truncated FID (no sinc wiggles, sharper lines)')
        s.row('LP back', self.sp_lpb, 'forward', self.cmb_lpf)
        self.cb_sup = QtWidgets.QCheckBox('Suppress')
        self.cb_sup.setToolTip('Solvent signal suppression (low-frequency filter of the FID at that shift, Marion '
                               'et al. 1989): removes the line, keeps everything farther than the width')
        self.sp_supp = dspin(-5, 20, 4.79, 0.01, 3, ' ppm', 96)
        self.sp_supw = dspin(5, 300, 30, 5, 0, ' Hz', 70)
        s.row(self.cb_sup, self.sp_supp, self.sp_supw)
        self.b_fid = primary(QtWidgets.QPushButton('Process the FID'))
        self.b_fid.clicked.connect(self.do_reprocess_now)
        s.row(self.b_fid)
        sl.addWidget(s)

    def _build_phase(self, sl):
        s = Section('Phase', open_=False)
        self.sec_phase = s
        self.sl_ph0 = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal); self.sl_ph0.setRange(-1800, 1800)
        self.sp_ph0 = dspin(-360, 360, 0, 0.5, 1, '°', 76)
        self.sl_ph1 = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal); self.sl_ph1.setRange(-3600, 3600)
        self.sp_ph1 = dspin(-2000, 2000, 0, 1, 1, '°', 76)
        self.sl_ph0.valueChanged.connect(lambda v: self._phase_from_slider())
        self.sl_ph1.valueChanged.connect(lambda v: self._phase_from_slider())
        self.sp_ph0.valueChanged.connect(lambda v: self._phase_from_spin())
        self.sp_ph1.valueChanged.connect(lambda v: self._phase_from_spin())
        s.row('PH0', self.sl_ph0, self.sp_ph0, stretch=False)
        s.row('PH1', self.sl_ph1, self.sp_ph1, stretch=False)
        self.lbl_pivot = QtWidgets.QLabel('')
        s.add(self.lbl_pivot)
        self.cmb_phm = QtWidgets.QComboBox()
        for k, t in (('auto', 'APKM (TopSpin apkm)'), ('entropy', 'Minimum entropy (ACME)'),
                     ('regions', 'Peak regions (experimental)')):
            self.cmb_phm.addItem(t, k)
        self.cmb_phm.setToolTip('APKM: symmetric isolated peaks + signal and baseline regions (TopSpin\'s apkm; on '
                                '36 real spectra 2 degrees from TopSpin\'s own phase). Minimum entropy: as '
                                'MestReNova\'s "Min. entropy".')
        self.cb_ph0only = QtWidgets.QCheckBox('Zero order only')
        s.row('Auto', self.cmb_phm)
        s.row(self.cb_ph0only)
        b1 = QtWidgets.QPushButton('Auto'); b1.clicked.connect(self.do_auto_phase)
        b1a = QtWidgets.QPushButton('Auto, all shown'); b1a.clicked.connect(lambda: self.do_auto_phase(every=True))
        s.row(b1a)
        b2 = QtWidgets.QPushButton('Reset'); b2.clicked.connect(self.do_reset_phase)
        b3 = QtWidgets.QPushButton('+180°'); b3.clicked.connect(lambda: self._nudge_phase(180))
        s.row(b1, b2, b3)
        note = QtWidgets.QLabel('These add to the phase the file already has.')
        note.setWordWrap(True); note.setStyleSheet(f"color: {theme.T['muted']};")
        s.add(note)
        sl.addWidget(s)

    def _build_baseline(self, sl):
        s = Section('Baseline', open_=False)
        self.cmb_bl = QtWidgets.QComboBox()
        self.cmb_bl.addItem('None', 'none')
        for k in baseline_mod.METHODS:
            self.cmb_bl.addItem(baseline_mod.LABELS[k], k)
        self.cmb_bl.setCurrentIndex(self.cmb_bl.findData('whittaker'))
        self.cmb_bl.setToolTip('Whittaker smoother: MestReNova\'s default, the best on every test shape. '
                               'Polynomial = TopSpin abs. AsLS / arPLS / Ablative need no signal detection.')
        s.row('Method', self.cmb_bl)
        self.cmb_det = QtWidgets.QComboBox()
        for k, t in (('either', 'Wavelet or abs (best)'), ('cwt', 'Wavelet (MestReNova)'), ('abs', 'abs rule (TopSpin)')):
            self.cmb_det.addItem(t, k)
        self.cmb_det.setToolTip('How baseline points (no signal) are found')
        s.row('Points', self.cmb_det)
        self.sp_blo = QtWidgets.QSpinBox(); self.sp_blo.setRange(0, 20); self.sp_blo.setValue(5)
        self.sp_blo.setToolTip('Polynomial order (TopSpin ABSG = 5); Bernstein 6')
        self.sp_bls = dspin(-2, 9, 2, 0.5, 1, width=60)
        self.sp_bls.setToolTip('Stiffness, log10 lambda per 1024 points: lower follows rolls more closely')
        s.row('Order', self.sp_blo, 'Stiffness', self.sp_bls)
        self.cmb_mp = QtWidgets.QComboBox()
        for k, t in (('spline', 'Cubic spline'), ('segments', 'Segments'), ('poly', 'Polynomial'),
                     ('whittaker', 'Whittaker')):
            self.cmb_mp.addItem(t, k)
        self.b_mp = QtWidgets.QPushButton('Pick points', checkable=True)
        self.b_mp.setToolTip('Multipoint: click on the baseline to add a point, right-click a point to remove it')
        self.b_mp.toggled.connect(lambda on: self.set_mode('blpoints' if on else 'zoom'))
        b_ap = QtWidgets.QPushButton('Auto points'); b_ap.clicked.connect(self.do_auto_blpoints)
        b_cp = QtWidgets.QPushButton('Clear'); b_cp.clicked.connect(self.do_clear_blpoints)
        s.row('Multipoint', self.cmb_mp)
        s.row(self.b_mp, b_ap, b_cp)
        self.cb_blprev = QtWidgets.QCheckBox('Show the baseline before applying')
        self.cb_blprev.toggled.connect(lambda _on: self.draw())
        s.add(self.cb_blprev)
        for w in (self.cmb_bl, self.cmb_det, self.cmb_mp):
            w.currentIndexChanged.connect(lambda _i: self.cb_blprev.isChecked() and self.draw())
        for w in (self.sp_blo, self.sp_bls):
            w.valueChanged.connect(lambda _v: self.cb_blprev.isChecked() and self.draw())
        b = primary(QtWidgets.QPushButton('Apply')); b.clicked.connect(lambda: self.do_baseline(None))
        b0 = QtWidgets.QPushButton('Remove'); b0.clicked.connect(lambda: self.do_baseline('none'))
        ba = QtWidgets.QPushButton('All shown'); ba.clicked.connect(lambda: self.do_baseline(None, every=True))
        s.row(b, ba, b0)
        sl.addWidget(s)

    def _build_lineshape(self, sl):
        s = Section('Line shape (reference deconvolution)', open_=False)
        self.sec_rd = s
        self.cmb_rdref = QtWidgets.QComboBox()
        for k, t in (('TSP', 'TSP / DSS (0 ppm)'), ('TMS', 'TMS (0 ppm)'), ('CHCl3', 'CHCl3 (7.26)'),
                     ('other', 'Another singlet')):
            self.cmb_rdref.addItem(t, k)
        self.cmb_rdref.setToolTip('The reference singlet. TSP / DSS / TMS: their 29Si and 13C satellites are built '
                                  'into the ideal line, so they are not copied next to every signal.')
        s.row('Reference', self.cmb_rdref)
        b_find = QtWidgets.QPushButton('Find it'); b_find.clicked.connect(self.do_find_reference)
        self.b_rdreg = QtWidgets.QPushButton('Drag the region', checkable=True)
        self.b_rdreg.toggled.connect(lambda on: self.set_mode('rdregion' if on else 'zoom'))
        s.row(b_find, self.b_rdreg)
        self.lbl_rdreg = QtWidgets.QLabel('No region'); self.lbl_rdreg.setWordWrap(True)
        s.add(self.lbl_rdreg)
        self.sp_rdw = dspin(0, 20, 0, 0.05, 2, ' Hz', 90)
        self.sp_rdw.setSpecialValueText('auto')
        self.sp_rdw.setToolTip('Target line width. auto: the Lorentzian that fits the top of the reference line. '
                               'Narrower sharpens every line (more noise).')
        self.cmb_rdshape = QtWidgets.QComboBox()
        self.cmb_rdshape.addItem('Lorentzian', 'lorentz'); self.cmb_rdshape.addItem('Gaussian', 'gauss')
        s.row('Width', self.sp_rdw, self.cmb_rdshape)
        b_ap = primary(QtWidgets.QPushButton('Correct')); b_ap.clicked.connect(self.do_refdecon)
        b_all = QtWidgets.QPushButton('All shown'); b_all.clicked.connect(lambda: self.do_refdecon(every=True))
        b_all.setToolTip('Correct every shown spectrum, each with its own reference line (e.g. a temperature series)')
        b_un = QtWidgets.QPushButton('Undo'); b_un.clicked.connect(self.do_undo_refdecon)
        s.row(b_ap, b_all, b_un)
        self.lbl_shape = QtWidgets.QLabel('')
        self.lbl_shape.setStyleSheet(f"color: {theme.T['muted']}; font-family: Consolas, monospace;")
        self.lbl_shape.setToolTip('Line-shape test figures of the reference singlet: a good shim gives a narrow '
                                  'half-height width, small 0.55 % / 0.11 % widths (the foot) and asymmetry near 0')
        s.add(self.lbl_shape)
        sl.addWidget(s)

    def _build_reference(self, sl):
        s = Section('Reference', open_=False)
        self.cmb_solv = QtWidgets.QComboBox()
        for k in processing.SOLVENTS:
            self.cmb_solv.addItem(k)
        s.row('Solvent', self.cmb_solv)
        b1 = QtWidgets.QPushButton('To the solvent'); b1.clicked.connect(self.do_solvent_ref)
        b2 = QtWidgets.QPushButton('TSP / TMS = 0'); b2.clicked.connect(self.do_zero_ref)
        s.row(b1, b2)
        b3 = QtWidgets.QPushButton('Click a signal…'); b3.clicked.connect(lambda: self.set_mode('reference'))
        b4 = QtWidgets.QPushButton('Undo'); b4.clicked.connect(self.do_unref)
        s.row(b3, b4)
        self.lbl_ref = QtWidgets.QLabel(''); self.lbl_ref.setWordWrap(True)
        s.add(self.lbl_ref)
        sl.addWidget(s)

    def _build_analysis(self, sl):
        s = Section('Peaks, integrals, multiplets', open_=True)
        self.sp_snr = dspin(2, 500, 10, 1, 0, width=70)
        self.sp_snr.setToolTip('Signals must stand this many times the noise above the baseline')
        s.row('Signal / noise ≥', self.sp_snr)
        b1 = QtWidgets.QPushButton('Pick peaks'); b1.clicked.connect(self.do_pick)
        b2 = QtWidgets.QPushButton('Integrate'); b2.clicked.connect(self.do_auto_integrals)
        b3 = primary(QtWidgets.QPushButton('Multiplets')); b3.clicked.connect(self.do_auto_multiplets)
        s.row(b1, b2, b3)
        b6 = QtWidgets.QPushButton('Fit lines'); b6.clicked.connect(self.do_fit_lines)
        b6.setToolTip('Line fitting (deconvolution) of every signal region, or of the zoomed range: each line\'s '
                      'shift, width, height, area (as MestReNova\'s GSD)')
        self.cb_fitmult = QtWidgets.QCheckBox('Multiplets from fitted lines')
        self.cb_fitmult.setToolTip('Multiplet shifts and J from the fitted line positions (resolves shoulders)')
        s.row(b6, self.cb_fitmult)
        b4 = QtWidgets.QPushButton('Clear all'); b4.clicked.connect(lambda: self._clear('all'))
        b5 = QtWidgets.QPushButton('Copy report'); b5.clicked.connect(self.copy_report)
        s.row(b4, b5)
        note = QtWidgets.QLabel('Edit the H column of the Integrals or Multiplets table to set the count; the others '
                                'follow.')
        note.setWordWrap(True); note.setStyleSheet(f"color: {theme.T['muted']};")
        s.add(note)
        sl.addWidget(s)

    # ======================================================================================= opening
    def open_folder_dialog(self):
        start = theme.settings().value('last_dir', os.path.expanduser('~'))
        d = QtWidgets.QFileDialog.getExistingDirectory(self, 'Open a folder of NMR experiments', start)
        if d:
            self.open_paths([d])

    def open_file_dialog(self):
        start = theme.settings().value('last_dir', os.path.expanduser('~'))
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(self, 'Open NMR data', start,
                                                          nmrdata.FILE_FILTER + ';;Spinora session (*.spn)')
        if files:
            self.open_paths(files)

    def open_paths(self, paths, show=True):
        """Folders are scanned into the list; files (or a file inside an experiment) are opened and shown."""
        for p in paths:
            p = os.path.abspath(p)
            if p.lower().endswith(workspace.SESSION_EXT):
                self.open_session(p)
                continue
            theme.settings().setValue('last_dir', os.path.dirname(p) if os.path.isfile(p) else p)
            if os.path.isdir(p) and not os.path.isfile(os.path.join(p, 'procpar')) and not nmrdata.is_bruker_expt(p):
                self.add_folder(p, show=show)
            else:
                expt, _proc = nmrdata._bruker_expt_and_proc(p)
                target = expt or p
                self.add_folder(os.path.dirname(target) if expt else None, show=False, single=target)
                self.show_paths([target], only=False)
            self._remember_recent(p)

    def add_folder(self, folder, show=True, single=None):
        """Put the experiments of folder (or the single experiment) into the list. With show, the first 1D
        experiment is shown when nothing is shown yet."""
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            if single:
                if os.path.isdir(single) and nmrdata.is_bruker_expt(single):
                    exps = [nmrdata.bruker_experiment(single)]
                else:
                    exps = [nmrdata.Experiment(path=single, name=os.path.basename(single),
                                               expno=os.path.splitext(os.path.basename(single))[0],
                                               title=os.path.basename(single))]
            else:
                exps = nmrdata.scan(folder)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if not exps:
            QtWidgets.QMessageBox.information(self, APP_NAME, f'No NMR experiments were found in\n{folder}')
            return
        if folder and folder not in self.folders and not single:
            self.folders.append(folder)
        relax_runs = []
        self.tree.blockSignals(True)
        try:
            for e in exps:
                if self._find_node(e.path):
                    continue
                parent = self._group_node(os.path.dirname(e.path))
                n = QtWidgets.QTreeWidgetItem(parent)
                n.setData(0, QtCore.Qt.ItemDataRole.UserRole, e.path)
                n.setText(0, e.expno or e.name)
                n.setText(1, nmrdata.experiment_type(e.pulprog, e.kind, e.nucleus, e.nucleus2))
                n.setIcon(1, type_badge(n.text(1), e.kind))
                n.setText(2, f'{e.temperature:.0f}' if e.temperature is not None else '')
                n.setText(3, (e.title.splitlines()[0] if e.title else ''))
                tip = '\n'.join(x for x in (e.path, f'Pulse program: {e.pulprog}' if e.pulprog else '',
                                            f'Solvent: {e.solvent}' if e.solvent else '', e.title) if x)
                for c in range(4):
                    n.setToolTip(c, tip)
                n.setFlags(n.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
                n.setCheckState(0, QtCore.Qt.CheckState.Unchecked)
                n.setData(1, QtCore.Qt.ItemDataRole.UserRole, e.kind)
                if n.text(1) in ('T1', 'T2'):
                    n.setFlags(n.flags() & ~QtCore.Qt.ItemFlag.ItemIsUserCheckable)
                    n.setData(0, QtCore.Qt.ItemDataRole.CheckStateRole, None)
                    for c in range(4):
                        n.setToolTip(c, tip + f'\n\n{n.text(1)} series: double-click to fit {n.text(1)} of every signal')
                    relax_runs.append(n)
            self.tree.expandAll()
        finally:
            self.tree.blockSignals(False)
        if show and not any(it.visible for it in self.loaded()):
            first = next((e for e in exps if e.kind == '1d'), None) or exps[0]
            if nmrdata.experiment_type(first.pulprog, first.kind) in ('T1', 'T2'):
                self.open_relax(first.path)
            else:
                self.show_paths([first.path])
        self.apply_filter()
        if relax_runs:
            names = ', '.join(f'{n.text(0)} ({n.text(1)})' for n in relax_runs[:4])
            self.statusBar().showMessage(f'Relaxation series found: {names} – double-click to get T1 / T2 '
                                         '(Analysis > T1 / T2 relaxation, Ctrl+Shift+T)', 15000)

    def _group_node(self, folder):
        for i in range(self.tree.topLevelItemCount()):
            n = self.tree.topLevelItem(i)
            if n.data(0, QtCore.Qt.ItemDataRole.UserRole + 1) == folder:
                return n
        n = QtWidgets.QTreeWidgetItem(self.tree)
        n.setText(0, os.path.basename(folder) or folder)
        n.setToolTip(0, folder)
        n.setData(0, QtCore.Qt.ItemDataRole.UserRole + 1, folder)
        f = n.font(0); f.setBold(True); n.setFont(0, f)
        n.setFirstColumnSpanned(True)
        return n

    def _find_node(self, path):
        it = QtWidgets.QTreeWidgetItemIterator(self.tree)
        while it.value():
            n = it.value()
            if n.data(0, QtCore.Qt.ItemDataRole.UserRole) == path:
                return n
            it += 1
        return None

    def _nodes(self):
        out = []
        it = QtWidgets.QTreeWidgetItemIterator(self.tree)
        while it.value():
            n = it.value()
            if n.data(0, QtCore.Qt.ItemDataRole.UserRole):
                out.append(n)
            it += 1
        return out

    def apply_filter(self):
        words = self.filter.text().lower().split()
        for i in range(self.tree.topLevelItemCount()):
            g = self.tree.topLevelItem(i)
            any_shown = False
            for k in range(g.childCount()):
                n = g.child(k)
                text = ' '.join(n.text(c) for c in range(4)).lower()
                ok = all(w in text for w in words)
                n.setHidden(not ok)
                any_shown |= ok
            g.setHidden(not any_shown)

    def load(self, path):
        """The item for path (read on first use); None (with a message) if the file cannot be read."""
        if path in self.items:
            return self.items[path]
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            spec = nmrdata.load(path)
            it = workspace.make_item(spec)
        except Exception as e:
            applog.log.warning('cannot open %s: %s', path, e, exc_info=True)
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.warning(self, APP_NAME, f'Could not open\n{path}\n\n{e}')
            return None
        QtWidgets.QApplication.restoreOverrideCursor()
        self.items[path] = it
        self.order.append(path)
        for (folder, nuc), d in self.run_refs.items():       # the run was referenced already
            if folder == os.path.dirname(path):
                workspace.shift_reference(it, nuc, d)
        if os.path.dirname(path) in self.run_xi:            # ... on the unified scale
            nu0, std = self.run_xi[os.path.dirname(path)]
            workspace.apply_unified(it, nu0, std)
        if it.spec.kind == '1d':
            used = {x.color for x in self.items.values() if getattr(x, 'color', None)}
            pal = appearance.palette()
            it.color = next((c for c in pal if c not in used), pal[len(self.order) % len(pal)])
            it.visible = False
        else:
            it.visible = False
        applog.log.info('opened %s', path)
        return it

    def loaded(self):
        return [self.items[p] for p in self.order if p in self.items]

    def show_paths(self, paths, only=False):
        self.tree.blockSignals(True)
        try:
            if only:
                for n in self._nodes():
                    n.setCheckState(0, QtCore.Qt.CheckState.Unchecked)
                for it in self.loaded():
                    it.visible = False
            for p in paths:
                n = self._find_node(p)
                it = self.load(p)
                if it is None:
                    continue
                it.visible = True
                if n:
                    n.setCheckState(0, QtCore.Qt.CheckState.Checked)
                    self.tree.setCurrentItem(n)
                self._set_active_from(it)
        finally:
            self.tree.blockSignals(False)
        self.after_change()

    def _set_active_from(self, it):
        if it is None:
            return
        if it.spec.kind == '1d':
            self.active = it
            self.pages.setCurrentIndex(0)
        else:
            self.pages.setCurrentIndex(1)

    def _tree_changed(self, node, col):
        path = node.data(0, QtCore.Qt.ItemDataRole.UserRole)
        if not path or col != 0:
            return
        on = node.checkState(0) == QtCore.Qt.CheckState.Checked
        if on:
            it = self.load(path)
            if it is None:
                self.tree.blockSignals(True); node.setCheckState(0, QtCore.Qt.CheckState.Unchecked)
                self.tree.blockSignals(False)
                return
            it.visible = True
            if it.spec.kind == '2d':
                # one 2D at a time unless the user ticks a second one of the same nuclei (overlay)
                for other in self.loaded():
                    if other is not it and other.spec.kind == '2d' and other.visible and \
                            other.spec.nuclei != it.spec.nuclei:
                        other.visible = False
                        on_node = self._find_node(other.spec.path)
                        if on_node:
                            self.tree.blockSignals(True)
                            on_node.setCheckState(0, QtCore.Qt.CheckState.Unchecked)
                            self.tree.blockSignals(False)
            self._set_active_from(it)
        else:
            it = self.items.get(path)
            if it:
                it.visible = False
                if it is self.active:
                    self.active = next((x for x in self.loaded() if x.spec.kind == '1d' and x.visible), None)
        self.after_change()

    def _tree_current(self, node, _prev):
        if node is None:
            return
        path = node.data(0, QtCore.Qt.ItemDataRole.UserRole)
        it = self.items.get(path) if path else None
        if it is not None and it.visible:
            self._set_active_from(it)
            self.after_change(redraw=it.spec.kind == '1d')

    def _tree_double(self, node, _col):
        path = node.data(0, QtCore.Qt.ItemDataRole.UserRole)
        if path and node.text(1) in ('T1', 'T2'):
            self.open_relax(path)
            return
        if path:
            it = self.load(path)
            if it is not None and it.spec.kind == '2d':
                for other in self.loaded():
                    if other.spec.kind == '2d':
                        other.visible = False
                self.tree.blockSignals(True)
                for n in self._nodes():
                    if n.data(1, QtCore.Qt.ItemDataRole.UserRole) == '2d':
                        n.setCheckState(0, QtCore.Qt.CheckState.Unchecked)
                self.tree.blockSignals(False)
                self.show_paths([path])
            else:
                only_1d = [n for n in self._nodes() if n.data(1, QtCore.Qt.ItemDataRole.UserRole) != '2d']
                self.tree.blockSignals(True)
                for n in only_1d:
                    n.setCheckState(0, QtCore.Qt.CheckState.Unchecked)
                self.tree.blockSignals(False)
                for x in self.loaded():
                    if x.spec.kind == '1d':
                        x.visible = False
                self.show_paths([path])

    def _tree_menu(self, pos):
        node = self.tree.itemAt(pos)
        menu = QtWidgets.QMenu(self)
        path = node.data(0, QtCore.Qt.ItemDataRole.UserRole) if node else None
        if path:
            if node.text(1) in ('T1', 'T2'):
                menu.addAction(f'Fit {node.text(1)}…', lambda: self.open_relax(path))
            else:
                menu.addAction('Show only this', lambda: self._tree_double(node, 0))
            it = self.items.get(path)
            if it is not None and it.spec.kind == '1d':
                menu.addAction('Colour…', lambda: self._pick_colour(it))
            menu.addAction('Open its folder in Explorer', lambda: QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(path if os.path.isdir(path) else os.path.dirname(path))))
        if node is not None and not path:
            g = node
            menu.addAction('Tick all 1D ' + (node.text(0) or ''), lambda: self._tick_group(g, '1d'))
            menu.addAction('Untick all', lambda: self._tick_group(g, None))
            menu.addAction('Remove from the list', lambda: self._remove_group(g))
        if menu.actions():
            menu.exec(self.tree.viewport().mapToGlobal(pos))

    def _tick_group(self, g, kind):
        paths = []
        for k in range(g.childCount()):
            n = g.child(k)
            if n.isHidden():
                continue
            if kind is None:
                n.setCheckState(0, QtCore.Qt.CheckState.Unchecked)
            elif n.data(1, QtCore.Qt.ItemDataRole.UserRole) == kind:
                paths.append(n.data(0, QtCore.Qt.ItemDataRole.UserRole))
        if paths:
            self.show_paths(paths)

    def _remove_group(self, g):
        folder = g.data(0, QtCore.Qt.ItemDataRole.UserRole + 1)
        for k in range(g.childCount()):
            p = g.child(k).data(0, QtCore.Qt.ItemDataRole.UserRole)
            self.items.pop(p, None)
            if p in self.order:
                self.order.remove(p)
        if folder in self.folders:
            self.folders.remove(folder)
        self.tree.takeTopLevelItem(self.tree.indexOfTopLevelItem(g))
        if self.active is not None and self.active.spec.path not in self.items:
            self.active = None
        self.after_change()

    def _pick_colour(self, it):
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(it.color), self, 'Colour of the spectrum')
        if c.isValid():
            it.color = c.name()
            self.draw()

    def close_all(self):
        self.tree.clear()
        self.items.clear(); self.order.clear(); self.folders.clear(); self.run_refs.clear(); self.run_xi.clear()
        self.active = None
        self.session_path = None
        self.after_change()

    # ---- recent
    def _remember_recent(self, p):
        s = theme.settings()
        rec = [x for x in (s.value('recent', []) or []) if x != p]
        if isinstance(rec, str):
            rec = [rec]
        rec.insert(0, p)
        s.setValue('recent', rec[:12])
        self._fill_recent()

    def _fill_recent(self):
        self.recent_menu.clear()
        rec = theme.settings().value('recent', []) or []
        if isinstance(rec, str):
            rec = [rec]
        for p in rec:
            self.recent_menu.addAction(p, lambda pp=p: self.open_paths([pp]))
        self.recent_menu.setEnabled(bool(rec))

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.open_paths(paths)

    # ======================================================================================= state -> widgets
    def shown_1d(self):
        return [it for it in self.loaded() if it.spec.kind == '1d' and it.visible]

    def shown_2d(self):
        return [it for it in self.loaded() if it.spec.kind == '2d' and it.visible]

    def after_change(self, redraw=True):
        if self.active is not None and (self.active.spec.path not in self.items or not self.active.visible):
            self.active = None
        if self.active is None:
            sh = self.shown_1d()
            self.active = sh[-1] if sh else None
        self.refresh_side()
        self.fill_tables()
        if self.active is not None and self.rd_region is not None and self.sec_rd.btn.isChecked() and \
                'Before' not in self.lbl_shape.text():
            m = self.active.line_shape(self.rd_region)
            self.lbl_shape.setText(_shape_text(m, 'Now') if m else '')
        if redraw:
            self.draw()
        self.view2d.set_items(self.shown_2d())

    def refresh_side(self):
        it = self.active
        is1d = self.pages.currentIndex() == 0
        self.side_scroll.setVisible(is1d)
        self.side_scroll.setEnabled(it is not None)
        if it is None:
            self.lbl_active.setText('No 1D spectrum shown')
            self.lbl_info.setText('')
            return
        s = it.spec
        self.lbl_active.setText(s.name)
        bits = [f"{s.info.get('type') or s.nucleus}", f'{s.sf:.1f} MHz' if s.sf else '',
                s.info.get('solvent') or '', f"{s.info['temperature']:.1f} °C" if s.info.get('temperature')
                is not None else '', s.info.get('pulprog') or '']
        title = (s.info.get('title') or '').strip()
        self.lbl_info.setText('  ·  '.join(b for b in bits if b) + (f'\n{title}' if title else ''))
        src = s.proc.get('source')
        if src == 'topspin':
            self.lbl_proc.setText(f"Showing TopSpin's processed spectrum (LB {s.proc.get('lb', 0):g} Hz, "
                                  f"SI {s.proc.get('si', 0)}). Process the FID to change the window or size.")
        elif src == 'fid':
            self.lbl_proc.setText(f"Processed here from the FID: {s.proc.get('window')} LB {s.proc.get('lb'):g} Hz, "
                                  f"{s.proc.get('si')} points.")
        else:
            self.lbl_proc.setText('A processed spectrum from the file (no FID to reprocess).')
        self.b_fid.setEnabled(it.can_reprocess)
        self.sec_phase.setEnabled(it.can_phase)
        p = s.proc
        self.cmb_win.setCurrentIndex(max(0, self.cmb_win.findData(p.get('window', 'em'))))
        self.sp_lb.setValue(float(p.get('lb', 0.3) or 0))
        self.sp_gb.setValue(float(p.get('gb', 0.1) or 0.1))
        self._show_phase(it)
        self.cmb_bl.setCurrentIndex(max(0, self.cmb_bl.findData(it.bl_method)))
        sol = it.solvent()
        if sol:
            self.cmb_solv.setCurrentText(sol)
            w = processing.solvent_shift(sol, it.nucleus, s.info.get('temperature'))
            if w is not None and not self.cb_sup.isChecked():
                self.sp_supp.setValue(w)
        self.lbl_ref.setText(f'Moved by {it.ref_shift:+.4f} ppm from the file.' if it.ref_shift else
                             'As in the file.')

    def _show_phase(self, it):
        for w, v in ((self.sl_ph0, int(round(it.ph0 * 10))), (self.sl_ph1, int(round(it.ph1 * 10))),
                     (self.sp_ph0, it.ph0), (self.sp_ph1, it.ph1)):
            w.blockSignals(True); w.setValue(v); w.blockSignals(False)
        piv = it.ppm[0] + (it.ppm[-1] - it.ppm[0]) * it.pivot
        self.lbl_pivot.setText(f'Pivot {piv:.2f} ppm (in Phase mode, click to move it)')

    def fill_tables(self):
        it = self.active
        for t in (self.t_peaks, self.t_int, self.t_mult, self.t_params, self.t_fit):
            t.blockSignals(True)
            t.setRowCount(0)
        try:
            if it is None:
                self.report.setPlainText('')
                return
            sf = it.spec.sf or 0
            dig = 2 if it.nucleus != '1H' else 3
            for r, (p, h) in enumerate(it.peaks):
                self.t_peaks.insertRow(r)
                self._cell(self.t_peaks, r, 0, f'{p:.{dig}f}', p)
                self._cell(self.t_peaks, r, 1, f'{p * sf:.1f}' if sf else '')
                self._cell(self.t_peaks, r, 2, f'{h:.4g}')
                self._cell(self.t_peaks, r, 3, it.assignment_label('p', p))
            for r, g in enumerate(it.integrals):
                self.t_int.insertRow(r)
                self._cell(self.t_int, r, 0, f"{g['a']:.3f}", (g['a'] + g['b']) / 2)
                self._cell(self.t_int, r, 1, f"{g['b']:.3f}")
                self._cell(self.t_int, r, 2, f"{g['area']:.4g}")
                nh = it.nh(g['area'])
                self._cell(self.t_int, r, 3, f'{nh:.2f}' if nh is not None else '', editable=True)
                c = it.concentration(g['area'])
                self._cell(self.t_int, r, 4, f'{c:.4g}' if c is not None else '')
                self._cell(self.t_int, r, 5, it.assignment_label('i', (g['a'] + g['b']) / 2))
            for r, m in enumerate(it.multiplets):
                self.t_mult.insertRow(r)
                self._cell(self.t_mult, r, 0, f"{m['shift']:.3f}", m['shift'])
                self._cell(self.t_mult, r, 1, m['name'])
                self._cell(self.t_mult, r, 2, ', '.join(f'{j:.1f}' for j in m['js']))
                nh = it.nh(m['area'])
                self._cell(self.t_mult, r, 3, f'{nh:.2f}' if nh is not None else '', editable=True)
                self._cell(self.t_mult, r, 4, f"{m['hi']:.3f} – {m['lo']:.3f}")
                self._cell(self.t_mult, r, 5, str(len(m.get('peaks', []))))
                c = it.concentration(m['area'])
                self._cell(self.t_mult, r, 6, f'{c:.4g}' if c is not None else '')
                self._cell(self.t_mult, r, 7, it.assignment_label('m', m['shift']))
            r = 0
            for f in it.fits:
                for ln in f['lines']:
                    self.t_fit.insertRow(r)
                    self._cell(self.t_fit, r, 0, f"{ln['ppm']:.4f}", ln['ppm'])
                    self._cell(self.t_fit, r, 1, f"{ln['fwhm_hz']:.2f}")
                    self._cell(self.t_fit, r, 2, f"{ln['height']:.4g}")
                    self._cell(self.t_fit, r, 3, f"{ln['area']:.4g}")
                    nh = it.nh(ln['area'])
                    self._cell(self.t_fit, r, 4, f'{nh:.2f}' if nh is not None else '')
                    self._cell(self.t_fit, r, 5, f"{ln['eta']:.2f}")
                    r += 1
            self.tabs.setTabText(3, f'Fitted lines ({r})')
            for k, v in self._param_rows(it):
                r = self.t_params.rowCount(); self.t_params.insertRow(r)
                self._cell(self.t_params, r, 0, k); self._cell(self.t_params, r, 1, v)
            self.report.setPlainText(it.report())
            self.tabs.setTabText(0, f'Peaks ({len(it.peaks)})')
            self.tabs.setTabText(1, f'Integrals ({len(it.integrals)})')
            self.tabs.setTabText(2, f'Multiplets ({len(it.multiplets)})')
        finally:
            for t in (self.t_peaks, self.t_int, self.t_mult, self.t_params, self.t_fit):
                t.blockSignals(False)
            for t in (self.t_peaks, self.t_int, self.t_mult):
                t.resizeColumnsToContents()

    def _param_rows(self, it):
        s = it.spec
        a = s.params
        rows = [('Name', s.name), ('Path', s.path), ('Nucleus', s.nucleus),
                ('Frequency', f'{s.sf:.4f} MHz' if s.sf else ''), ('Title', s.info.get('title', ''))]
        for k, label in (('PULPROG', 'Pulse program'), ('SOLVENT', 'Solvent'), ('NS', 'Scans'), ('DS', 'Dummy scans'),
                         ('TD', 'Time-domain points'), ('SW', 'Sweep width (ppm)'), ('SW_h', 'Sweep width (Hz)'),
                         ('O1', 'O1 (Hz)'), ('D1', 'D1'), ('RG', 'Receiver gain'), ('TE', 'Temperature (K)'),
                         ('PROBHD', 'Probe'), ('INSTRUM', 'Instrument')):
            v = a.get(k)
            if k == 'D1' and isinstance(a.get('D'), list) and len(a['D']) > 1:
                v = f"{a['D'][1]} s"
            if v not in (None, ''):
                rows.append((label, str(v)))
        if isinstance(a.get('DATE'), (int, float)):
            import datetime
            rows.append(('Acquired', datetime.datetime.fromtimestamp(a['DATE']).strftime('%Y-%m-%d %H:%M')))
        p = s.proc
        rows += [('Points', str(s.real.size)), ('Processing', p.get('source', '')),
                 ('Window', f"{p.get('window', '')} LB {p.get('lb', '')} Hz"),
                 ('Phase in file', f"PHC0 {p.get('ph0', 0):.2f}, PHC1 {p.get('ph1', 0):.2f}"),
                 ('Extra phase', f'{it.ph0:.1f}, {it.ph1:.1f}'), ('Reference shift', f'{it.ref_shift:+.4f} ppm'),
                 ('Noise SD', f'{it.noise:.4g}')]
        return rows

    def _cell(self, t, r, c, text, data=None, editable=False):
        cell = QtWidgets.QTableWidgetItem(text)
        if data is not None:
            cell.setData(QtCore.Qt.ItemDataRole.UserRole, data)
        if not editable:
            cell.setFlags(cell.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
        t.setItem(r, c, cell)

    def _int_edited(self, cell):
        it = self.active
        if it is None or cell.column() != 3:
            return
        try:
            n = float(cell.text().replace(',', '.'))
        except ValueError:
            self.fill_tables(); return
        it.set_nh(it.integrals[cell.row()]['area'], n)
        self.fill_tables(); self.draw()

    def _mult_edited(self, cell):
        it = self.active
        if it is None or cell.column() != 3:
            return
        try:
            n = float(cell.text().replace(',', '.'))
        except ValueError:
            self.fill_tables(); return
        it.set_nh(it.multiplets[cell.row()]['area'], n)
        self.fill_tables(); self.draw()

    def _table_jump(self, t, row):
        cell = t.item(row, 0)
        if cell is None or t is self.t_params:
            return
        x = cell.data(QtCore.Qt.ItemDataRole.UserRole)
        if x is None:
            return
        w = 0.15 if self.active.nucleus == '1H' else 4.0
        self.canvas.view = {'x': (x + w, x - w), 'y': {}}
        self.draw()

    def _table_menu(self, t, pos):
        it = self.active
        if it is None or t is self.t_params:
            return
        rows = sorted({i.row() for i in t.selectedIndexes()}, reverse=True)
        menu = QtWidgets.QMenu(self)
        a_del = menu.addAction('Delete the selected rows')
        a_del.setEnabled(bool(rows))
        a_copy = menu.addAction('Copy the table')
        chosen = menu.exec(t.viewport().mapToGlobal(pos))
        if chosen is a_del:
            if t is self.t_fit:
                flat = [(fi, li) for fi, f in enumerate(it.fits) for li in range(len(f['lines']))]
                for r in rows:
                    if r < len(flat):
                        fi, li = flat[r]
                        del it.fits[fi]['lines'][li]
                it.fits = [f for f in it.fits if f['lines']]
                self.fill_tables(); self.draw()
                return
            lst = it.peaks if t is self.t_peaks else it.integrals if t is self.t_int else it.multiplets
            for r in rows:
                if r < len(lst):
                    del lst[r]
            self.fill_tables(); self.draw()
        elif chosen is a_copy:
            QtWidgets.QApplication.clipboard().setText(self._table_text(t))

    @staticmethod
    def _table_text(t, sep='\t'):
        rows = [sep.join(t.horizontalHeaderItem(c).text() for c in range(t.columnCount()))]
        for r in range(t.rowCount()):
            rows.append(sep.join((t.item(r, c).text() if t.item(r, c) else '') for c in range(t.columnCount())))
        return '\n'.join(rows) + '\n'

    # ======================================================================================= drawing (1D)
    def _theme_changed(self):
        for k, a in self.tb_actions.items():
            a.setIcon(icons.icon({'open': 'open', 'stack': 'stack', 'report': 'report', 'export': 'export'}.get(k, k)))
        self.draw()
        self.view2d.draw()

    def _set_stack(self, on):
        for w in (self.cb_stack, self.tb_stack):
            w.blockSignals(True); w.setChecked(on); w.blockSignals(False)
        self.canvas.view = None
        self.draw()

    def _norm_factor(self, it):
        """What a spectrum is divided by in an overlay: its tallest point away from the solvent signal."""
        return it.display_max()

    def draw(self):
        c = self.canvas
        view = c.view
        c.layout(1)
        ax = c.ax
        T = theme.T
        shown = self.shown_1d()
        self._lines = {}
        self.stack1d.setCurrentIndex(0 if not self.items else 1)
        if not self.items:
            self._fill_welcome()
        if not shown:
            ax.text(0.5, 0.5, 'Tick a 1D experiment in the list',
                    ha='center', va='center', transform=ax.transAxes, color=T['muted'])
            ax.set_xticks([]); ax.set_yticks([])
            c.style(); c.draw_idle()
            return
        stack = self.a_stack.isChecked() and len(shown) > 1
        norm = self.a_norm.isChecked() and len(shown) > 1
        off = self.sl_offset.value() / 100.0
        skew = self.sl_skew.value() / 1000.0
        L = appearance.LOOK
        lw = float(L['line_width']) if self.sp_lw.value() == 0.8 else self.sp_lw.value()
        xs = [it.ppm for it in shown]
        full = (max(x.max() for x in xs), min(x.min() for x in xs))
        if self.a_fullsw.isChecked():
            framed = full
        else:                                               # the signals framed, as MestReNova opens a spectrum
            ext = [it.signal_extent() for it in shown]
            framed = (max(e[0] for e in ext), min(e[1] for e in ext))
        xl = view['x'] if view and view.get('x') else framed
        width = abs(full[0] - full[1])
        ymax_all, ymin_all = -np.inf, np.inf
        order = shown if not stack else list(reversed(shown))
        for k, it in enumerate(order):
            y = it.y * it.scale
            if norm:
                y = y / self._norm_factor(it)
            base = 0.0
            dx = 0.0
            if stack:
                base = k * off * (1.0 if norm else self._norm_factor(it))
                dx = -k * skew * width
            ppm = it.ppm + dx
            col = theme.lighten_ink((L['spectrum_colour'] if len(shown) == 1 and L['spectrum_colour'] else None)
                                    or it.color or T['ink'])
            line, = ax.plot(ppm, y + base, color=col, gid='spectrum', lw=lw * (1.25 if it is self.active and len(shown) > 1 else 1),
                            label=it.label(), zorder=3 if it is self.active else 2)
            self._lines[id(it)] = (line, base, (1 / self._norm_factor(it) if norm else 1.0) * it.scale, dx)
            m = (ppm <= max(xl)) & (ppm >= min(xl))
            if m.any():
                ymax_all = max(ymax_all, np.max(y[m] + base)); ymin_all = min(ymin_all, np.min(y[m] + base))
        ax.set_xlim(max(xl), min(xl))
        if view and view.get('y') and 0 in view['y']:
            ax.set_ylim(view['y'][0])
        else:
            span = (ymax_all - ymin_all) if np.isfinite(ymax_all) else 1.0
            top = ymax_all + 0.05 * span
            labels = self.a_labels.isChecked() and self.active is not None and self.active.peaks
            if labels:
                top = ymax_all + 0.45 * span
            bottom = ymin_all - 0.05 * span
            if self.active is not None and self.active.multiplets:
                bottom = ymin_all - 0.32 * span
            elif self.active is not None and self.active.integrals:
                bottom = ymin_all - 0.16 * span
            ax.set_ylim(bottom, top)
        nuc = self.active.nucleus if self.active else shown[0].nucleus
        ax.set_xlabel(f'{_nuc_tex(nuc)}  \u03b4 (ppm)', **appearance.font_kw('axis_size'))
        if L['minor_ticks']:
            ax.minorticks_on()
            ax.tick_params(axis='x', which='minor', length=2.5)
        ax.tick_params(axis='both', labelsize=float(L['tick_size']))
        if L['font_family']:
            for t in ax.get_xticklabels() + ax.get_yticklabels():
                t.set_fontfamily(L['font_family'])
        if len(shown) > 1:
            leg = ax.legend(loc='upper left', fontsize=8, frameon=True, handlelength=1.5)
            leg.set_draggable(True)
        elif self.active is not None and L['title']:
            s_ = self.active.spec
            bits = [s_.name, s_.info.get('type') or s_.nucleus, s_.info.get('solvent') or '',
                    f"{s_.info['temperature']:.0f} \u00b0C" if s_.info.get('temperature') is not None else '']
            ax.set_title('   '.join(b for b in bits if b), loc='left', color=T['muted'], pad=4,
                         **appearance.font_kw('title_size'))
        c.style()
        if L['grid']:                                       # (grid(False, **style) would switch it on)
            ax.grid(True, color=T['fig_grid'], lw=0.5)
        else:
            ax.grid(False)
        if not (self.a_yaxis.isChecked() or L['show_y_axis']):
            ax.set_yticks([])
            for sp in ('left', 'right', 'top'):
                ax.spines[sp].set_visible(L['frame'] == 'box')
        else:
            ax.set_ylabel('Intensity' + (' (normalised)' if norm else ''))
        if self.active is not None and id(self.active) in self._lines:
            self._annotate(ax, self.active)
        if self.active is not None and id(self.active) in self._lines:
            self._draw_extras(ax, self.active)
        self._mol_ax = None
        if self.active is not None and self.active.mol is not None:
            self._draw_structure(ax, self.active)
        if self.mode == 'phase' and self.active is not None:
            it = self.active
            piv = it.ppm[0] + (it.ppm[-1] - it.ppm[0]) * it.pivot
            ax.axvline(piv, color=theme.current_accent, lw=1, ls='--', zorder=1)
        c.view = view
        c.draw_idle()

    def _draw_structure(self, ax, it):
        import molecule
        T = theme.T
        inset = ax.inset_axes(it.mol_box)
        inset._parent_panel = ax                            # events over it belong to the spectrum panel
        inset.patch.set_alpha(0.0)
        shifts = None
        if self.a_molshifts.isChecked():
            shifts = {}
            dig = 2 if it.nucleus == '1H' else 1
            for a in it.assignments:
                for n in a['atoms']:
                    i = it.mol.atom_by_number(n)
                    if i is not None:
                        shifts[i] = (shifts[i] + ', ' if i in shifts else '') + f"{a['ppm']:.{dig}f}"
        assigned = {it.mol.atom_by_number(n) for n in it.assigned_numbers()}
        sel = [self._sel_atom] if getattr(self, '_sel_atom', None) in it.mol.atoms else []
        molecule.draw(inset, it.mol, ink=T['fig_fg'], numbers=self.a_molnums.isChecked(), highlight=sel,
                      assigned=assigned, number_colour=T['accent2'], shifts=shifts,
                      fontsize=float(appearance.LOOK['peak_label_size']) + 1.5)
        if self.mode == 'assign':
            for sp in inset.spines.values():
                sp.set_visible(True); sp.set_color(theme.current_accent); sp.set_linestyle('--')
            inset.set_axis_on(); inset.set_xticks([]); inset.set_yticks([])
        self._mol_ax = inset

    def _in_structure(self, e):
        """(x, y) in the structure's own coordinates when the event is over it, else None."""
        ax = getattr(self, '_mol_ax', None)
        if ax is None or getattr(e, 'x', None) is None or getattr(e, 'y', None) is None:
            return None
        if not ax.get_window_extent().contains(e.x, e.y):
            return None
        return tuple(ax.transData.inverted().transform((e.x, e.y)))

    # ---- structure actions
    def paste_structure(self):
        import molecule
        it = self._need()
        if not it:
            return
        try:
            mol = molecule.Molecule.from_clipboard(QtWidgets.QApplication.clipboard().mimeData())
        except ValueError as e:
            QtWidgets.QMessageBox.information(self, APP_NAME, str(e))
            return
        if it.mol is not None:
            it.replace_molecule(it.mol.updated_from(mol.raw) if mol.raw else mol)
        else:
            it.mol = mol
        self.statusBar().showMessage(f'{it.mol.formula()}: drag it to move, wheel over it to resize, '
                                     'Assign (7) to link atoms and signals', 8000)
        self.after_change()

    def remove_structure(self):
        it = self._need()
        if it and it.mol is not None:
            it.mol = None
            it.assignments = []
            self.after_change()

    def copy_assignments(self):
        it = self._need()
        if not it or not it.assignments:
            return
        rows = ['Atom\tShift (ppm)\tSignal']
        kind = {'m': 'multiplet', 'p': 'peak', 'i': 'integral'}
        for a in sorted(it.assignments, key=lambda q: min(q['atoms'])):
            for n in a['atoms']:
                rows.append(f"{n}\t{a['ppm']:.4f}\t{kind[a['kind']]}")
        QtWidgets.QApplication.clipboard().setText('\n'.join(rows) + '\n')

    def kekulex_exe(self):
        """Kekulex: the installed program, the one set in the settings, or its source next to this project."""
        s = theme.settings().value('kekulex_path', '')
        cands = [s, os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Programs', 'StructureEditor', 'Kekulex.exe'),
                 os.path.join(os.environ.get('ProgramFiles', ''), 'Kekulex', 'Kekulex.exe'),
                 os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Programs', 'Kekulex', 'Kekulex.exe')]
        for c in cands:
            if c and os.path.isfile(c):
                return [c]
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Where is Kekulex?', os.path.expanduser('~'),
                                                        'Kekulex (Kekulex.exe)')
        if path:
            theme.settings().setValue('kekulex_path', path)
            return [path]
        return None

    def edit_in_kekulex(self):
        """The structure opened in Kekulex; each save there (and closing it) brings the drawing back here."""
        import json
        import tempfile
        it = self._need()
        if not it:
            return
        exe = self.kekulex_exe()
        if not exe:
            return
        folder = os.path.join(tempfile.gettempdir(), 'Spinora_structures')
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f'{abs(hash(it.spec.path)) % 10 ** 8}.sed')
        d = it.mol.kekulex_dict() if it.mol is not None else dict(format='structure-editor', version=2, style={},
                                                                   atoms=[], bonds=[])
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump(d, fh, indent=1)
        self._kek_item, self._kek_path = it, path
        self._kek_mtime = os.path.getmtime(path)
        proc = QtCore.QProcess(self)
        proc.finished.connect(lambda *_a: self._kekulex_saved(final=True))
        proc.start(exe[0], exe[1:] + [path])
        self._kek_proc = proc
        watcher = QtCore.QFileSystemWatcher([path], self)
        watcher.fileChanged.connect(lambda _p: QtCore.QTimer.singleShot(300, self._kekulex_saved))
        self._kek_watch = watcher
        self.statusBar().showMessage('Editing in Kekulex: save there (Ctrl+S) and Spinora follows; close it when done',
                                     10000)

    def _kekulex_saved(self, final=False):
        import json
        import molecule
        path, it = getattr(self, '_kek_path', None), getattr(self, '_kek_item', None)
        if not path or it is None or not os.path.isfile(path):
            return
        mt = os.path.getmtime(path)
        if mt != self._kek_mtime:
            self._kek_mtime = mt
            try:
                with open(path, encoding='utf-8') as fh:
                    d = json.load(fh)
                new = it.mol.updated_from(d) if it.mol is not None else molecule.Molecule.from_kekulex(d)
                it.replace_molecule(new)
                self.after_change()
                self.statusBar().showMessage(f'Structure updated from Kekulex: {new.formula()}', 6000)
            except (ValueError, OSError, KeyError) as e:
                applog.log.warning('Kekulex drawing not read: %s', e)
        if final:
            self._kek_path = None
            w = getattr(self, '_kek_watch', None)
            if w is not None:
                w.deleteLater(); self._kek_watch = None
        elif hasattr(self, '_kek_watch') and self._kek_watch is not None and path not in self._kek_watch.files():
            self._kek_watch.addPath(path)                   # some editors replace the file: keep watching it

    def _structure_menu(self, it, atom_id):
        menu = QtWidgets.QMenu(self)
        a_num = menu.addAction(f'Change the number of atom {it.mol.number_of(atom_id)}\u2026') if atom_id is not None \
            else None
        a_clear = None
        if atom_id is not None and it.mol.number_of(atom_id) in it.assigned_numbers():
            a_clear = menu.addAction('Remove its assignments')
        menu.addSeparator()
        a_edit = menu.addAction('Edit in Kekulex\u2026')
        a_rm = menu.addAction('Remove the structure')
        chosen = menu.exec(QtGui.QCursor.pos())
        if chosen is None:
            return
        if chosen is a_num:
            n, ok = QtWidgets.QInputDialog.getInt(self, 'Atom number', 'New number', it.mol.number_of(atom_id) or 1,
                                                  1, 999)
            if ok:
                it.renumber_atom(atom_id, n)
        elif chosen is a_clear:
            num = it.mol.number_of(atom_id)
            for a in list(it.assignments):
                if num in a['atoms']:
                    a['atoms'].remove(num)
                    if not a['atoms']:
                        it.assignments.remove(a)
        elif chosen is a_edit:
            self.edit_in_kekulex(); return
        elif chosen is a_rm:
            self.remove_structure(); return
        self.after_change()

    def _draw_extras(self, ax, it):
        """Fitted lines, the baseline preview (with its points) and the reference deconvolution region."""
        line, base, fac, dx = self._lines[id(it)]
        T = theme.T
        lo, hi = sorted(ax.get_xlim())
        for f in it.fits:
            if f['hi'] < lo or f['lo'] > hi:
                continue
            x = np.linspace(f['hi'], f['lo'], max(50, int(abs(f['hi'] - f['lo']) / abs(it.ppm[1] - it.ppm[0]))))
            a, b, xc = f['baseline']
            total = a + b * (x - xc)
            for ln in f['lines']:
                one = linefit.pseudo_voigt(x, ln['ppm'], ln['height'], ln['fwhm_hz'] / it.spec.sf, ln['eta'])
                total = total + one
                ax.plot(x + dx, (one + a + b * (x - xc)) * fac + base, color=T['accent2'], lw=0.6, alpha=0.8,
                        zorder=4)
            ax.plot(x + dx, total * fac + base, color=T['err'], lw=0.9, ls='--', zorder=5)
        if self.cb_blprev.isChecked():
            method, opts = self._bl_opts()
            try:
                b, mask = it.baseline_estimate(method, **opts)
            except Exception as e:                          # a preview must never break drawing
                applog.log.warning('baseline preview: %s', e)
                b, mask = None, None
            if b is not None:
                yb = b - (it._bl if it._bl is not None and it._bl.size == b.size else 0)
                ax.plot(it.ppm + dx, yb * fac + base, color=T['err'], lw=1.0, ls='--', zorder=5)
                pts = opts.get('points') if method == 'multipoint' else None
                if pts:
                    idx = [int(np.argmin(np.abs(it.ppm - p))) for p in pts]
                    ax.plot(it.ppm[idx] + dx, yb[idx] * fac + base, 'o', ms=5, mfc='none', mec=T['err'], zorder=6)
        if self.rd_region is not None and self.sec_rd.btn.isChecked():
            ax.axvspan(self.rd_region[1] + dx, self.rd_region[0] + dx, color=T['accent2'], alpha=0.12, zorder=0)

    def _annotate(self, ax, it):
        T = theme.T
        line, base, fac, dx = self._lines[id(it)]
        xl = ax.get_xlim(); yl = ax.get_ylim()
        lo, hi = min(xl), max(xl)
        L = appearance.LOOK
        acc2 = appearance.colour('integral_colour', T['accent2'])
        ppm, y = it.ppm, it.y
        # integrals: shaded area, the running integral, the value under the axis
        top_area = max([g['area'] for g in it.integrals] + [m['area'] for m in it.multiplets] + [0]) or 1.0
        h_curve = 0.25 * (yl[1] - yl[0])
        for g in it.integrals:
            if g['b'] > hi or g['a'] < lo:
                continue
            x, cum = processing.integral_curve(ppm, y, g['a'], g['b'])
            if x.size < 2:
                continue
            m = (ppm >= g['b']) & (ppm <= g['a'])
            ax.fill_between(ppm[m] + dx, base, y[m] * fac + base, color=acc2, alpha=0.18, lw=0, zorder=1)
            cum = cum / top_area * h_curve
            top_y = np.max(y[m] * fac + base) if m.any() else base
            if L['integral_curve']:
                ax.plot(x + dx, cum - cum.min() + top_y + 0.03 * (yl[1] - yl[0]), color=acc2, lw=1.0, zorder=4)
            nh = it.nh(g['area'])
            txt = f'{nh:.2f}' if nh is not None else f"{g['area']:.3g}"
            if L['integral_values']:
                ax.annotate(txt, xy=((g['a'] + g['b']) / 2 + dx, 0.01), xycoords=('data', 'axes fraction'),
                            ha='center', va='bottom', color=acc2, rotation=90 if len(it.integrals) > 12 else 0,
                            **appearance.font_kw('integral_label_size'))
            ax.annotate('', xy=(g['a'] + dx, 0.075), xytext=(g['b'] + dx, 0.075), xycoords=('data', 'axes fraction'),
                        arrowprops=dict(arrowstyle='-', color=acc2, lw=1.2))
        # multiplets: a bar over the region; type, shift and H under it, spread apart with leader lines
        mts = [mt for mt in it.multiplets if not (mt['lo'] > hi or mt['hi'] < lo)] if L['multiplet_labels'] else []
        if mts:
            acc = appearance.colour('multiplet_colour', theme.current_accent)
            w_px = max(ax.get_window_extent().width, 1)
            step = (7 * 4.2 * self.canvas.fig.dpi / 72.0) / w_px
            fit = max(1, int(1 / step))
            texts = mts if len(mts) <= fit else sorted(sorted(mts, key=lambda m: -m['area'])[:fit],
                                                       key=lambda m: -m['shift'])
            for mt in mts:
                ax.annotate('', xy=(mt['hi'] + dx, 0.115), xytext=(mt['lo'] + dx, 0.115),
                            xycoords=('data', 'axes fraction'),
                            arrowprops=dict(arrowstyle='|-|,widthA=0.2,widthB=0.2', color=acc, lw=0.9))
            fx = [(xl[0] - (m['shift'] + dx)) / (xl[0] - xl[1]) for m in texts]
            pos = _spread(fx, step)
            for mt, f0, f1 in zip(texts, fx, pos):
                nh = it.nh(mt['area'])
                lab = f"{mt['name']}\n{mt['shift']:.2f}" + (f'\n{nh:.2f}H' if nh is not None else '')
                al = it.assignment_label('m', mt['shift'])
                if al:
                    lab = al + '\n' + lab
                if abs(f1 - f0) > 1e-3:
                    ax.plot([f0, f0, f1], [0.115, 0.13, 0.145], transform=ax.transAxes, color=acc, lw=0.5)
                ax.text(f1, 0.147, lab, transform=ax.transAxes, ha='center', va='bottom', color=acc, **appearance.font_kw('multiplet_label_size'),
                        linespacing=0.95)
        # peak labels, spread so they do not overlap, with leader lines
        if self.a_labels.isChecked():
            pk = [(p, h) for p, h in it.peaks if lo <= p + dx <= hi]
            if pk:
                self._peak_labels(ax, it, pk, base, fac, dx)

    def _peak_labels(self, ax, it, pk, base, fac, dx):
        T = theme.T
        fig = self.canvas.fig
        xl = ax.get_xlim(); yl = ax.get_ylim()
        bbox = ax.get_window_extent()
        w_px = max(bbox.width, 1)
        fs = float(appearance.LOOK['peak_label_size'])
        step = (fs * 1.35 * fig.dpi / 72.0) / w_px          # one label's width in axes fraction
        dig = int(appearance.LOOK['peak_digits']) or (2 if it.nucleus == '1H' else 1)
        if len(pk) > int(1 / step):                         # too many to show: keep the tallest that fit
            keep = sorted(pk, key=lambda q: -q[1])[:int(1 / step)]
            pk = sorted(keep, key=lambda q: -q[0])
        fx = [(xl[0] - (p + dx)) / (xl[0] - xl[1]) for p, _ in pk]          # 0 at the left edge
        pos = _spread(fx, step)
        top_y = []
        for (p, h) in pk:
            yy = h * fac + base
            top_y.append(min(0.80, max(0.0, (yy - yl[0]) / (yl[1] - yl[0]))))
        y_bend = min(0.82, max(top_y) + 0.03) if top_y else 0.82
        y_lab = y_bend + 0.05
        col = appearance.colour('peak_label_colour', T['fig_fg'])
        for (p, h), f0, f1, ty in zip(pk, fx, pos, top_y):
            ax.plot([f0, f0, f1, f1], [ty + 0.01, y_bend, y_lab - 0.015, y_lab], transform=ax.transAxes,
                    color=col, lw=0.5, zorder=4, clip_on=False)
            al = it.assignment_label('p', p)
            ax.text(f1, y_lab + 0.005, f'{p:.{dig}f}' + (f'  {al}' if al else ''), transform=ax.transAxes, rotation=90,
                    ha='center', va='bottom',
                    color=col, clip_on=False, **appearance.font_kw('peak_label_size'))

    # ======================================================================================= mouse (1D)
    def set_mode(self, mode):
        self.mode = mode
        if mode in self.mode_actions:
            self.mode_actions[mode].setChecked(True)
        if mode == 'phase':
            self.sec_phase.btn.setChecked(True)
        if mode == 'reference':
            self.statusBar().showMessage('Click the signal whose shift you know', 6000)
        if mode == 'rdregion':
            self.statusBar().showMessage('Drag across the reference singlet with its shim artefacts, and nothing '
                                         'else', 8000)
        if mode == 'blpoints':
            self.statusBar().showMessage('Click on the baseline to add points; right-click a point to remove it', 8000)
        for btn, m in ((getattr(self, 'b_mp', None), 'blpoints'), (getattr(self, 'b_rdreg', None), 'rdregion')):
            if btn is not None and btn.isChecked() != (mode == m):
                btn.blockSignals(True); btn.setChecked(mode == m); btn.blockSignals(False)
        if mode in ('blpoints', 'rdregion'):
            for a in self.mode_actions.values():
                a.setChecked(False)
            self.mode = mode
            self.draw()
            return
        self.draw()

    ZOOM_NAMES = {'x': 'horizontal (the height follows)', 'xy': 'box', 'y': 'vertical'}

    def cycle_zoom(self):
        order = ['x', 'xy', 'y']
        c = self.canvas
        c.zoom_mode = order[(order.index(c.zoom_mode) + 1) % 3] if c.zoom_mode in order else 'x'
        theme.settings().setValue('zoom_mode', c.zoom_mode)
        self.view2d.canvas.zoom_mode = 'xy'
        self._show_zoom_mode()
        self.statusBar().showMessage(f'Zoom: {self.ZOOM_NAMES[c.zoom_mode]}  (Z changes it)', 4000)

    def _show_zoom_mode(self):
        self.zoom_label.setText(f'Zoom: {self.ZOOM_NAMES.get(self.canvas.zoom_mode, "")}   [Z]')

    def _autoscale_y(self, panel=0):
        """Fit the height to what is in view (after a horizontal zoom): the tallest point, with room for the labels
        above and the integral / multiplet marks below; a huge negative line (presaturated water) does not count."""
        ax = self.canvas.ax
        lo, hi = sorted(ax.get_xlim())
        ymax, ymin = -np.inf, np.inf
        for line in ax.get_lines():
            if line.get_gid() != 'spectrum':
                continue
            x, y = np.asarray(line.get_xdata()), np.asarray(line.get_ydata())
            m = (x >= lo) & (x <= hi)
            if m.any():
                ymax = max(ymax, float(y[m].max())); ymin = min(ymin, float(y[m].min()))
        if not np.isfinite(ymax) or ymax <= ymin:
            return
        span = ymax - max(ymin, ymax - 1.3 * (ymax - ymin))
        ymin = max(ymin, -0.3 * abs(ymax))                   # a deep negative line is cut, not followed
        it = self.active
        top = ymax + (0.45 if (it is not None and it.peaks and self.a_labels.isChecked()) else 0.08) * (ymax - ymin)
        bottom = ymin - (0.32 if it is not None and it.multiplets else
                         0.16 if it is not None and it.integrals else 0.05) * (ymax - ymin)
        ax.set_ylim(bottom, top)

    def _wheel_structure(self, panel, e):
        it = self.active
        if it is None or it.mol is None or self._in_structure(e) is None:
            return False
        f = 1.1 if e.button == 'up' else 1 / 1.1
        x, y, w, h = it.mol_box
        cx, cy = x + w / 2, y + h / 2
        w, h = min(1.0, w * f), min(1.0, h * f)
        it.mol_box = [cx - w / 2, cy - h / 2, w, h]
        self._redraw_timer.start()
        return True

    def _dblclick(self, panel, e):
        it = self.active
        if it is not None and it.mol is not None and self._in_structure(e) is not None:
            self.edit_in_kekulex()
            return True
        return False

    def _hover(self, x, y):
        if x is None:
            self.coords.setText('')
            return
        it = self.active
        if it is not None and it.spec.sf:
            self.coords.setText(f'{x:.4f} ppm   {x * it.spec.sf:.1f} Hz')
        else:
            self.coords.setText(f'{x:.4f} ppm')

    def _click(self, panel, x, y):
        it = self.active
        if it is None or self.mode == 'zoom':
            return False
        dx = self._lines.get(id(it), (None, 0, 1, 0))[3]
        x = x - dx
        if self.mode == 'peak':
            it.add_peak_near(x)
        elif self.mode == 'reference':
            self._ask_reference(it.nearest_peak(x)[0])
            return True
        elif self.mode == 'assign':
            if getattr(self, '_sel_atom', None) is None or it.mol is None:
                self.statusBar().showMessage('First click an atom of the structure', 5000)
                return True
            tol = abs(self.canvas.ax.get_xlim()[0] - self.canvas.ax.get_xlim()[1]) * 0.01
            sig = it.signal_near(x, tol)
            if sig is None:                                 # nothing there yet: label the peak and use it
                p = it.add_peak_near(x)
                sig = ('p', p[0])
            it.assign(sig[0], sig[1], it.mol.number_of(self._sel_atom))
            self._sel_atom = None
            self.fill_tables(); self.draw()
            return True
        elif self.mode == 'phase':
            it.pivot = float(np.clip((x - it.ppm[0]) / (it.ppm[-1] - it.ppm[0]), 0, 1))
            self._show_phase(it)
        elif self.mode == 'blpoints':
            pts = list(it.bl_opts.get('points') or [])
            pts.append(float(x))
            it.bl_opts['points'] = sorted(pts, reverse=True)
            self.cmb_bl.setCurrentIndex(self.cmb_bl.findData('multipoint'))
            self.cb_blprev.setChecked(True)
            self.draw()
            return True
        else:
            return False
        self.fill_tables(); self.draw()
        return True

    def _ask_reference(self, observed):
        it = self.active
        want = processing.solvent_shift(self.cmb_solv.currentText(), it.nucleus, it.spec.info.get('temperature'))
        v, ok = QtWidgets.QInputDialog.getDouble(self, 'Reference', f'This signal (now at {observed:.4f} ppm) is at:',
                                                 want if want is not None and abs(want - observed) < 0.5 else
                                                 round(observed, 3), -1000, 1000, 4)
        if ok:
            before = it.ref_shift
            it.set_reference(observed, v)
            self._propagate_ref(it, before)
            self.canvas.view = None if not self.canvas.view else {
                'x': tuple(a + (v - observed) for a in self.canvas.view['x']) if self.canvas.view.get('x') else None,
                'y': self.canvas.view.get('y', {})}
            self.refresh_side(); self.fill_tables(); self.draw()

    def _grab(self, panel, e):
        self._last_press = (getattr(e, 'x', None), getattr(e, 'y', None))
        it = self.active
        pt = self._in_structure(e) if it is not None and it.mol is not None else None
        if pt is not None and e.button == 1:
            import molecule
            if getattr(e, 'dblclick', False):
                self.edit_in_kekulex()
                return True
            if self.mode == 'assign':
                atom = molecule.nearest_atom(it.mol, *pt, max_dist=0.6)
                if atom is not None and it.mol.atoms[atom]['el'] != 'H':
                    self._sel_atom = atom
                    self.statusBar().showMessage(f'Atom {it.mol.number_of(atom)}: now click its signal', 6000)
                    self.draw()
                    return True
            # drag the structure about
            self._mol_drag = (e.x, e.y, list(it.mol_box))
            return True
        if self.mode not in ('integral', 'multiplet', 'rdregion') or e.button != 1 or self.active is None or \
                e.xdata is None:
            return False
        ax = self.canvas.ax
        span = ax.axvspan(e.xdata, e.xdata, color=theme.T['accent2'] if self.mode == 'integral' else
                          theme.current_accent, alpha=0.2, zorder=0)
        self._drag = (e.xdata, span, e.x)
        return True

    def _drag_move(self, e):
        md = getattr(self, '_mol_drag', None)
        if md is not None and self.active is not None:
            bb = self.canvas.ax.get_window_extent()
            x0, y0, box = md
            self.active.mol_box = [box[0] + (e.x - x0) / bb.width, box[1] + (e.y - y0) / bb.height, box[2], box[3]]
            self._redraw_timer.start()
            return
        if not self._drag or e.xdata is None:
            return
        x0, span, _px = self._drag
        a, b = sorted((x0, e.xdata))
        span.set_x(a); span.set_width(b - a)
        self.canvas.draw_idle()

    def _release(self, panel, e):
        if getattr(self, '_mol_drag', None) is not None:
            self._mol_drag = None
            self.draw()
            return
        if not self._drag:
            return
        x0, span, px = self._drag
        self._drag = None
        span.remove()
        x1 = e.xdata
        it = self.active
        if x1 is None or abs((e.x or px) - px) < 4 or it is None:
            self.canvas.draw_idle()
            return
        dx = self._lines.get(id(it), (None, 0, 1, 0))[3]
        a, b = x0 - dx, x1 - dx
        if self.mode == 'rdregion':
            self.rd_region = (max(a, b), min(a, b))
            self.b_rdreg.setChecked(False)
            self.show_rd_region()
            return
        if self.mode == 'integral':
            it.add_integral(a, b)
        else:
            if it.add_multiplet(a, b) is None:
                self.statusBar().showMessage('No signal in that region', 4000)
        self.fill_tables(); self.draw()

    def _context(self, panel, x, y):
        it = self.active
        if it is None:
            return
        if it.mol is not None and getattr(self, '_mol_ax', None) is not None:
            px, py = getattr(self, '_last_press', (None, None))
            if px is not None and self._mol_ax.get_window_extent().contains(px, py):
                import molecule
                mx, my = self._mol_ax.transData.inverted().transform((px, py))
                self._structure_menu(it, molecule.nearest_atom(it.mol, mx, my, max_dist=0.6))
                return
        if self.mode == 'blpoints' and it.bl_opts.get('points'):      # right-click removes the nearest point
            pts = it.bl_opts['points']
            k = min(range(len(pts)), key=lambda j: abs(pts[j] - x))
            del pts[k]
            self.draw()
            return
        tol = abs(self.canvas.ax.get_xlim()[0] - self.canvas.ax.get_xlim()[1]) * 0.01
        menu = QtWidgets.QMenu(self)
        near_peak = min(it.peaks, key=lambda q: abs(q[0] - x)) if it.peaks else None
        a_peak = menu.addAction('Delete the peak label here')
        a_peak.setEnabled(near_peak is not None and abs(near_peak[0] - x) < tol)
        a_add = menu.addAction('Label the peak here')
        g_here = next((g for g in it.integrals if g['b'] <= x <= g['a']), None)
        m_here = next((m for m in it.multiplets if m['lo'] <= x <= m['hi']), None)
        a_int = menu.addAction('Delete this integral'); a_int.setEnabled(g_here is not None)
        a_mul = menu.addAction('Delete this multiplet'); a_mul.setEnabled(m_here is not None)
        a_nh = menu.addAction('Set the number of H here…')
        a_nh.setEnabled(g_here is not None or m_here is not None)
        menu.addSeparator()
        a_ref = menu.addAction('Reference this signal…')
        chosen = menu.exec(QtGui.QCursor.pos())
        if chosen is None:
            return
        if chosen is a_peak:
            it.remove_peak_near(x, tol)
        elif chosen is a_add:
            it.add_peak_near(x)
        elif chosen is a_int:
            it.integrals.remove(g_here)
        elif chosen is a_mul:
            it.multiplets.remove(m_here)
        elif chosen is a_nh:
            area = (m_here or g_here)['area']
            cur = it.nh(area) or 1.0
            v, ok = QtWidgets.QInputDialog.getDouble(self, 'Number of H', 'This signal is', round(cur, 2), 0.01, 1e4, 2)
            if ok:
                it.set_nh(area, v)
        elif chosen is a_ref:
            self._ask_reference(it.nearest_peak(x, tol)[0])
            return
        self.fill_tables(); self.draw()

    # ======================================================================================= actions
    def _need(self):
        if self.active is None:
            QtWidgets.QMessageBox.information(self, APP_NAME, 'Show a 1D spectrum first (tick it in the list).')
            return None
        return self.active

    def _phase_from_slider(self):
        it = self.active
        if it is None:
            return
        it.set_phase(self.sl_ph0.value() / 10.0, self.sl_ph1.value() / 10.0)
        self._show_phase(it)
        self._redraw_timer.start()

    def _phase_from_spin(self):
        it = self.active
        if it is None:
            return
        it.set_phase(self.sp_ph0.value(), self.sp_ph1.value())
        self._show_phase(it)
        self._redraw_timer.start()

    def _nudge_phase(self, d):
        it = self._need()
        if it:
            it.set_phase(((it.ph0 + d + 180) % 360) - 180, it.ph1)
            self._show_phase(it); self.after_change()

    def do_auto_phase(self, every=False):
        it = self._need()
        if not it:
            return
        if every:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
            try:
                for x in self.shown_1d():
                    if x.can_phase:
                        x.auto_phase(self.cmb_phm.currentData(), first_order=not self.cb_ph0only.isChecked())
                        x.refresh_areas()
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
            self.after_change()
            return
        if not it.can_phase:
            QtWidgets.QMessageBox.information(self, APP_NAME, 'This spectrum has no imaginary part, so it cannot be '
                                              'phased (process the FID, or open the Bruker folder instead).')
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            it.auto_phase(self.cmb_phm.currentData(), first_order=not self.cb_ph0only.isChecked())
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        it.refresh_areas()
        self.after_change()

    def do_reset_phase(self):
        it = self._need()
        if it:
            it.set_phase(0, 0, 0.5)
            it.refresh_areas()
            self.after_change()

    def _bl_opts(self):
        method = self.cmb_bl.currentData()
        it = self.active
        pts = it.bl_opts.get('points') if it is not None else None
        order = self.sp_blo.value() if method in ('poly', 'bernstein') or (method == 'multipoint' and
                                                                          self.cmb_mp.currentData() == 'poly') else None
        return method, dict(detector=self.cmb_det.currentData(), order=order, log_lambda=self.sp_bls.value(),
                            points=pts, point_kind=self.cmb_mp.currentData())

    def do_baseline(self, method, every=False):
        it = self._need()
        if not it:
            return
        m, opts = self._bl_opts()
        method = method or m
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            for x in (self.shown_1d() if every else [it]):
                x.apply_baseline(method, **opts)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.cb_blprev.setChecked(False)
        self.after_change()

    def do_auto_blpoints(self):
        it = self._need()
        if not it:
            return
        it.bl_opts['points'] = None
        b, _m = it.baseline_estimate('multipoint', point_kind=self.cmb_mp.currentData())
        mask = baseline_mod.baseline_points(it.y, self.cmb_det.currentData(), it.ppm)
        idx = baseline_mod.auto_points(it.y, mask)
        it.bl_opts['points'] = [float(it.ppm[i]) for i in idx]
        self.cmb_bl.setCurrentIndex(self.cmb_bl.findData('multipoint'))
        self.cb_blprev.setChecked(True)
        self.draw()

    def do_clear_blpoints(self):
        it = self._need()
        if it:
            it.bl_opts['points'] = None
            self.draw()

    # ---- line shape
    def do_find_reference(self):
        it = self._need()
        if not it:
            return
        ref = self.cmb_rdref.currentData()
        reg = it.find_reference('CHCl3' if ref == 'CHCl3' else 'TSP')
        if reg is None:
            QtWidgets.QMessageBox.information(self, APP_NAME, 'No reference singlet was found there. Use "Drag the '
                                              'region" across a clean singlet.')
            return
        self.rd_region = reg
        self.show_rd_region()

    def show_rd_region(self):
        it = self.active
        if self.rd_region is None or it is None:
            self.lbl_rdreg.setText('No region')
            self.lbl_shape.setText('')
            return
        hi, lo = max(self.rd_region), min(self.rd_region)
        self.lbl_rdreg.setText(f'Region {hi:.3f} \u2013 {lo:.3f} ppm ({(hi - lo) * (it.spec.sf or 0):.0f} Hz)')
        m = it.line_shape(self.rd_region)
        self.lbl_shape.setText(_shape_text(m, 'Now') if m else '')
        self.draw()

    def do_refdecon(self, every=False):
        it = self._need()
        if not it:
            return
        if self.rd_region is None:
            self.do_find_reference()
            if self.rd_region is None:
                return
        ref = self.cmb_rdref.currentData()
        width = self.sp_rdw.value() or None
        shape = self.cmb_rdshape.currentData()
        targets = [x for x in self.shown_1d() if x.can_phase] if every else [it]
        msgs = []
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            for x in targets:
                region = self.rd_region
                if x is not it:                             # each spectrum's own line: re-centred on its maximum
                    c = (self.rd_region[0] + self.rd_region[1]) / 2
                    half = abs(self.rd_region[0] - self.rd_region[1]) / 2
                    m = (x.ppm > c - half) & (x.ppm < c + half)
                    if m.sum() < 5:
                        continue
                    c2 = float(x.ppm[np.flatnonzero(m)[int(np.argmax(x.y[m]))]])
                    region = (c2 + half, c2 - half)
                before = x.line_shape(region)
                try:
                    if x.rd is not None:
                        x.undo_refdecon()
                    x.apply_refdecon(region, width, shape, ref)
                except ValueError as e:
                    msgs.append(f'{x.name}: {e}')
                    continue
                after = x.line_shape(region)
                if x is it and before and after:
                    self.lbl_shape.setText(_shape_text(before, 'Before') + '\n' + _shape_text(after, 'After'))
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if msgs:
            QtWidgets.QMessageBox.warning(self, APP_NAME, '\n'.join(msgs))
        self.after_change()

    def do_undo_refdecon(self):
        it = self._need()
        if it and it.rd is not None:
            it.undo_refdecon()
            self.show_rd_region()
            self.after_change()

    def do_solvent_ref(self):
        it = self._need()
        if not it:
            return
        name = self.cmb_solv.currentText()
        before = it.ref_shift
        res = it.solvent_reference(name)
        if res is None:
            QtWidgets.QMessageBox.information(self, APP_NAME, f'No {name} signal was found near where it should be '
                                              f'for {it.nucleus}. Use "Click a signal" instead.')
            return
        obs, want = res
        self._propagate_ref(it, before)
        self.statusBar().showMessage(f'{name}: the signal at {obs:.3f} ppm is now {want:.3f} ppm', 8000)
        self.canvas.view = None
        self.after_change()

    def do_zero_ref(self):
        it = self._need()
        if not it:
            return
        w = 0.4 if it.nucleus == '1H' else 4.0
        pk = processing.pick_peaks(it.ppm, it.y, snr=5, region=(-w, w))
        if not pk:
            QtWidgets.QMessageBox.information(self, APP_NAME, 'No signal was found near 0 ppm.')
            return
        p = max(pk, key=lambda q: q[1])[0]
        before = it.ref_shift
        it.set_reference(p, 0.0)
        self._propagate_ref(it, before)
        self.statusBar().showMessage(f'The signal at {p:.3f} ppm is now 0.000 ppm', 8000)
        self.canvas.view = None
        self.after_change()

    def _propagate_ref(self, it, before):
        """Referencing one spectrum moves every spectrum of the same run (folder) for that nucleus, 1D and the
        matching axis of the 2Ds, opened now or later (Process > Reference the whole run)."""
        delta = it.ref_shift - before
        if not delta or not self.a_runref.isChecked():
            return
        folder = os.path.dirname(it.spec.path)
        key = (folder, it.nucleus)
        self.run_refs[key] = self.run_refs.get(key, 0.0) + delta
        for other in self.loaded():
            if other is it or os.path.dirname(other.spec.path) != folder:
                continue
            workspace.shift_reference(other, it.nucleus, delta)

    def do_unified_ref(self):
        """13C, 15N, 31P ... spectra and 2D axes of the run referenced from its 1H spectrum's reference (IUPAC Xi;
        DSS ratios in water, TMS ratios otherwise)."""
        it = self.active
        two_d = self.pages.currentIndex() == 1 and self.view2d.item is not None
        base = self.view2d.item if two_d else it
        if base is None:
            self._need()
            return
        folder = os.path.dirname(base.spec.path)
        h = it if (it is not None and it.nucleus == '1H' and os.path.dirname(it.spec.path) == folder) else None
        if h is None:
            h = next((x for x in self.loaded() if x.spec.kind == '1d' and x.nucleus == '1H' and
                      os.path.dirname(x.spec.path) == folder and x.ref_shift), None)
        if h is None:
            QtWidgets.QMessageBox.information(self, APP_NAME, 'Reference a 1H spectrum of this run first (to the '
                                              'solvent, to TSP / DSS / TMS = 0 or to any signal); the other nuclei '
                                              'follow from it.')
            return
        solvent = processing.solvent_name(h.spec.info.get('solvent', '')) or ''
        std = 'DSS' if solvent in ('D2O',) else 'TMS'
        nu0 = workspace.zero_frequency(h)
        self.run_xi[folder] = (nu0, std)
        changed = []
        for x in self.loaded():
            if os.path.dirname(x.spec.path) != folder or x is h:
                continue
            for n in workspace.apply_unified(x, nu0, std):
                if n != '1H':
                    changed.append(f'{x.spec.info.get("expno") or x.name} {n}')
        self.statusBar().showMessage(f'Unified scale ({std} ratios) from {h.name}: ' + (', '.join(changed) or
                                     'no other nuclei open yet; they follow when opened'), 10000)
        self.canvas.view = None
        self.after_change()
        self.view2d.draw()

    def do_unref(self):
        it = self._need()
        if it and it.ref_shift:
            before = it.ref_shift
            it.set_reference(it.ref_shift, 0.0)
            it.ref_shift = 0.0
            self._propagate_ref(it, before)
            self.canvas.view = None
            self.after_change()

    def show_appearance(self):
        dlg = appearance.AppearanceDialog(self, on_change=lambda: (self.draw(), self.view2d.draw()))
        self._appearance_dialog = dlg
        dlg.show()

    def show_processing_dialog(self):
        """MestReNova / TopSpin style processing settings for the spectrum in front (1D or 2D)."""
        import processing_dialog as pdlg
        if self.pages.currentIndex() == 1:
            it = self.view2d.item
            if it is None:
                return
            if not it.can_reprocess:
                QtWidgets.QMessageBox.information(self, APP_NAME, 'TopSpin processed this 2D and its ser file is not '
                                                  'here, so it can only be shown as it is.')
                return
            dlg = pdlg.ProcessingDialog2D(it, self)
            dlg.applied.connect(self._apply_2d_processing)
        else:
            it = self._need()
            if not it:
                return
            dlg = pdlg.ProcessingDialog1D(it, self)
            dlg.applied.connect(self._apply_1d_processing)
        self._proc_dialog = dlg
        dlg.show()

    def _apply_1d_processing(self, opts, every):
        import processing_dialog as pdlg
        targets = self.shown_1d() if every else [self.active]
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            for it in targets:
                if it is not None:
                    pdlg.apply_1d(it, opts)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.canvas.view = None
        self.after_change()

    def _apply_2d_processing(self, opts, every):
        targets = [x for x in self.shown_2d() if x.can_reprocess] if every else [self.view2d.item]
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            for it in targets:
                it.reprocess(opts)
                it.spec.proc['user'] = True
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.view2d.canvas.view = None
        self.view2d.set_items(self.shown_2d())

    def show_lineshape(self):
        self.sec_rd.btn.setChecked(True)
        self.side_scroll.ensureWidgetVisible(self.lbl_shape)
        if self.rd_region is None and self.active is not None:
            self.do_find_reference()

    def do_reprocess(self):
        it = self._need()
        if not it:
            return
        if not it.can_reprocess:
            QtWidgets.QMessageBox.information(self, APP_NAME, 'There is no FID for this spectrum.')
            return
        self.sec_proc.btn.setChecked(True)
        self.side_scroll.ensureWidgetVisible(self.b_fid)

    def do_reprocess_now(self):
        it = self._need()
        if not it or not it.can_reprocess:
            return
        # the extra phase turns about its pivot: as PHC0 / PHC1 (about the left edge) that is
        # ph0 - ph1 * pivot and ph1
        opts = dict(window=self.cmb_win.currentData(), lb=self.sp_lb.value(), gb=self.sp_gb.value(),
                    zf=self.cmb_zf.currentData(), ph0=it.spec.proc.get('ph0', 0) + it.ph0 - it.ph1 * it.pivot,
                    ph1=it.spec.proc.get('ph1', 0) + it.ph1, dc=self.cb_dc.isChecked(), lp_back=self.sp_lpb.value(),
                    lp_fwd=self.cmb_lpf.currentData(),
                    suppress_ppm=(self.sp_supp.value() - it.ref_shift) if self.cb_sup.isChecked() else None,
                    suppress_hz=self.sp_supw.value())
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            it.reprocess(opts)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.after_change()

    def do_pick(self):
        it = self._need()
        if it:
            lo, hi = sorted(self.canvas.ax.get_xlim())
            whole = abs(hi - lo) >= 0.95 * abs(it.ppm[0] - it.ppm[-1])
            it.auto_peaks(snr=self.sp_snr.value(), region=None if whole else (hi, lo))
            self.after_change()
            self.statusBar().showMessage(f'{len(it.peaks)} peaks' + ('' if whole else ' in the zoomed range'), 5000)

    def do_auto_integrals(self):
        it = self._need()
        if it:
            it.auto_integrals(snr=self.sp_snr.value())
            self.after_change()

    def do_relax(self):
        """The T1 / T2 window for the selected relaxation run (or the only / first one in the list)."""
        node = self.tree.currentItem()
        runs = [n for n in self._nodes() if n.text(1) in ('T1', 'T2')]
        if node is not None and node.text(1) in ('T1', 'T2'):
            return self.open_relax(node.data(0, QtCore.Qt.ItemDataRole.UserRole))
        if len(runs) == 1:
            return self.open_relax(runs[0].data(0, QtCore.Qt.ItemDataRole.UserRole))
        if runs:
            names = [f'{n.parent().text(0) if n.parent() else ""} / {n.text(0)}  ({n.text(1)})' for n in runs]
            name, ok = QtWidgets.QInputDialog.getItem(self, 'T1 / T2 relaxation', 'Relaxation series:', names, 0,
                                                      False)
            if ok:
                self.open_relax(runs[names.index(name)].data(0, QtCore.Qt.ItemDataRole.UserRole))
            return
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, 'A T1 / T2 experiment (or the folder of its run)',
                                                            theme.settings().value('last_dir', ''))
        if not folder:
            return
        if relax.is_relaxation(folder):
            return self.open_relax(folder)
        found = [e.path for e in nmrdata.scan(folder) if relax.is_relaxation(e.path)]
        if not found:
            QtWidgets.QMessageBox.information(self, APP_NAME, 'No T1 / T2 series (t1ir, t1sr, cpmg ... with a ser '
                                              f'file) in\n{folder}')
            return
        self.open_paths([folder], show=False)
        self.open_relax(found[0])

    def open_relax(self, path):
        if not hasattr(self, '_relax'):
            self._relax = {}
        s = self._relax.get(path)
        if s is None:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
            self.statusBar().showMessage('Transforming the spectra of the relaxation series…')
            QtWidgets.QApplication.processEvents()
            try:
                s = relax.Series(path)
            except Exception as e:
                applog.log.warning('relaxation %s: %s', path, e, exc_info=True)
                QtWidgets.QApplication.restoreOverrideCursor()
                QtWidgets.QMessageBox.warning(self, APP_NAME, f'Could not read the relaxation series\n{path}\n\n{e}')
                return
            finally:
                self.statusBar().clearMessage()
            QtWidgets.QApplication.restoreOverrideCursor()
            self._relax[path] = s
        import relax_dialog
        dlg = relax_dialog.RelaxDialog(s, self)
        dlg.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        dlg.show()
        return dlg

    def do_series(self):
        it = self._need()
        if not it:
            return
        shown = self.shown_1d()
        if len(shown) < 3 or it not in shown:
            QtWidgets.QMessageBox.information(self, APP_NAME, 'Show three or more spectra of the series (tick them), '
                                              'with the one to choose the signals in selected.')
            return
        temps = [x.spec.info.get('temperature') for x in shown]
        if all(t is not None for t in temps) and len(set(temps)) > 1:
            values, unit = temps, '\u00b0C'
        else:
            values, unit = list(range(1, len(shown) + 1)), 'spectrum'
        if not (it.multiplets or it.integrals or it.peaks):
            it.auto_multiplets(snr=self.sp_snr.value())
            self.after_change()
        if it.multiplets:
            sig = [(f"{m['name']} {m['shift']:.2f}", m['lo'], m['hi']) for m in it.multiplets]
        elif it.integrals:
            sig = [(f"{(g['a'] + g['b']) / 2:.2f}", g['b'], g['a']) for g in it.integrals]
        else:
            w = 0.01 if it.nucleus == '1H' else 0.3
            sig = [(f'{p:.3f}', p - w, p + w) for p, _h in it.peaks]
        if not sig:
            QtWidgets.QMessageBox.information(self, APP_NAME, 'No signals to follow: pick peaks or multiplets first.')
            return
        from series_dialog import SeriesDialog
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            dlg = SeriesDialog(shown, it, sig, values, unit, self)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self._series_dialog = dlg
        dlg.exec()

    def quant_signals(self, it):
        """[(label, area, centre ppm)] of the multiplets and integrals: the choices for the qNMR standard."""
        out = [(f"{m['name']} {m['shift']:.3f}", m['area'], m['shift']) for m in it.multiplets]
        out += [(f"{g['a']:.3f} \u2013 {g['b']:.3f}", g['area'], (g['a'] + g['b']) / 2) for g in it.integrals]
        return out

    def do_quant(self):
        it = self._need()
        if not it:
            return
        sigs = self.quant_signals(it)
        if not sigs:
            QtWidgets.QMessageBox.information(self, APP_NAME, 'Integrate or find the multiplets first; one of them '
                                              'is the standard.')
            return
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle('Concentrations from a standard')
        form = QtWidgets.QFormLayout(dlg)
        cmb = QtWidgets.QComboBox()
        for lab, _a, _c in sigs:
            cmb.addItem(lab)
        near0 = next((k for k, (_l, _a, c) in enumerate(sigs) if abs(c) < 0.1), None)
        cmb.setCurrentIndex(near0 or 0)
        sp_h = QtWidgets.QSpinBox(); sp_h.setRange(1, 99); sp_h.setValue(9 if near0 is not None else 1)
        sp_c = dspin(0.0001, 1e6, (it.quant or {}).get('conc', 1.0), 0.1, 4, ' mM', 120)
        form.addRow('The standard', cmb)
        form.addRow('Its protons', sp_h)
        form.addRow('Its concentration', sp_c)
        note = QtWidgets.QLabel('TSP / DSS: 9 H. Every other signal uses its own H count (rounded) from the H column. '
                                'Quantitative only with a long relaxation delay (D1 at least 5 T1).')
        note.setWordWrap(True)
        form.addRow(note)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok |
                                        QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(dlg.accept); bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        theme.register_window(dlg)
        self._quant_dialog = (dlg, cmb, sp_h, sp_c)
        if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        self.set_quant(it, cmb.currentIndex(), sp_h.value(), sp_c.value())

    def set_quant(self, it, index, nh, conc):
        lab, area, _c = self.quant_signals(it)[index]
        it.quant = dict(area=float(area), nh=int(nh), conc=float(conc), label=lab)
        self.fill_tables()
        self.tabs.setCurrentIndex(2 if it.multiplets else 1)

    def do_fit_lines(self):
        it = self._need()
        if not it:
            return
        lo, hi = sorted(self.canvas.ax.get_xlim())
        whole = abs(hi - lo) >= 0.95 * abs(it.ppm[0] - it.ppm[-1])
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            n = it.fit_lines(None if whole else (hi, lo), snr=self.sp_snr.value())
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.after_change()
        self.tabs.setCurrentIndex(3)
        self.statusBar().showMessage(f'{n} lines fitted' + ('' if whole else ' in the zoomed range'), 6000)

    def do_auto_multiplets(self):
        it = self._need()
        if it:
            it.multiplets_from_fit = self.cb_fitmult.isChecked()
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
            try:
                it.auto_multiplets(snr=self.sp_snr.value())
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
            self.after_change()
            self.tabs.setCurrentIndex(2)

    def _clear(self, what):
        it = self._need()
        if not it:
            return
        if what in ('peaks', 'all'):
            it.peaks = []
        if what in ('integrals', 'all'):
            it.integrals = []
        if what in ('multiplets', 'all'):
            it.multiplets = []
        if what in ('fits', 'all'):
            it.fits = []
        if what == 'all':
            it.h_per_area = None
        self.after_change()

    def copy_report(self):
        it = self._need()
        if it:
            text = it.report()
            QtWidgets.QApplication.clipboard().setText(text)
            self.statusBar().showMessage('Report line copied' if text else 'Nothing to report yet: pick peaks or '
                                         'multiplets first', 5000)

    def show_report(self):
        self.tabs.setCurrentIndex(4)
        if self.active is not None and not (self.active.multiplets or self.active.integrals or self.active.peaks):
            self.statusBar().showMessage('Pick peaks (13C) or multiplets (1H) first; the report follows them', 6000)

    # ======================================================================================= export
    def export_figure(self):
        two_d = self.pages.currentIndex() == 1
        canvas = self.view2d.canvas if two_d else self.canvas
        start = theme.settings().value('last_export', os.path.expanduser('~'))
        name = (self.view2d.item.name if two_d and self.view2d.item else
                self.active.name if self.active else 'spectrum').replace(' / ', '_').replace('/', '_')
        path, flt = QtWidgets.QFileDialog.getSaveFileName(
            self, 'Export figure', os.path.join(start, name + '.png'),
            'PNG image (*.png);;SVG drawing (*.svg);;PDF (*.pdf);;TIFF image (*.tif)')
        if not path:
            return
        theme.settings().setValue('last_export', os.path.dirname(path))
        self.save_figure(canvas, path, redraw=(self.view2d.draw if two_d else self.draw))
        self.statusBar().showMessage(f'Saved {path}', 6000)

    def save_figure(self, canvas, path, redraw, dpi=300):
        """Always on a white page with dark lines, whatever the screen theme."""
        was_dark = theme.plot_dark()
        if was_dark:
            theme.set('light'); redraw(); canvas.draw()
        try:
            canvas.fig.savefig(path, dpi=dpi, facecolor='white', bbox_inches='tight')
        finally:
            if was_dark:
                theme.set('dark'); redraw()

    def export_data(self):
        shown = self.shown_1d()
        if not shown:
            return
        start = theme.settings().value('last_export', os.path.expanduser('~'))
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Export spectrum data', os.path.join(
            start, (self.active or shown[0]).name.replace(' / ', '_') + '.csv'), 'CSV (*.csv)')
        if not path:
            return
        theme.settings().setValue('last_export', os.path.dirname(path))
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            if len(shown) == 1:
                w.writerow(['ppm', shown[0].name])
                for x, y in zip(shown[0].ppm, shown[0].y):
                    w.writerow([f'{x:.6f}', f'{y:.6g}'])
            else:                                           # one ppm / intensity column pair per spectrum
                w.writerow(sum([[f'ppm ({it.name})', it.name] for it in shown], []))
                n = max(it.y.size for it in shown)
                for i in range(n):
                    row = []
                    for it in shown:
                        row += [f'{it.ppm[i]:.6f}', f'{it.y[i]:.6g}'] if i < it.y.size else ['', '']
                    w.writerow(row)
        self.statusBar().showMessage(f'Saved {path}', 6000)

    def export_tables(self):
        start = theme.settings().value('last_export', os.path.expanduser('~'))
        two_d = self.pages.currentIndex() == 1
        base = (self.view2d.item.name if two_d and self.view2d.item else self.active.name if self.active else 'tables')
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Export tables', os.path.join(
            start, base.replace(' / ', '_') + '_tables.csv'), 'CSV (*.csv)')
        if not path:
            return
        with open(path, 'w', encoding='utf-8', newline='') as f:
            if two_d:
                f.write(self.view2d.peaks_csv())
            else:
                for t, name in ((self.t_peaks, 'Peaks'), (self.t_int, 'Integrals'), (self.t_mult, 'Multiplets')):
                    f.write(f'{name}\n')
                    f.write(self._table_text(t, sep=','))
                    f.write('\n')
                if self.active is not None:
                    f.write('Report\n"' + self.active.report().replace('"', '""') + '"\n')
        self.statusBar().showMessage(f'Saved {path}', 6000)

    # ======================================================================================= session
    def save_session(self, as_=False):
        if not self.items:
            return
        path = self.session_path
        if as_ or not path:
            start = theme.settings().value('last_dir', os.path.expanduser('~'))
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save session', os.path.join(start, 'session.spn'),
                                                            'Spinora session (*.spn)')
            if not path:
                return
        extra = dict(stack=self.a_stack.isChecked(), active=self.active.spec.path if self.active else None,
                     run_refs=[[f, n, d] for (f, n), d in self.run_refs.items()],
                     run_xi=[[f, nu, std] for f, (nu, std) in self.run_xi.items()],
                     look=dict(appearance.LOOK),
                     view=self.canvas.view and {'x': self.canvas.view.get('x')})
        workspace.save_session(path, self.loaded(), self.folders, extra)
        self.session_path = path
        self.setWindowTitle(f'{APP_NAME} {__version__} – {os.path.basename(path)}')
        self.statusBar().showMessage(f'Saved {path}', 5000)

    def open_session_dialog(self):
        start = theme.settings().value('last_dir', os.path.expanduser('~'))
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Open session', start, 'Spinora session (*.spn)')
        if path:
            self.open_session(path)

    def open_session(self, path):
        try:
            folders, entries, extra = workspace.load_session(path)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, APP_NAME, f'Could not open the session\n{path}\n\n{e}')
            return
        self.close_all()
        self.run_refs = {(f, n): d for f, n, d in extra.get('run_refs', [])}
        self.run_xi = {f: (nu, std) for f, nu, std in extra.get('run_xi', [])}
        if extra.get('look'):                               # the session's own appearance
            appearance.LOOK.update({k: v for k, v in extra['look'].items() if k in appearance.DEFAULTS})
        for f in folders:
            if os.path.isdir(f):
                self.add_folder(f, show=False)
        missing = []
        self.tree.blockSignals(True)
        for it, st, err in entries:
            if it is None:
                missing.append(f"{st.get('path')}: {err}")
                continue
            p = it.spec.path
            self.items[p] = it
            self.order.append(p)
            n = self._find_node(p)
            if n is None:
                parent = self._group_node(os.path.dirname(p))
                n = QtWidgets.QTreeWidgetItem(parent)
                n.setData(0, QtCore.Qt.ItemDataRole.UserRole, p)
                n.setData(1, QtCore.Qt.ItemDataRole.UserRole, it.spec.kind)
                n.setText(0, it.spec.info.get('expno') or os.path.basename(p))
                n.setText(1, it.spec.info.get('type', ''))
                n.setFlags(n.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            n.setCheckState(0, QtCore.Qt.CheckState.Checked if it.visible else QtCore.Qt.CheckState.Unchecked)
            if it.spec.kind == '1d' and not it.color:
                it.color = COLORS[len(self.order) % len(COLORS)]
        self.tree.blockSignals(False)
        self.tree.expandAll()
        self.active = self.items.get(extra.get('active')) if extra.get('active') else None
        self._set_stack(bool(extra.get('stack')))
        self.session_path = path
        self.setWindowTitle(f'{APP_NAME} {__version__} – {os.path.basename(path)}')
        self.after_change()
        if missing:
            QtWidgets.QMessageBox.warning(self, APP_NAME, 'Some spectra of the session could not be opened:\n\n' +
                                          '\n'.join(missing))

    # ======================================================================================= help
    def show_help(self):
        QtWidgets.QMessageBox.information(self, f'{APP_NAME} – mouse and keys', HELP)

    def show_about(self):
        QtWidgets.QMessageBox.about(self, f'About {APP_NAME}', f'<b>{APP_NAME}</b> {__version__}<br>'
                                    'NMR spectrum viewer and processor.<br><br>'
                                    'Reads Bruker TopSpin folders (1D, 2D, raw 1D FIDs), JCAMP-DX, Varian/Agilent 1D '
                                    'and ppm/intensity text.<br><br>'
                                    f'Log file: {applog.LOG_FILE}')

    def closeEvent(self, e):
        theme.save_geometry(self, 'main')
        super().closeEvent(e)


HELP = """Experiments: Open folder scans a folder (an NMR run, or a folder of runs) for every experiment.
Tick experiments to show them; double-click shows only that one. 2D experiments open on the 2D page.

Mouse on a spectrum (Zoom mode):
  drag a box: zoom      wheel: zoom across      Ctrl+wheel: zoom up/down
  right-drag: pan       double-click or F: the whole spectrum      right-click: menu

Modes (toolbar or keys 1-6):
  1 Zoom   2 Peaks (click a signal)   3 Integrate (drag across)   4 Multiplet (drag across)
  5 Reference (click a signal, type its shift)   6 Phase (sliders on the right; click = pivot)

Ctrl+Shift+P auto phase (APKM, as TopSpin's apkm)    Ctrl+B baseline (Whittaker)    Ctrl+R reference to the solvent
Line shape: reference deconvolution with TSP / DSS / TMS / CHCl3 or any clean singlet corrects a poor shim in
every line of the spectrum (Process > Line shape)
Ctrl+P pick peaks    Ctrl+I integrate    Ctrl+M multiplets    Ctrl+Shift+F fit lines (deconvolution)    Ctrl+Shift+C copy the report line
Ctrl+T stack    Ctrl+E export the figure    Ctrl+S save the session

2D page: - / + move the lowest contour level; Pick cross peaks lists them; click a row to zoom to it."""


BADGE_COLOURS = {'1H': '#1F4E9A', '13C': '#1F8A4C', 'DEPT': '#2E8B57', 'DEPT-135': '#2E8B57', 'APT': '#2E8B57',
                 'COSY': '#6A3FA0', 'TOCSY': '#8E44AD', 'NOESY': '#AD1457', 'ROESY': '#AD1457', 'HSQC': '#D35400',
                 'HMQC': '#D35400', 'HMBC': '#C0392B', 'DOSY': '#00838F', '15N': '#7F6000', '19F': '#00838F',
                 '31P': '#7F6000', 'T1': '#00695C', 'T2': '#00695C'}
_badges = {}


def type_badge(text, kind):
    """A small rounded colour mark for the experiment list (by type: 1H blue, 13C green, COSY violet, HSQC orange
    ...), a square for 2D."""
    col = BADGE_COLOURS.get(text, '#455A64' if kind == '2d' else '#607D8B')
    key = (col, kind)
    if key not in _badges:
        pm = QtGui.QPixmap(24, 24)
        pm.fill(QtCore.Qt.GlobalColor.transparent)
        p = QtGui.QPainter(pm)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        p.setPen(QtCore.Qt.PenStyle.NoPen)
        p.setBrush(QtGui.QColor(col))
        if kind == '2d':
            p.drawRoundedRect(QtCore.QRectF(5, 5, 14, 14), 3, 3)
        else:
            p.drawEllipse(QtCore.QRectF(6, 6, 12, 12))
        p.end()
        pm.setDevicePixelRatio(2.0)
        _badges[key] = QtGui.QIcon(pm)
    return _badges[key]


def _shape_text(m, when):
    """One row of line-shape figures: widths at 50 % / 0.55 % / 0.11 % of the height (Hz) and the asymmetry."""
    if not m:
        return ''
    head = 'Width (Hz) at 50 / 0.55 / 0.11 %,  asymmetry\n' if when in ('Now', 'Before') else ''
    return f"{head}{when:<7}{m['fwhm']:.2f} / {m['w055']:.1f} / {m['w011']:.1f},  {m['asym']:+.2f}"


def _spread(fx, step):
    """Label positions near fx (sorted, axes fraction) at least step apart, kept inside 0..1."""
    n = len(fx)
    if n == 0:
        return []
    pos = list(fx)
    for _ in range(60):
        moved = False
        for i in range(1, n):
            gap = pos[i] - pos[i - 1]
            if gap < step:
                d = (step - gap) / 2
                pos[i - 1] -= d; pos[i] += d
                moved = True
        lo = min(pos[0], 0.0)
        hi = max(pos[-1], 1.0)
        if lo < 0:
            pos = [p - lo for p in pos]
        if hi > 1:
            pos = [p - (hi - 1) for p in pos]
        if not moved:
            break
    return pos


def _nuc_tex(n):
    import re
    m = re.match(r'(\d+)(\w+)', n or '')
    return f'$^{{{m.group(1)}}}${m.group(2)}' if m else (n or '')


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    applog.setup()
    app = theme.make_app(argv, APP_NAME)
    appearance.load()
    w = MainWindow()
    w.show()
    paths = [a for a in argv[1:] if os.path.exists(a)]
    if paths:
        QtCore.QTimer.singleShot(0, lambda: w.open_paths(paths))
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
