"""relax_dialog.py - the T1 / T2 window: the spectra of the run overlaid (coloured by delay) with the signal regions,
a table of T1 (or T2) per signal, and the recovery curve of the selected signals with the fit.

Drag on the spectrum (with "Add region" on) to add a signal, right-click a region to remove it, click a point in the
curve plot to leave it out of the fit (click again to take it back)."""
import os

import numpy as np
from matplotlib import cm
from matplotlib.patches import Rectangle
from PyQt6 import QtCore, QtGui, QtWidgets

import relax
import theme
from plotcanvas import PlotCanvas


class _Item(QtWidgets.QTableWidgetItem):
    """A table cell that sorts by its number (UserRole + 1), not by its text; empty cells go last."""

    def __lt__(self, other):
        a = self.data(QtCore.Qt.ItemDataRole.UserRole + 1)
        b = other.data(QtCore.Qt.ItemDataRole.UserRole + 1)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return a < b
        return super().__lt__(other)


class RelaxDialog(QtWidgets.QDialog):
    def __init__(self, series, parent=None):
        super().__init__(parent)
        self.s = s = series
        self.setWindowTitle(f'{s.kind} relaxation – {s.name}')
        self.setWindowFlag(QtCore.Qt.WindowType.WindowMaximizeButtonHint, True)
        self.resize(1300, 820)
        lay = QtWidgets.QVBoxLayout(self)
        t = s.t[np.isfinite(s.t)]
        head = QtWidgets.QLabel(
            f'<b>{s.name}</b> &nbsp; {s.acq.get("PULPROG", "")} &nbsp; {s.nucleus} &nbsp; {len(s.t)} spectra, '
            f'delays {relax.fmt_time(t.min()) if t.size else "?"} – {relax.fmt_time(t.max()) if t.size else "?"}'
            f' &nbsp; D1 = {s.d1:g} s &nbsp; {s.solvent or ""}'
            + (f' &nbsp; {s.temperature:.1f} °C' if s.temperature is not None else ''))
        lay.addWidget(head)
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(QtWidgets.QLabel('Measure'))
        self.cmb_how = QtWidgets.QComboBox()
        self.cmb_how.addItem('Integral of the region', 'integral'); self.cmb_how.addItem('Height of the top', 'height')
        self.cmb_how.setToolTip('Integrals use the whole signal (better for multiplets); heights are what TopSpin\'s '
                                'T1/T2 module uses by default')
        bar.addWidget(self.cmb_how)
        bar.addWidget(QtWidgets.QLabel('  Model'))
        self.cmb_model = QtWidgets.QComboBox()
        for k, v in relax.MODELS.items():
            if (s.kind == 'T2') == (k == 'T2'):
                self.cmb_model.addItem(v, k)
        i = self.cmb_model.findData(s.default_model())
        self.cmb_model.setCurrentIndex(max(i, 0))
        bar.addWidget(self.cmb_model)
        self.b_add = QtWidgets.QPushButton('Add region (drag)')
        self.b_add.setCheckable(True)
        self.b_add.setToolTip('On: drag across a signal on the spectrum to measure it. Right-click a region to remove '
                              'it.')
        bar.addWidget(self.b_add)
        b_auto = QtWidgets.QPushButton('Find signals again'); b_auto.clicked.connect(self.auto)
        bar.addWidget(b_auto)
        bar.addStretch(1)
        self.cb_all = QtWidgets.QCheckBox('All the spectra'); self.cb_all.setChecked(True)
        self.cb_all.setToolTip('Off: only the most relaxed spectrum (the one the signals are chosen on)')
        self.cb_all.toggled.connect(self.draw_spectra)
        bar.addWidget(self.cb_all)
        lay.addLayout(bar)
        self.cmb_how.currentIndexChanged.connect(lambda _i: self.refit(keep=True))
        self.cmb_model.currentIndexChanged.connect(lambda _i: self.refit(keep=True))
        # ---- phase (the same for every spectrum) and signals
        bar2 = QtWidgets.QHBoxLayout()
        bar2.addWidget(QtWidgets.QLabel('Phase  PH0'))
        self.sp_ph0 = QtWidgets.QDoubleSpinBox()
        self.sp_ph1 = QtWidgets.QDoubleSpinBox()
        for sp, rng in ((self.sp_ph0, 720), (self.sp_ph1, 7200)):
            sp.setRange(-rng, rng); sp.setDecimals(1); sp.setSuffix(' \u00b0'); sp.setSingleStep(1.0)
            sp.setKeyboardTracking(False); sp.setAccelerated(True); sp.setMinimumWidth(90)
        self.sp_ph0.setToolTip('Zero-order phase (TopSpin PHC0), applied to every spectrum of the series. '
                               'Arrow keys / wheel: 1\u00b0 steps (Shift: 10\u00b0)')
        self.sp_ph1.setToolTip('First-order phase (TopSpin PHC1). Changed about the selected signal, which keeps '
                               'its phase, as TopSpin does about the pivot')
        bar2.addWidget(self.sp_ph0)
        bar2.addWidget(QtWidgets.QLabel('PH1'))
        bar2.addWidget(self.sp_ph1)
        self.lb_pivot = QtWidgets.QLabel('')
        self.lb_pivot.setStyleSheet('color: gray')
        bar2.addWidget(self.lb_pivot)
        b_aph = QtWidgets.QPushButton('Auto phase')
        b_aph.setToolTip('APKM on the most relaxed spectrum, the water line left out')
        b_aph.clicked.connect(self.auto_phase)
        bar2.addWidget(b_aph)
        b_ph_reset = QtWidgets.QPushButton('Phase as read')
        b_ph_reset.setToolTip('Back to the phase found when the series was opened')
        b_ph_reset.clicked.connect(lambda: self._phase_to(self._phase_start))
        bar2.addWidget(b_ph_reset)
        self.cb_line = QtWidgets.QCheckBox('Straight baseline under each integral')
        self.cb_line.setToolTip('Integrals over a line drawn between the region edges (TopSpin\'s bias / slope): '
                                'helps on a sloping baseline (a water tail), costs a little noise')
        self.cb_line.setChecked(s.local_baseline)
        self.cb_line.toggled.connect(self._line_toggled)
        bar2.addWidget(self.cb_line)
        bar2.addStretch(1)
        self.b_del = QtWidgets.QPushButton('Remove signal')
        self.b_del.setToolTip('Remove the selected signals from the table (Del); "Bring back removed" undoes it')
        self.b_del.clicked.connect(self.remove_selected)
        bar2.addWidget(self.b_del)
        self.b_back = QtWidgets.QPushButton('Bring back removed')
        self.b_back.clicked.connect(self.restore_removed)
        bar2.addWidget(self.b_back)
        lay.addLayout(bar2)
        self._phase_start = (s.ph0, s.ph1)
        self._ph_prev1 = s.ph1
        self._set_phase_boxes(s.ph0, s.ph1)
        self.sp_ph0.valueChanged.connect(self._phase_changed)
        self.sp_ph1.valueChanged.connect(self._ph1_changed)
        self._phase_timer = QtCore.QTimer(self, singleShot=True, interval=120, timeout=self._phase_now)

        vs = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        lay.addWidget(vs, 1)
        self.spec_canvas = PlotCanvas(self)
        self.spec_canvas.zoom_mode = 'x'
        self.spec_canvas.on_grab = self._grab
        self.spec_canvas.on_drag = self._drag
        self.spec_canvas.on_release = self._release
        self.spec_canvas.on_context = self._context
        self.spec_canvas.on_reset = self.draw_spectra
        self.spec_canvas.on_autoscale_y = self._autoscale
        vs.addWidget(self.spec_canvas)
        hs = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.table = QtWidgets.QTableWidget(0, 7)
        lab = s.kind
        self.table.setHorizontalHeaderLabels(['Signal (ppm)', 'Region', f'{lab} (s)', '± (s)', 'R²',
                                              'B/A' if s.kind == 'T1' else 'A', 'Fit'])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self.draw_fits)
        self.table.itemSelectionChanged.connect(self.draw_spectra)
        self.table.itemSelectionChanged.connect(self._pivot_fraction)
        self.table.setToolTip('B/A: 2 for a perfect inversion. Del removes the selected signals (right-click for '
                              'more).')
        self.table.setSortingEnabled(True)
        self.table.horizontalHeader().setSortIndicator(0, QtCore.Qt.SortOrder.DescendingOrder)
        self.table.horizontalHeader().setToolTip('Click a column heading to order the table by it (again: reverse)')
        self.table.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._table_menu)
        hs.addWidget(self.table)
        box = QtWidgets.QWidget()
        bl = QtWidgets.QVBoxLayout(box); bl.setContentsMargins(0, 0, 0, 0)
        bl.addWidget(QtWidgets.QLabel('Spectra used'))
        self.delays = QtWidgets.QListWidget()
        self.delays.setToolTip('Untick a delay to leave that spectrum out of every fit')
        for i, t in enumerate(s.t):
            it = QtWidgets.QListWidgetItem(f'#{i + 1}   {relax.fmt_time(t)}')
            it.setFlags(it.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.CheckState.Checked)
            self.delays.addItem(it)
        self.delays.itemChanged.connect(self._delay_ticked)
        bl.addWidget(self.delays, 1)
        b_all = QtWidgets.QPushButton('Use all again')
        b_all.setToolTip('Every spectrum and every point back in the fits')
        b_all.clicked.connect(self.use_all)
        bl.addWidget(b_all)
        box.setMaximumWidth(150)
        hs.addWidget(box)
        self.fit_canvas = PlotCanvas(self)
        self.fit_canvas.on_click_xy = self._toggle_point
        self.fit_canvas.on_context = self._fit_context
        hs.addWidget(self.fit_canvas)
        hs.setSizes([560, 130, 620])
        vs.addWidget(hs)
        vs.setSizes([380, 420])
        self.notes = QtWidgets.QLabel('')
        self.notes.setWordWrap(True)
        self.notes.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.notes)
        bb = QtWidgets.QHBoxLayout()
        b1 = QtWidgets.QPushButton('Copy table'); b1.clicked.connect(self.copy)
        b2 = QtWidgets.QPushButton('Save CSV…'); b2.clicked.connect(self.save)
        b3 = QtWidgets.QPushButton('Save figure…'); b3.clicked.connect(self.save_fig)
        b4 = QtWidgets.QPushButton('Close'); b4.clicked.connect(self.accept)
        for b in (b1, b2, b3):
            bb.addWidget(b)
        bb.addStretch(1); bb.addWidget(b4)
        lay.addLayout(bb)
        QtGui.QShortcut(QtGui.QKeySequence.StandardKey.Delete, self.table, activated=self.remove_selected)
        theme.register_window(self)
        self._press = None
        self._band = None
        self._full = None
        if not s.regions:
            s.auto_regions()
        self.refit()
        self.draw_spectra(reset=True)

    # ------------------------------------------------------------------------------------------ fitting
    def auto(self):
        self.s.removed = []
        self.s.auto_regions()
        self.refit()
        self.draw_spectra()

    def refit(self, keep=False):
        before = [self.s.results[i]['region'] for i in self.selected()] if keep and self.s.results else []
        self.s.fit_all(self.cmb_how.currentData(), self.cmb_model.currentData())
        self.fill()
        rows = [i for i, r in enumerate(self.s.results) if r['region'] in before]
        self.table.blockSignals(True)
        if rows:
            self.select_results(rows)
        elif len(self.s.results) <= 6:
            self.table.selectAll()
        elif self.s.results:
            self.select_results([self._best_row()])
        self.table.blockSignals(False)
        self.draw_fits()
        self.notes.setText('<br>'.join('• ' + n for n in self.s.advice()) +
                           ('<br>' if self.s.advice() else '') +
                           '<span style="color:gray">Drag on the spectrum with "Add region" on to measure another '
                           'signal; right-click a region to remove it. Click a point of the curve to leave it out '
                           'for that signal (right-click: for every signal); untick a delay under "Spectra used" to '
                           'drop that whole spectrum.</span>')

    def _best_row(self):
        g = [i for i, r in enumerate(self.s.results) if r.get('good') and not r.get('label')]
        return g[0] if g else 0

    def fill(self):
        res = self.s.results
        self.table.blockSignals(True)
        self.table.setSortingEnabled(False)                 # filled in result order, then sorted as the user chose
        self.table.clearSelection()
        self.table.setRowCount(len(res))
        for i, r in enumerate(res):
            hi, lo = r['region']
            good = r.get('good')
            cells = [f"{r['ppm']:.3f}" + (f"  {r['label']}" if r.get('label') else ''), f'{hi:.2f} – {lo:.2f}',
                     f"{r['T']:.3f}" if r['ok'] else '–', f"{r['dT']:.3f}" if r['ok'] else '',
                     f"{r['r2']:.4f}" if np.isfinite(r['r2']) else '',
                     (f"{r.get('inversion', float('nan')):.2f}" if self.s.kind == 'T1' else f"{r['A']:.3g}")
                     if r['ok'] else '',
                     ('good' if good else 'poor' if r['ok'] and r['T'] < 100 else 'failed') +
                     (', B/A fixed' if r.get('fixed_k') else '') + (', beyond the delays' if r.get('beyond') else '')]
            nan = float('nan')
            keys = [r['ppm'], hi, r['T'] if r['ok'] else nan, r['dT'] if r['ok'] else nan, r['r2'],
                    (r.get('inversion', nan) if self.s.kind == 'T1' else r['A']) if r['ok'] else nan,
                    0 if good else 1 if r['ok'] and r['T'] < 100 else 2]
            for c, t in enumerate(cells):
                item = _Item(t)
                item.setData(QtCore.Qt.ItemDataRole.UserRole, i)        # the result this row shows
                k = keys[c]
                item.setData(QtCore.Qt.ItemDataRole.UserRole + 1,
                             float(k) if k is not None and np.isfinite(k) else float('inf'))
                if not good:
                    item.setForeground(QtGui.QColor('#B3261E' if not r['ok'] else '#9A6700'))
                if c == 2 and good:
                    f = item.font(); f.setBold(True); item.setFont(f)
                self.table.setItem(i, c, item)
        self.table.setSortingEnabled(True)
        self.table.resizeColumnsToContents()
        self.table.blockSignals(False)

    def _result_of_row(self, row):
        it = self.table.item(row, 0)
        return it.data(QtCore.Qt.ItemDataRole.UserRole) if it is not None else None

    def selected(self):
        """The indices into self.s.results of the selected rows (whatever order the table is sorted in)."""
        out = {self._result_of_row(i.row()) for i in self.table.selectedIndexes()}
        return sorted(i for i in out if i is not None)

    def select_results(self, indices):
        want = set(indices)
        self.table.clearSelection()
        for row in range(self.table.rowCount()):
            if self._result_of_row(row) in want:
                self.table.setRangeSelected(
                    QtWidgets.QTableWidgetSelectionRange(row, 0, row, self.table.columnCount() - 1), True)

    def remove_selected(self):
        rows = self.selected()
        if not rows:
            return
        drop = [self.s.results[i]['region'] for i in rows]
        self._remove(drop)

    def _remove(self, drop):
        self.s.removed.extend(r for r in drop if r in self.s.regions)
        self.s.regions = [r for r in self.s.regions if r not in drop]
        self.refit()
        self.draw_spectra()

    def restore_removed(self):
        if not self.s.removed:
            return
        self.s.regions = sorted(set(self.s.regions) | set(self.s.removed), reverse=True)
        self.s.removed = []
        self.refit(keep=True)
        self.draw_spectra()

    def _table_menu(self, pos):
        menu = QtWidgets.QMenu(self)
        row = self.table.rowAt(pos.y())
        if row >= 0:                                        # a right click on a row not selected: that row alone
            i = self._result_of_row(row)
            if i is not None and i not in self.selected():
                self.select_results([i])
        rows = self.selected()
        if rows:
            names = ', '.join(f"{self.s.results[i]['ppm']:.2f}" for i in rows[:4]) + (' \u2026' if len(rows) > 4 else '')
            a = menu.addAction(f'Delete {"this line" if len(rows) == 1 else f"these {len(rows)} lines"} '
                               f'({names} ppm)', self.remove_selected)
            a.setShortcut(QtGui.QKeySequence.StandardKey.Delete)
            menu.addSeparator()
        poor = [r['region'] for r in self.s.results if not r.get('good')]
        if poor:
            menu.addAction(f'Remove the {len(poor)} poor / failed fits', lambda: self._remove(poor))
        if self.s.removed:
            menu.addAction(f'Bring back the {len(self.s.removed)} removed', self.restore_removed)
        if menu.actions():
            menu.exec(self.table.viewport().mapToGlobal(pos))

    # ------------------------------------------------------------------------------------------ phase
    def _set_phase_boxes(self, ph0, ph1):
        for sp, v in ((self.sp_ph0, ph0), (self.sp_ph1, ph1)):
            sp.blockSignals(True); sp.setValue(v); sp.blockSignals(False)
        self._ph_prev1 = ph1

    def _pivot_fraction(self):
        """Where the selected signal sits, as a fraction of the width from the left edge (PHC1's k / N)."""
        rows = self.selected()
        p = self.s.results[rows[0]]['ppm'] if rows and self.s.results else None
        if p is None:
            self.lb_pivot.setText('')
            return 0.5
        self.lb_pivot.setText(f'(about {p:.2f} ppm)')
        return float((self.s.ppm[0] - p) / (self.s.ppm[0] - self.s.ppm[-1]))

    def _ph1_changed(self, v):
        d = v - self._ph_prev1                              # keep the selected signal's phase: PH0 takes -d x k
        self._ph_prev1 = v
        self.sp_ph0.blockSignals(True)
        self.sp_ph0.setValue(self.sp_ph0.value() - d * self._pivot_fraction())
        self.sp_ph0.blockSignals(False)
        self._phase_timer.start()

    def _phase_changed(self, _v):
        self._phase_timer.start()

    def _phase_now(self):
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            self.s.set_phase(self.sp_ph0.value(), self.sp_ph1.value())
            self.refit(keep=True)
            self.draw_spectra()
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def _phase_to(self, ph):
        self._set_phase_boxes(*ph)
        self._phase_now()

    def auto_phase(self):
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            ph = self.s.auto_phase()
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self._phase_to(ph)

    def _line_toggled(self, on):
        self.s.local_baseline = bool(on)
        self.refit(keep=True)

    # ------------------------------------------------------------------------------------------ plots
    def _colours(self):
        t = np.nan_to_num(self.s.t, nan=0.0)
        order = np.argsort(np.argsort(t))
        return [cm.viridis(0.9 * k / max(len(t) - 1, 1)) for k in order]

    def draw_spectra(self, reset=False):
        c = self.spec_canvas
        view = None if reset is True else c.view
        c.layout(1)
        ax = c.ax
        s = self.s
        cols = self._colours()
        rows = range(len(s.Y)) if self.cb_all.isChecked() else [s.ref]
        step = max(1, s.ppm.size // 20000)                 # enough points to draw, fast to redraw
        x = s.ppm[::step]
        for i in rows:
            off = i in s.excluded
            ax.plot(x, s.Y[i, ::step], color='0.75' if off else cols[i], lw=0.5 if off else 0.7, ls=':' if off else '-',
                    gid='spectrum', zorder=1 if off else 2,
                    label=(relax.fmt_time(s.t[i]) + (' (off)' if off else '')) if len(rows) <= 16 else None)
        sel = {self.s.results[i]['region'] for i in self.selected()} if self.s.results else set()
        by_region = {r['region']: r for r in s.results}
        for reg in s.regions:
            hi, lo = reg
            on = reg in sel
            ax.axvspan(lo, hi, color=theme.current_accent if on else '0.5', alpha=0.18 if on else 0.08, lw=0)
            r = by_region.get(reg)
            if r is not None:
                txt = (r.get('label') + ' ' if r.get('label') else '') + \
                    (f"{r['T']:.2f} s" if r['ok'] and r['T'] < 100 else '?')
                ax.annotate(txt, (r['ppm'], 1.0), xycoords=('data', 'axes fraction'), ha='center', va='bottom',
                            fontsize=7, rotation=90 if len(s.regions) > 10 else 0,
                            color='black' if r.get('good') else '#9A6700', annotation_clip=True)
        ax.set_xlim(s.ppm.max(), s.ppm.min())
        ax.set_xlabel(f'{s.nucleus}  δ (ppm)')
        ax.set_yticks([])
        for sp in ('left', 'right', 'top'):
            ax.spines[sp].set_visible(False)
        if len(rows) > 1 and len(rows) <= 16:
            ax.legend(fontsize=6.5, ncol=2, loc='upper left', frameon=False, title='delay', title_fontsize=7)
        c.style()
        ax.grid(False)
        if view is None and s.regions:                      # framed on the signals
            lo = min(r[1] for r in s.regions); hi = max(r[0] for r in s.regions)
            pad = 0.08 * (hi - lo) + 0.1
            ax.set_xlim(hi + pad, lo - pad)
            self._autoscale(0)
            c.view = {'x': ax.get_xlim(), 'y': {0: ax.get_ylim()}}
        else:
            c.view = view
            c.apply_view()
        c.draw_idle()

    def _autoscale(self, panel=0):
        """Height from the signal regions in view (the water line and its tails left out)."""
        ax = self.spec_canvas.ax
        lo, hi = sorted(ax.get_xlim())
        rows = slice(None) if self.cb_all.isChecked() else [self.s.ref]
        labels = getattr(self.s, 'labels', {})
        m = np.zeros(self.s.ppm.size, bool)
        for reg in self.s.regions:
            if reg not in labels and reg[1] < hi and reg[0] > lo:
                m |= (self.s.ppm <= reg[0]) & (self.s.ppm >= reg[1])
        if not m.any():
            m = (self.s.ppm >= lo) & (self.s.ppm <= hi)
        if not m.any():
            return
        ys = self.s.Y[rows][:, m]
        top, bot = float(ys.max()), float(ys.min())
        span = (top - bot) or 1.0
        ax.set_ylim(bot - 0.08 * span, top + 0.3 * span)

    def draw_fits(self):
        c = self.fit_canvas
        c.layout(1)
        ax = c.ax
        s = self.s
        rows = self.selected()
        res = s.results
        if not rows or not res:
            ax.text(0.5, 0.5, 'Select a signal in the table', ha='center', va='center', transform=ax.transAxes)
            c.style(); c.draw_idle()
            return
        norm = len(rows) > 1
        tt = s.t[np.isfinite(s.t)]
        tf = np.linspace(0, tt.max() * 1.05 if tt.size else 1, 300)
        for k, i in enumerate(rows[:12]):
            r = res[i]
            if not r['ok']:
                continue
            f = abs(r['A']) if norm and r['A'] else 1.0
            line, = ax.plot(tf, relax.model_curve(r['model'], r['p'], tf) / f, '-', lw=1.2,
                            label=f"{r['ppm']:.2f}{' ' + r['label'] if r.get('label') else ''}: "
                                  f"{s.kind} = {r['T']:.3f} ± {r['dT']:.3f} s")
            col = line.get_color()
            used = r['used']
            ax.plot(s.t[used], r['y'][used] / f, 'o', ms=5, color=col)
            if (~used).any():                               # left out: hollow (x = the whole spectrum is off)
                own = np.array([not u and i_ not in s.excluded for i_, u in enumerate(used)])
                allx = np.array([i_ in s.excluded for i_ in range(len(used))])
                if own.any():
                    ax.plot(s.t[own], r['y'][own] / f, 'o', ms=6, mfc='none', mec=col, mew=1.2)
                if allx.any():
                    ax.plot(s.t[allx], r['y'][allx] / f, 'x', ms=6, color=col, mew=1.2)
        ax.axhline(0, color='0.6', lw=0.6)
        ax.set_xlabel('delay (s)' if s.kind == 'T1' else 'echo time (s)')
        ax.set_ylabel('intensity / A' if norm else ('integral' if self.cmb_how.currentData() == 'integral'
                                                     else 'height'))
        ax.legend(fontsize=7.5, loc='lower right' if s.kind == 'T1' else 'upper right')
        c.style()
        c.draw_idle()

    def _point_at(self, x, y):
        """(result row, FID index) of the plotted point nearest the click (within 15 px), or None."""
        rows = self.selected()
        if not rows or x is None or y is None:
            return None
        norm = len(rows) > 1
        ax = self.fit_canvas.ax
        q = ax.transData.transform((x, y))
        best = None
        for i in rows[:12]:
            r = self.s.results[i]
            if not r['ok']:
                continue
            f = abs(r['A']) if norm and r['A'] else 1.0
            px = ax.transData.transform(np.column_stack([self.s.t, r['y'] / f]))
            d = np.hypot(*(px - q).T)
            k = int(np.nanargmin(d))
            if d[k] <= 15 and (best is None or d[k] < best[2]):
                best = (i, k, d[k])
        return best[:2] if best else None

    def _toggle_point(self, panel, x, y):
        """A click on a point: out of (or back into) the fit of that signal only; a point whose whole spectrum
        is off comes back for every signal."""
        hit = self._point_at(x, y)
        if hit is None:
            return True
        i, k = hit
        if k in self.s.excluded:
            self._set_delay(k, True)
            return True
        reg = self.s.results[i]['region']
        self.s.point_excl.setdefault(reg, set()).symmetric_difference_update({k})
        self.refit(keep=True)
        return True

    def _fit_context(self, panel, x, y):
        hit = self._point_at(x, y)
        if hit is None:
            return
        i, k = hit
        r = self.s.results[i]
        t = relax.fmt_time(self.s.t[k])
        menu = QtWidgets.QMenu(self)
        own = k in self.s.point_excl.get(r['region'], set())
        menu.addAction(('Use' if own else 'Leave out') + f' this point ({t}) for {r["ppm"]:.2f} ppm',
                       lambda: self._toggle_point(panel, x, y))
        off = k in self.s.excluded
        menu.addAction(('Use' if off else 'Leave out') + f' the {t} spectrum for every signal',
                       lambda: self._set_delay(k, off))
        menu.exec(QtGui.QCursor.pos())

    def _set_delay(self, k, on):
        it = self.delays.item(k)
        if it is not None:
            it.setCheckState(QtCore.Qt.CheckState.Checked if on else QtCore.Qt.CheckState.Unchecked)

    def _delay_ticked(self, item):
        k = self.delays.row(item)
        if item.checkState() == QtCore.Qt.CheckState.Checked:
            self.s.excluded.discard(k)
        else:
            self.s.excluded.add(k)
        f = item.font(); f.setStrikeOut(k in self.s.excluded); item.setFont(f)
        self.refit(keep=True)
        self.draw_spectra()

    def use_all(self):
        self.s.point_excl = {}
        self.delays.blockSignals(True)
        for k in range(self.delays.count()):
            it = self.delays.item(k)
            it.setCheckState(QtCore.Qt.CheckState.Checked)
            f = it.font(); f.setStrikeOut(False); it.setFont(f)
        self.delays.blockSignals(False)
        self.s.excluded = set()
        self.refit(keep=True)
        self.draw_spectra()

    # ------------------------------------------------------------------------------------- adding regions
    def _grab(self, panel, e):
        if not self.b_add.isChecked() or e.button != 1 or e.xdata is None:
            return False
        self._press = e.xdata
        ax = self.spec_canvas.ax
        self._band = ax.axvspan(e.xdata, e.xdata, color=theme.current_accent, alpha=0.25)
        return True

    def _drag(self, e):
        if self._press is None or self._band is None or e.xdata is None:
            return
        a, b = sorted((self._press, e.xdata))
        self._band.set_xy([[a, 0], [a, 1], [b, 1], [b, 0], [a, 0]])
        self.spec_canvas.draw_idle()

    def _release(self, panel, e):
        if self._press is None:
            return
        x0, x1 = self._press, (e.xdata if e.xdata is not None else self._press)
        self._press = None
        hi, lo = max(x0, x1), min(x0, x1)
        if hi - lo > 0.002:
            self.s.regions = sorted(set(self.s.regions) | {(float(hi), float(lo))}, reverse=True)
            self.refit()
            for i, r in enumerate(self.s.results):
                if r['region'] == (float(hi), float(lo)):
                    self.select_results([i])
        self.draw_spectra()

    def _context(self, panel, x, y):
        if x is None:
            return
        for reg in self.s.regions:
            if reg[1] <= x <= reg[0]:
                menu = QtWidgets.QMenu(self)
                menu.addAction(f'Remove the region {reg[0]:.2f} – {reg[1]:.2f} ppm', lambda r=reg: self._drop(r))
                menu.exec(QtGui.QCursor.pos())
                return

    def _drop(self, reg):
        self.s.regions = [r for r in self.s.regions if r != reg]
        self.refit()
        self.draw_spectra()

    # ------------------------------------------------------------------------------------------ output
    def copy(self):
        QtWidgets.QApplication.clipboard().setText(relax.table(self.s, self.cmb_how.currentData()))

    def save(self):
        start = os.path.join(self.s.path, f'{self.s.kind}_results.csv')
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save CSV', start, 'CSV (*.csv)')
        if path:
            with open(path, 'w', encoding='utf-8', newline='') as f:
                f.write(relax.table(self.s, self.cmb_how.currentData()).replace('\t', ','))

    def save_fig(self):
        start = os.path.join(self.s.path, f'{self.s.kind}_fits.png')
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save figure', start, 'PNG (*.png);;PDF (*.pdf);;SVG (*.svg)')
        if path:
            self.fit_canvas.fig.savefig(path, dpi=300, facecolor='white', bbox_inches='tight')
