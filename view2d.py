"""
view2d.py - the 2D page: contour plot with 1D projections on top (F2) and on the left (F1), contour level controls,
cross peak picking and the cross peak table.

    View2D(get_1d_items)   get_1d_items() -> the opened 1D items, offered as projections
    view.set_items([Item2D ...])
"""
import numpy as np
from matplotlib.colors import to_rgba
from PyQt6 import QtCore, QtWidgets
from PyQt6.QtGui import QCursor

import appearance
import theme
from plotcanvas import PlotCanvas

PAIRS = [('#1F4E9A', '#C0392B'), ('#1F8A4C', '#D35400'), ('#6A3FA0', '#B8860B'), ('#00838F', '#AD1457')]
MAX_PTS = 900                                               # contour at most this many points per dimension on screen


class Canvas2D(PlotCanvas):
    """PlotCanvas with a contour panel (panels[0]) and its projections: top (shares x) and left (shares y)."""

    def layout(self, n=1, heights=None, side=False):
        self.view = None if not getattr(self, 'panels', None) else self.view
        self.fig.clear()
        self.twins = {}
        self.side = False
        gs = self.fig.add_gridspec(2, 2, width_ratios=[1, 6], height_ratios=[1, 5])
        main = self.fig.add_subplot(gs[1, 1])
        top = self.fig.add_subplot(gs[0, 1], sharex=main)
        left = self.fig.add_subplot(gs[1, 0], sharey=main)
        self.panels = [main, top, left]
        return self.panels


class View2D(QtWidgets.QWidget):
    status = QtCore.pyqtSignal(str)

    def __init__(self, get_1d_items, parent=None):
        super().__init__(parent)
        self.get_1d_items = get_1d_items
        self.items = []
        self.peak_mode = False
        self._timer = QtCore.QTimer(self, singleShot=True, interval=120, timeout=self.draw)
        lay = QtWidgets.QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(4)
        bar = QtWidgets.QHBoxLayout(); bar.setSpacing(6)
        lay.addLayout(bar)
        bar.addWidget(QtWidgets.QLabel('Lowest level'))
        self.b_down = QtWidgets.QPushButton('−'); self.b_down.setFixedWidth(30); self.b_down.setToolTip('Lower contours (more noise shows)')
        self.b_up = QtWidgets.QPushButton('+'); self.b_up.setFixedWidth(30); self.b_up.setToolTip('Higher contours (less noise)')
        self.b_down.setAutoRepeat(True); self.b_up.setAutoRepeat(True)
        self.b_down.clicked.connect(lambda: self.scale_levels(1 / 1.25))
        self.b_up.clicked.connect(lambda: self.scale_levels(1.25))
        self.lbl_level = QtWidgets.QLabel('')
        bar.addWidget(self.b_down); bar.addWidget(self.b_up); bar.addWidget(self.lbl_level)
        bar.addSpacing(10)
        bar.addWidget(QtWidgets.QLabel('Levels'))
        self.sp_n = QtWidgets.QSpinBox(); self.sp_n.setRange(1, 40); self.sp_n.setValue(12)
        self.sp_n.valueChanged.connect(self._levels_changed)
        bar.addWidget(self.sp_n)
        bar.addWidget(QtWidgets.QLabel('×'))
        self.sp_f = QtWidgets.QDoubleSpinBox(); self.sp_f.setRange(1.05, 4.0); self.sp_f.setSingleStep(0.05)
        self.sp_f.setValue(1.4); self.sp_f.setToolTip('Each contour level is this many times the one below')
        self.sp_f.valueChanged.connect(self._levels_changed)
        bar.addWidget(self.sp_f)
        self.cb_neg = QtWidgets.QCheckBox('Negative'); self.cb_neg.setChecked(True)
        self.cb_neg.setToolTip('Draw negative contours too (CH2 in an edited HSQC, NOE / ROE signs)')
        self.cb_neg.toggled.connect(self._levels_changed)
        bar.addWidget(self.cb_neg)
        bar.addStretch(1)
        bar = QtWidgets.QHBoxLayout(); bar.setSpacing(6)
        lay.addLayout(bar)
        bar.addWidget(QtWidgets.QLabel('Projections: top'))
        self.cmb_top = QtWidgets.QComboBox(); self.cmb_top.setMinimumWidth(140)
        bar.addWidget(self.cmb_top)
        bar.addWidget(QtWidgets.QLabel('Left'))
        self.cmb_left = QtWidgets.QComboBox(); self.cmb_left.setMinimumWidth(140)
        bar.addWidget(self.cmb_left)
        for c in (self.cmb_top, self.cmb_left):
            c.currentIndexChanged.connect(lambda _i: self.draw())
        bar.addStretch(1)
        self.b_pick = QtWidgets.QPushButton('Pick cross peaks'); self.b_pick.clicked.connect(self.pick)
        self.b_click = QtWidgets.QPushButton('Click to add', checkable=True)
        self.b_click.setToolTip('Each click on the contour plot adds the cross peak under the mouse')
        self.b_click.toggled.connect(lambda on: setattr(self, 'peak_mode', on))
        self.b_clear = QtWidgets.QPushButton('Clear'); self.b_clear.clicked.connect(self.clear_peaks)
        self.b_proc = QtWidgets.QPushButton('Processing\u2026')
        self.b_proc.setToolTip('Window, size, phase, linear prediction, symmetrisation (for 2D made from the ser file)')
        self.b_proc.clicked.connect(lambda: self.window().show_processing_dialog())
        for b in (self.b_proc, self.b_pick, self.b_click, self.b_clear):
            bar.addWidget(b)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        lay.addWidget(split, 1)
        self.canvas = Canvas2D(self)
        split.addWidget(self.canvas)
        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(['F2 (ppm)', 'F1 (ppm)', 'Intensity'])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.itemSelectionChanged.connect(self._row_selected)
        split.addWidget(self.table)
        split.setSizes([1000, 190])
        self.table.setMinimumWidth(150)
        self.canvas.on_view_changed = lambda: self._timer.start()
        self.canvas.on_reset = self.draw
        self.canvas.on_hover_xy = self._hover
        self.canvas.on_pre_click = self._click
        self.canvas.on_context = self._context

    # ------------------------------------------------------------------ items
    @property
    def item(self):
        return self.items[0] if self.items else None

    def set_items(self, items):
        same = [id(i) for i in items] == [id(i) for i in self.items]
        self.items = list(items)
        if not same:
            self.canvas.view = None
        it = self.item
        if it is not None:
            for w, v in ((self.sp_n, it.nlevels), (self.sp_f, it.factor), (self.cb_neg, it.negative)):
                w.blockSignals(True)
                (w.setChecked if isinstance(w, QtWidgets.QCheckBox) else w.setValue)(v)
                w.blockSignals(False)
        self.fill_projections()
        self.fill_table()
        self.draw()

    def fill_projections(self):
        it = self.item
        one_d = self.get_1d_items()
        for cmb, dim in ((self.cmb_top, 0), (self.cmb_left, 1)):
            cur = cmb.currentData()
            cmb.blockSignals(True)
            cmb.clear()
            cmb.addItem('Projection (skyline)', 'sky')
            cmb.addItem('None', 'none')
            best = None
            if it is not None:
                nuc = it.spec.nuclei[dim]
                for k, o in enumerate(one_d):
                    if o.nucleus == nuc:
                        cmb.addItem(o.name, id(o))
                        if best is None or _closer(o, it, best):
                            best = o
            i = cmb.findData(cur) if cur not in (None, 'sky') else -1   # keep a 1D the user picked; else the best
            if i < 0 and best is not None:
                i = cmb.findData(id(best))
            cmb.setCurrentIndex(max(i, 0))
            cmb.blockSignals(False)

    def _projection(self, which):
        cmb = self.cmb_top if which == 0 else self.cmb_left
        d = cmb.currentData()
        if d in (None, 'sky', 'none'):
            return d or 'sky'
        for o in self.get_1d_items():
            if id(o) == d:
                return o
        return 'sky'

    # ------------------------------------------------------------------ levels
    def scale_levels(self, f):
        for it in self.items:
            it.base *= f
        self.draw()

    def _levels_changed(self, *_):
        for it in self.items:
            it.nlevels, it.factor, it.negative = self.sp_n.value(), self.sp_f.value(), self.cb_neg.isChecked()
        self.draw()

    # ------------------------------------------------------------------ drawing
    def draw(self):
        c = self.canvas
        view = c.view
        c.layout()
        main, top, left = c.panels
        T = theme.T
        if not self.items:
            main.text(0.5, 0.5, 'Tick a 2D experiment (HSQC, HMBC, COSY, NOESY ...) in the list',
                      ha='center', va='center', transform=main.transAxes, color=T['muted'])
            for a in (top, left):
                a.set_axis_off()
            main.set_xticks([]); main.set_yticks([])
            c.style(); c.draw_idle()
            return
        it0 = self.item
        x0, x1 = it0.ppm2[0], it0.ppm2[-1]
        y0, y1 = it0.ppm1[0], it0.ppm1[-1]
        fx, fy = it0.signal_extent()                         # the cross peaks framed
        if view and view.get('x'):
            xl = view['x']
        else:
            xl = fx
        yl = view['y'].get(0) if view and view.get('y') else fy
        for k, it in enumerate(self.items):
            pos_c, neg_c = PAIRS[k % len(PAIRS)]
            if k == 0:
                pos_c, neg_c = appearance.LOOK['contour_pos'] or pos_c, appearance.LOOK['contour_neg'] or neg_c
            if theme.plot_dark():
                pos_c, neg_c = _lift(pos_c), _lift(neg_c)
            self._contour(main, it, xl, yl, pos_c, neg_c)
            for pk in it.peaks:
                if min(xl) <= pk[0] <= max(xl) and min(yl) <= pk[1] <= max(yl):
                    main.plot(pk[0], pk[1], marker='+', ms=8, mew=1.2, color=T['fig_fg'], zorder=5)
        main.set_xlim(xl); main.set_ylim(yl)
        if not main.xaxis_inverted():
            main.invert_xaxis()
        if not main.yaxis_inverted():
            main.invert_yaxis()
        main.set_xlim(max(xl), min(xl)); main.set_ylim(max(yl), min(yl))
        n2, n1 = it0.spec.nuclei
        main.set_xlabel(f'{_nuc_label(n2)} (ppm)'); main.yaxis.set_label_position('right'); main.yaxis.tick_right()
        main.set_ylabel(f'{_nuc_label(n1)} (ppm)')
        self._draw_projection(top, 0, xl)
        self._draw_projection(left, 1, yl)
        for a in (top, left):
            for s in a.spines.values():
                s.set_visible(False)
            a.tick_params(labelbottom=False, labelleft=False, bottom=False, left=False)
        top.set_yticks([]); left.set_xticks([])
        c.style()
        for a in (top, left):
            a.grid(False)
        main.grid(True, color=T['fig_grid'], lw=0.5, alpha=0.6)
        c.view = view
        self.lbl_level.setText(f'{it0.base:.3g}  ({it0.base / it0.noise:.1f} × noise)')
        c.draw_idle()

    def _contour(self, ax, it, xl, yl, pos_c, neg_c):
        p2, p1, d = it.ppm2, it.ppm1, it.spec.data
        j = np.where((p2 <= max(xl)) & (p2 >= min(xl)))[0]
        i = np.where((p1 <= max(yl)) & (p1 >= min(yl)))[0]
        if j.size < 2 or i.size < 2:
            return
        j0, j1 = max(0, j.min() - 1), min(d.shape[1], j.max() + 2)
        i0, i1 = max(0, i.min() - 1), min(d.shape[0], i.max() + 2)
        sj = max(1, (j1 - j0) // MAX_PTS); si = max(1, (i1 - i0) // MAX_PTS)
        sub = d[i0:i1, j0:j1]
        if sj > 1 or si > 1:                                # keep the extremes when thinning (no lost peaks)
            h, w = sub.shape[0] // si * si, sub.shape[1] // sj * sj
            blk = sub[:h, :w].reshape(h // si, si, w // sj, sj)
            mx, mn = blk.max(axis=(1, 3)), blk.min(axis=(1, 3))
            sub = np.where(np.abs(mn) > np.abs(mx), mn, mx)
            xx, yy = p2[j0:j0 + w:sj], p1[i0:i0 + h:si]
        else:
            xx, yy = p2[j0:j1], p1[i0:i1]
        lv = it.levels()
        if sub.max() > lv[0]:
            ax.contour(xx, yy, sub, levels=lv, colors=[pos_c], linewidths=float(appearance.LOOK['contour_width']))
        if it.negative and sub.min() < -lv[0]:
            ax.contour(xx, yy, sub, levels=-lv[::-1], colors=[neg_c], linewidths=float(appearance.LOOK['contour_width']),
                       linestyles='solid')

    def _draw_projection(self, ax, dim, lim):
        src = self._projection(dim)
        T = theme.T
        if src == 'none':
            return
        it = self.item
        if src == 'sky':
            d = it.spec.data
            y = d.max(axis=dim)
            x = it.ppm2 if dim == 0 else it.ppm1
            top = None
        else:
            x, y = src.ppm, src.y
            top = src.display_max()                         # not the solvent line
        m = (x <= max(lim)) & (x >= min(lim))
        if m.sum() < 2:
            return
        x, y = x[m], y[m]
        hi = min(y.max(), top) if top else y.max()
        lo = -0.03 * hi
        if dim == 0:
            ax.plot(x, y, color=T['ink'], lw=0.7)
            ax.set_ylim(lo, hi * 1.05)
        else:
            ax.plot(y, x, color=T['ink'], lw=0.7)
            ax.set_xlim(hi * 1.05, lo)

    # ------------------------------------------------------------------ mouse
    def _hover(self, i, x, y):
        if i == 0 and x is not None and self.item is not None:
            n2, n1 = self.item.spec.nuclei
            self.status.emit(f'F2 ({n2}) {x:.3f} ppm    F1 ({n1}) {y:.{2 if n1 == "1H" else 1}f} ppm')

    def _click(self, i, x, y):
        if i != 0 or not self.peak_mode or self.item is None:
            return False
        self.item.add_peak_near(x, y)
        self.fill_table(); self.draw()
        return True

    def _context(self, i, x, y):
        if i != 0 or self.item is None:
            return
        menu = QtWidgets.QMenu(self)
        a_add = menu.addAction('Add the cross peak here')
        a_del = menu.addAction('Delete the nearest cross peak')
        a_del.setEnabled(bool(self.item.peaks))
        chosen = menu.exec(QCursor.pos())
        if chosen is a_add:
            self.item.add_peak_near(x, y)
        elif chosen is a_del:
            it = self.item
            sx = abs(it.ppm2[0] - it.ppm2[-1]); sy = abs(it.ppm1[0] - it.ppm1[-1])
            k = min(range(len(it.peaks)), key=lambda n: ((it.peaks[n][0] - x) / sx) ** 2 + ((it.peaks[n][1] - y) / sy) ** 2)
            del it.peaks[k]
        else:
            return
        self.fill_table(); self.draw()

    # ------------------------------------------------------------------ peaks
    def pick(self):
        if self.item is None:
            return
        self.item.pick_peaks()
        self.fill_table(); self.draw()
        self.status.emit(f'{len(self.item.peaks)} cross peaks above the lowest contour level')

    def clear_peaks(self):
        if self.item is not None:
            self.item.peaks = []
            self.fill_table(); self.draw()

    def fill_table(self):
        it = self.item
        peaks = it.peaks if it else []
        self.table.setRowCount(len(peaks))
        n1 = it.spec.nuclei[1] if it else '1H'
        for r, (x, y, v) in enumerate(sorted(peaks, key=lambda p: (-p[0], -p[1]))):
            for cidx, txt in enumerate((f'{x:.3f}', f'{y:.{3 if n1 == "1H" else 2}f}', f'{v:.3g}')):
                cell = QtWidgets.QTableWidgetItem(txt)
                cell.setData(QtCore.Qt.ItemDataRole.UserRole, (x, y))
                self.table.setItem(r, cidx, cell)

    def _row_selected(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows or self.item is None:
            return
        x, y = self.table.item(rows[0].row(), 0).data(QtCore.Qt.ItemDataRole.UserRole)
        it = self.item
        dx = 0.3 if it.spec.nuclei[0] == '1H' else 5
        dy = 0.3 if it.spec.nuclei[1] == '1H' else 5
        self.canvas.view = {'x': (x + dx, x - dx), 'y': {0: (y + dy, y - dy)}}
        self.draw()

    def peaks_csv(self):
        it = self.item
        if not it:
            return ''
        n2, n1 = it.spec.nuclei
        rows = [f'F2 {n2} (ppm),F1 {n1} (ppm),intensity']
        rows += [f'{x:.4f},{y:.4f},{v:.6g}' for x, y, v in sorted(it.peaks, key=lambda p: (-p[0], -p[1]))]
        return '\n'.join(rows) + '\n'


def _closer(o, it, best):
    """Is 1D item o a better projection for 2D item it than best (same folder, then the nearest temperature)?"""
    import os
    def score(x):
        same = os.path.dirname(x.spec.path) == os.path.dirname(it.spec.path)
        t1, t2 = x.spec.info.get('temperature'), it.spec.info.get('temperature')
        dt = abs(t1 - t2) if t1 is not None and t2 is not None else 99
        return (not x.visible, not same, dt)
    return score(o) < score(best)


def _nuc_label(n):
    import re
    m = re.match(r'(\d+)(\w+)', n or '')
    return f'$^{{{m.group(1)}}}${m.group(2)}' if m else (n or '')


def _lift(c):
    r, g, b, _ = to_rgba(c)
    return (r + (1 - r) * 0.45, g + (1 - g) * 0.45, b + (1 - b) * 0.45)
