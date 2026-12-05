"""series_dialog.py - the window for series.track: shifts of each signal across the shown spectra, the slope
(ppb per unit, e.g. ppb/K for a temperature series), and a plot of the shift change against the series value."""
import csv

from PyQt6 import QtCore, QtWidgets

import series
import theme
from plotcanvas import PlotCanvas


class SeriesDialog(QtWidgets.QDialog):
    def __init__(self, items, ref, signals, values, unit='°C', parent=None):
        super().__init__(parent)
        self.setWindowTitle('Shifts across the series')
        self.resize(1100, 640)
        self.unit = unit
        self.raw_rows = series.track(items, ref, signals, values)
        near0 = [r for r in self.raw_rows if abs(r['centre']) < 0.15 and all(p is not None for p in r['shifts'])]
        self.ref_row = min(near0, key=lambda r: abs(r['centre'])) if near0 else None
        self.rows = self.raw_rows
        self.names = [it.spec.info.get('expno') or it.name for it in sorted(items, key=lambda i: values[items.index(i)])]
        lay = QtWidgets.QVBoxLayout(self)
        per = 'K' if unit == '\u00b0C' else unit
        per = 'K' if unit == '\u00b0C' else unit
        per = 'K' if unit == '\u00b0C' else unit
        note = QtWidgets.QLabel(
            'Each signal is followed by its shape from the selected spectrum outwards. Slope in ppb per ' + per +
            '; for NH / OH, more negative than about \u22124.6 ppb/K means exposed to the solvent, less negative an '
            'intramolecular hydrogen bond.')
        note.setWordWrap(True)
        lay.addWidget(note)
        self.cb_rel = QtWidgets.QCheckBox('Shifts against the internal reference (TSP / DSS / TMS near 0 ppm) of each '
                                          'spectrum')
        self.cb_rel.setToolTip('Recommended: the reference does not move with temperature, so drift of the lock or of '
                               'the referencing across the series cancels')
        self.cb_rel.setEnabled(self.ref_row is not None)
        self.cb_rel.setChecked(self.ref_row is not None)
        self.cb_rel.toggled.connect(self.refill)
        lay.addWidget(self.cb_rel)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        lay.addWidget(split, 1)
        vals = self.rows[0]['values'] if self.rows else sorted(values)
        heads = ['Signal', 'Slope (ppb/K)' if unit == '°C' else f'Slope (ppb/{unit})', 'R²'] + \
                [f'{v:g} {unit}' for v in vals]
        self.table = QtWidgets.QTableWidget(len(self.rows), len(heads))
        self.table.setHorizontalHeaderLabels(heads)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.fill()
        self.table.itemSelectionChanged.connect(self.draw)
        split.addWidget(self.table)
        self.canvas = PlotCanvas(self)
        split.addWidget(self.canvas)
        split.setSizes([560, 520])
        bb = QtWidgets.QHBoxLayout()
        b1 = QtWidgets.QPushButton('Copy table'); b1.clicked.connect(self.copy)
        b2 = QtWidgets.QPushButton('Save CSV…'); b2.clicked.connect(self.save)
        b3 = QtWidgets.QPushButton('Close'); b3.clicked.connect(self.accept)
        bb.addWidget(b1); bb.addWidget(b2); bb.addStretch(1); bb.addWidget(b3)
        lay.addLayout(bb)
        theme.register_window(self)
        if self.ref_row is not None:
            self.refill(True)
        self.table.selectAll()
        self.draw()

    def refill(self, on=None):
        on = self.cb_rel.isChecked() if on is None else on
        self.rows = series.relative_to(self.raw_rows, self.ref_row) if on and self.ref_row else self.raw_rows
        self.fill()
        self.draw()

    def fill(self):
        for r, row in enumerate(self.rows):
            cells = [row['label'], f"{row['slope'] * 1000:.2f}" if row['slope'] is not None else '',
                     f"{row['r2']:.3f}" if row['r2'] is not None else '']
            cells += [f'{p:.4f}' if p is not None else '\u2013' for p in row['shifts']]
            for c, t in enumerate(cells):
                self.table.setItem(r, c, QtWidgets.QTableWidgetItem(t))
        self.table.resizeColumnsToContents()

    def draw(self):
        c = self.canvas
        c.layout(1)
        ax = c.ax
        sel = sorted({i.row() for i in self.table.selectedIndexes()}) or range(len(self.rows))
        for r in sel:
            row = self.rows[r]
            pts = [(v, (p - row['centre']) * 1000) for v, p in zip(row['values'], row['shifts']) if p is not None]
            if not pts:
                continue
            xs, ys = zip(*pts)
            line, = ax.plot(xs, ys, 'o', ms=4, label=row['label'])
            if row['slope'] is not None:
                ax.plot(xs, [(row['intercept'] + row['slope'] * x - row['centre']) * 1000 for x in xs], '-',
                        color=line.get_color(), lw=1)
        ax.set_xlabel(self.unit)
        ax.set_ylabel('Δδ (ppb)')
        if len(list(sel)) <= 12:
            ax.legend(fontsize=7, loc='best')
        c.style()
        c.draw_idle()

    def text(self, sep='\t'):
        t = self.table
        out = [sep.join(t.horizontalHeaderItem(i).text() for i in range(t.columnCount()))]
        for r in range(t.rowCount()):
            out.append(sep.join(t.item(r, i).text() if t.item(r, i) else '' for i in range(t.columnCount())))
        return '\n'.join(out) + '\n'

    def copy(self):
        QtWidgets.QApplication.clipboard().setText(self.text())

    def save(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save CSV', 'shifts_series.csv', 'CSV (*.csv)')
        if path:
            with open(path, 'w', encoding='utf-8', newline='') as f:
                f.write(self.text(','))
