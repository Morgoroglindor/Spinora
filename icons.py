"""
icons.py - the toolbar icons, drawn as simple line glyphs in the theme's text colour (no image files to ship).

    icons.icon('open')      QIcon at 1x and 2x, with a matching disabled variant; call again after a theme change

Names: open, browse, prev, next, export, figure, kinetics, theme, help, zoom, peak, integral, multiplet, reference,
phase, stack, report. Each is drawn on an 18 x 18 grid.
"""
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QIcon, QPainter, QPainterPath, QPen, QPixmap

import theme


def _path(*pts, close=False):
    p = QPainterPath(QPointF(*pts[0]))
    for x, y in pts[1:]:
        p.lineTo(x, y)
    if close:
        p.closeSubpath()
    return p


def _open(p):                                              # folder
    p.drawPath(_path((2.5, 5), (2.5, 14.5), (15.5, 14.5), (15.5, 6.5), (8.6, 6.5), (7, 4.5), (3.2, 4.5), close=True))
    p.drawLine(QPointF(2.5, 8.5), QPointF(15.5, 8.5))


def _browse(p):                                            # a list of files
    for y in (5, 9, 13):
        p.drawEllipse(QPointF(3.5, y), 0.6, 0.6)
        p.drawLine(QPointF(6.5, y), QPointF(15, y))


def _prev(p):
    p.drawPath(_path((11, 4), (6, 9), (11, 14)))


def _next(p):
    p.drawPath(_path((7, 4), (12, 9), (7, 14)))


def _export(p):                                            # arrow down into a tray
    p.drawLine(QPointF(9, 2.5), QPointF(9, 11))
    p.drawPath(_path((5.5, 7.5), (9, 11), (12.5, 7.5)))
    p.drawPath(_path((2.5, 11), (2.5, 15), (15.5, 15), (15.5, 11)))


def _figure(p):                                            # a picture: frame, hills, sun
    p.drawRoundedRect(QRectF(2.5, 3.5, 13, 11), 1.5, 1.5)
    p.drawPath(_path((3, 13.5), (7, 9), (9.8, 11.8), (11.5, 10.2), (15, 13.5)))
    p.drawEllipse(QPointF(11.8, 6.6), 1.2, 1.2)


def _kinetics(p):                                          # axes with points rising and levelling off
    p.drawPath(_path((2.5, 2.5), (2.5, 15.5), (15.5, 15.5)))
    for x, y in ((5, 12.5), (8, 8.5), (11, 6.3), (14, 5.2)):
        p.drawEllipse(QPointF(x, y), 1.1, 1.1)


def _theme(p):                                             # a half-filled circle (light / dark)
    p.drawEllipse(QPointF(9, 9), 6, 6)
    half = QPainterPath(QPointF(9, 3)); half.arcTo(QRectF(3, 3, 12, 12), 90, -180); half.closeSubpath()
    p.fillPath(half, p.pen().color())


def _help(p):
    p.drawEllipse(QPointF(9, 9), 6.5, 6.5)
    f = QFont(p.font()); f.setPixelSize(10); f.setBold(True); p.setFont(f)
    p.drawText(QRectF(3, 3, 12, 12.6), Qt.AlignmentFlag.AlignCenter, '?')


def _zoom(p):                                              # a magnifier
    p.drawEllipse(QPointF(7.5, 7.5), 4.5, 4.5)
    p.drawLine(QPointF(10.8, 10.8), QPointF(15.5, 15.5))


def _peak(p):                                              # a peak with its label tick
    p.drawPath(_path((2, 15), (6.5, 14.5), (8, 12), (9, 5), (10, 12), (11.5, 14.5), (16, 15)))
    p.drawLine(QPointF(9, 3.8), QPointF(9, 1.8))


def _integral(p):                                          # a peak and its rising integral line
    p.drawPath(_path((2, 15.5), (6.5, 15), (8, 12), (9, 7), (10, 12), (11.5, 15), (16, 15.5)))
    path = QPainterPath(QPointF(2, 11))
    path.cubicTo(QPointF(8, 11), QPointF(10, 3), QPointF(16, 3))
    p.drawPath(path)


def _multiplet(p):                                         # a doublet of doublets
    for x, h in ((4, 7), (7.5, 4), (10.5, 4), (14, 7)):
        p.drawLine(QPointF(x, 15.5), QPointF(x, h))
    p.drawLine(QPointF(2, 15.5), QPointF(16, 15.5))


def _reference(p):                                         # a target
    p.drawEllipse(QPointF(9, 9), 5.5, 5.5)
    p.drawLine(QPointF(9, 1.5), QPointF(9, 16.5))
    p.drawLine(QPointF(1.5, 9), QPointF(16.5, 9))


def _phase(p):                                             # a dispersive line shape
    path = QPainterPath(QPointF(1.5, 9))
    path.cubicTo(QPointF(6, 9), QPointF(7, 2), QPointF(8.3, 2.5))
    path.cubicTo(QPointF(9, 9), QPointF(9, 9), QPointF(9.7, 15.5))
    path.cubicTo(QPointF(11, 16), QPointF(12, 9), QPointF(16.5, 9))
    p.drawPath(path)


def _stack(p):                                             # three stacked traces
    for y in (5, 9.5, 14):
        p.drawPath(_path((2, y), (7, y), (8.5, y - 3), (10, y), (16, y)))


def _report(p):                                            # a page with text lines
    p.drawRoundedRect(QRectF(3.5, 2, 11, 14), 1.2, 1.2)
    for y in (5.5, 8.5, 11.5):
        p.drawLine(QPointF(6, y), QPointF(12, y))



def _assign(p):                                            # a hexagon with a numbered vertex
    import math
    pts = [(9 + 6 * math.cos(math.radians(30 + 60 * k)), 9 + 6 * math.sin(math.radians(30 + 60 * k))) for k in range(6)]
    p.drawPath(_path(*pts, close=True))
    p.setBrush(QColor(p.pen().color()))
    p.drawEllipse(QPointF(*pts[1]), 1.6, 1.6)


_DRAW = dict(open=_open, browse=_browse, prev=_prev, next=_next, export=_export, figure=_figure, kinetics=_kinetics,
             theme=_theme, help=_help, zoom=_zoom, peak=_peak, integral=_integral, multiplet=_multiplet,
             reference=_reference, phase=_phase, stack=_stack, report=_report, assign=_assign)


def _pixmap(name, color, scale):
    pm = QPixmap(18 * scale, 18 * scale)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    p.scale(scale, scale)
    pen = QPen(QColor(color), 1.4); pen.setCapStyle(Qt.PenCapStyle.RoundCap); pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    _DRAW[name](p)
    p.end()
    pm.setDevicePixelRatio(scale)
    return pm


def icon(name):
    """The icon `name` in the current theme's colours."""
    ic = QIcon()
    for scale in (1, 2):
        ic.addPixmap(_pixmap(name, theme.T['text'], scale), QIcon.Mode.Normal)
        ic.addPixmap(_pixmap(name, theme.T['disabled'], scale), QIcon.Mode.Disabled)
    return ic
