"""Ten icon designs for Spinora drawn on one sheet (development tool).

    .venv\\Scripts\\python tools\\icon_ideas.py out.png        the sheet
    .venv\\Scripts\\python tools\\icon_ideas.py --ico N         make spinora.ico from design N (1-10)
"""
import io
import math
import os
import sys

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import (QBrush, QColor, QFont, QGuiApplication, QImage, QLinearGradient, QPainter, QPainterPath,
                         QPen, QRadialGradient)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def lorentz(x, c, w=0.012):
    return 1 / (1 + ((x - c) / w) ** 2)


def trace_path(x0, y0, w, h, peaks, n=500):
    x = np.linspace(0, 1, n)
    y = sum(a * lorentz(x, c, wd) for c, a, wd in peaks)
    path = QPainterPath(QPointF(x0, y0))
    for a, b in zip(x, y):
        path.lineTo(x0 + a * w, y0 - b * h)
    return path


def tile(p, s, top, bottom, radius=46):
    g = QLinearGradient(0, 0, 0, 256 * s)
    g.setColorAt(0, QColor(top)); g.setColorAt(1, QColor(bottom))
    p.setPen(Qt.PenStyle.NoPen); p.setBrush(QBrush(g))
    p.drawRoundedRect(QRectF(8 * s, 8 * s, 240 * s, 240 * s), radius * s, radius * s)


def pen(c, w, s):
    q = QPen(QColor(c), w * s); q.setCapStyle(Qt.PenCapStyle.RoundCap); q.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    return q


# ------------------------------------------------------------------------------------------- the ten designs
def d1(p, s):   # 1. violet tile, white multiplet spectrum (the current icon, refined)
    tile(p, s, '#7A4FC0', '#4E2A8A')
    p.setPen(pen('#4FD1C5', 7, s)); p.drawLine(QPointF(30 * s, 200 * s), QPointF(226 * s, 200 * s))
    p.setPen(pen('white', 9, s)); p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(trace_path(30 * s, 200 * s, 196 * s, 150 * s,
                          [(.17, .55, .012), (.23, .55, .012), (.47, .35, .012), (.53, .7, .012), (.59, .35, .012),
                           (.8, 1, .012)]))


def d2(p, s):   # 2. a spinning top: precessing spin arrow with its cone
    tile(p, s, '#123A6B', '#0A1F3D')
    p.setPen(pen('#7FD6FF', 6, s)); p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawEllipse(QRectF(64 * s, 58 * s, 128 * s, 40 * s))                 # precession orbit
    p.setPen(pen('#7FD6FF', 3, s))
    p.drawLine(QPointF(128 * s, 200 * s), QPointF(64 * s, 78 * s)); p.drawLine(QPointF(128 * s, 200 * s), QPointF(192 * s, 78 * s))
    p.setPen(pen('white', 11, s))
    p.drawLine(QPointF(128 * s, 200 * s), QPointF(168 * s, 72 * s))      # the spin
    p.setBrush(QColor('white')); p.setPen(Qt.PenStyle.NoPen)
    tip = QPainterPath(QPointF(176 * s, 46 * s)); tip.lineTo(150 * s, 74 * s); tip.lineTo(184 * s, 82 * s); tip.closeSubpath()
    p.drawPath(tip)
    p.setBrush(QColor('#FFB347')); p.drawEllipse(QPointF(128 * s, 200 * s), 14 * s, 14 * s)


def d3(p, s):   # 3. a doublet of doublets as clean sticks with a J bracket
    tile(p, s, '#F7F3FF', '#E4DAF7')
    p.setPen(pen('#5B3196', 12, s))
    for x, h in ((62, 120), (102, 120), (154, 120), (194, 120)):
        p.drawLine(QPointF(x * s, 200 * s), QPointF(x * s, (200 - h) * s))
    p.setPen(pen('#1F8A8A', 5, s)); p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawLine(QPointF(62 * s, 60 * s), QPointF(102 * s, 60 * s)); p.drawLine(QPointF(62 * s, 50 * s), QPointF(62 * s, 70 * s))
    p.drawLine(QPointF(102 * s, 50 * s), QPointF(102 * s, 70 * s))
    p.setPen(pen('#5B3196', 5, s)); p.drawLine(QPointF(40 * s, 204 * s), QPointF(216 * s, 204 * s))


def d4(p, s):   # 4. magnet poles with a field line and a peak between them
    tile(p, s, '#2B2D42', '#14151F')
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor('#E63946')); p.drawRoundedRect(QRectF(34 * s, 40 * s, 44 * s, 176 * s), 10 * s, 10 * s)
    p.setBrush(QColor('#457B9D')); p.drawRoundedRect(QRectF(178 * s, 40 * s, 44 * s, 176 * s), 10 * s, 10 * s)
    p.setPen(pen('white', 8, s)); p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(trace_path(84 * s, 190 * s, 88 * s, 130 * s, [(.5, 1, .05)]))
    p.setPen(pen('#A8DADC', 3, s))
    for y in (70, 128, 186):
        p.drawLine(QPointF(84 * s, y * s), QPointF(172 * s, y * s))


def d5(p, s):   # 5. a 2D contour plot: cross peaks and the diagonal
    tile(p, s, '#0F4C5C', '#08303A')
    p.setPen(pen('#BFE9E3', 4, s)); p.drawLine(QPointF(44 * s, 212 * s), QPointF(212 * s, 44 * s))
    for cx, cy, col in ((92, 164, '#FFD166'), (164, 92, '#FFD166'), (92, 92, '#EF476F'), (164, 164, '#06D6A0'),
                        (128, 128, '#FFFFFF')):
        p.setBrush(Qt.BrushStyle.NoBrush)
        for r, a in ((26, 4), (17, 4), (8, 5)):
            p.setPen(pen(col, a, s)); p.drawEllipse(QPointF(cx * s, cy * s), r * s, r * s * 0.8)


def d6(p, s):   # 6. a hexagon (molecule) whose bottom edge turns into a spectrum - structure meets spectrum
    tile(p, s, '#FFFFFF', '#EDEFF5')
    pts = [QPointF((110 + 54 * math.cos(math.radians(90 + 60 * k))) * s, (96 - 54 * math.sin(math.radians(90 + 60 * k))) * s)
           for k in range(6)]
    p.setPen(pen('#2E3A59', 9, s)); p.setBrush(Qt.BrushStyle.NoBrush)
    for a, b in zip(pts, pts[1:] + pts[:1]):
        p.drawLine(a, b)
    p.setPen(pen('#6A3FA0', 8, s))
    p.drawPath(trace_path(30 * s, 214 * s, 196 * s, 62 * s, [(.25, .6, .015), (.31, .6, .015), (.55, 1, .015), (.78, .45, .015)]))
    p.setBrush(QColor('#1F8A8A')); p.setPen(Qt.PenStyle.NoPen); p.drawEllipse(pts[1], 12 * s, 12 * s)


def d7(p, s):   # 7. the letter S drawn as an FID that decays
    tile(p, s, '#5B3196', '#2D1450')
    t = np.linspace(0, 1, 400)
    y = np.exp(-3.2 * t) * np.cos(2 * math.pi * 6.5 * t)
    path = QPainterPath(QPointF(36 * s, (128 - 70 * y[0]) * s))
    for a, b in zip(t, y):
        path.lineTo((36 + 184 * a) * s, (128 - 70 * b) * s)
    p.setPen(pen('#FFFFFF', 7, s)); p.setBrush(Qt.BrushStyle.NoBrush); p.drawPath(path)
    p.setPen(pen('#4FD1C5', 4, s))
    env = QPainterPath(QPointF(36 * s, 58 * s))
    for a in t:
        env.lineTo((36 + 184 * a) * s, (128 - 70 * math.exp(-3.2 * a)) * s)
    p.drawPath(env)


def d8(p, s):   # 8. round badge: a magnifier over a multiplet (analysis)
    g = QRadialGradient(128 * s, 110 * s, 140 * s)
    g.setColorAt(0, QColor('#8E6BD8')); g.setColorAt(1, QColor('#43217A'))
    p.setPen(Qt.PenStyle.NoPen); p.setBrush(QBrush(g)); p.drawEllipse(QRectF(10 * s, 10 * s, 236 * s, 236 * s))
    p.setPen(pen('white', 6, s)); p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(trace_path(40 * s, 176 * s, 176 * s, 80 * s, [(.15, .5, .02), (.3, .9, .02), (.45, .5, .02), (.75, .8, .02)]))
    p.setPen(pen('#FFD166', 10, s)); p.drawEllipse(QPointF(150 * s, 100 * s), 46 * s, 46 * s)
    p.drawLine(QPointF(184 * s, 134 * s), QPointF(222 * s, 172 * s))


def d9(p, s):   # 9. a stacked series (temperature) in warm-to-cold colours
    tile(p, s, '#1D1F2B', '#11121A')
    cols = ['#4CC9F0', '#4895EF', '#7B5CFA', '#C77DFF', '#F72585']
    for k, c in enumerate(cols):
        y0 = (206 - 30 * k) * s
        p.setPen(pen(c, 6, s)); p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(trace_path((30 + 8 * k) * s, y0, 180 * s, 56 * s,
                              [(.3 + 0.02 * k, .7, .02), (.36 + 0.02 * k, .7, .02), (.7, 1, .02)]))


def d10(p, s):  # 10. minimal: one Lorentzian peak with its integral curve, flat colours
    tile(p, s, '#1F8A8A', '#145F5F')
    p.setPen(pen('white', 11, s)); p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(trace_path(32 * s, 204 * s, 192 * s, 150 * s, [(.5, 1, .06)]))
    x = np.linspace(0, 1, 300)
    cum = np.cumsum(lorentz(x, .5, .06)); cum /= cum[-1]
    path = QPainterPath(QPointF(32 * s, (190 - 0) * s))
    for a, b in zip(x, cum):
        path.lineTo((32 + 192 * a) * s, (190 - 120 * b) * s)
    p.setPen(pen('#FFD166', 6, s)); p.drawPath(path)


DESIGNS = [(d1, 'Violet multiplet'), (d2, 'Spinning top'), (d3, 'dd sticks + J'), (d4, 'Magnet poles'),
           (d5, '2D contours'), (d6, 'Molecule + spectrum'), (d7, 'FID "S"'), (d8, 'Magnifier badge'),
           (d9, 'Temperature stack'), (d10, 'Peak + integral')]


def render(fn, size):
    img = QImage(size, size, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    fn(p, size / 256.0)
    p.end()
    return img


def sheet(path):
    cols, cell, lab = 5, 300, 60
    W, H = cols * cell, 2 * (cell + lab) + 20
    img = QImage(W, H, QImage.Format.Format_ARGB32)
    img.fill(QColor('#F4F5F8'))
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    f = QFont('Segoe UI', 15); p.setFont(f)
    for k, (fn, name) in enumerate(DESIGNS):
        r, c = divmod(k, cols)
        x, y = c * cell + 22, r * (cell + lab) + 20
        p.drawImage(QPointF(x, y), render(fn, 256))
        p.drawImage(QPointF(x + 200, y + 262), render(fn, 32))   # how it looks small (taskbar size)
        p.setPen(QColor('#222'))
        p.drawText(QRectF(x, y + 262, 196, 36), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   f'{k + 1}. {name}')
    p.end()
    img.save(path)


def make_ico(n):
    from PIL import Image
    from PyQt6.QtCore import QBuffer, QIODevice
    imgs = []
    for size in (16, 24, 32, 48, 64, 128, 256):
        q = render(DESIGNS[n - 1][0], size)
        b = QBuffer(); b.open(QIODevice.OpenModeFlag.WriteOnly); q.save(b, 'PNG')
        imgs.append(Image.open(io.BytesIO(bytes(b.data()))).convert('RGBA'))
    out = os.path.join(HERE, 'spinora.ico')
    imgs[-1].save(out, sizes=[(i.width, i.height) for i in imgs], append_images=imgs[:-1])
    print('wrote', out)


if __name__ == '__main__':
    app = QGuiApplication.instance() or QGuiApplication(sys.argv)
    if '--ico' in sys.argv:
        make_ico(int(sys.argv[sys.argv.index('--ico') + 1]))
    else:
        sheet(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'icon_ideas.png'))
