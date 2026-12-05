"""Draws spinora.ico: a violet rounded square with a white NMR trace (a doublet, a triplet and a singlet) over a
teal baseline. Run from the project folder:  .venv\\Scripts\\python tools\\make_icon.py  [--png preview.png]"""
import io
import os
import sys

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPainterPath, QPen

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZES = (16, 24, 32, 48, 64, 128, 256)


def trace():
    x = np.linspace(0, 1, 600)
    y = np.zeros_like(x)
    for c, h in ((0.17, 0.55), (0.23, 0.55), (0.47, 0.35), (0.53, 0.70), (0.59, 0.35), (0.80, 1.0)):
        y += h / (1 + ((x - c) / 0.012) ** 2)
    return x, y


def draw(size):
    img = QImage(size, size, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    s = size / 256.0
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor('#5B3196'))
    p.drawRoundedRect(QRectF(8 * s, 8 * s, 240 * s, 240 * s), 46 * s, 46 * s)
    p.setBrush(QColor('#6E44AC'))
    p.drawRoundedRect(QRectF(8 * s, 8 * s, 240 * s, 120 * s), 46 * s, 46 * s)
    p.drawRect(QRectF(8 * s, 80 * s, 240 * s, 48 * s))
    base = 196 * s
    p.setPen(QPen(QColor('#4FD1C5'), max(1.0, 7 * s), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.drawLine(QPointF(30 * s, base), QPointF(226 * s, base))
    x, y = trace()
    path = QPainterPath(QPointF(30 * s + x[0] * 196 * s, base - y[0] * 150 * s))
    for a, b in zip(x[1:], y[1:]):
        path.lineTo(30 * s + a * 196 * s, base - b * 150 * s)
    p.setPen(QPen(QColor('white'), max(1.2, 9 * s if size >= 48 else 2.2 * size / 32), Qt.PenStyle.SolidLine,
                  Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(path)
    p.end()
    return img


def main():
    app = QGuiApplication.instance() or QGuiApplication(sys.argv)
    from PIL import Image
    imgs = []
    for size in SIZES:
        q = draw(size)
        buf = io.BytesIO()
        from PyQt6.QtCore import QBuffer, QIODevice
        qb = QBuffer(); qb.open(QIODevice.OpenModeFlag.WriteOnly); q.save(qb, 'PNG')
        imgs.append(Image.open(io.BytesIO(bytes(qb.data()))).convert('RGBA'))
    out = os.path.join(HERE, 'spinora.ico')
    imgs[-1].save(out, sizes=[(s, s) for s in SIZES], append_images=imgs[:-1])
    if '--png' in sys.argv:
        imgs[-1].save(sys.argv[sys.argv.index('--png') + 1])
    print('wrote', out)


if __name__ == '__main__':
    main()
