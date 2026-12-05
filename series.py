"""
series.py - following signals through a series of spectra (temperature, pH, time ...) and fitting how they move.

    track(items, ref, signals, values)   each signal (a ppm range in the reference spectrum) found again in every
                                         spectrum by cross-correlating its shape (a whole multiplet is followed, not
                                         one maximum), stepping outwards from the reference so a signal may drift
                                         far over the series. Returns rows with the shift in each spectrum.
    fit_line(x, y)                       slope, intercept, R^2 (temperature coefficients in ppb/K: slope x 1000)

A temperature coefficient more negative than about -4.6 ppb/K marks an NH / OH exposed to the solvent, less
negative ones an intramolecular hydrogen bond (Baxter & Williamson, J. Biomol. NMR 1997, 9, 359; Cierpicki &
Otlewski, J. Biomol. NMR 2001, 21, 249).
"""
import numpy as np


def _segment(item, lo, hi):
    m = (item.ppm >= lo) & (item.ppm <= hi)
    return item.ppm[m], item.y[m]


def _best_shift(tx, ty, item, centre_guess, max_shift):
    """The shift d (ppm) that best lays the template (tx, ty) onto item around centre_guess (correlation of
    normalised shapes, parabolic refinement). Returns (d, correlation)."""
    step = abs(item.ppm[1] - item.ppm[0])
    shifts = np.arange(-max_shift, max_shift + step / 2, step) + centre_guess
    t = ty - ty.mean()
    tn = np.linalg.norm(t) or 1.0
    order = np.argsort(item.ppm)
    xp, yp = item.ppm[order], item.y[order]
    best = []
    for d in shifts:
        seg = np.interp(tx + d, xp, yp)
        s = seg - seg.mean()
        best.append(float(np.dot(s, t) / ((np.linalg.norm(s) or 1.0) * tn)))
    best = np.array(best)
    k = int(np.argmax(best))
    off = 0.0
    if 0 < k < best.size - 1:
        a, b, c = best[k - 1], best[k], best[k + 1]
        den = a - 2 * b + c
        if den:
            off = max(-0.5, min(0.5, 0.5 * (a - c) / den))
    return float(shifts[k] + off * step), float(best[k])


def track(items, ref, signals, values, max_step=0.06):
    """items: the spectra (Item1D) of the series, values: their temperatures (or pH, times ...), ref: the item the
    signals were chosen in, signals: [(label, lo, hi)] ppm ranges in ref. Returns
    [dict(label, centre (in ref), values, shifts (ppm per item, None where lost), corr, slope, intercept, r2)]."""
    order = np.argsort(values)
    items = [items[i] for i in order]
    values = [values[i] for i in order]
    r = items.index(ref)
    rows = []
    for label, lo, hi in signals:
        lo, hi = sorted((lo, hi))
        tx, ty = _segment(ref, lo, hi)
        centre = (lo + hi) / 2
        shifts = [None] * len(items)
        corr = [None] * len(items)
        shifts[r], corr[r] = 0.0, 1.0
        for direction in (1, -1):                           # outwards from the reference, step by step
            prev = 0.0
            k = r + direction
            while 0 <= k < len(items):
                d, c = _best_shift(tx, ty, items[k], prev, max_step)
                if c < 0.5:                                 # lost (overlap, vanished): stop following it
                    break
                shifts[k], corr[k] = d, c
                prev = d
                k += direction
        pos = [centre + d if d is not None else None for d in shifts]
        xs = [v for v, p in zip(values, pos) if p is not None]
        ys = [p for p in pos if p is not None]
        slope, icpt, r2 = fit_line(xs, ys)
        rows.append(dict(label=label, centre=centre, values=values, shifts=pos, corr=corr, slope=slope,
                         intercept=icpt, r2=r2))
    return rows


def relative_to(rows, ref_row):
    """Rows with every shift measured against ref_row's signal in the same spectrum (an internal reference such as
    TSP / DSS, which does not move with temperature): lock or referencing drift across the series cancels."""
    out = []
    for row in rows:
        if row is ref_row:
            out.append(dict(row))
            continue
        pos = []
        for p, q in zip(row['shifts'], ref_row['shifts']):
            pos.append(None if p is None or q is None else p - (q - ref_row['centre']))
        xs = [v for v, p in zip(row['values'], pos) if p is not None]
        ys = [p for p in pos if p is not None]
        slope, icpt, r2 = fit_line(xs, ys)
        out.append(dict(row, shifts=pos, slope=slope, intercept=icpt, r2=r2))
    return out


def fit_line(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if x.size < 2 or np.ptp(x) == 0:
        return None, None, None
    b, a = np.polyfit(x, y, 1)
    pred = a + b * x
    ss = np.sum((y - y.mean()) ** 2)
    r2 = 1 - np.sum((y - pred) ** 2) / ss if ss > 0 else 1.0
    return float(b), float(a), float(r2)
