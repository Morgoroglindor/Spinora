"""Automatic phase against the phase Bruker stored with its example data (procs PHC0 / PHC1) - development tool.

    .venv\Scripts\python tools\bench_phase_bruker.py [C:\Bruker\TopSpin4.5.0\examdata]
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'tools'))
import nmrdata  # noqa: E402
import phasing  # noqa: E402
import processing  # noqa: E402
from bench_phase import residual  # noqa: E402

root = sys.argv[1] if len(sys.argv) > 1 else r'C:\Bruker\TopSpin4.5.0\examdata'
errs = []
for e in nmrdata.scan(root):
    if e.kind != '1d':
        continue
    s = nmrdata.load(e.path)
    if not s.proc.get('from_procs') or s.proc.get('auto_phase'):
        continue
    z = s.real + 1j * s.imag                                # as Bruker phased it
    t = time.time()
    p0, p1 = phasing.auto(z.real, z.imag, 'auto', sw_hz=float(s.params['SW_h']), sf=s.sf,
                          negative_ok=processing.negative_lines(s.params.get('PULPROG')),
                          ph1_limit=120.0 if s.nucleus == '1H' else None)
    err = residual(z, 0.0, 0.0, p0, p1)
    errs.append(err)
    print(f'{s.name[:44]:44s} {s.nucleus:4s} {str(s.params.get("PULPROG"))[:12]:12s} error {err:6.1f} deg  '
          f'({p0:7.1f}, {p1:7.1f})  {time.time() - t:.1f}s', flush=True)
errs = np.array(errs)
print(f'\n{errs.size} spectra: median {np.median(errs):.1f}, within 5: {np.mean(errs < 5) * 100:.0f} %, '
      f'over 30: {np.mean(errs > 30) * 100:.0f} %')
