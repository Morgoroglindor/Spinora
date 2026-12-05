import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('QT_QPA_FONTDIR', 'C:/Windows/Fonts')

SF = 500.13
SW_H = 10000.0
O1 = 2350.0                                                 # Hz from BF1: the carrier at 4.70 ppm


def lines_1h():
    """(ppm, J list, nH) of a test molecule: a singlet, a doublet, a triplet, a dd and a quartet."""
    return [(7.50, [], 1), (6.80, [8.0], 2), (3.65, [7.0, 7.0], 2), (2.40, [16.0, 6.5], 1), (1.20, [7.0] * 3, 3)]


def make_fid(td=32768, lw=0.6, grpdly=76, noise=2.0, phase=30.0, lines=None, sfo1=None):
    """A Bruker-like FID: complex points with a digital filter delay of grpdly points (a pure time shift) and a
    constant phase error."""
    sfo1 = sfo1 if sfo1 is not None else SF + O1 * 1e-6
    t = np.arange(td) / SW_H
    fid = np.zeros(td, complex)
    rng = np.random.default_rng(1)
    for ppm, js, nh in (lines or lines_1h() + [(7.26, [], 0.3)]):     # + residual CHCl3
        comps = {0.0: 1.0}
        for j in js:
            nxt = {}
            for f, w in comps.items():
                for g in (f - j / 2, f + j / 2):
                    nxt[g] = nxt.get(g, 0) + w / 2
            comps = nxt
        for df, w in comps.items():
            hz = ppm * SF + df - (sfo1 - SF) * 1e6     # offset from the carrier
            fid += 1000.0 * nh * w * np.exp(2j * np.pi * hz * (t - grpdly / SW_H)) * np.exp(-np.pi * lw * t)
    fid *= np.exp(1j * np.deg2rad(phase))
    fid[t < grpdly / SW_H] *= 0.0                           # nothing before the filter delay
    fid += noise * (rng.standard_normal(td) + 1j * rng.standard_normal(td))
    return fid


def write_params(path, d, title='Parameter file'):
    with open(path, 'w', encoding='latin-1') as f:
        f.write(f'##TITLE= {title}\n##JCAMPDX= 5.0\n')
        for k, v in d.items():
            if isinstance(v, list):
                f.write(f'##${k}= (0..{len(v) - 1})\n' + ' '.join(str(x) for x in v) + '\n')
            elif isinstance(v, str):
                f.write(f'##${k}= <{v}>\n')
            else:
                f.write(f'##${k}= {v}\n')
        f.write('##END=\n')


def make_bruker_1d(folder, expno=1, with_pdata=True, temperature_k=298.15, solvent='CDCl3', grpdly=76, phase=30.0):
    """An experiment folder like TopSpin's: acqus + fid, and (with_pdata) pdata/1 with procs, 1r, 1i, title."""
    e = os.path.join(folder, str(expno))
    os.makedirs(e, exist_ok=True)
    td = 32768
    fid = make_fid(td=td, grpdly=grpdly, phase=phase)
    acq = dict(TD=2 * td, SW_h=SW_H, SW=SW_H / SF, SFO1=SF + O1 * 1e-6, BF1=SF, O1=O1, GRPDLY=grpdly, DTYPA=2,
               BYTORDA=0, NUC1='1H', PULPROG='zg30', SOLVENT=solvent, TE=temperature_k, NS=16, D=[0, 1.0, 0],
               DATE=1662474462)
    write_params(os.path.join(e, 'acqus'), acq, 'Parameter file, TopSpin 4.1')
    raw = np.empty(2 * td); raw[0::2] = fid.real; raw[1::2] = fid.imag
    raw.astype('<f8').tofile(os.path.join(e, 'fid'))
    if with_pdata:
        import processing
        import nmrdata
        si = 65536
        s = nmrdata.Spectrum1D(ppm=np.zeros(0), real=np.zeros(0), params=dict(acq), fid=fid)
        processing.reprocess(s, dict(window="em", lb=0.3, si=si, ph0=phase, ph1=0.0))
        p = os.path.join(e, 'pdata', '1')
        os.makedirs(p, exist_ok=True)
        nc = -3
        scale = 2.0 ** -nc
        (s.real * scale).round().astype('<i4').tofile(os.path.join(p, '1r'))
        (-s.imag * scale).round().astype('<i4').tofile(os.path.join(p, '1i'))       # TopSpin's sign
        write_params(os.path.join(p, 'procs'), dict(SI=si, SF=SF, SW_p=SW_H, OFFSET=float(s.ppm[0]), NC_proc=nc,
                                                    BYTORDP=0, DTYPP=0, PHC0=phase, PHC1=0.0, LB=0.3, WDW=1,
                                                    XDIM=0))
        with open(os.path.join(p, 'title'), 'w', encoding='latin-1') as f:
            f.write(f'Test compound {temperature_k - 273.15:.0f}\u00b0C\n')
    return e


def make_bruker_2d(folder, expno=10, si2=512, si1=256, xdim2=128, xdim1=64, nuc1='13C'):
    """A processed 2D (2rr in TopSpin's tiles) with three cross peaks, one negative."""
    e = os.path.join(folder, str(expno))
    p = os.path.join(e, 'pdata', '1')
    os.makedirs(p, exist_ok=True)
    write_params(os.path.join(e, 'acqus'), dict(TD=1024, SW_h=SW_H, SFO1=SF, BF1=SF, NUC1='1H',
                                                PULPROG='hsqcedetgpsisp2.3', SOLVENT='CDCl3', TE=298.15))
    sf1 = 125.76
    write_params(os.path.join(e, 'acqu2s'), dict(TD=256, NUC1=nuc1, SFO1=sf1, FnMODE=6))
    off2, swp2 = 10.0, 12.0 * SF
    off1, swp1 = 160.0, 160.0 * sf1
    ppm2 = off2 - np.arange(si2) * (swp2 / SF) / si2
    ppm1 = off1 - np.arange(si1) * (swp1 / sf1) / si1
    m = np.zeros((si1, si2))
    peaks = [(7.26, 128.0, 1.0), (3.65, 60.0, -0.8), (1.20, 15.0, 0.6)]
    for x, y, a in peaks:
        m += a * 1e6 * np.exp(-((ppm2[None, :] - x) / 0.02) ** 2 - ((ppm1[:, None] - y) / 0.8) ** 2)
    m += np.random.default_rng(2).normal(0, 1e3, m.shape)
    n1, n2 = si1 // xdim1, si2 // xdim2
    tiles = m.reshape(n1, xdim1, n2, xdim2).transpose(0, 2, 1, 3).reshape(-1)
    tiles.round().astype('<i4').tofile(os.path.join(p, '2rr'))
    write_params(os.path.join(p, 'procs'), dict(SI=si2, SF=SF, SW_p=swp2, OFFSET=off2, NC_proc=0, XDIM=xdim2,
                                                BYTORDP=0, DTYPP=0))
    write_params(os.path.join(p, 'proc2s'), dict(SI=si1, SF=sf1, SW_p=swp1, OFFSET=off1, NC_proc=0, XDIM=xdim1,
                                                 BYTORDP=0, DTYPP=0))
    return e, m, ppm2, ppm1, peaks


@pytest.fixture
def run_folder(tmp_path):
    """A run like an NMR facility returns: 1H at 25 C (processed), 1H at 10 C (FID only), a 2D HSQC."""
    root = tmp_path / 'run'
    make_bruker_1d(str(root), 1)
    make_bruker_1d(str(root), 2, with_pdata=False, temperature_k=283.15)
    make_bruker_2d(str(root), 3)
    return str(root)


@pytest.fixture(autouse=True)
def _settings_file(tmp_path, monkeypatch):
    monkeypatch.setenv('SPN_SETTINGS_FILE', str(tmp_path / 'settings.ini'))
