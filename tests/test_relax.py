"""T1 fitting (relax.py) on synthetic inversion-recovery data and a synthetic Bruker t1ir run."""
import os

import numpy as np
import pytest

import relax


def test_fit_inversion_recovery():
    t = np.array([0.002, 0.01, 0.05, 0.1, 0.3, 0.5, 1, 1.5, 2, 3, 5, 8])
    y = 100 * (1 - 1.9 * np.exp(-t / 0.8)) + np.random.default_rng(1).normal(0, 0.5, t.size)
    r = relax.fit(t, y, 'invrec')
    assert r['ok'] and abs(r['T'] - 0.8) < 0.02 and abs(r['inversion'] - 1.9) < 0.05 and r['r2'] > 0.999


def test_fit_fixed_inversion_for_slow_signal():
    t = np.array([0.002, 0.01, 0.1, 0.5, 1, 2, 3])
    y = 50 * (1 - 2 * np.exp(-t / 8.0))
    r = relax.fit(t, y, 'invrec', k=2.0)
    assert r['ok'] and abs(r['T'] - 8.0) < 0.1


def test_fit_t2_and_satrec():
    t = np.linspace(0.01, 2, 12)
    assert abs(relax.fit(t, 10 * np.exp(-t / 0.3), 'T2')['T'] - 0.3) < 1e-3
    assert abs(relax.fit(t, 10 * (1 - np.exp(-t / 0.5)), 'satrec')['T'] - 0.5) < 1e-3


def test_read_list(tmp_path):
    p = tmp_path / 'vdlist'
    p.write_text('10m\n0.5s\n200u\n1.5\n\n')
    assert np.allclose(relax.read_list(str(p)), [0.01, 0.5, 2e-4, 1.5])


def test_kind_of():
    assert relax.kind_of({'PULPROG': '<t1ir>'}) == 'T1'
    assert relax.kind_of({'PULPROG': 'cpmgpr1d'}) == 'T2'
    assert relax.kind_of({'PULPROG': 'zg30'}) is None


REAL = r'C:\Users\alexa\Desktop\Doutorado\RMNs\BN_HPLC\5'


@pytest.mark.skipif(not os.path.isdir(REAL), reason='the BN_HPLC T1 run is not on this computer')
def test_real_t1_run():
    s = relax.Series(REAL)
    assert s.kind == 'T1' and len(s.t) == 14
    s.auto_regions()
    res = s.fit_all()
    good = [r for r in res if r['good'] and not r['label']]
    assert len(good) >= 10
    def at(ppm):
        return min(good, key=lambda r: abs(r['ppm'] - ppm))['T']
    assert abs(at(3.17) - 0.40) < 0.05 and abs(at(3.53) - 0.87) < 0.08 and abs(at(7.08) - 1.15) < 0.1
    assert any(r['label'] == 'HDO' for r in res)


@pytest.mark.skipif(not os.path.isdir(REAL), reason='the BN_HPLC T1 run is not on this computer')
def test_real_t1_leave_out_data():
    s = relax.Series(REAL)
    s.auto_regions()
    s.excluded = {2}                                        # the whole 0.1 s spectrum out
    reg = s.regions[0]
    s.point_excl = {reg: {0}}                               # and the first point of one signal
    res = s.fit_all()
    assert all(not r['used'][2] for r in res)
    assert not res[0]['used'][0] and all(r['used'][0] for r in res[1:])
    assert '(not used)' in relax.table(s)


@pytest.mark.skipif(not os.path.isdir(REAL), reason='the BN_HPLC T1 run is not on this computer')
def test_real_t1_phase():
    s = relax.Series(REAL)
    s.auto_regions()
    good = lambda: {round(r['ppm'], 2): r['T'] for r in s.fit_all() if r['good'] and not r['label']}
    t_ok = good()
    p0, p1 = s.ph0, s.ph1
    s.set_phase(p0 + 90, p1)                                # a quarter turn out: the T1 values go wrong
    bad = good()
    s.set_phase(p0, p1)
    assert good() == t_ok and bad != t_ok
    assert s.auto_phase() == pytest.approx((p0, p1), abs=3)
