"""Unit tests for the core models and compensators (run: python -m pytest -q tests)."""
import sys, os, numpy as np, json
_CODE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'code')
sys.path.insert(0, _CODE); os.chdir(_CODE)   # scripts read ../results relative to code/
from common import he_stiction, count_reversals
from twin_two_loop import stick

def test_he_stiction_band_and_jump():
    fs, fd = 0.7, 0.2
    assert stick(0.69, 0.0, fs, fd) == 0.0                     # inside the static band: no motion
    assert abs(stick(0.71, 0.0, fs, fd) - 0.51) < 1e-12        # slip: x = u - sign(u-x) fd
    assert abs(stick(-0.8, 0.0, fs, fd) - (-0.6)) < 1e-12

def test_he_stiction_ramp_produces_stick_slip():
    u = np.linspace(0, 10, 2001); x = he_stiction(u, 0.7, 0.2, 0, 0.0, 0.0)
    moves = np.abs(np.diff(x))[np.abs(np.diff(x)) > 1e-9]
    assert len(moves) > 5 and np.all(moves > 0.4)              # jumps of about fs-fd, nothing smaller

def test_count_reversals():
    z = np.array([0, 1, 2, 1, 0, 1, 2]); assert count_reversals(z, 0.5) == 2

def test_describing_function_limits():
    from df_retune import N_of_A
    assert abs(N_of_A(0.3)) < 1e-9                              # below the band: no output
    assert abs(abs(N_of_A(50.0)) - 1) < 0.02                    # large amplitude: gain -> 1

def test_extended_kernel_matches_original():
    from compensation_design import inputs3, windows, ensemble, ctrl3, strat
    from twin_three_loop import sim3, x03, noise3
    from published_compensators import sim3x
    I = inputs3(3); w = windows(I, [0])[0]; th = ensemble(I, 1, 2)[0][0]; base = ctrl3(3)
    for st, p in [('none', []), ('knocker', [0.26, 3, 4]), ('twomove', [1.3, 5, 0.56])]:
        c, cL = strat(st, p, base)
        a = sim3(w['SPL'], w['SPP'], w['SP3'], x03(w), th, c, cL, noise3(w), 3, 7)
        b = sim3x(w['SPL'], w['SPP'], w['SP3'], x03(w), th, c, cL, noise3(w), 3, 7, 0, np.zeros(4), np.array([0.7, 0.2]), np.zeros(len(w['SPL'])))
        for i in range(10): assert np.array_equal(a[i], b[i])

def test_twin_is_deterministic():
    from compensation_design import inputs3, windows, ensemble, ctrl3
    from twin_three_loop import sim3, x03, noise3
    I = inputs3(3); w = windows(I, [0])[0]; th = ensemble(I, 1, 2)[0][0]
    r1 = sim3(w['SPL'], w['SPP'], w['SP3'], x03(w), th, ctrl3(3), np.zeros(4), noise3(w), 3, 3)[0]
    r2 = sim3(w['SPL'], w['SPP'], w['SP3'], x03(w), th, ctrl3(3), np.zeros(4), noise3(w), 3, 3)[0]
    assert np.array_equal(r1, r2)

def test_published_two_move_on_its_own_benchmark():
    from twomove_selfreg_check import loop, CASES
    (Ad, Bd, Cd), dly, kc, kint, fs, fd, sp = CASES['B1 self-regulating FOPTD']
    n = 40000; y0 = loop(n, Ad, Bd, Cd, dly, kc, kint*0.5, fs, fd, 0, 3., 5, .5, fs, fd, .01, 0, sp)[0]
    y4 = loop(n, Ad, Bd, Cd, dly, kc, kint*0.5, fs, fd, 4, 3., 5, .5, fs, fd, .01, 0, sp)[0]
    assert np.abs(sp - y4[n//2:]).mean() < 0.3 * np.abs(sp - y0[n//2:]).mean()

def test_ar1_disturbance_statistics():
    from disturbance import ar1
    d = ar1(400000, 0.99, 0.01, 1); assert abs(d.std() - 0.01/np.sqrt(1-0.99**2)) < 0.01


def test_movements_merge_consecutive_same_direction_steps():
    from common import movements
    z = np.array([0.0, 0.0, 0.3, 0.6, 0.9, 0.9, 0.9, 0.6, 0.6, 0.65, 0.95])   # one 0.9 rise in three steps, one fall, one rise
    st, sz = movements(z, 0.15)
    assert list(st) == [2, 7, 10] and np.allclose(sz, [0.9, -0.3, 0.3])


def test_gap_removes_positioner_offset():
    from common import gap_and_size
    rng = np.random.default_rng(0); u = np.cumsum(rng.normal(0, 0.05, 20000)); x = he_stiction(u, 0.7, 0.2, 0, 0.0, 0.0)
    g0, s0, *_ = gap_and_size(u, x); g1, s1, *_ = gap_and_size(u, x + 0.6)     # same valve, position read with an offset
    assert np.allclose(s0, s1) and abs(np.corrcoef(g0, s0)[0, 1] - np.corrcoef(g1, s1)[0, 1]) < 1e-6
