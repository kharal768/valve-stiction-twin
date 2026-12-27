"""Level-loop hybrid twin: open-loop simulation helpers and the identified LCV01 inflow model.

Inputs: results/stiction_params.json
Outputs: results/twin_params.json
Paper: Section 4.2 (used by the closed-loop twins).
"""
import numpy as np, pandas as pd, json
from paths import RESULTS
from numba import njit
from common import load, he_stiction

COLS = dict(L='P1_LIT01', SP='x1002_07_SETPOINT_OUT', D='P1_LCV01D', Z='P1_LCV01Z', F1='P1_FT01Z',
            F3='P1_FT03', P='P1_PIT01', F3D='P1_FCV03D')
def arrays(df):
    return {k: df[v].values.astype(np.float64) for k, v in COLS.items()}

# ---------- identification ----------
def ident_inflow(a):
    """F1[k] = a1*F1[k-1] + b0 + b1*Z[k-1] + b2*Z[k-1]*sqrt(P[k-1])   (first-order valve-flow dynamics)"""
    F1, Z, P = a['F1'], a['Z'], a['P']
    X = np.column_stack([F1[:-1], np.ones(len(F1)-1), Z[:-1], Z[:-1]*np.sqrt(np.maximum(P[:-1], 1e-3))])
    th, *_ = np.linalg.lstsq(X, F1[1:], rcond=None); return th
def ident_inflow_ms(a, h=30):
    """multi-step-consistent inflow model: fit static gain on 30-s smoothed signals, then time constant by sim error"""
    from scipy.optimize import least_squares
    F1, Z, P = a['F1'], a['Z'], a['P']
    def sim(th):
        al, b0, b1, b2 = th
        return sim_inflow(Z, P, F1[0], al, b0, b1, b2)
    th0 = ident_inflow(a)
    n = 40000
    sub = {k: v[:n] for k, v in a.items()}
    def res(th):
        return (sim_inflow(sub['Z'], sub['P'], sub['F1'][0], *th) - sub['F1'])[::5]
    r = least_squares(res, th0, x_scale='jac'); return r.x
def ident_level(a, w=10):
    """mass balance: (L[k+w]-L[k])/w = c0 + c1*F1[k] + c2*F3[k]"""
    L, F1, F3 = a['L'], a['F1'], a['F3']
    dL = (L[w:]-L[:-w])/w
    X = np.column_stack([np.ones(len(dL)), F1[:-w], F3[:-w]])
    th, *_ = np.linalg.lstsq(X, dL, rcond=None); return th
def ident_pi(a):
    """velocity-form PI with feed-forward, one-sample lag: dD[k] = kp*de[k-1] + ki*e[k-1] + kf*dF3D[k-1]"""
    e = a['SP']-a['L']; D = a['D']; F3D = a['F3D']
    y = D[2:]-D[1:-1]
    X = np.column_stack([e[1:-1]-e[:-2], e[1:-1], F3D[1:-1]-F3D[:-2]])
    th, *_ = np.linalg.lstsq(X, y, rcond=None); return th

# ---------- simulation kernels ----------
@njit(cache=True)
def sim_inflow(Z, P, f0, al, b0, b1, b2):
    n = Z.shape[0]; F = np.empty(n); F[0] = f0
    for k in range(1, n):
        F[k] = al*F[k-1] + b0 + b1*Z[k-1] + b2*Z[k-1]*np.sqrt(max(P[k-1], 1e-3))
    return F

@njit(cache=True)
def sim_open(D, P, F3, L0, F10, Z0, fs, fd, off, al, b0, b1, b2, c0, c1, c2, corr):
    """open-loop twin: measured valve demand D -> stiction -> inflow -> level.
    corr: additive per-sample level-derivative correction from ML residual model (zeros for physics-only)."""
    n = D.shape[0]; L = np.empty(n); Z = np.empty(n); F = np.empty(n)
    L[0] = L0; F[0] = F10; zp = Z0 - off; Z[0] = Z0
    for k in range(1, n):
        u = D[k]; ur = u - zp
        if abs(ur) > fs: zp = u - np.sign(ur)*fd
        Z[k] = zp + off
        F[k] = al*F[k-1] + b0 + b1*Z[k-1] + b2*Z[k-1]*np.sqrt(max(P[k-1], 1e-3))
        L[k] = L[k-1] + c0 + c1*F[k-1] + c2*F3[k-1] + corr[k-1]
    return L, Z, F

@njit(cache=True)
def sim_closed(SP, P, F3, F3D, L0, F10, Z0, D0, fs, fd, off, al, b0, b1, b2, c0, c1, c2,
               kp, ki, kf, noise, comp_type, cp1, cp2, cp3, seed):
    """closed-loop twin. comp_type: 0 none; 1 knocker (cp1=amplitude, cp2=period, cp3=width);
    2 error-deadband PI (cp1=deadband on e); 3 proposed friction-aware two-move compensator
    (cp1 = kick gain relative to fs, cp2 = hold samples, cp3 = minimum accumulated demand change to trigger).
    noise: std of level measurement noise injected into the controller (reproduces sensor noise)."""
    np.random.seed(seed)
    n = SP.shape[0]; L = np.empty(n); Z = np.empty(n); D = np.empty(n); U = np.empty(n); F = np.empty(n)
    L[0] = L0; F[0] = F10; D[0] = D0; U[0] = D0; zp = Z0 - off; Z[0] = Z0
    em1 = SP[0]-L0; hold = 0; lastcmd = D0; tgt = D0
    for k in range(1, n):
        ym = L[k-1] + noise*np.random.randn()
        e = SP[k-1] - ym
        ee = e
        if comp_type == 2:
            if abs(e) < cp1: ee = 0.0
            elif e > 0: ee = e - cp1
            else: ee = e + cp1
        dD = kp*(ee - em1) + ki*ee + kf*(F3D[k-1] - (F3D[k-2] if k >= 2 else F3D[0]))
        em1 = ee
        Dk = min(max(D[k-1] + dD, 0.0), 100.0); D[k] = Dk
        u = Dk
        if comp_type == 1:   # knocker (Hagglund 2002): pulses in direction of controller output rate
            if (k % int(cp2)) < int(cp3):
                u = Dk + cp1*np.sign(Dk - D[k-1] if Dk != D[k-1] else 1.0)
        elif comp_type == 3:   # friction-aware two-move: move valve only in discrete, overshoot-compensated steps
            if hold > 0:
                hold -= 1; u = lastcmd
            else:
                delta = Dk - tgt
                if abs(delta) >= cp3:
                    tgt = Dk
                    lastcmd = Dk + np.sign(delta)*cp1*fs   # kick that breaks static friction and lands near target
                    hold = int(cp2); u = lastcmd
                else:
                    u = lastcmd
        U[k] = u
        ur = u - zp
        if abs(ur) > fs: zp = u - np.sign(ur)*fd
        Z[k] = zp + off
        F[k] = al*F[k-1] + b0 + b1*Z[k-1] + b2*Z[k-1]*np.sqrt(max(P[k-1], 1e-3))
        L[k] = L[k-1] + c0 + c1*F[k-1] + c2*F3[k-1]
    return L, Z, D, U, F

def identify(files=(1,)):
    a = [arrays(load(i)) for i in files]
    cat = {k: np.concatenate([x[k] for x in a]) for k in a[0]}
    th_in = ident_inflow_ms(a[0])
    th_lv = ident_level(cat)
    th_pi = ident_pi(cat)
    st = json.load(open(RESULTS+'/stiction_params.json'))['LCV01']
    return dict(inflow=th_in.tolist(), level=th_lv.tolist(), pi=th_pi.tolist(), stiction=st)


if __name__ == '__main__':
    # step (2) of the identification chain: initial open-loop identification on file 1, saved for inflow_phys.py,
    # level_identification.py and controller_identification.py, which refine it in place
    json.dump(identify(), open(RESULTS+'/twin_params.json', 'w'), indent=1)
