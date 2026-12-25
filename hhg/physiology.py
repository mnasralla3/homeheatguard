"""Danger criteria, JOS-3 constant-exposure lookup, heat-dose rates and the edge physiology emulator."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import curve_fit
import jos3

from .occupant import PROF, STEP, HOR

MASS_KG = {'Young': 75.0, 'Older': 62.0}
FLUID_REPLACEMENT = {'Young': 0.75, 'Older': 0.5}
DT_H = STEP / 3600.0
TO_GRID = np.arange(24, 51, 1.0)
RH_GRID = np.array([5, 10, 20, 30, 45, 60, 80.0])


def time_to_danger(tc, wle, profile, f=None, lim=0.02, core=38.0):
    """Hours from outage start until core >= `core` or net water loss >= `lim` x body mass (inf if neither)."""
    tc = np.asarray(tc, float)[-HOR:]
    wle = np.asarray(wle, float)[-HOR:]
    f = FLUID_REPLACEMENT[profile] if f is None else f
    loss_kg = np.cumsum(wle * STEP) * (1 - f) / 1000.0
    t = np.inf
    a = np.nonzero(tc >= core)[0]
    if a.size:
        t = min(t, (a[0] + 1) * DT_H)
    b = np.nonzero(loss_kg >= lim * MASS_KG[profile])[0]
    if b.size:
        t = min(t, (b[0] + 1) * DT_H)
    return t


def jos3_constant_exposure(profile, to, rh, hours=48):
    """JOS-3 response to constant operative temperature `to` and humidity `rh` after 2 h at 24 degC."""
    m = jos3.JOS3(**PROF[profile])
    m.Va, m.PAR, m.Icl, m.posture = 0.15, 1.2, 0.5, 'sitting'
    m.To, m.RH = 24.0, 40.0
    m.simulate(24, dtime=300)
    m.To, m.RH = float(to), float(rh)
    n = int(hours * 3600 / STEP)
    m.simulate(n, dtime=STEP)
    d = m.dict_results()
    return np.array(d['TcrPelvis'][-n:]), np.array(d['Wle'][-n:])


def build_lookup():
    """Constant-exposure JOS-3 trajectories on the (To, RH) grid for both profiles (takes a few minutes)."""
    lut = {}
    for p in PROF:
        tc = np.zeros((len(TO_GRID), len(RH_GRID), HOR), np.float32)
        wl = np.zeros_like(tc)
        for i, to in enumerate(TO_GRID):
            for j, rh in enumerate(RH_GRID):
                tc[i, j], wl[i, j] = jos3_constant_exposure(p, to, rh)
        lut[p] = dict(tc=tc, wl=wl)
    return dict(TO=TO_GRID, RH=RH_GRID, LUT=lut)


def dose_rate(lut, profile, f=None, lim=0.02, core=38.0):
    """HHG-Dose: interpolator of 1/t_D(To, RH) in 1/h (Miner-rule dose rate)."""
    td = np.zeros((len(lut['TO']), len(lut['RH'])))
    for i in range(len(lut['TO'])):
        for j in range(len(lut['RH'])):
            td[i, j] = time_to_danger(lut['LUT'][profile]['tc'][i, j], lut['LUT'][profile]['wl'][i, j], profile, f, lim, core)
    rate = np.where(np.isfinite(td), 1.0 / np.maximum(td, DT_H), 0.0)
    return RegularGridInterpolator((lut['TO'], lut['RH']), rate, bounds_error=False, fill_value=None), td


def fit_emulator(lut, profile):
    """Edge physiology emulator: first-order core response (Teq, tau) and steady sweat rate on the (To, RH) grid."""
    tt = np.arange(1, HOR + 1) * DT_H
    shape = (len(lut['TO']), len(lut['RH']))
    teq, tau, wl, tc0 = np.zeros(shape), np.zeros(shape), np.zeros(shape), []
    f = lambda t, te, ta, t0: te - (te - t0) * np.exp(-t / ta)
    for i in range(shape[0]):
        for j in range(shape[1]):
            tc = np.asarray(lut['LUT'][profile]['tc'][i, j], float)
            w = np.asarray(lut['LUT'][profile]['wl'][i, j], float)
            try:
                (te, ta, t0), _ = curve_fit(f, tt, tc, p0=[tc[-1], 3.0, tc[0]], bounds=([30, 0.05, 30], [45, 200, 45]), maxfev=20000)
            except Exception:
                te, ta, t0 = tc[-1], 3.0, tc[0]
            teq[i, j], tau[i, j], wl[i, j] = te, ta, w[24:].mean()
            tc0.append(t0)
    return dict(Teq=teq, Tau=tau, Wl=wl, Tc0=float(np.median(tc0)), TO=np.asarray(lut['TO']), RH=np.asarray(lut['RH']))


class Emulator:
    """Runs the emulator on an exposure series; all operations are vectorised and need only three lookup tables."""

    def __init__(self, tables, profile, f=None):
        g = (tables['TO'], tables['RH'])
        kw = dict(bounds_error=False, fill_value=None)
        self.teq = RegularGridInterpolator(g, tables['Teq'], **kw)
        self.tau = RegularGridInterpolator(g, tables['Tau'], **kw)
        self.wl = RegularGridInterpolator(g, tables['Wl'], **kw)
        self.tc0 = tables['Tc0']
        self.profile = profile
        self.f = FLUID_REPLACEMENT[profile] if f is None else f

    def coefficients(self, T, RH):
        X = np.column_stack([np.clip(T, 24, 50), np.clip(RH, 5, 80)])
        a = np.exp(-DT_H / np.maximum(self.tau(X), 0.05))
        b = (1 - a) * self.teq(X)
        dloss = np.maximum(self.wl(X), 0) * STEP * (1 - self.f) / 1000 / MASS_KG[self.profile] * 100  # % body mass per step
        return a, b, dloss

    @staticmethod
    def recurse(a, b, x0):
        """x_{k} = a_k x_{k-1} + b_k, solved in closed form."""
        A = np.cumprod(a)
        return A * (x0 + np.cumsum(b / A))

    def run(self, T, RH, tc0=None, loss0=0.0):
        a, b, dl = self.coefficients(T, RH)
        return self.recurse(a, b, self.tc0 if tc0 is None else tc0), loss0 + np.cumsum(dl)
