"""Comparison with alternative warnings and robustness tests (paper Section 3.8, Table 6, Figure 6).

Runs after 01_simulate.py and 02_lookup.py. For every outage scenario it rebuilds the noisy sensor readings and
online forecasts exactly as 03_evaluate.py does (same random seed and order), then
  1. compares HHG-Dual with ablations (core only, hydration only, no forecast), tuned environmental warnings
     (indoor air temperature, heat index, indoor WBGT, forecast indoor temperature) and fixed thresholds,
     all calibrated on the 2019-2022 heatwaves with the same rule and tested on 2023-2025;
  2. tests a wrong fluid-replacement assumption, individual variability in fluid replacement, sweat rate and core
     temperature (with and without logged water intake) and a wrong occupant profile;
  3. varies the actionable window and gives heatwave-clustered bootstrap intervals.
Writes results/comparison_heldout.csv, mismatch.csv, variability.csv, window_sensitivity.csv, bootstrap_heatwave.csv.
"""
import os, sys, pickle, itertools
import numpy as np, pandas as pd
from scipy.stats import binomtest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from hhg.occupant import PROF, HOR
from hhg.physiology import time_to_danger, dose_rate, Emulator, FLUID_REPLACEMENT
from hhg.warning import (indoor_forecasts, estimator_states, first_alert, heat_index, psat, CHECK_EVERY, DT_H)

ROOT = os.path.join(os.path.dirname(__file__), '..')
RES = os.path.join(ROOT, 'results')
TH = np.arange(26, 43, 1.0)                      # thresholds for the forecast indoor-temperature warning (deg C)
FG = np.round(np.arange(0, 0.951, 0.05), 2)      # fluid-replacement grid for the hydration forecast
KS = np.arange(0, HOR, CHECK_EVERY)


def score(T, a, lo=1, hi=12):
    d = np.isfinite(T); lead = T - a; al = np.isfinite(a)
    return dict(act=((lead >= lo) & (lead <= hi))[d].mean(), timely=(lead >= lo)[d].mean(), FA=al[~d].mean(),
                nd=int(d.sum()), ns=int((~d).sum()),
                lead=float(np.median(lead[d & al])) if (d & al).any() else np.nan,
                t_alert=float(np.median(a[d & al])) if (d & al).any() else np.nan)


def pick(df):
    """Same rule as for HHG-Dual: false alarms <= 3 %, then within 1 point of the best actionable share, largest L."""
    c = df[df.FA <= 0.03]
    if len(c) == 0:
        return df.assign(y=df.act - df.FA).sort_values('y', ascending=False).iloc[0]
    c = c[c.act >= c.act.max() - 0.01]
    return c.sort_values(['L', 'FA'], ascending=[False, True]).iloc[0] if 'L' in c else c.sort_values('FA').iloc[0]


def wbgt_indoor(T, RH):
    """Indoor WBGT from air temperature and humidity (simplified formula reviewed by Lemke and Kjellstrom, 2012)."""
    e = RH / 100 * 6.105 * np.exp(17.27 * T / (237.7 + T))
    return 0.567 * T + 0.393 * e + 3.94


if __name__ == '__main__':
    traj = pickle.load(open(os.path.join(RES, 'trajectories.pkl'), 'rb'))
    lut = pickle.load(open(os.path.join(RES, 'jos3_lookup.pkl'), 'rb'))
    z = np.load(os.path.join(RES, 'emulator_tables.npz'))
    tabs = {p: {k: z[f'{p}_{k}'] for k in ['Teq', 'Tau', 'Wl', 'Tc0', 'TO', 'RH']} for p in PROF}
    for p in PROF:
        tabs[p]['Tc0'] = float(tabs[p]['Tc0'])
    emu = {p: Emulator(tabs[p], p) for p in PROF}
    emu0 = {p: Emulator(tabs[p], p, f=0.0) for p in PROF}          # gross water loss (no drinking)
    rate = {p: dose_rate(lut, p)[0] for p in PROF}
    rng = np.random.default_rng(7)
    order, REC, ENVT, ENVH, ENVW, EF, WX, GN, ttd_args = [], [], [], [], [], [], [], [], []
    for key, tr in traj.items():
        Tm = tr['Ti'] + rng.normal(0, 0.3, HOR)
        RHm = np.clip(tr['RH'] + rng.normal(0, 3, HOR), 3, 100)
        Te_fc = tr['Te'] + rng.normal(0, 1.5)
        fc = indoor_forecasts(Tm, RHm, Te_fc)
        ftt = np.full((len(KS), len(TH)), np.inf)
        for i, k in enumerate(KS):
            if k in fc:
                mx = np.maximum.accumulate(fc[k][0])
                for j, th in enumerate(TH):
                    h = np.nonzero(mx >= th)[0]
                    if h.size:
                        ftt[i, j] = (h[0] + 1) * DT_H
        for p in PROF:
            order.append((key, p)); REC.append(estimator_states(Tm, RHm, fc, emu[p], rate[p]))
            ENVT.append(Tm[KS]); ENVH.append(heat_index(Tm, RHm)[KS]); ENVW.append(wbgt_indoor(Tm, RHm)[KS]); EF.append(ftt)
            tc, g = emu0[p].run(Tm, RHm)
            W = np.full((len(KS), len(FG)), np.inf)
            for i, k in enumerate(KS):
                if k in fc:
                    _, gf = emu0[p].run(fc[k][0], fc[k][1], tc0=tc[k], loss0=g[k])
                    j = np.searchsorted(gf, 2.0 / (1 - FG), side='left')
                    W[i] = np.where(j < len(gf), (j + 1) * DT_H, np.inf)
            WX.append(W); GN.append(g[KS]); ttd_args.append((tr[p]['tc'], tr[p]['wle'], p))
    REC, ENVT, ENVH, ENVW, EF, WX, GN = map(np.stack, (REC, ENVT, ENVH, ENVW, EF, WX, GN))
    n = len(order); ar = np.arange(n)
    meta = pd.DataFrame([dict(city=k[0], year=k[1], variant=k[2], start_h=k[3], profile=p) for k, p in order])
    cal = (meta.year <= 2022).values; tst = ~cal
    prof = meta.profile.values
    jbase = np.array([int(np.where(np.isclose(FG, FLUID_REPLACEMENT[p]))[0][0]) for p in prof])

    def ttd(f=None, s=None, d=None):
        f = np.array([FLUID_REPLACEMENT[p] for p in prof]) if f is None else f
        s = np.ones(n) if s is None else s; d = np.zeros(n) if d is None else d
        return np.array([time_to_danger(tc, np.asarray(w) * s[i], p, f[i], 0.02, 38.0 - d[i])
                         for i, (tc, w, p) in enumerate(ttd_args)])
    T0 = ttd()

    def dual(j, dc, trip, L, R=REC):
        return first_alert((R[:, :, 0] >= 38 - dc) | (GN * (1 - FG[j])[:, None] >= trip * 2) | (np.minimum(R[:, :, 3], WX[ar, :, j]) <= L))

    def water(j, trip, L):
        return first_alert((GN * (1 - FG[j])[:, None] >= trip * 2) | (WX[ar, :, j] <= L))

    POL = {
        'HHG-Dual': (lambda dc, trip, L: dual(jbase, dc, trip, L), dict(dc=[0, .1, .2, .3, .5], trip=[.6, .7, .8, .9, 1.0], L=[0, 1, 2, 3, 4, 6, 8, 10, 12])),
        'HHG-Dose': (lambda trip, L: first_alert((REC[:, :, 2] >= trip) | (REC[:, :, 5] <= L)), dict(trip=[.4, .5, .6, .7, .8, .9, 1.0], L=[0, 1, 2, 3, 4, 6, 8, 10, 12])),
        'Core-only (Ethos-like)': (lambda dc, L: first_alert((REC[:, :, 0] >= 38 - dc) | (REC[:, :, 3] <= L)), dict(dc=[0, .1, .2, .3, .5, .7, 1.0], L=[0, 1, 2, 3, 4, 6, 8, 10, 12])),
        'Water-only': (lambda trip, L: water(jbase, trip, L), dict(trip=[.4, .5, .6, .7, .8, .9, 1.0], L=[0, 1, 2, 3, 4, 6, 8, 10, 12])),
        'Dual, no forecast': (lambda dc, trip: first_alert((REC[:, :, 0] >= 38 - dc) | (REC[:, :, 1] >= trip * 2)), dict(dc=[0, .1, .2, .3, .5], trip=[.2, .3, .4, .5, .6, .7, .8, .9, 1.0])),
        'Indoor temperature (tuned)': (lambda th: first_alert(ENVT >= th), dict(th=list(np.arange(26, 44.1, 0.5)))),
        'Heat index (tuned)': (lambda th: first_alert(ENVH >= th), dict(th=list(np.arange(27, 60.1, 1.0)))),
        'Indoor WBGT (tuned)': (lambda th: first_alert(ENVW >= th), dict(th=list(np.arange(22, 36.1, 0.5)))),
        'Forecast indoor temperature (Gustin-type)': (lambda th, L: first_alert((ENVT >= th) | (EF[:, :, list(TH).index(th)] <= L)), dict(th=list(TH), L=[0, 1, 2, 3, 4, 6, 8, 10, 12, 24])),
    }
    FIXED = {'Temp-31': first_alert(ENVT >= 31), 'HI-Danger (39.4 °C)': first_alert(ENVH >= 39.4), 'WBGT-32 (ISO 7243)': first_alert(ENVW >= 32)}

    def calib(fun, grid, T):
        ks = list(grid)
        df = pd.DataFrame([dict(zip(ks, v), **score(T[cal], fun(*v)[cal])) for v in itertools.product(*[grid[k] for k in ks])])
        b = pick(df); par = {k: b[k] for k in ks}
        return fun(*[par[k] for k in ks]), par

    # 1. comparison with the occupant's physiology known
    SEL = {nm: calib(f, g, T0) for nm, (f, g) in POL.items()}
    SEL.update({nm: (a, {}) for nm, a in FIXED.items()})
    aD = SEL['HHG-Dual'][0]; rows = []
    for nm, (a, par) in SEL.items():
        m = tst & np.isfinite(T0); okD = ((T0 - aD) >= 1) & ((T0 - aD) <= 12); ok = ((T0 - a) >= 1) & ((T0 - a) <= 12)
        b, c = int((okD & ~ok)[m].sum()), int((~okD & ok)[m].sum())
        rows.append(dict(policy=nm, settings=', '.join(f'{k}={v:g}' for k, v in par.items()), **score(T0[tst], a[tst]),
                         mcn_b=b, mcn_c=c, mcn_p=binomtest(b, b + c).pvalue if b + c else 1.0))
    pd.DataFrame(rows).to_csv(os.path.join(RES, 'comparison_heldout.csv'), index=False)

    # 2a. wrong fluid-replacement assumption and wrong profile
    rows = []
    other = np.array([order.index((k, 'Older' if p == 'Young' else 'Young')) for k, p in order])
    for name, f in [('True f higher (0.9/0.75)', {'Young': 0.9, 'Older': 0.75}), ('True f lower (0.5/0.25)', {'Young': 0.5, 'Older': 0.25})]:
        T = ttd(np.array([f[p] for p in prof]))
        for nm in ['HHG-Dual', 'Water-only', 'Core-only (Ethos-like)', 'HHG-Dose', 'Indoor temperature (tuned)', 'Forecast indoor temperature (Gustin-type)', 'Temp-31']:
            rows.append(dict(case=name, policy=nm, **score(T[tst], SEL[nm][0][tst])))
    aW = first_alert((REC[other, :, 0] >= 37.9) | (REC[other, :, 1] >= 2) | (np.minimum(REC[other, :, 3], REC[other, :, 4]) <= 6))
    rows.append(dict(case='Wrong occupant profile registered', policy='HHG-Dual', **score(T0[tst], aW[tst])))
    pd.DataFrame(rows).to_csv(os.path.join(RES, 'mismatch.csv'), index=False)

    # 2b. individual variability (five draws), settings re-chosen under variability
    gD = dict(dc=[0, .1, .2, .3, .5], trip=[.4, .5, .6, .7, .8, .9, 1.0], L=[0, 1, 2, 3, 4, 6, 8, 10, 12])
    gW = dict(trip=[.4, .5, .6, .7, .8, .9, 1.0], L=[0, 1, 2, 3, 4, 6, 8, 10, 12])
    rows = []
    for sd in range(1, 6):
        r = np.random.default_rng(200 + sd)
        jt = np.clip(jbase + r.integers(-4, 5, n), 0, len(FG) - 1)
        s = np.exp(r.normal(0, 0.2, n)); d = np.clip(r.normal(0, 0.2, n), -0.5, 0.5)
        T = ttd(FG[jt], s, d)
        res = {'HHG-Dual | assumed f | original settings': dual(jbase, .1, 1.0, 6),
               'HHG-Dual | assumed f | re-chosen settings': calib(lambda dc, trip, L: dual(jbase, dc, trip, L), gD, T)[0],
               'Water-only | assumed f | re-chosen settings': calib(lambda trip, L: water(jbase, trip, L), gW, T)[0],
               'HHG-Dual | logged intake | original settings': dual(jt, .1, 1.0, 6),
               'HHG-Dual | logged intake | re-chosen settings': calib(lambda dc, trip, L: dual(jt, dc, trip, L), gD, T)[0]}
        for nm in ['Indoor temperature (tuned)', 'Forecast indoor temperature (Gustin-type)', 'Core-only (Ethos-like)']:
            res[nm + ' | re-chosen settings'] = calib(*POL[nm], T)[0]
        res['HI-Danger (39.4 °C)'] = FIXED['HI-Danger (39.4 °C)']; res['Temp-31'] = FIXED['Temp-31']
        rows += [dict(seed=sd, policy=nm, **score(T[tst], a[tst])) for nm, a in res.items()]
    pd.DataFrame(rows).to_csv(os.path.join(RES, 'variability.csv'), index=False)

    # 3. actionable window and heatwave-clustered bootstrap
    wins = [(1, 6), (1, 8), (1, 12), (1, 18), (1, 24), (0.5, 12), (2, 12)]
    pd.DataFrame([dict(window=f'{lo:g}-{hi:g} h', policy=nm, act=score(T0[tst], SEL[nm][0][tst], lo, hi)['act'])
                  for lo, hi in wins for nm in SEL]).pivot(index='policy', columns='window', values='act').to_csv(
        os.path.join(RES, 'window_sensitivity.csv'))
    ev = (meta.city + '_' + meta.year.astype(str)).values; evs = np.unique(ev[tst]); r = np.random.default_rng(11); B = []
    for _ in range(2000):
        idx = np.concatenate([np.where((ev == e) & tst)[0] for e in r.choice(evs, len(evs))])
        sD = score(T0[idx], aD[idx]); row = {'Dual_act': sD['act'], 'Dual_FA': sD['FA']}
        for nm in ['Water-only', 'HHG-Dose', 'Core-only (Ethos-like)', 'Indoor temperature (tuned)', 'Forecast indoor temperature (Gustin-type)', 'Temp-31']:
            s_ = score(T0[idx], SEL[nm][0][idx]); row[nm + '_dact'] = sD['act'] - s_['act']; row[nm + '_dFA'] = sD['FA'] - s_['FA']
        B.append(row)
    B = pd.DataFrame(B); q = B.quantile([0.025, 0.975]).T; q['mean'] = B.mean()
    q.to_csv(os.path.join(RES, 'bootstrap_heatwave.csv'))
    print(pd.read_csv(os.path.join(RES, 'comparison_heldout.csv')).round(3).to_string())
