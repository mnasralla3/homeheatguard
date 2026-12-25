"""Evaluate the warning policies: sensor noise, online forecasts, estimator states, calibration on 2019-2022
events and held-out test on 2023-2025 events. Writes results/*.csv."""
import os, sys, pickle, itertools
import numpy as np, pandas as pd
from scipy.stats import binomtest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from hhg.occupant import PROF, HOR
from hhg.physiology import time_to_danger, dose_rate, Emulator
from hhg.warning import (indoor_forecasts, estimator_states, alert_dual, alert_dose, threshold_alert, heat_index,
                         p_wifi, p_nbiot, p_lorawan)

ROOT = os.path.join(os.path.dirname(__file__), '..')
RES = os.path.join(ROOT, 'results')


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def score(T, a):
    d = np.isfinite(T); lead = T - a
    return dict(actionable=((lead >= 1) & (lead <= 12))[d].mean(), timely=(lead >= 1)[d].mean(),
                false_alarm=np.isfinite(a[~d]).mean(), n_danger=int(d.sum()), n_safe=int((~d).sum()),
                median_lead_h=np.median(lead[d & np.isfinite(a)]))


if __name__ == '__main__':
    traj = pickle.load(open(os.path.join(RES, 'trajectories.pkl'), 'rb'))
    lut = pickle.load(open(os.path.join(RES, 'jos3_lookup.pkl'), 'rb'))
    z = np.load(os.path.join(RES, 'emulator_tables.npz'))
    tabs = {p: {k: z[f'{p}_{k}'] for k in ['Teq', 'Tau', 'Wl', 'Tc0', 'TO', 'RH']} for p in PROF}
    for p in PROF:
        tabs[p]['Tc0'] = float(tabs[p]['Tc0'])
    emu = {p: Emulator(tabs[p], p) for p in PROF}
    rate = {p: dose_rate(lut, p)[0] for p in PROF}
    rng = np.random.default_rng(7)
    rows, recs = [], []
    for key, tr in traj.items():
        Tm = tr['Ti'] + rng.normal(0, 0.3, HOR)                 # air-temperature sensor
        RHm = np.clip(tr['RH'] + rng.normal(0, 3, HOR), 3, 100)
        Te_fc = tr['Te'] + rng.normal(0, 1.5)                   # biased cached forecast
        fc = indoor_forecasts(Tm, RHm, Te_fc)          # no irradiance term (see hhg/warning.py)
        a31, ahi = threshold_alert(Tm, 31.0), threshold_alert(heat_index(Tm, RHm), 39.4)
        for p in PROF:
            recs.append(estimator_states(Tm, RHm, fc, emu[p], rate[p]))
            rows.append(dict(city=key[0], year=key[1], variant=key[2], start_h=key[3], profile=p,
                             TTD=time_to_danger(tr[p]['tc'], tr[p]['wle'], p), **{'a_Temp-31': a31, 'a_HI-Danger': ahi}))
    meta = pd.DataFrame(rows); REC = np.stack(recs); T = meta.TTD.values
    cal = (meta.year <= 2022).values; tst = ~cal
    grid = []
    for dc, trip, L in itertools.product([0, 0.05, 0.1, 0.15, 0.2, 0.3], [0.5, 0.6, 0.7, 0.8, 0.9, 0.92, 0.94, 0.96, 0.98, 1.0], [1, 2, 3, 4, 6, 8]):
        grid.append(dict(policy='HHG-Dual', core_margin=dc, trip=trip, L=L, **score(T[cal], alert_dual(REC, dc, trip, L)[cal])))
    for trip, L in itertools.product([0.5, 0.6, 0.7, 0.8, 0.9], [2, 3, 4, 6, 8]):
        grid.append(dict(policy='HHG-Dose', core_margin=np.nan, trip=trip, L=L, **score(T[cal], alert_dose(REC, trip, L)[cal])))
    G = pd.DataFrame(grid); G.to_csv(os.path.join(RES, 'calibration_grid.csv'), index=False)

    def pick(pol):  # largest L within 1 point of the best actionable rate, false alarms <= 3 %
        c = G[(G.policy == pol) & (G.false_alarm <= 0.03)]
        c = c[c.actionable >= c.actionable.max() - 0.01]
        return c.sort_values(['L', 'false_alarm'], ascending=[False, True]).iloc[0]

    bd, bo = pick('HHG-Dual'), pick('HHG-Dose')
    meta['a_HHG-Dual'] = alert_dual(REC, bd.core_margin, bd.trip, bd.L)
    meta['a_HHG-Dose'] = alert_dose(REC, bo.trip, bo.L)
    meta.to_csv(os.path.join(RES, 'scenario_results.csv'), index=False)
    out = []
    for pol in ['HHG-Dual', 'HHG-Dose', 'HI-Danger', 'Temp-31']:
        a = meta['a_' + pol].values
        for split, m in [('calibration 2019-2022', cal), ('test 2023-2025', tst)]:
            out.append(dict(policy=pol, split=split, **score(T[m], a[m])))
            ad = a[m][np.isfinite(T[m])]
            out[-1].update(delivery_wifi_or_nbiot=float(np.mean(1 - (1 - p_wifi(ad[np.isfinite(ad)])) * (1 - p_nbiot(ad[np.isfinite(ad)])))),
                           delivery_lorawan=float(np.mean(p_lorawan(ad[np.isfinite(ad)]))))
    pd.DataFrame(out).to_csv(os.path.join(RES, 'heldout_results.csv'), index=False)
    print(pd.DataFrame(out).round(3).to_string())
