"""Adaptive thermal comfort during the outages (paper Section 3.2, Table 3b).

Re-runs only the 5R1C dwelling model for all outage scenarios (no JOS-3, a few minutes) and scores the indoor
operative temperature against the adaptive comfort limits of EN 16798-1:
  running mean outdoor temperature  T_rm = (1 - a) * sum_n a^(n-1) T_ed,n   (a = 0.8, previous days' daily means)
  upper limit, Category II          T_max = 0.33 T_rm + 18.8 + 3
  upper limit, Category III         T_max = 0.33 T_rm + 18.8 + 4
The standard defines the limits for T_rm up to 30 C; above that T_rm is held at 30 C (flagged in the output).
Writes results/adaptive_comfort.csv (per outage) and results/adaptive_comfort_summary.csv.
"""
import os, sys, multiprocessing as mp
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from hhg.weather import load_weather, find_events, poa, LOC
from hhg.building import VARIANTS, make_bldg, simulate_zone
from hhg.occupant import HOR

ROOT = os.path.join(os.path.dirname(__file__), '..')
RES = os.path.join(ROOT, 'results')
W = load_weather(os.path.join(ROOT, 'data', 'weather'))
EV = find_events(W)
SOL = {c: poa(W[c], LOC[c]['lat'], LOC[c]['lon'], LOC[c]['alb']) for c in W}
STARTS_H = list(range(0, 48, 4))
DT_H = 300 / 3600


def running_mean(c, alpha=0.8, ndays=7):
    """Running mean outdoor temperature for each local day, from the previous days' daily means."""
    t = W[c]['T'].copy(); t.index = t.index + pd.Timedelta(hours=LOC[c]['utc'])
    ted = t.resample('D').mean()
    w = alpha ** np.arange(ndays)                      # weights for days n = 1..7 before, normalised to sum 1
    lagged = np.column_stack([ted.shift(i + 1).values for i in range(ndays)])
    return pd.Series((lagged * w).sum(1) / w.sum(), index=ted.index)


RM = {c: running_mean(c) for c in W}


def event_job(args):
    c, year = args
    e = EV[(EV.city == c) & (EV.year == year)].iloc[0]
    utc = LOC[c]['utc']
    ev0 = e.start - pd.Timedelta(hours=utc)
    wx = W[c].loc[ev0 - pd.Timedelta(days=2): ev0 + pd.Timedelta(days=4, hours=1)]
    sol = SOL[c].loc[wx.index[0]: wx.index[-1]]
    idx = pd.date_range(wx.index[0], wx.index[-1], freq='300s')
    rows = []
    for var in VARIANTS:
        b = make_bldg(c, var)
        for sh in STARTS_H:
            k0 = idx.get_loc(ev0 + pd.Timedelta(hours=sh))
            power = np.ones(len(idx), bool); power[k0:k0 + HOR] = False
            r = simulate_zone(b, wx, sol, utc, power).iloc[k0:k0 + HOR]
            day = (r.index + pd.Timedelta(hours=utc)).normalize()
            trm_raw = RM[c].reindex(day).values
            trm = np.minimum(trm_raw, 30.0)
            to = r['To'].values
            ex2 = np.clip(to - (0.33 * trm + 21.8), 0, None); ex3 = np.clip(to - (0.33 * trm + 22.8), 0, None)
            rows.append(dict(city=c, year=int(year), variant=var, start_h=sh,
                             trm_mean=float(np.mean(trm_raw)), trm_capped=bool(np.any(trm_raw > 30)),
                             to_max=float(to.max()), to_mean=float(to.mean()),
                             h_above_catII=float((ex2 > 0).sum() * DT_H), dh_above_catII=float(ex2.sum() * DT_H),
                             h_above_catIII=float((ex3 > 0).sum() * DT_H), dh_above_catIII=float(ex3.sum() * DT_H)))
    return rows


if __name__ == '__main__':
    tasks = [(c, int(y)) for c, y in EV[['city', 'year']].values]
    rows = []
    with mp.get_context('fork').Pool() as pool:
        for o in pool.imap_unordered(event_job, tasks):
            rows += o
    df = pd.DataFrame(rows).sort_values(['city', 'year', 'variant', 'start_h'])
    df.to_csv(os.path.join(RES, 'adaptive_comfort.csv'), index=False)
    g = df.groupby(['city', 'variant'])
    s = pd.DataFrame({'h_above_catII_median': g.h_above_catII.median(), 'dh_above_catII_median': g.dh_above_catII.median(),
                      'h_above_catIII_median': g.h_above_catIII.median(), 'to_max_median': g.to_max.median(),
                      'trm_mean': g.trm_mean.mean(), 'share_trm_capped': g.trm_capped.mean()}).reset_index()
    s.to_csv(os.path.join(RES, 'adaptive_comfort_summary.csv'), index=False)
    print(s.round(2).to_string())
