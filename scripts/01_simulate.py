"""Simulate all outage scenarios (3 cities x 7 heatwaves x 7 envelope variants x 12 outage starts) with the
5R1C dwelling model and JOS-3 for both occupants. Writes results/trajectories.pkl (about 1 h on 4 cores)."""
import os, sys, pickle, multiprocessing as mp
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from hhg.weather import load_weather, find_events, poa, LOC
from hhg.building import VARIANTS, make_bldg, simulate_zone
from hhg.occupant import PROF, HOR, jos_traj

ROOT = os.path.join(os.path.dirname(__file__), '..')
W = load_weather(os.path.join(ROOT, 'data', 'weather'))
EV = find_events(W)
SOL = {c: poa(W[c], LOC[c]['lat'], LOC[c]['lon'], LOC[c]['alb']) for c in W}
STARTS_H = list(range(0, 48, 4))


def event_job(args):
    c, year = args
    e = EV[(EV.city == c) & (EV.year == year)].iloc[0]
    utc = LOC[c]['utc']
    ev0 = e.start - pd.Timedelta(hours=utc)
    wx = W[c].loc[ev0 - pd.Timedelta(days=2): ev0 + pd.Timedelta(days=4, hours=1)]
    sol = SOL[c].loc[wx.index[0]: wx.index[-1]]
    idx = pd.date_range(wx.index[0], wx.index[-1], freq='300s')
    out = {}
    for var in VARIANTS:
        b = make_bldg(c, var)
        for sh in STARTS_H:
            k0 = idx.get_loc(ev0 + pd.Timedelta(hours=sh))
            power = np.ones(len(idx), bool)
            power[k0:k0 + HOR] = False
            r = simulate_zone(b, wx, sol, utc, power).iloc[k0:k0 + HOR]
            d = {k: r[k].values.astype(np.float32) for k in ['Te', 'Ti', 'To', 'GHI']}
            d['RH'] = r['RHi'].values.astype(np.float32)
            for p in PROF:
                tc, wle, _ = jos_traj(p, r.To.values, r.RHi.values)
                d[p] = dict(tc=tc.astype(np.float32), wle=wle.astype(np.float32))
            out[(c, int(year), var, sh)] = d
    return out


if __name__ == '__main__':
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    EV.to_csv(os.path.join(ROOT, 'data', 'heatwave_events.csv'), index=False)
    tasks = [(c, int(y)) for c, y in EV[['city', 'year']].values]
    traj = {}
    with mp.get_context('fork').Pool() as pool:
        for i, o in enumerate(pool.imap_unordered(event_job, tasks)):
            traj.update(o)
            print(f'{i + 1}/{len(tasks)} events', flush=True)
    pickle.dump(traj, open(os.path.join(ROOT, 'results', 'trajectories.pkl'), 'wb'))
    print('scenarios', len(traj))
