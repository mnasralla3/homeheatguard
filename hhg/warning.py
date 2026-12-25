"""Edge warning policies (HHG-Dual, HHG-Dose, Temp-31, HI-Danger) and the outage-aware delivery model."""
import numpy as np
from scipy.signal import lfilter
from scipy.stats import lognorm

from .physiology import DT_H, Emulator
from .occupant import HOR

CHECK_EVERY = 3          # evaluate every 15 min
MIN_FIT = 12             # 1 h of data before the first fit
HORIZON = 288            # 24 h forecast


def psat(T):
    return 610.94 * np.exp(17.625 * T / (T + 243.04))


def heat_index(T, RH):
    """NWS heat index (Rothfusz regression with low-humidity adjustment), degC in and out."""
    F = T * 9 / 5 + 32
    hi = 0.5 * (F + 61 + (F - 68) * 1.2 + RH * 0.094)
    full = (-42.379 + 2.04901523 * F + 10.14333127 * RH - 0.22475541 * F * RH - 6.83783e-3 * F ** 2
            - 5.481717e-2 * RH ** 2 + 1.22874e-3 * F ** 2 * RH + 8.5282e-4 * F * RH ** 2 - 1.99e-6 * F ** 2 * RH ** 2)
    adj = np.where((RH < 13) & (F >= 80) & (F <= 112), -((13 - RH) / 4) * np.sqrt(np.clip((17 - np.abs(F - 95)) / 17, 0, None)), 0)
    hi = np.where((hi + F) / 2 >= 80, full + adj, hi)
    return (hi - 32) * 5 / 9


def threshold_alert(x, thr):
    a = np.nonzero(x >= thr)[0]
    return (a[0] + 1) * DT_H if a.size else np.inf


def indoor_forecasts(Tm, RHm, Te_fc, G=None, use_solar=False):
    """Online 1R1C identification and 24 h indoor forecast at each check step.

    Model: T[k+1] - T[k] = a (Te[k] - T[k]) + b G[k] + c. As in the paper, the irradiance term is off by default
    (b = 0, c absorbs mean solar and internal gains), because with 1-2 h of data it makes the fit ill-conditioned."""
    if G is None or not use_solar:
        G = np.zeros(len(Tm))
    w = psat(Tm) * RHm / 100
    out = {}
    for k in range(0, HOR, CHECK_EVERY):
        if k < MIN_FIT:
            continue
        X = np.column_stack([Te_fc[:k] - Tm[:k], G[:k], np.ones(k)])
        y = Tm[1:k + 1] - Tm[:k]
        (a, b, c), *_ = np.linalg.lstsq(X, y, rcond=None)
        a = float(np.clip(a, 1e-4, 0.5))
        H = min(HORIZON, HOR - k - 1)
        if H <= 0:
            continue
        u = a * Te_fc[k:k + H] + b * G[k:k + H] + c
        Tf = lfilter([1.0], [1.0, -(1 - a)], u, zi=[(1 - a) * Tm[k]])[0]
        RHf = np.clip(100 * np.mean(w[max(0, k - 12):k + 1]) / psat(Tf), 5, 80)
        out[k] = (Tf, RHf)
    return out


def estimator_states(Tm, RHm, forecasts, emu: Emulator, dose_rate):
    """Per check step: emulated core, emulated loss, dose, and predicted hours to core/loss/dose crossing."""
    ks = np.arange(0, HOR, CHECK_EVERY)
    tc, loss = emu.run(Tm, RHm)
    X = np.column_stack([np.clip(Tm, 24, 50), np.clip(RHm, 5, 80)])
    D = np.cumsum(dose_rate(X)) * DT_H
    rec = np.full((len(ks), 6), np.inf)
    for i, k in enumerate(ks):
        rec[i, :3] = tc[k], loss[k], D[k]
        if k in forecasts:
            Tf, RHf = forecasts[k]
            tcf, lf = emu.run(Tf, RHf, tc0=tc[k], loss0=loss[k])
            for col, series, lim in ((3, tcf, 38.0), (4, lf, 2.0)):
                h = np.nonzero(series >= lim)[0]
                rec[i, col] = (h[0] + 1) * DT_H if h.size else np.inf
            Df = D[k] + np.cumsum(dose_rate(np.column_stack([np.clip(Tf, 24, 50), RHf]))) * DT_H
            h = np.nonzero(Df >= 1.0)[0]
            rec[i, 5] = (h[0] + 1) * DT_H if h.size else np.inf
    return rec


def first_alert(hit):
    kh = (np.arange(0, HOR, CHECK_EVERY) + 1) * DT_H
    i = np.where(hit.any(-1), hit.argmax(-1), -1)
    return np.where(i >= 0, kh[np.maximum(i, 0)], np.inf)


def alert_dual(rec, core_margin=0.1, loss_trip=1.0, lead_h=6.0):
    """HHG-Dual: emulated core >= 38 - margin, emulated loss >= trip x 2 %, or predicted crossing within lead_h."""
    hit = (rec[..., 0] >= 38.0 - core_margin) | (rec[..., 1] >= loss_trip * 2.0) | (np.minimum(rec[..., 3], rec[..., 4]) <= lead_h)
    return first_alert(hit)


def alert_dose(rec, trip=0.6, lead_h=8.0):
    """HHG-Dose: Miner-rule dose >= trip or predicted dose crossing within lead_h."""
    return first_alert((rec[..., 2] >= trip) | (rec[..., 5] <= lead_h))


# ---- delivery: probability that a remote path is still powered t hours after the outage starts
def p_wifi(t, ups_share=0.2, autonomy_h=2.0):
    return ups_share * (np.asarray(t) <= autonomy_h)


def p_nbiot(t, backed_share=0.8, median_h=4.0, sigma=0.49):
    return backed_share * (1 - lognorm.cdf(t, sigma, scale=median_h))


def p_lorawan(t, median_h=12.0, sigma=0.49):
    return 1 - lognorm.cdf(t, sigma, scale=median_h)
