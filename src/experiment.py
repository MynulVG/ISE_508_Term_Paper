"""
experiment.py  -  runs the 24 inventory setups (4 review periods x 3 target service
levels x 2 lead times) for one series and a set of forecasting methods.

Forecasts do not depend on the target service level, and the simple methods give
a flat forecast. So each method is evaluated once per forecast origin, and the
24 setups reuse those values.  Origins are the union of the review grids of
R = 3, 7, 14, 21 from one year before the simulation (needed for the error-based
safety stock) to day 1940.
"""
import numpy as np
import pandas as pd
import methods as mt
import simulator as sm

ERR_START = sm.KNOWN + 1 - 365          # first origin whose error feeds the safety stock (day 1183)
TSLS = (0.9, 0.95, 0.99)

# flat methods: level = forecast for every future day (numba functions from methods.py)
FLAT_LEVEL = {
    'Naive': lambda x: x[-1],
    'MA':    mt._ma_level,
    'SES':   mt.sexps,
    'CRO':   lambda x: mt._croston_level(x, 1.0),
    'SBA':   lambda x: mt._croston_level(x, 0.95),
    'TSB':   lambda x: mt._tsb_level(x[-56:], mt.TSB_A, mt.TSB_B),
    'ADIDA': mt._adida_level,
    'iMAPA': lambda x: mt._imapa_level(x, False),
}
FAST_METHODS = ['Naive', 'sNaive', 'Quant', 'MA', 'SES', 'CRO', 'TSB', 'SBA', 'ADIDA', 'iMAPA']


def origin_grid(start=ERR_START):
    return np.unique(np.concatenate([sm.review_days(R, start, sm.PERIODS) for R in (3, 7, 14, 21)]))


def _clean_level(v):
    return 0.0 if np.isnan(v) else max(v, 0.0)


def flat_levels(y, origins, methods):
    y = np.asarray(y, float)
    return {m: np.array([_clean_level(FLAT_LEVEL[m](y[:o])) for o in origins]) for m in methods if m in FLAT_LEVEL}


def quant_levels(y, origins, tsls=TSLS):
    """Variant 'daily': type-8 quantile of the daily history (later multiplied by R+L)."""
    y = np.asarray(y, float)
    return {tsl: np.array([np.quantile(y[:o], tsl, method='median_unbiased') for o in origins]) for tsl in tsls}


def quant_sums(y, o, fh, tsl):
    """Variant 'sums' (default): type-8 TSL-quantile of all (R+L)-day demand totals in the history
    up to day o.  Notebook 03 shows this fits Appendix B best."""
    cs = np.concatenate([[0.0], np.cumsum(np.asarray(y[:o], float))])
    return max(np.quantile(cs[fh:] - cs[:-fh], tsl, method='median_unbiased'), 0.0)


# ----------------------------------------------------------------------------
# forecast paths for the non-flat model-based methods (ES, ARIMA), h = 30 days
# ----------------------------------------------------------------------------
H_PATH = 30


def es_paths(y, origins, h=H_PATH):
    """ETS on the last 56 days, m = 7. The model form is selected once, at the first origin,
    and re-estimated at every origin (this mirrors the authors' code, see DISCREPANCIES #7)."""
    y = np.asarray(y, float)
    try:
        code = mt.ets_select(y[:origins[0]])
    except Exception:
        code = 'ZZZ'
    P = np.zeros((len(origins), h), np.float32)
    for j, o in enumerate(origins):
        try:
            P[j] = mt.clean(mt.ets(y[:o], h, code))
        except Exception:
            P[j] = 0.0                                   # R: try-error -> forecast 0
    return P, code


def arima_paths(y, origins, h=H_PATH):
    """auto.arima equivalent (statsforecast AutoARIMA) on the last 56 days, m = 7, refitted at every origin."""
    y = np.asarray(y, float)
    P = np.zeros((len(origins), h), np.float32)
    for j, o in enumerate(origins):
        try:
            P[j] = mt.clean(mt.arima(y[:o], h))
        except Exception:
            P[j] = 0.0
    return P


def run_series(y, methods=FAST_METHODS, setups=sm.SETUPS, ss_rule='paper', paths=None, origins=None,
               quant_variant='sums', timing=None, **sim_kw):
    """Simulate every setup for one series.
    paths: optional {method: array (n_origins, 30)} of stored forecast paths (ES, ARIMA, LGBM),
    aligned with `origins`.  quant_variant: 'sums' (default) or 'daily', see notebook 03.
    timing: optional dict, filled with the forecasting seconds per method.
    Returns a list of result dicts (one per method and setup)."""
    import time as _time
    y = np.asarray(y, float)
    origins = origin_grid() if origins is None else origins
    pos = {int(o): j for j, o in enumerate(origins)}
    lev = {}
    for m in methods:
        if m in FLAT_LEVEL:
            t0 = _time.perf_counter()
            lev.update(flat_levels(y, origins, [m]))
            if timing is not None:
                timing[m] = timing.get(m, 0.0) + _time.perf_counter() - t0
    qlev = quant_levels(y, origins) if ('Quant' in methods and quant_variant == 'daily') else None
    scaler_eq9 = np.mean(np.abs(np.diff(y)))         # Eq. (9) denominator, see notebook 02
    start = ERR_START if ss_rule == 'paper' else sm.KNOWN + 1
    out = []
    for R, tsl, L in setups:
        fh = R + L
        og = sm.review_days(R, start, sm.PERIODS)
        for m in methods:
            if m in lev:
                fs = {o: fh * lev[m][pos[o]] for o in og}
            elif m == 'sNaive':
                t0 = _time.perf_counter()
                fs = {o: np.resize(y[o - 7:o], fh).sum() for o in og}
                if timing is not None:
                    timing['sNaive'] = timing.get('sNaive', 0.0) + _time.perf_counter() - t0
            elif m == 'Quant' and quant_variant == 'daily':
                fs = {o: fh * max(qlev[tsl][pos[o]], 0.0) for o in og}
            elif m == 'Quant':
                t0 = _time.perf_counter()
                fs = {o: quant_sums(y, o, fh, tsl) for o in og}
                if timing is not None:
                    timing['Quant'] = timing.get('Quant', 0.0) + _time.perf_counter() - t0
            elif paths is not None and m in paths:
                P = paths[m]
                fs = {o: np.clip(P[pos[o], :fh], 0, None).sum() for o in og}
            else:
                raise KeyError(m)
            r = sm.simulate_fast(y, R, L, tsl, fs, ss_rule=ss_rule, **sim_kw)
            r['method'] = m
            r['SPL'] = r['pinball_mean'] / scaler_eq9
            out.append(r)
    return out


def add_costs(df, price, h=0.01, b=0.125, k=0.5):
    """Eq. (8): C_H = h * mean stock * p (annual), C_L = b * p * lost units, C_O = k * orders."""
    p = df['id'].map(price)
    df = df.copy()
    df['C_H'] = h * df['mean_inventory'] * p
    df['C_L'] = b * p * df['lost_sales']
    df['C_O'] = k * df['count_orders']
    df['Ctot'] = df['C_H'] + df['C_L'] + df['C_O']
    return df


def summarise(df, n_scale=None):
    """Aggregate per setup and method the way Appendix B reports them: means over series
    for SPL, scaled holding, scaled lost sales, service level and fill rate; totals for costs.
    n_scale: if given, cost totals are rescaled to that many series (to compare a sample with
    the paper's 7,783 series), separately for every method."""
    g = df.groupby(['FT', 'target_service_level', 'L', 'method'])
    k = 1.0 if n_scale is None else n_scale / g['id'].nunique()       # per method (ARIMA may be a subsample)
    s = pd.DataFrame({
        'SPL': g['SPL'].mean(), 'SPL_code': g['PL'].mean(),
        'Scaled Holding Inventory': g['inventory_days'].mean(),
        'Scaled Lost Sales': g['scaled_lost_sales'].mean(),
        'SL': g['service_level'].mean(), 'Fill Rate': g['fill_rate'].mean(),
        'C_H': g['C_H'].sum() * k, 'C_L': g['C_L'].sum() * k, 'C_O': g['C_O'].sum() * k,
        'Ctot': g['Ctot'].sum() * k}).reset_index()
    s = s.rename(columns={'FT': 'R', 'target_service_level': 'TSL'})
    s['TSL'] = s['TSL'].astype(float).round(2)          # float32 storage -> exact keys for merging
    s['R'] = s['R'].astype(int); s['L'] = s['L'].astype(int)
    return s


def compare_with_paper(summary, appendixB):
    """Long table: reproduced value, paper value and ratio for every setup, method and measure."""
    long = summary.melt(id_vars=['R', 'TSL', 'L', 'method'], var_name='measure', value_name='ours')
    j = appendixB.merge(long, on=['R', 'TSL', 'L', 'method', 'measure'], how='inner')
    j['ratio'] = j['ours'] / j['value']
    return j.rename(columns={'value': 'paper'})
