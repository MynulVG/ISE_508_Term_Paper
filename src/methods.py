"""
methods.py  -  forecasting methods of Theodorou et al. (2025), ported from the
authors' Experiments.R (github.com/vagth/Forecasting-accuracy-and-inventory-performance).

Every function takes the full known history `x` (float array, leading zeros
included, exactly as the authors' RS() passes `known_demand`) and returns the
forecast for horizons 1..h as a numpy array.  Comments give the R line numbers.
"""
import numpy as np
from numba import njit

# ----------------------------------------------------------------------------
# helpers: intervals(), demand(), SES()                       (R lines 30-50, 142-159)
# ----------------------------------------------------------------------------
@njit(cache=True)
def intervals(x):
    """Exact port of R intervals(): the output always starts with a 1 (an NA
    that R replaces by 1), followed by the gap preceding every non-zero value
    (the gap before the first sale is dropped if it is 0)."""
    out = np.empty(x.shape[0] + 1)
    out[0] = 1.0
    k = 1
    counter = 0
    for v in x:
        if v == 0:
            counter += 1
        else:
            if counter > 0:
                out[k] = counter
                k += 1
            counter = 1
    return out[:k]


@njit(cache=True)
def demand(x):
    return x[x != 0]


@njit(cache=True)
def ses_mse(a, x):
    """In-sample MSE of SES, y[1]=x[1], fitted y[t] vs x[t] for t=1..n."""
    lvl = x[0]
    s = 0.0
    for t in range(x.shape[0]):
        e = lvl - x[t]
        s += e * e
        lvl = a * x[t] + (1.0 - a) * lvl
    return s / x.shape[0]


@njit(cache=True)
def ses_level(a, x):
    """Final SES level y[n+1] (the one-step-ahead forecast)."""
    lvl = x[0]
    for t in range(x.shape[0]):
        lvl = a * x[t] + (1.0 - a) * lvl
    return lvl


@njit(cache=True)
def ses_opt_alpha(x, lo=0.1, hi=0.3, tol=1e-7):
    """R: optim(c(0), SES, lower=0.1, upper=0.3, method='L-BFGS-B').
    Bounded 1-D minimisation, here by golden-section search (the R optimiser
    and this one agree to within the tolerance for unimodal MSE curves)."""
    g = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c = b - g * (b - a)
    d = a + g * (b - a)
    fc = ses_mse(c, x)
    fd = ses_mse(d, x)
    while (b - a) > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = ses_mse(c, x)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = ses_mse(d, x)
    # also check the bounds (L-BFGS-B can stop on a bound)
    best_a, best_f = (c, fc) if fc < fd else (d, fd)
    for e in (lo, hi):
        fe = ses_mse(e, x)
        if fe < best_f:
            best_a, best_f = e, fe
    return best_a


@njit(cache=True)
def sexps(x):
    """R SexpS(): SES with alpha optimised in [0.1, 0.3]; returns the level."""
    return ses_level(ses_opt_alpha(x), x)


# ----------------------------------------------------------------------------
# Naive, seasonal Naive                                          (R lines 129-135)
# ----------------------------------------------------------------------------
def naive(x, h):
    return np.full(h, x[-1], dtype=float)


def snaive(x, h):
    last7 = np.asarray(x[-7:], dtype=float)
    return np.resize(last7, h)          # head(rep(tail(x,7), h), h)


# ----------------------------------------------------------------------------
# Quant (not in the authors' code; Appendix A item 3)
# ----------------------------------------------------------------------------
def quant(x, h, prob):
    """R quantile(x, probs=prob, type=8) of the known history, repeated h times."""
    return np.full(h, np.quantile(np.asarray(x, float), prob, method='median_unbiased'))


# ----------------------------------------------------------------------------
# MA with order k in 2..14 chosen by in-sample MSE                (R lines 223-235)
# ----------------------------------------------------------------------------
@njit(cache=True)
def _ma_level(x):
    n = x.shape[0]
    cs = np.zeros(n + 1)
    for i in range(n):
        cs[i + 1] = cs[i] + x[i]
    best_k, best_mse = 2, np.inf
    for k in range(2, 15):
        if n <= k:
            break
        s = 0.0
        for i in range(k, n):                # 0-based target i uses x[i-k..i-1]
            e = (cs[i] - cs[i - k]) / k - x[i]
            s += e * e
        mse = s / (n - k)
        if mse < best_mse:                   # which.min -> first minimum
            best_mse, best_k = mse, k
    return (cs[n] - cs[n - best_k]) / best_k


def ma(x, h):
    return np.full(h, _ma_level(np.asarray(x, float)))


def ses(x, h):
    return np.full(h, sexps(np.asarray(x, float)))


# ----------------------------------------------------------------------------
# Croston (classic, alpha=0.1) and SBA (x 0.95)                  (R lines 160-176)
# ----------------------------------------------------------------------------
@njit(cache=True)
def _croston_level(x, mult):
    d = demand(x)
    if d.shape[0] == 0:
        return np.nan
    yd = ses_level(0.1, d)
    yi = ses_level(0.1, intervals(x))
    return mult * yd / yi


def croston(x, h):
    return np.full(h, _croston_level(np.asarray(x, float), 1.0))


def sba(x, h):
    return np.full(h, _croston_level(np.asarray(x, float), 0.95))


# ----------------------------------------------------------------------------
# TSB on the last 56 days, grid search                           (R lines 177-206)
# ----------------------------------------------------------------------------
TSB_A = np.array([0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.8])
TSB_B = np.array([0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3])


@njit(cache=True)
def _tsb_level(x, A, B):
    n = x.shape[0]
    first_z = np.nan
    for v in x:
        if v != 0:
            first_z = v
            break
    if np.isnan(first_z):
        return np.nan                         # R: which.min(all NA) -> try-error -> 0
    best_mse, best_f = np.inf, np.nan
    for a in A:
        for b in B:
            p = 1.0 if x[0] != 0 else 0.0
            z = first_z
            s = 0.0
            for i in range(1, n):
                s += (p * z - x[i]) ** 2      # lagged fit yfit[i-1] vs x[i]
                pi = 1.0 if x[i] != 0 else 0.0
                p = p + a * (pi - p)
                if pi != 0:
                    z = z + b * (x[i] - z)
            mse = s / (n - 1)
            if mse < best_mse:
                best_mse, best_f = mse, p * z
    return best_f


def tsb(x, h):
    return np.full(h, _tsb_level(np.asarray(x[-56:], float), TSB_A, TSB_B))


# ----------------------------------------------------------------------------
# ADIDA and iMAPA (temporal aggregation + SES)                   (R lines 207-222)
# ----------------------------------------------------------------------------
@njit(cache=True)
def _aggregate(x, al):
    m = x.shape[0] // al
    start = x.shape[0] - m * al
    out = np.empty(m)
    for j in range(m):
        s = 0.0
        for i in range(al):
            s += x[start + j * al + i]
        out[j] = s
    return out


@njit(cache=True)
def _adida_level(x):
    al = int(np.round(np.mean(intervals(x))))       # R round(): half to even, as numpy
    return sexps(_aggregate(x, al)) / al


@njit(cache=True)
def _imapa_level(x, use_max):
    iv = intervals(x)
    mal = int(np.max(iv)) if use_max else int(np.round(np.mean(iv)))
    s = 0.0
    for al in range(1, mal + 1):
        s += sexps(_aggregate(x, al)) / al
    return s / mal


def adida(x, h):
    return np.full(h, _adida_level(np.asarray(x, float)))


def imapa(x, h, use_max=False):
    """use_max=False -> authors' code (max level = round(mean interval));
    use_max=True  -> supplement's wording (max level = maximum interval)."""
    return np.full(h, _imapa_level(np.asarray(x, float), use_max))


# ----------------------------------------------------------------------------
# ETS and ARIMA on the last 56 days, weekly seasonality (statsforecast)
# ----------------------------------------------------------------------------
def ets_select(x):
    """Automatic ETS selection on tail(x,56) with m=7; returns the model code,
    e.g. 'ANA'. (Authors: smooth::es(); here statsforecast AutoETS.)"""
    from statsforecast.models import AutoETS
    y = np.asarray(x[-56:], float)
    m = AutoETS(season_length=7, model='ZZZ').fit(y)
    comp = m.model_['components']             # e.g. ['A','N','A','False']
    return comp[0] + comp[1] + ('d' if str(comp[3]) == 'True' else '') + comp[2]


def ets(x, h, model='ZZZ'):
    from statsforecast.models import AutoETS
    y = np.asarray(x[-56:], float)
    damped = None
    if len(model) == 4:                       # e.g. 'AAdN'
        model, damped = model[0] + model[1] + model[3], True
    try:
        f = AutoETS(season_length=7, model=model, damped=damped).fit(y).predict(h)['mean']
    except Exception:
        f = AutoETS(season_length=7, model='ZZZ').fit(y).predict(h)['mean']
    return np.asarray(f, float)


def arima(x, h):
    from statsforecast.models import AutoARIMA
    y = np.asarray(x[-56:], float)
    return np.asarray(AutoARIMA(season_length=7).fit(y).predict(h)['mean'], float)


# ----------------------------------------------------------------------------
# registry and the authors' post-processing (R lines 320-321)
# ----------------------------------------------------------------------------
FLAT_METHODS = {'Naive': naive, 'MA': ma, 'SES': ses, 'CRO': croston, 'SBA': sba,
                'TSB': tsb, 'ADIDA': adida, 'iMAPA': imapa}


def clean(f):
    """try-error / NA -> 0 forecast; negative values -> 0 (as in RS())."""
    f = np.asarray(f, float)
    if f.size == 0 or np.any(np.isnan(f)):
        return np.zeros(f.size)
    return np.where(f < 0, 0.0, f)
