"""
simulator.py  -  order-up-to inventory simulation with lost sales,
port of RS() in the authors' Experiments.R (lines 237-396), plus the
safety-stock rule described in the paper (Eq. 1).

Time line (1-based days, as in R). The series has 1,941 days; RS() drops the
last one, so periods = 1940.
    days    1 .. 1547   history only (stock = 0)
    days 1548 .. 1575   burn-in of the simulation (28 days)
    days 1576 .. 1940   evaluation year (365 days)  -> all inventory measures
Reviews happen on days 1940, 1940-R, 1940-2R, ... (R: round(seq(periods,1,by=-FT))).
At a review on day t, the demand of day t is already known, the order-up-to
level S_t covers days t+1 .. t+R+L, and the order arrives L days later.

Two safety-stock rules:
    'code'  : authors' GitHub code. ss = round(qnorm(TSL) * sd(all past demand) * sqrt(R+L), 2),
              the same for every forecasting method.
    'paper' : paper Eq. (1). ss = empirical TSL-quantile of the method's own past
              errors over the risk horizon, e = D^{R+L} - Dhat^{R+L}, from
              rolling-origin forecasts that start one year before the simulation.
"""
import numpy as np
from numba import njit
from scipy.stats import norm

PERIODS = 1940                 # length(actual_demand) - 1
KNOWN = PERIODS - 393          # 1547: last day before the simulation starts
EVAL_START = PERIODS - 365 + 1 # 1576
SETUPS = [(R, tsl, L) for R in (3, 7, 14, 21) for tsl in (0.9, 0.95, 0.99) for L in (3, 9)]

OUT_COLS = ['FT', 'L', 'target_service_level', 'fill_rate', 'service_level', 'mean_inventory',
            'max_inventory', 'lost_sales', 'out_of_stock_days', 'inventory_days', 'sum_orders',
            'count_orders', 'sum_demand', 'sum_forecasts', 'ME', 'MAE', 'RMSE', 'RMSSE', 'RMSsE',
            'FD2', 'PLd', 'PL']


def review_days(R, first=KNOWN + 1, last=PERIODS):
    """Review days on the authors' grid (anchored at day 1940), ascending, within [first, last]."""
    d = np.arange(PERIODS, 0, -R)          # grid always anchored at day 1940
    return np.sort(d[(d >= first) & (d <= last)])


def code_ss(tsl, known, R, L):
    """Authors' SS(): z * sd(known demand) * sqrt(R+L), rounded to 2 decimals."""
    return np.round(norm.ppf(tsl) * np.std(known, ddof=1) * np.sqrt(L + R), 2)


def r_quantile7(v, p):
    return np.quantile(v, p) if len(v) else 0.0          # numpy default = R type 7


# ============================================================================
# 1) Reference implementation: a line-by-line port of RS(). Slow, used to
#    validate against R and to validate the fast version below.
# ============================================================================
def rs_reference(y, R, L, tsl, forecaster, ss_rule='code', err_start=None, init_stock=0.0):
    """y: full daily series (1,941 values). forecaster(known, h) -> array of h forecasts.
    Returns a dict with the 22 outputs of RS()."""
    fh = R + L
    A = np.concatenate([[np.nan], np.asarray(y, float)[:PERIODS]])      # A[1..1940]
    def act_sum(o):                                                     # sum(A[o+1 .. o+fh]); NA if beyond
        return np.nan if o + fh > PERIODS else A[o + 1:o + fh + 1].sum()

    reviews = set(review_days(R, 1, PERIODS).tolist())
    # paper rule: rolling-origin errors on the same review grid, one year before the simulation
    errs = []                                   # list of (origin, error)
    if ss_rule == 'paper':
        es = (KNOWN + 1 - 365) if err_start is None else err_start
        for o in review_days(R, es, KNOWN):
            f = _clean(forecaster(A[1:o + 1], fh))
            if o + fh <= PERIODS:
                errs.append((o, act_sum(o) - f.sum()))

    orders = [None] + [0.0] * KNOWN
    sent = [None] + [0.0] * KNOWN
    s = [None] + [init_stock] * KNOWN
    forecasts = [0.0] * (KNOWN + 1)             # R: rep(0, known_periods+1)
    frst_diffs = [0.0] * KNOWN
    pin_frc, pin_act, act_m = [], [], []
    count_ft = 0
    for t in range(KNOWN + 1, PERIODS + 1):
        sent.append(min(A[t], s[t - 1]))
        if t in reviews:
            count_ft += 1
            known = A[1:t + 1]
            raw = np.asarray(forecaster(known, fh), float)
            failed = raw.size == 0 or np.any(np.isnan(raw))   # R: try-error -> forecast <- 0 (length 1)
            f = _clean(raw)
            if ss_rule == 'code':
                ss = code_ss(tsl, known, R, L)
            else:
                ss = r_quantile7([e for (o, e) in errs if o + fh <= t], tsl)
            Q = f.sum() + ss
            pin_frc.append(Q)
            pin_act.append(act_sum(t))
            forecasts.extend([0.0] if failed else f[:fh].tolist())
            act_m.extend([A[i] if i <= PERIODS else np.nan for i in range(t + 1, t + fh + 1)])
            frst_diffs.extend([np.mean(np.diff(known) ** 2)] * R)
            pipeline = sum(orders[max(t - L, 1):t])
            orders.append(float(np.round(max(Q - s[t - 1] + sent[t] - pipeline, 0))))
            if ss_rule == 'paper' and t + fh <= PERIODS:
                errs.append((t, act_sum(t) - f.sum()))
        else:
            orders.append(0.0)
            if count_ft == 0:
                forecasts.append(0.0)
        s.append(s[t - 1] - sent[t] + orders[t - L])

    act_m = np.array([v for v in act_m if not np.isnan(v)])
    fc = np.array(forecasts[KNOWN + 1:])[:len(act_m)]      # forecasts[(known_periods+2):length]
    ev = slice(EVAL_START, PERIODS + 1)
    inv = np.array(s[ev], float); ordv = np.array(orders[ev], float)
    sentv = np.array(sent[ev], float); dem = A[ev]
    fd = np.array(frst_diffs[EVAL_START - 1:], float)       # frst_diffs[-index]
    pa = np.array([v for v in pin_act if not np.isnan(v)]); pf = np.array(pin_frc[:len(pa)])
    temp = np.where(pa >= pf, (pa - pf) * tsl, (pf - pa) * (1 - tsl))
    scaler = fd.mean()
    err = act_m - np.resize(fc, act_m.shape)      # R recycles the shorter vector (TSB try-error case)
    pos = dem > 0
    return dict(FT=R, L=L, target_service_level=tsl,
                fill_rate=sentv.sum() / dem.sum(),
                service_level=np.mean(sentv[pos] / dem[pos]),
                mean_inventory=inv.mean(), max_inventory=inv.max(),
                lost_sales=dem.sum() - sentv.sum(),
                out_of_stock_days=int((inv == 0).sum()),
                inventory_days=inv.mean() / dem.mean(),
                sum_orders=ordv.sum(), count_orders=int((ordv > 0).sum()),
                sum_demand=act_m.sum(), sum_forecasts=fc.sum(),
                ME=err.mean(), MAE=np.abs(err).mean(), RMSE=np.sqrt(np.mean(err ** 2)),
                RMSSE=np.sqrt(np.mean(err ** 2) / scaler),
                RMSsE=np.sqrt(np.mean(err ** 2) / act_m.mean() ** 2),
                FD2=np.abs(err).mean() / np.abs(fd).mean(),
                PLd=np.mean(temp / scaler), PL=temp.mean() / scaler)


def _clean(f):
    f = np.asarray(f, float)
    if f.size == 0 or np.any(np.isnan(f)):
        return np.zeros(f.size)
    return np.where(f < 0, 0.0, f)


# ============================================================================
# 2) Fast implementation. Forecasts are computed once per review origin and
#    reused for the three target service levels; the stock dynamics run in numba.
# ============================================================================
@njit(cache=True)
def _simulate(A, is_review, S, L, init_stock):
    """A: demand, 1-based (A[0] unused), length PERIODS+1. S: order-up-to level per day
    (used only on review days). Returns stock s, sales 'sent' and orders, 1-based."""
    n = A.shape[0] - 1
    s = np.zeros(n + 1); sent = np.zeros(n + 1); orders = np.zeros(n + 1)
    for t in range(1, KNOWN + 1):
        s[t] = init_stock
    for t in range(KNOWN + 1, n + 1):
        sent[t] = min(A[t], s[t - 1])
        if is_review[t]:
            pipe = 0.0
            for j in range(max(t - L, 1), t):
                pipe += orders[j]
            q = S[t] - s[t - 1] + sent[t] - pipe
            orders[t] = np.round(q) if q > 0 else 0.0
        s[t] = s[t - 1] - sent[t] + orders[t - L]
    return s, sent, orders


def simulate_fast(y, R, L, tsl, fsum, ss_rule='paper', err_start=None, err_window=None, init_stock=0.0):
    """y: full series. fsum: dict {origin day: sum of the forecasts over days origin+1..origin+R+L}
    for every origin on the review grid from err_start (paper rule) or KNOWN+1 (code rule) to 1940.
    Returns the inventory measures and the pinball losses of rs_reference() (the point-forecast
    error measures ME/MAE/RMSE are not used in the paper and are left out)."""
    fh = R + L
    A = np.concatenate([[np.nan], np.asarray(y, float)[:PERIODS]])
    csum = np.concatenate([[0.0], np.cumsum(A[1:])])                 # csum[t] = sum A[1..t]
    act_sum = lambda o: np.nan if o + fh > PERIODS else csum[o + fh] - csum[o]
    rev = review_days(R)
    is_review = np.zeros(PERIODS + 1, np.bool_); is_review[rev] = True
    S = np.zeros(PERIODS + 1)
    if ss_rule == 'paper':
        es = (KNOWN + 1 - 365) if err_start is None else err_start
        eo = review_days(R, es, PERIODS)
        e_orig = np.array([o for o in eo if o + fh <= PERIODS])
        e_val = np.array([act_sum(o) - fsum[o] for o in e_orig])
        for t in rev:
            use = e_orig + fh <= t
            if err_window is not None:                       # optional rolling window (days)
                use &= e_orig > t - err_window
            v = e_val[use]
            S[t] = fsum[t] + (np.quantile(v, tsl) if len(v) else 0.0)
    elif ss_rule == 'none':                                  # S = forecast only (used for Quant variants)
        for t in rev:
            S[t] = fsum[t]
    else:
        sd = {t: np.std(A[1:t + 1], ddof=1) for t in rev}
        for t in rev:
            S[t] = fsum[t] + np.round(norm.ppf(tsl) * sd[t] * np.sqrt(fh), 2)
    s, sent, orders = _simulate(A, is_review, S, L, init_stock)
    return _metrics(A, csum, s, sent, orders, rev, S, R, L, tsl)


def _metrics(A, csum, s, sent, orders, rev, S, R, L, tsl):
    fh = R + L
    ev = slice(EVAL_START, PERIODS + 1)
    inv, ordv, sentv, dem = s[ev], orders[ev], sent[ev], A[ev]
    pos = dem > 0
    # scaler of the authors' code: mean over the evaluation part of frst_diffs,
    # where frst_diffs repeats mean(diff(known)^2) R times per review
    d2 = np.concatenate([[0.0], np.cumsum(np.diff(A[1:]) ** 2)])   # d2[t-1] = sum of first t-1 squared diffs
    fdv = np.concatenate([np.zeros(KNOWN)] + [np.full(R, d2[t - 1] / (t - 1)) for t in rev])
    fd = fdv[EVAL_START - 1:]
    scaler = fd.mean()
    ok = rev + fh <= PERIODS
    pa = np.array([csum[t + fh] - csum[t] for t in rev[ok]]); pf = S[rev[ok]]
    temp = np.where(pa >= pf, (pa - pf) * tsl, (pf - pa) * (1 - tsl))
    out = dict(FT=R, L=L, target_service_level=tsl,
               fill_rate=sentv.sum() / dem.sum(), service_level=np.mean(sentv[pos] / dem[pos]),
               mean_inventory=inv.mean(), max_inventory=inv.max(),
               lost_sales=dem.sum() - sentv.sum(), out_of_stock_days=int((inv == 0).sum()),
               inventory_days=inv.mean() / dem.mean(), sum_orders=ordv.sum(),
               count_orders=int((ordv > 0).sum()),
               PLd=np.mean(temp / scaler), PL=temp.mean() / scaler)
    # extras: unscaled pinball loss (scaled differently in experiment.py, see notebook 02),
    # mean daily demand of the evaluation year and lost sales in days of demand
    out['pinball_mean'] = temp.mean()
    out['n_reviews_pinball'] = int(ok.sum())
    out['mean_demand'] = dem.mean()
    out['scaled_lost_sales'] = (dem.sum() - sentv.sum()) / dem.mean()
    return out
