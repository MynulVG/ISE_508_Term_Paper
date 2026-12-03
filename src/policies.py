"""
policies.py  -  extensions of the inventory policy (notebook 07).

1. Cost-based service targets: the newsvendor critical ratio implied by the paper's own costs,
       TSL*(R) = b / (b + h R / 365),  b = 12.5% of price per lost unit, h = 1% of price per year,
   i.e. 99.93% (R=3), 99.85% (R=7), 99.69% (R=14), 99.54% (R=21). The price cancels out.
2. (R, s, S) ordering: at a review, order only if the inventory position is below the paper's
   order-up-to level (now the reorder point s), and then order up to s + Q*, where Q* is the
   economic order quantity  Q* = sqrt(2 K d / h_day)  (K = $0.50 per order, d = forecast daily
   demand, h_day = 1% x price / 365). With Q* = 0 this is exactly the paper's order-up-to policy.

The safety stock is the paper's (Eq. 1): the TSL-quantile of the method's own past errors.
"""
import numpy as np
from numba import njit
import simulator as sm
import experiment as ex

B_LOST, H_YEAR, K_ORDER = 0.125, 0.01, 0.5


def critical_ratio(R, b=B_LOST, h=H_YEAR):
    return b / (b + h * R / 365.0)


@njit(cache=True)
def _simulate_sS(A, is_review, s_lvl, S_lvl, L, init_stock):
    n = A.shape[0] - 1
    s = np.zeros(n + 1); sent = np.zeros(n + 1); orders = np.zeros(n + 1)
    for t in range(1, sm.KNOWN + 1):
        s[t] = init_stock
    for t in range(sm.KNOWN + 1, n + 1):
        sent[t] = min(A[t], s[t - 1])
        if is_review[t]:
            pipe = 0.0
            for j in range(max(t - L, 1), t):
                pipe += orders[j]
            ip = s[t - 1] - sent[t] + pipe
            if ip < s_lvl[t]:
                q = S_lvl[t] - ip
                orders[t] = np.round(q) if q > 0 else 0.0
        s[t] = s[t - 1] - sent[t] + orders[t - L]
    return s, sent, orders


def simulate_policies(y, R, L, tsls, fsum, policy='OUT', price=None, err_start=None, h_year=H_YEAR):
    """Simulate one series, one (R, L), one method, for several target service levels at once
    (the past errors are computed once). fsum: {origin: forecast of total demand over R+L}.
    h_year: annual holding cost as a share of the price (used for the EOQ of the (R, s, S) policy).
    Returns a list of metric dicts (same fields as simulator.simulate_fast plus policy fields)."""
    fh = R + L
    A = np.concatenate([[np.nan], np.asarray(y, float)[:sm.PERIODS]])
    csum = np.concatenate([[0.0], np.cumsum(A[1:])])
    rev = sm.review_days(R)
    is_review = np.zeros(sm.PERIODS + 1, np.bool_); is_review[rev] = True
    es = ex.ERR_START if err_start is None else err_start
    eo = sm.review_days(R, es, sm.PERIODS)
    e_orig = np.array([o for o in eo if o + fh <= sm.PERIODS])
    e_val = np.array([(csum[o + fh] - csum[o]) - fsum[o] for o in e_orig])
    usable = [e_val[e_orig + fh <= t] for t in rev]
    out = []
    for tsl in tsls:
        S = np.zeros(sm.PERIODS + 1)
        for k, t in enumerate(rev):
            v = usable[k]
            S[t] = fsum[t] + (np.quantile(v, tsl) if len(v) else 0.0)
        if policy == 'RsS':
            Q = np.zeros(sm.PERIODS + 1)
            h_day = h_year * price / 365.0
            for t in rev:
                d = max(fsum[t] / fh, 0.0)
                Q[t] = np.sqrt(2 * K_ORDER * d / h_day) if h_day > 0 else 0.0
            s, sent, orders = _simulate_sS(A, is_review, S, S + Q, L, 0.0)
        else:
            s, sent, orders = _simulate_sS(A, is_review, S, S, L, 0.0)
        r = sm._metrics(A, csum, s, sent, orders, rev, S, R, L, tsl)
        out.append(r)
    return out


def forecast_sums(y, methods, origins, paths=None):
    """{method: {R+L: {origin: forecast total over R+L days}}} for the 8 (R, L) combinations.
    Quant is handled separately because it depends on the target service level."""
    y = np.asarray(y, float)
    pos = {int(o): j for j, o in enumerate(origins)}
    lev = ex.flat_levels(y, origins, [m for m in methods if m in ex.FLAT_LEVEL])
    out = {}
    for m in methods:
        if m == 'Quant':
            continue
        out[m] = {}
        for fh in sorted({R + L for R in (3, 7, 14, 21) for L in (3, 9)}):
            if m in lev:
                out[m][fh] = {int(o): fh * lev[m][pos[int(o)]] for o in origins}
            elif m == 'sNaive':
                out[m][fh] = {int(o): np.resize(y[o - 7:o], fh).sum() for o in origins}
            elif paths is not None and m in paths:
                P = paths[m]
                out[m][fh] = {int(o): float(np.clip(P[pos[int(o)], :fh], 0, None).sum()) for o in origins}
    return out
