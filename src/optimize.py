"""
optimize.py  -  Extension E: the optimized (R, s, S) policy (notebook 09).

For each product i and forecasting method, two decision variables are chosen:
    TSL_i  the target service level that sets the reorder point  s = D^{R+L} + q(TSL_i)
    m_i    the multiplier of the EOQ, so that an order raises the inventory position to s + m_i * EOQ
Both are chosen on a grid by minimizing the product's total cost in a calibration window that
lies before the evaluation year, and are then applied unchanged in the evaluation year.
m_i = 0 gives the order-up-to policy of the paper, (TSL_i, m_i) = (0.95, 1) the (R, s, S) policy
of Extension B.

Windows (1-based days, as in simulator.py):
    calibration: simulation starts on day CAL_START with zero stock, 28-day burn-in,
                 costs measured on days CAL_MEAS .. CAL_END (182 days, all before day 1548)
    evaluation:  the paper's window, start on day 1548, costs on days 1576 .. 1940
The safety stock uses the method's own past errors from origin 1183 onward (simulator.py), so
in the calibration window fewer past errors are available than in the evaluation year.

The EOQ depends on the holding charge h through 1/sqrt(h). The orders under (TSL, m) at charge h
are therefore the orders under (TSL, c) at the base charge h0 = 1% with c = m * sqrt(h0 / h).
The grid is simulated once on the union of these c values, and costs are evaluated for each h.
"""
import numpy as np
from numba import njit
import simulator as sm
import experiment as ex

B_LOST, K_ORDER, H_BASE = 0.125, 0.5, 0.01
TSL_GRID = np.array([0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999])
M_GRID = np.array([0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0])
H_LIST = (0.01, 0.25)
C_GRID = np.array(sorted({round(m * np.sqrt(H_BASE / h), 8) for h in H_LIST for m in M_GRID}))

CAL_START, CAL_MEAS, CAL_END = sm.KNOWN + 1 - 210, sm.KNOWN + 1 - 182, sm.KNOWN   # 1338, 1366, 1547
EVA_START, EVA_MEAS, EVA_END = sm.KNOWN + 1, sm.EVAL_START, sm.PERIODS              # 1548, 1576, 1940
WINDOWS = {'cal': (CAL_START, CAL_MEAS, CAL_END), 'eval': (EVA_START, EVA_MEAS, EVA_END)}


def c_index(h):
    """Positions in C_GRID of the multipliers M_GRID at holding charge h."""
    c = np.round(M_GRID * np.sqrt(H_BASE / h), 8)
    return np.array([int(np.argmin(np.abs(C_GRID - v))) for v in c])


@njit(cache=True)
def _grid(A, is_review, S, Qb, cs, L, t0, tm, t1):
    """Simulate every (TSL, c) pair. S: (nT, n+1) reorder points, Qb: (nT, n+1) EOQ at h0 per day.
    Returns mean stock, lost units and number of orders over days tm..t1, each (nT, nC)."""
    nT, nC = S.shape[0], cs.shape[0]
    inv = np.zeros((nT, nC)); lost = np.zeros((nT, nC)); nord = np.zeros((nT, nC))
    orders = np.zeros(t1 + 1)
    ndays = t1 - tm + 1
    for a in range(nT):
        for b in range(nC):
            for j in range(t0, t1 + 1):
                orders[j] = 0.0
            s_prev = 0.0; si = 0.0; sl = 0.0; no = 0.0
            for t in range(t0, t1 + 1):
                sent = min(A[t], s_prev)
                if is_review[t]:
                    pipe = 0.0
                    for j in range(max(t - L, t0), t):
                        pipe += orders[j]
                    ip = s_prev - sent + pipe
                    if ip < S[a, t]:
                        q = S[a, t] + cs[b] * Qb[a, t] - ip
                        orders[t] = np.round(q) if q > 0 else 0.0
                arr = orders[t - L] if t - L >= t0 else 0.0
                s_now = s_prev - sent + arr
                if t >= tm:
                    si += s_now
                    sl += A[t] - sent
                    if orders[t] > 0:
                        no += 1.0
                s_prev = s_now
            inv[a, b] = si / ndays; lost[a, b] = sl; nord[a, b] = no
    return inv, lost, nord


def reorder_points(A, csum, R, L, fsum, tsls, rev):
    """S[k, t] = forecast + TSL_k-quantile of the past errors usable on review day t (paper Eq. 1)."""
    fh = R + L
    eo = sm.review_days(R, ex.ERR_START, sm.PERIODS)
    e_orig = np.array([o for o in eo if o + fh <= sm.PERIODS])
    e_val = np.array([(csum[o + fh] - csum[o]) - fsum[o] for o in e_orig])
    S = np.zeros((len(tsls), sm.PERIODS + 1))
    for t in rev:
        v = e_val[e_orig + fh <= t]
        S[:, t] = fsum[t] + (np.quantile(v, tsls) if len(v) else 0.0)
    return S


def grid_costs(y, R, L, fsum, price, tsls=TSL_GRID, fsum_by_tsl=None):
    """Mean stock, lost units and orders for every (window, TSL, c).
    fsum: {origin: forecast total over R+L days}. For Quant, fsum_by_tsl gives one such dict per TSL.
    Returns {window: (inv, lost, nord)} with arrays of shape (len(tsls), len(C_GRID))."""
    fh = R + L
    A = np.concatenate([[np.nan], np.asarray(y, float)[:sm.PERIODS]])
    csum = np.concatenate([[0.0], np.cumsum(A[1:])])
    rev = sm.review_days(R, CAL_START, sm.PERIODS)
    is_review = np.zeros(sm.PERIODS + 1, np.bool_); is_review[rev] = True
    fl = [fsum] * len(tsls) if fsum_by_tsl is None else fsum_by_tsl
    if fsum_by_tsl is None:
        S = reorder_points(A, csum, R, L, fsum, tsls, rev)
    else:
        S = np.vstack([reorder_points(A, csum, R, L, fl[k], np.array([tk]), rev) for k, tk in enumerate(tsls)])
    h_day = H_BASE * price / 365.0
    Qb = np.zeros((len(tsls), sm.PERIODS + 1))
    if h_day > 0:
        for k in range(len(tsls)):
            for t in rev:
                Qb[k, t] = np.sqrt(2 * K_ORDER * max(fl[k][t] / fh, 0.0) / h_day)
    out = {}
    for w, (t0, tm, t1) in WINDOWS.items():
        out[w] = _grid(A, is_review, S, Qb, C_GRID, L, t0, tm, t1)
    return out


def cost(inv, lost, nord, price, h, window):
    """Annual total cost (Eq. 8). Lost sales and orders in the 182-day calibration window are
    scaled to a year, so that both windows are on the same footing."""
    t0, tm, t1 = WINDOWS[window]
    f = 365.0 / (t1 - tm + 1)
    return h * price * inv + (B_LOST * price * lost + K_ORDER * nord) * f


def choose(inv, lost, nord, price, h):
    """(i_tsl, i_m) of the cheapest grid point in the calibration window at charge h.
    Ties go to the smallest multiplier, then the lowest target (np.argmin keeps the first)."""
    ci = c_index(h)
    C = cost(inv[:, ci], lost[:, ci], nord[:, ci], price, h, 'cal')     # (nT, nM)
    k = int(np.argmin(C.T.ravel()))                                     # m-major order
    return k % C.shape[0], k // C.shape[0]
