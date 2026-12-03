"""
lgbm_model.py  -  LightGBM baseline of Theodorou et al. (2025), ported from the
authors' lgbm/lgbmForecasts.R.

Features (one row per series and day, R lines 37-115):
  * series start at their first sale; a series needs >= 730 days from there;
    rows start at the 210th day after the first sale
  * lag7, lag14, lag28 = sales 30, 37 and 44 days earlier (all features are lagged by
    at least 30 days, so one model can forecast 1..30 days ahead directly)
  * M_k, S_k = mean and sd of the k days ending 30 days earlier, k = 7, 14, 30, 60, 180
  * calendar: day of month, month, weekday (1 = Sunday), week of year, SNAP day of the
    state, event name and type, weekend flag; product and state identifiers
Encoding: the authors write the features to CSV and read them back with readr, so the
calendar columns become numbers; only event_name, event_type, prod_id and state_id are
expanded into dummies by sparse.model.matrix(sales ~ . - 1) (the first of these keeps all
levels, the others drop their first level).
Model: one model pooled over all states, trained on the last 2.25 years before the origin,
Tweedie loss, hyper-parameters from the M5 winning solution (R lines 168-183).
"""
import re
import numpy as np
import pandas as pd
import scipy.sparse as sp

WINDOWS = (7, 14, 30, 60, 180)
NUM_COLS = ['day_id', 'month_id', 'weekday_id', 'week_id', 'snap', 'weekend',
            'lag28', 'lag14', 'lag7'] + [f'M_{k}' for k in WINDOWS] + [f'S_{k}' for k in WINDOWS]
CAT_COLS = ['event_name', 'event_type', 'prod_id', 'state_id']

PARAMS = dict(objective='tweedie', tweedie_variance_power=1.1, bagging_fraction=0.5, bagging_freq=1,
              learning_rate=0.015, num_leaves=2 ** 8 - 1, min_data_in_leaf=2 ** 8 - 1,
              feature_fraction=0.5, max_bin=100, boost_from_average=False, verbose=-1)
N_ESTIMATORS = 1000
TRAIN_YEARS = 2.25


def calendar_features(cal, n_days=1941):
    c = cal.iloc[:n_days].copy()
    dt = pd.to_datetime(c['date'])
    out = pd.DataFrame({
        'day_id': dt.dt.day.values,
        'month_id': dt.dt.month.values,
        'weekday_id': ((dt.dt.dayofweek.values + 1) % 7) + 1,      # lubridate wday: 1 = Sunday
        'week_id': dt.dt.dayofyear.values // 7 + 1,                # lubridate week() (checked against R)
        'event_name': c['event_name_1'].fillna('NoEvent').values,
        'event_type': c['event_type_1'].fillna('NoEvent').values})
    out['weekend'] = out['weekday_id'].isin([1, 7]).astype(int)
    snap = {s: c[f'snap_{s}'].values for s in ('CA', 'TX', 'WI')}
    return out, snap


def series_features(x, s0, calf, snap_state):
    """Feature rows of one series as a dict of numpy arrays (float32 / int codes).
    x: full daily sales (1,941 values); s0: 0-based index of the first sale.
    Returns None if the series has < 730 days from its first sale."""
    xt = np.asarray(x[s0:], float)
    n = xt.shape[0]
    if n < 730:
        return None
    p = np.arange(209, n)                       # 0-based positions of R's i = 210..nrow
    c1 = np.concatenate([[0.0], np.cumsum(xt)])
    c2 = np.concatenate([[0.0], np.cumsum(xt * xt)])
    f = {'sales': xt[p], 'origin': (s0 + p + 1).astype(np.int16),
         'lag7': xt[p - 30], 'lag14': xt[p - 37], 'lag28': xt[p - 44]}
    e = p - 30                                  # window ends 30 days before the target day
    for k in WINDOWS:
        s1 = c1[e + 1] - c1[e + 1 - k]
        s2 = c2[e + 1] - c2[e + 1 - k]
        f[f'M_{k}'] = s1 / k
        f[f'S_{k}'] = np.sqrt(np.maximum(s2 - s1 * s1 / k, 0.0) / (k - 1))
    rows = s0 + p
    for col in ('day_id', 'month_id', 'weekday_id', 'week_id', 'weekend'):
        f[col] = calf[col].to_numpy()[rows]
    f['event_name'] = calf['event_name'].cat.codes.to_numpy()[rows]
    f['event_type'] = calf['event_type'].cat.codes.to_numpy()[rows]
    f['snap'] = snap_state[rows]
    for k in list(f):
        if k not in ('origin', 'event_name', 'event_type') and f[k].dtype != np.float32:
            f[k] = f[k].astype(np.float32)
    return f


def build_feature_table(Y_all, ids, items, states, cal):
    """All series with >= 730 days from the first sale (8,613 in M5). Returns one long DataFrame
    with categorical identifier columns (built from integer codes to keep memory low)."""
    calf, snap = calendar_features(cal, Y_all.shape[1])
    calf['event_name'] = calf['event_name'].astype('category')
    calf['event_type'] = calf['event_type'].astype('category')
    id_cat = pd.Index(sorted(set(ids))); item_cat = pd.Index(sorted(set(items))); state_cat = pd.Index(sorted(set(states)))
    cols = {}
    for x, sid, it, st in zip(Y_all, ids, items, states):
        nz = np.flatnonzero(x)
        if len(nz) == 0:
            continue
        f = series_features(x, int(nz[0]), calf, snap[st])
        if f is None:
            continue
        m = len(f['sales'])
        f['id'] = np.full(m, id_cat.get_loc(sid), np.int32)
        f['prod_id'] = np.full(m, item_cat.get_loc(it), np.int32)
        f['state_id'] = np.full(m, state_cat.get_loc(st), np.int8)
        for k, v in f.items():
            cols.setdefault(k, []).append(v)
    F = pd.DataFrame({k: np.concatenate(v) for k, v in cols.items()})
    F['event_name'] = pd.Categorical.from_codes(F['event_name'].astype(np.int16), calf['event_name'].cat.categories)
    F['event_type'] = pd.Categorical.from_codes(F['event_type'].astype(np.int16), calf['event_type'].cat.categories)
    used_items = item_cat[np.unique(F['prod_id'])]
    F['prod_id'] = pd.Categorical(item_cat[F['prod_id'].to_numpy()], categories=used_items)
    F['state_id'] = pd.Categorical.from_codes(F['state_id'], state_cat)
    F['id'] = pd.Categorical.from_codes(F['id'], id_cat)
    return F


def design_matrix(F, mode='onehot'):
    """mode='onehot' reproduces R's sparse.model.matrix(sales ~ . - 1) as a CSR matrix, built
    directly (no dense intermediate) to keep memory low; mode='native' keeps the four
    identifiers as LightGBM categorical features (faster, not what the authors did).
    Category codes come from F's global categories, so any row subset gives the same columns."""
    if mode == 'native':
        return F[NUM_COLS + CAT_COLS], NUM_COLS + CAT_COLS
    n = len(F)
    num = F[NUM_COLS].to_numpy(np.float32)                      # explicit zeros are harmless for LightGBM
    cols = [np.broadcast_to(np.arange(len(NUM_COLS), dtype=np.int32), (n, len(NUM_COLS)))]
    vals = [num]
    names = list(NUM_COLS)
    offset = len(NUM_COLS)
    for j, c in enumerate(CAT_COLS):
        cats = F[c].cat.categories
        keep_from = 0 if j == 0 else 1          # first factor: all levels; later ones drop the first level
        code = F[c].cat.codes.to_numpy().astype(np.int32) - keep_from
        present = code >= 0
        # dropped level -> explicit 0 stored in this factor's first column (value 0 = absent)
        cols.append(np.where(present, code, 0)[:, None] + offset)
        vals.append(present.astype(np.float32)[:, None])
        names += [f'{c}{v}' for v in cats[keep_from:]]
        offset += len(cats) - keep_from
    width = len(NUM_COLS) + len(CAT_COLS)
    indices = np.concatenate(cols, axis=1).ravel()
    data = np.concatenate(vals, axis=1).ravel()
    indptr = np.arange(0, n * width + 1, width, dtype=np.int64)
    X = sp.csr_matrix((data, indices, indptr), shape=(n, offset))
    X.sum_duplicates()                          # (no duplicates exist; keeps scipy happy)
    return X, names


def model_origins(first_origin, last=1940, every=28):
    """Training origins anchored at day 1940 (the authors trained at every day from 1940 down);
    every=1 reproduces daily retraining on the needed origins."""
    T = np.arange(last, 0, -every)
    T = T[T >= first_origin - every + 1]
    return np.sort(T)


def train_and_predict(F, T, target_mask, pred_last, n_estimators=N_ESTIMATORS, num_threads=1,
                      mode='onehot', params=None, seed=None):
    """Train on rows with T - 2.25 years <= day <= T (R: origin >= origin - 365*2.25), predict the rows
    of the target series with T < day <= pred_last. Returns (row indices, predictions, booster)."""
    import lightgbm as lgb
    day = F['origin'].to_numpy()
    tr = np.flatnonzero((day <= T) & (day >= T - 365 * TRAIN_YEARS))
    te = np.flatnonzero((day > T) & (day <= pred_last) & target_mask)
    p = dict(PARAMS if params is None else params)
    p['num_threads'] = num_threads
    if seed is not None:
        p['seed'] = seed
    Ftr = F.iloc[tr]
    Xtr, names = design_matrix(Ftr, mode)
    names = [re.sub(r'[^0-9A-Za-z_]', '_', n) for n in names]       # LightGBM-safe feature names
    ds = lgb.Dataset(Xtr, label=Ftr['sales'].to_numpy(), params={'max_bin': p['max_bin']},
                     feature_name=names if mode != 'native' else 'auto',
                     categorical_feature=CAT_COLS if mode == 'native' else 'auto', free_raw_data=True)
    ds.construct()
    del Xtr, Ftr
    bst = lgb.train(p, ds, num_boost_round=n_estimators)
    del ds
    Xte, _ = design_matrix(F.iloc[te], mode)
    return te, bst.predict(Xte, num_threads=num_threads).astype(np.float32), bst
