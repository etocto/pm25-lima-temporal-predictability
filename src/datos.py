"""Carga de datos, ingeniería de variables, esquemas de validación, modelos y métricas."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C


# ===================================================================== datos
def cargar():
    """Serie horaria en rejilla regular. NO se imputa: se analizan casos completos."""
    d = pd.read_csv(C.DATA, parse_dates=[C.COL_TIEMPO]).set_index(C.COL_TIEMPO)
    return d.asfreq('h')


def _calendario(idx):
    h, m, w = idx.hour.values, idx.month.values, idx.dayofweek.values
    return np.column_stack([
        np.sin(2*np.pi*h/24), np.cos(2*np.pi*h/24),
        np.sin(2*np.pi*m/12), np.cos(2*np.pi*m/12),
        np.sin(2*np.pi*w/7),  np.cos(2*np.pi*w/7)])


CAL = ['sin_h', 'cos_h', 'sin_m', 'cos_m', 'sin_w', 'cos_w']


def tarea_pronostico(d, est, h):
    """Objetivo y_{t+h}; predictores observados hasta t INCLUSIVE.

    Devuelve (X, y, t, seq, nombres, aux). `aux` alimenta los baselines:
      col 0 = y_t                              -> persistencia
      col 1 = y_{t+h-24*ceil(h/24)}            -> naive estacional diario
      col 2 = mes, col 3 = hora                -> climatología (ajustada en train)
    """
    s = d[est]
    X, nombres = [], []
    for L in C.RETARDOS:
        X.append(s.shift(L).values); nombres.append(f'lag{L}')
    for R in C.VENTANAS:
        X.append(s.rolling(R, min_periods=R).mean().values); nombres.append(f'rmean{R}')
        X.append(s.rolling(R, min_periods=R).std().values);  nombres.append(f'rstd{R}')
    X = np.column_stack(X + [_calendario(d.index)])
    nombres += CAL

    y = s.shift(-h).values
    m = 24 * int(np.ceil(h/24))
    aux = np.column_stack([s.values, s.shift(m - h).values,
                           d.index.month.values, d.index.hour.values])
    seq = np.column_stack([s.shift(L).values
                           for L in range(C.VENTANA_REC - 1, -1, -1)])

    ok = (~np.isnan(y) & ~np.isnan(X).any(axis=1)
          & ~np.isnan(seq).any(axis=1) & ~np.isnan(aux).any(axis=1))
    return X[ok], y[ok], d.index.values[ok], seq[ok], nombres, aux[ok]


def tarea_espacial(d, est):
    """Objetivo: estación `est` en t, desde las otras tres en t (sensor virtual)."""
    otras = [c for c in C.ESTACIONES if c != est]
    X = np.column_stack([d[o].values for o in otras] + [_calendario(d.index)])
    y = d[est].values
    ok = ~np.isnan(y) & ~np.isnan(X).any(axis=1)
    aux = np.column_stack([d.index.month.values, d.index.hour.values])
    return X[ok], y[ok], d.index.values[ok], None, otras + CAL, aux[ok]


# ==================================================== esquemas de validación
def holdout_aleatorio(n, t, k=5, semilla=C.SEMILLA):
    p = np.random.default_rng(semilla).permutation(n); c = int(n*0.72)
    return [(np.sort(p[:c]), np.sort(p[c:]))]


def kfold_aleatorio(n, t, k=5, semilla=C.SEMILLA):
    p = np.random.default_rng(semilla).permutation(n)
    f = np.array_split(p, k)
    return [(np.sort(np.concatenate([f[j] for j in range(k) if j != i])), np.sort(f[i]))
            for i in range(k)]


def blocked_cv(n, t, k=5, semilla=C.SEMILLA):
    f = np.array_split(np.arange(n), k)
    return [(np.concatenate([f[j] for j in range(k) if j != i]), f[i]) for i in range(k)]


def walk_forward(n, t, k=5, semilla=C.SEMILLA):
    """Origen móvil con ventana expansiva: sólo el pasado predice el futuro."""
    b = np.linspace(0, n, k+2).astype(int)
    out = []
    for i in range(1, k+1):
        tr, te = np.arange(0, b[i]), np.arange(b[i], b[i+1])
        if len(te) > 30 and len(tr) > 200:
            out.append((tr, te))
    return out


def loyo(n, t, k=5, semilla=C.SEMILLA):
    """Deja un año civil fuera."""
    anios = pd.DatetimeIndex(t).year.values
    out = []
    for a in np.unique(anios):
        te, tr = np.where(anios == a)[0], np.where(anios != a)[0]
        if len(te) > 30 and len(tr) > 200:
            out.append((tr, te))
    return out


def purged_kfold(n, t, k=5, semilla=C.SEMILLA):
    """Bloques contiguos con purga y embargo de C.EMBARGO horas a ambos lados."""
    f = np.array_split(np.arange(n), k); out = []
    for i in range(k):
        te = f[i]
        lo, hi = te[0] - C.EMBARGO, te[-1] + C.EMBARGO
        tr = np.concatenate([np.arange(0, max(0, lo)), np.arange(min(n, hi+1), n)])
        if len(te) > 30 and len(tr) > 200:
            out.append((tr, te))
    return out


ESQUEMAS = {
    'holdout_aleatorio': holdout_aleatorio,
    'kfold_aleatorio':   kfold_aleatorio,
    'blocked_cv':        blocked_cv,
    'purged_kfold':      purged_kfold,
    'loyo':              loyo,
    'walk_forward':      walk_forward,
}
ORDEN_ESQUEMAS = list(ESQUEMAS)


# ================================================================== modelos
def construir(nombre, semilla=C.SEMILLA):
    """Devuelve (estimador, requiere_estandarizacion)."""
    hp = C.HP
    if nombre == 'MLR':                      # regresión lineal múltiple
        return LinearRegression(), True
    if nombre == 'RF':
        return RandomForestRegressor(n_estimators=hp['rf_arboles'],
                                     min_samples_leaf=hp['rf_hoja_min'],
                                     random_state=semilla, n_jobs=C.N_JOBS), False
    if nombre == 'XGBoost':
        return xgb.XGBRegressor(n_estimators=hp['xgb_iter'],
                                learning_rate=hp['xgb_lr'],
                                max_depth=hp['xgb_prof'],
                                subsample=hp['xgb_submuestra'],
                                random_state=semilla, n_jobs=C.N_JOBS,
                                tree_method='hist', verbosity=0), False
    raise ValueError(f'modelo desconocido: {nombre}')


def ajustar_predecir(nombre, Xtr, ytr, Xte, semilla=C.SEMILLA):
    mdl, escalar = construir(nombre, semilla)
    if escalar:
        # El escalador se ajusta SOLO en train: ajustarlo sobre todo el
        # conjunto sería en sí mismo una forma de fuga.
        sx = StandardScaler().fit(Xtr)
        Xtr, Xte = sx.transform(Xtr), sx.transform(Xte)
    mdl.fit(Xtr, ytr)
    return mdl.predict(Xte)


# =============================================================== baselines
def baseline(nombre, aux_tr, y_tr, aux_te, tarea):
    if tarea == 'pronostico':
        if nombre == 'Persistencia':    return aux_te[:, 0]
        if nombre == 'NaiveEstacional': return aux_te[:, 1]
        if nombre != 'Climatologia':    raise ValueError(nombre)
        k_tr, k_te = aux_tr[:, 2]*100 + aux_tr[:, 3], aux_te[:, 2]*100 + aux_te[:, 3]
    else:
        if nombre != 'Climatologia':    raise ValueError(nombre)
        k_tr, k_te = aux_tr[:, 0]*100 + aux_tr[:, 1], aux_te[:, 0]*100 + aux_te[:, 1]
    tabla = pd.DataFrame({'k': k_tr, 'y': y_tr}).groupby('k')['y'].mean()
    return pd.Series(k_te).map(tabla).fillna(float(np.mean(y_tr))).values


_sec = C.BASELINES_SECUNDARIOS if C.INCLUIR_BASELINES_SECUNDARIOS else []
BASELINES = {'pronostico': ['Persistencia'] + _sec,
             'espacial':   ['Climatologia'] if C.INCLUIR_BASELINES_SECUNDARIOS else []}

# Orden de presentación: familias del manuscrito, luego los suplementarios.
ORDEN_MODELOS = C.ORDEN_MODELOS + [m for m in _sec if m not in C.ORDEN_MODELOS]


# ================================================================= métricas
def metricas(y, p):
    e = y - p
    ss = ((y - y.mean())**2).sum()
    return dict(rmse=float(np.sqrt((e**2).mean())),
                mae=float(np.abs(e).mean()),
                r2=float(1 - (e**2).sum()/ss) if ss > 0 else np.nan,
                n=int(len(y)))
