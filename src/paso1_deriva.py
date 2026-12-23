"""PASO 1 — Cuantificación de la deriva temporal (H3).

No depende de la grilla experimental: corre en segundos y produce las tablas
de deriva y los insumos de la Figura 4.

    python src/paso1_deriva.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from datos import cargar

d = cargar()
ANIOS = sorted(pd.DatetimeIndex(d.index).year.unique())
BASE_ANIO = ANIOS[0]


def psi(base, actual, bins=10):
    """Population Stability Index sobre deciles del año de referencia."""
    q = np.quantile(base, np.linspace(0, 1, bins+1))
    q[0], q[-1] = -np.inf, np.inf
    b = np.clip(np.histogram(base, q)[0] / len(base), 1e-6, None)
    a = np.clip(np.histogram(actual, q)[0] / len(actual), 1e-6, None)
    return float(((a - b) * np.log(a / b)).sum())


# ---------------------------------------------- 1. Kolmogorov-Smirnov anual
filas = []
for est in C.ESTACIONES:
    s = d[est]
    for i in range(len(ANIOS)-1):
        a = s[s.index.year == ANIOS[i]].dropna().values
        b = s[s.index.year == ANIOS[i+1]].dropna().values
        if len(a) < 100 or len(b) < 100:
            continue
        D, p = stats.ks_2samp(a, b)
        filas.append(dict(estacion=est, comparacion=f'{ANIOS[i]} vs {ANIOS[i+1]}',
                          D=round(D, 3), p=p, media_a=round(a.mean(), 1),
                          media_b=round(b.mean(), 1),
                          delta_media=round(b.mean()-a.mean(), 1)))
ks = pd.DataFrame(filas)
ks.to_csv(C.TAB / 'deriva_ks.csv', index=False)
print('=== Kolmogorov-Smirnov entre años consecutivos ===')
print(ks.to_string(index=False))

# ------------------------------------------------------------------ 2. PSI
filas = []
for est in C.ESTACIONES:
    s = d[est]
    base = s[s.index.year == BASE_ANIO].dropna().values
    for a in ANIOS[1:]:
        cur = s[s.index.year == a].dropna().values
        if len(cur) < 100:
            continue
        filas.append(dict(estacion=est, anio=a, PSI=round(psi(base, cur), 3)))
psi_df = pd.DataFrame(filas).pivot(index='estacion', columns='anio', values='PSI')
psi_df.to_csv(C.TAB / 'deriva_psi.csv')
print(f'\n=== PSI respecto a {BASE_ANIO}  (>0.10 moderado, >0.25 severo) ===')
print(psi_df.to_string())

# ------------------------------------- 3. deriva de la estructura de dependencia
filas = []
for est in C.ESTACIONES:
    otras = [c for c in C.ESTACIONES if c != est]
    for a in ANIOS:
        g = d[d.index.year == a]
        gg = g[[est]+otras].dropna()
        filas.append(dict(estacion=est, anio=a,
                          media=round(g[est].mean(), 1), sd=round(g[est].std(), 1),
                          r_vecinas=round(gg[est].corr(gg[otras].mean(axis=1)), 3)
                          if len(gg) > 100 else np.nan,
                          acf1=round(g[est].autocorr(1), 3)))
dep = pd.DataFrame(filas)
dep.to_csv(C.TAB / 'deriva_dependencia.csv', index=False)
print('\n=== Estructura de dependencia por año ===')
print(dep.to_string(index=False))

# --------------------------- 4. inestabilidad de los coeficientes del modelo
filas = []
for est in C.ESTACIONES:
    otras = [c for c in C.ESTACIONES if c != est]
    for a in ANIOS:
        g = d[d.index.year == a][[est]+otras].dropna()
        if len(g) < 500:
            continue
        m = LinearRegression().fit(g[otras], g[est])
        filas.append(dict(estacion=est, anio=a, n=len(g),
                          intercepto=round(float(m.intercept_), 2),
                          **{f'b_{c}': round(float(v), 3) for c, v in zip(otras, m.coef_)}))
co = pd.DataFrame(filas)
co.to_csv(C.TAB / 'deriva_coeficientes.csv', index=False)
print('\n=== Coeficientes de la regresión espacial reajustados por año ===')
print(co.to_string(index=False))

print(f'\nTablas escritas en {C.TAB}')
