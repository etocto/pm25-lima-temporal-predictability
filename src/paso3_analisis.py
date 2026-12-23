"""PASO 3 — Agregación, optimismo, Friedman/Nemenyi, Diebold-Mariano y bootstrap.

Trabaja sobre los resultados del PASO 2. Es rápido (segundos a un par de
minutos) porque nunca reajusta modelos: reutiliza las predicciones guardadas.

    python src/paso3_analisis.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from datos import ORDEN_MODELOS, ORDEN_ESQUEMAS

pd.set_option('display.width', 260)
HON = C.ESQUEMA_HONESTO
ORDEN_E = [e for e in ORDEN_ESQUEMAS if e != HON] + [HON]

# Los siete modelos del manuscrito frente a las referencias suplementarias.
# Las tablas principales se calculan SOLO sobre los primeros: la climatología
# es un predictor deliberadamente pobre y su optimismo (del orden de 1.2 en R^2)
# domina medias y máximos, inflando el titular del artículo con una cifra que
# no proviene de ninguno de los modelos que el estudio compara.
PRINCIPALES = [m for m in C.ORDEN_MODELOS]
SUPLEMENTARIOS = [m for m in ORDEN_MODELOS if m not in PRINCIPALES]

# Valores críticos de Nemenyi (rango studentizado / sqrt(2)) para alfa = 0.05
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
       7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}

raw = pd.read_csv(C.RAW)
raw = raw[raw['n'] > 0]


# ------------------------------------------------------------ 1. agregación
def _w(g, col):
    return float(np.average(g[col], weights=g['n']))


agg = (raw.groupby(['tarea', 'estacion', 'horizonte', 'esquema', 'modelo'],
                   as_index=False)
          .apply(lambda g: pd.Series({'r2': _w(g, 'r2'), 'rmse': _w(g, 'rmse'),
                                      'mae': _w(g, 'mae'), 'n': g['n'].sum(),
                                      'folds': len(g)}), include_groups=False))
agg.to_csv(C.TAB / 'agregado.csv', index=False)


# --------------------------------------------------------- 2. optimismo (Ec. 1)
ref = (agg[agg.esquema == HON]
       .set_index(['tarea', 'estacion', 'horizonte', 'modelo'])[['r2', 'rmse']]
       .rename(columns={'r2': 'r2_hon', 'rmse': 'rmse_hon'}))
opt = agg.join(ref, on=['tarea', 'estacion', 'horizonte', 'modelo'])
opt['d_r2'] = opt['r2'] - opt['r2_hon']
opt['d_rmse_rel'] = (opt['rmse_hon'] - opt['rmse']) / opt['rmse_hon']
opt.to_csv(C.TAB / 'optimismo.csv', index=False)

print('='*96)
print('TABLA 1 — Optimismo en R^2 respecto al esquema honesto, por esquema y tarea')
print('  (solo los modelos del manuscrito; las referencias suplementarias van aparte)')
print('='*96)
t1 = (opt[(opt.esquema != HON) & opt.modelo.isin(PRINCIPALES)]
      .pivot_table(index='esquema', columns='tarea', values='d_r2',
                   aggfunc=['mean', 'median', 'max'])
      .reindex([e for e in ORDEN_E if e != HON]).round(3))
print(t1.to_string()); t1.to_csv(C.TAB / 't1_optimismo_por_esquema.csv')

sup = opt[(opt.esquema != HON) & opt.modelo.isin(SUPLEMENTARIOS)]
if not sup.empty:
    print('\nTABLA 1b — Idem, referencias suplementarias (material complementario)')
    t1b = (sup.pivot_table(index='esquema', columns='tarea', values='d_r2',
                           aggfunc=['mean', 'median', 'max'])
              .reindex([e for e in ORDEN_E if e != HON]).round(3))
    print(t1b.to_string()); t1b.to_csv(C.TAB / 't1b_optimismo_suplementarios.csv')


# ------------------------------------------- 2b. optimismo NETO de persistencia
# La persistencia no tiene parámetros que sobreajustar, así que el optimismo que
# exhibe no puede ser fuga: mide cuánto MÁS FÁCIL es un conjunto de prueba
# aleatorio que uno futuro. Restarlo aísla la parte del optimismo que sí es
# atribuible a que el modelo explota la contigüidad temporal.
base_pers = (opt[opt.modelo == 'Persistencia']
             .set_index(['tarea', 'estacion', 'horizonte', 'esquema'])['d_r2']
             .rename('d_r2_pers'))
opt = opt.join(base_pers, on=['tarea', 'estacion', 'horizonte', 'esquema'])
opt['d_r2_neto'] = opt['d_r2'] - opt['d_r2_pers']
opt.to_csv(C.TAB / 'optimismo.csv', index=False)

for tarea, etiq in [('pronostico', 'Tarea 1: pronóstico'),
                    ('espacial', 'Tarea 2: reconstrucción espacial')]:
    sub = opt[(opt.tarea == tarea) & (opt.esquema != HON)]
    if sub.empty:
        continue
    print(f'\nTABLA 2 — Optimismo medio por modelo · {etiq}')
    print('  (d_r2 crudo; ver TABLA 2b para el neto de la dificultad del conjunto)')
    t2 = (sub.pivot_table(index='modelo', columns='esquema', values='d_r2', aggfunc='mean')
             .reindex([m for m in ORDEN_MODELOS])
             .reindex(columns=[e for e in ORDEN_E if e != HON]).dropna(how='all').round(3))
    print(t2.to_string()); t2.to_csv(C.TAB / f't2_optimismo_modelo_{tarea}.csv')

    print(f'\nTABLA 2b — Optimismo NETO (descontada la persistencia) · {etiq}')
    t2b = (sub.pivot_table(index='modelo', columns='esquema', values='d_r2_neto',
                           aggfunc='mean')
              .reindex(ORDEN_MODELOS)
              .reindex(columns=[e for e in ORDEN_E if e != HON])
              .dropna(how='all').round(3))
    print(t2b.to_string()); t2b.to_csv(C.TAB / f't2b_optimismo_neto_{tarea}.csv')

    print(f'\nTABLA 3 — R^2 por modelo y esquema · {etiq}')
    t3 = (agg[agg.tarea == tarea]
          .pivot_table(index='modelo', columns='esquema', values='r2', aggfunc='mean')
          .reindex(ORDEN_MODELOS).reindex(columns=ORDEN_E).dropna(how='all').round(3))
    print(t3.to_string()); t3.to_csv(C.TAB / f't3_r2_modelo_esquema_{tarea}.csv')

print('\nTABLA 3b — R^2 por modelo y horizonte bajo el esquema honesto (Tarea 1)')
t3b = (agg[(agg.tarea == 'pronostico') & (agg.esquema == HON)]
       .pivot_table(index='modelo', columns='horizonte', values='r2', aggfunc='mean')
       .reindex(ORDEN_MODELOS).dropna(how='all').round(3))
print(t3b.to_string()); t3b.to_csv(C.TAB / 't3b_r2_horizonte.csv')


# --------------------------------------------------- 3. Friedman + Nemenyi
def friedman(sub, label):
    piv = sub.pivot_table(index=['estacion', 'horizonte'], columns='modelo', values='r2')
    piv = piv[[m for m in ORDEN_MODELOS if m in piv.columns]].dropna()
    if len(piv) < 3 or piv.shape[1] < 3:
        return None
    N, k = piv.shape
    chi2, p = stats.friedmanchisquare(*[piv[c].values for c in piv.columns])
    cd = Q05[min(k, 10)] * np.sqrt(k*(k+1)/(6*N))
    return dict(esquema=label, N=N, k=k, chi2=round(float(chi2), 1), p=float(p),
                CD=round(float(cd), 2), rangos=piv.rank(axis=1, ascending=False).mean())


print('\n' + '='*96)
print('TABLA 4 — Rango medio de cada modelo BAJO CADA ESQUEMA (1 = mejor)')
print('='*96)
rangos, fried = {}, []
for e in ORDEN_E:
    r = friedman(agg[(agg.tarea == 'pronostico') & (agg.esquema == e)], e)
    if r is None:
        continue
    rangos[e] = r.pop('rangos')
    fried.append(r)
if rangos:
    rk = pd.DataFrame(rangos).reindex(ORDEN_MODELOS).dropna(how='all').round(2)
    print(rk.to_string())
    fr = pd.DataFrame(fried)
    print('\n' + fr.to_string(index=False))
    rk.to_csv(C.TAB / 't4_rangos.csv'); fr.to_csv(C.TAB / 't4_friedman.csv', index=False)

    print('\nTABLA 5 — Concordancia del ordenamiento con el esquema honesto')
    filas = []
    for e in rk.columns:
        if e == HON:
            continue
        a, b = rk[e].dropna(), rk[HON].dropna()
        idx = a.index.intersection(b.index)
        if len(idx) < 3:
            continue
        rho, prho = stats.spearmanr(a[idx], b[idx])
        tau, _ = stats.kendalltau(a[idx], b[idx])
        filas.append(dict(esquema=e, spearman=round(float(rho), 3),
                          p=round(float(prho), 4), kendall=round(float(tau), 3),
                          mejor_segun_esquema=a[idx].idxmin(),
                          mejor_segun_honesto=b[idx].idxmin(),
                          coincide=a[idx].idxmin() == b[idx].idxmin()))
    t5 = pd.DataFrame(filas)
    print(t5.to_string(index=False)); t5.to_csv(C.TAB / 't5_concordancia.csv', index=False)
else:
    print('(insuficientes combinaciones estación x horizonte; usa un perfil mayor)')


# ---------------------------------------------------- 4. Diebold-Mariano
def dm(y, p1, p2, h=1):
    """DM con corrección de muestras pequeñas (Harvey-Leybourne-Newbold).

    d>0 y p<alfa  =>  p1 es PEOR que p2.
    """
    dif = (y - p1)**2 - (y - p2)**2
    T = len(dif); m = dif.mean()
    s = np.mean((dif - m)**2)
    for lag in range(1, int(h)):
        s += 2*(1 - lag/h)*np.mean((dif[lag:] - m)*(dif[:-lag] - m))
    if s <= 0:
        return np.nan, np.nan
    est = m / np.sqrt(s/T) * np.sqrt((T + 1 - 2*h + h*(h-1)/T) / T)
    return float(est), float(2*(1 - stats.t.cdf(abs(est), T-1)))


def cargar_pred(tarea, est, h, esq, mod):
    """Devuelve (y, pred, clave) con clave = pliegue*10^7 + posición."""
    pre = f'{tarea}_{est}_{h}_{esq}_{mod}_'
    fs = [f for f in C.PRED.iterdir()
          if f.name.startswith(pre) and f.name[len(pre):-4].isdigit()]
    if not fs:
        return None
    fs.sort(key=lambda f: int(f.name[len(pre):-4]))
    ys, ps, ks = [], [], []
    for f in fs:
        a = np.load(f)
        fold = int(f.name[len(pre):-4])
        ys.append(a[:, 0]); ps.append(a[:, 1])
        if a.shape[1] < 3:
            raise ValueError(f'{f.name} sin columna de marca temporal; '
                             'vuelve a correr el PASO 2 con --reiniciar')
        ks.append(a[:, 2])
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(ks)


print('\n' + '='*96)
print('TABLA 6 — Diebold-Mariano bajo el esquema honesto: modelo vs. persistencia')
print('='*96)
filas = []
for (est, h), _ in agg[agg.tarea == 'pronostico'].groupby(['estacion', 'horizonte']):
    base = cargar_pred('pronostico', est, h, HON, 'Persistencia')
    if base is None:
        continue
    yb, pb, kb = base
    for m in [x for x in ORDEN_MODELOS if x not in ('Persistencia', 'NaiveEstacional')]:
        Pm = cargar_pred('pronostico', est, h, HON, m)
        if Pm is None:
            continue
        ym, pm, km = Pm
        com, ib, im_ = np.intersect1d(kb, km, return_indices=True)
        if len(com) < 50:
            continue
        e, p = dm(yb[ib], pm[im_], pb[ib], h=h)
        filas.append(dict(estacion=est, horizonte=h, modelo=m,
                          DM=round(e, 2) if e == e else np.nan, p=p))
if filas:
    dmdf = pd.DataFrame(filas)
    try:
        from statsmodels.stats.multitest import multipletests
        dmdf['p_BH'] = multipletests(dmdf['p'].fillna(1), method='fdr_bh')[1]
    except ImportError:
        dmdf['p_BH'] = dmdf['p']
    dmdf['veredicto'] = np.where(dmdf.p_BH >= C.ALFA, 'sin diferencia',
                        np.where(dmdf.DM > 0, 'peor que persistencia',
                                 'mejor que persistencia'))
    print(dmdf.pivot_table(index=['estacion', 'horizonte'], columns='modelo',
                           values='DM').round(2).to_string())
    print('\nVeredictos tras corrección de Benjamini-Hochberg:')
    print(dmdf.groupby(['modelo', 'veredicto']).size().unstack(fill_value=0).to_string())
    dmdf.to_csv(C.TAB / 't6_diebold_mariano.csv', index=False)


# ------------------------------------------- 5. bootstrap de bloques móviles
def boot_r2(y, p, B=C.BOOT_B, L=C.BOOT_L, semilla=C.SEMILLA):
    rng = np.random.default_rng(semilla)
    n = len(y); nb = int(np.ceil(n/L))
    ini = rng.integers(0, max(1, n-L), size=(B, nb))
    out = np.empty(B)
    for b in range(B):
        idx = np.concatenate([np.arange(s, min(s+L, n)) for s in ini[b]])[:n]
        yy, pp = y[idx], p[idx]
        ss = ((yy-yy.mean())**2).sum()
        out[b] = 1 - ((yy-pp)**2).sum()/ss if ss > 0 else np.nan
    return np.nanpercentile(out, [2.5, 97.5])


print('\n' + '='*96)
print(f'TABLA 7 — Bootstrap de bloques (L={C.BOOT_L} h, B={C.BOOT_B}): IC 95% del R^2')
print('  configuraciones con mayor optimismo observado')
print('='*96)
top = (opt[opt.esquema.isin(['kfold_aleatorio', 'holdout_aleatorio'])
           & opt.d_r2.notna() & opt.modelo.isin(PRINCIPALES)]
       .sort_values('d_r2', ascending=False).head(5))
filas = []
for _, r in top.iterrows():
    for e in [r.esquema, HON]:
        P = cargar_pred(r.tarea, r.estacion, int(r.horizonte), e, r.modelo)
        if P is None:
            continue
        y, p = P[0], P[1]
        lo, hi = boot_r2(y, p)
        filas.append(dict(tarea=r.tarea, estacion=r.estacion, h=int(r.horizonte),
                          modelo=r.modelo, esquema=e,
                          r2=round(float(1-((y-p)**2).sum()/((y-y.mean())**2).sum()), 3),
                          ic95=f'[{lo:.3f}, {hi:.3f}]'))
if filas:
    t7 = pd.DataFrame(filas)
    print(t7.to_string(index=False)); t7.to_csv(C.TAB / 't7_bootstrap.csv', index=False)

print(f'\nTablas escritas en {C.TAB}')
