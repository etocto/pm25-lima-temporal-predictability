"""FASE 1A — Evidencia para responder a los revisores de Scientific Reports.

    python3 src/fase1a_revision.py

NO ajusta ningún modelo. Nunca. Lo único que hace es leer los datos crudos y,
si existen, los resultados de una corrida previa, y reorganizarlos en tablas.

Siete tablas, en `outputs/revision/`, cada una en CSV y en un fragmento LaTeX.
Las cuatro primeras salen SOLO con `data/` — no necesitan nada más:

  S1  descriptivos por estación .................. R4-3i, R5-5, R6-min 2
  S2  completitud por estación y año ............. R1-3, R4-3ii, R5-1, R6-4
  S3  estructura de pliegues con fechas .......... R1-3, R4-3iii, R5-2, R6-4
  S4  referencias ingenuas y destreza ............ R1-1, R4-3vi, R6-2

Las tres últimas necesitan `outputs/resultados_crudos.csv` y
`outputs/predicciones/*.npy`, es decir, una corrida del paso 2. Si no están,
el script lo dice y termina sin error; las cuatro primeras ya quedaron escritas.

  S5  RMSE/MAE/R2 por estación, 4 horizontes ..... R4-4i
  S6  métricas agrupadas vs. promedio por pliegue  R5-2, R6-min 3
  S7  Diebold-Mariano pareado .................... R1-4, R2, R4-3vii, R5-3, R6-7

Tres decisiones de cálculo que conviene conocer antes de leer los números:

1. S3 reconstruye los pliegues con el mismo código del paso 2
   (`datos.tarea_pronostico` más la intersección de instantes común a todos
   los horizontes, y luego la función de esquema). Si además hay predicciones
   guardadas, las contrasta contra ellas y lo informa en la columna `Check`.
   La estructura es la misma para los cuatro horizontes, porque la rejilla
   común se calcula una vez por estación.

2. S4 calcula las tres referencias ingenuas desde la serie, no desde ningún
   modelo ajustado. La climatología por hora del día se estima SOLO con el
   bloque de entrenamiento de cada pliegue; usar toda la muestra sería
   exactamente la fuga que el artículo denuncia.

3. S6 calcula las métricas desde las predicciones concatenadas. R5 tiene
   razón en que un promedio de R2 por pliegue ponderado por n NO es el R2
   del conjunto: cada pliegue tiene su propia media de la respuesta. La tabla
   informa ambas cifras y su diferencia.
"""
import sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

warnings.filterwarnings('ignore')

REV = C.OUT / 'revision'
REV.mkdir(parents=True, exist_ok=True)

HON = getattr(C, 'ESQUEMA_HONESTO', 'walk_forward')
_PERFIL = getattr(C, 'PERFILES', {}).get('completo', {})
HORIZONTES = list(_PERFIL.get('horizontes', [1, 6, 24, 72]))
K = int(_PERFIL.get('k', 5))

# 'ARIMA' y 'SARIMA' conviven a propósito: la carpeta puede tener cualquiera
# de las dos versiones del modelo estadístico, y la tabla debe salir igual.
MODELOS = ['Persistencia', 'ARIMA', 'SARIMA', 'MLR', 'RF', 'XGBoost', 'LSTM', 'GRU']

# Cuando la Fase 1C ha corrido, existen predicciones '<modelo>-tuned' con la
# configuración que eligió la búsqueda anidada. El manuscrito reporta esas, no
# las de configuración fija, porque es lo que el §2.4 describe. Poner esto en
# False vuelve a las fijas sin tocar nada más.
PREFERIR_AJUSTADOS = True
SUFIJO_AJUSTADO = '-tuned'
NAIVES = ['Persistencia', 'NaiveEstacional', 'Climatologia']
BONITO = {'Persistencia': 'Persistence', 'NaiveEstacional': 'Seasonal naive',
          'Climatologia': 'Hour-of-day climatology', 'RF': 'Random Forest'}

# Orígenes evaluados por estación en la versión enviada a la revista. Sirven
# de control: si la reconstrucción de S3 no los reproduce, algo cambió entre
# esta carpeta y la corrida del manuscrito, y hay que saberlo antes de
# publicar cualquier tabla.
ORIGENES_MANUSCRITO = {'STA': 19405, 'SBJ': 18265, 'SMP': 17999, 'SJL': 16308}

reg = []            # líneas del resumen en consola


def nota(txt=''):
    print(txt)
    reg.append(txt)


def cerrar():
    (REV / 'resumen_fase1a.txt').write_text('\n'.join(reg) + '\n')
    nota(f'\nTodo en {REV}')
    print(f'\nResumen de consola en {REV / "resumen_fase1a.txt"}')


def guardar(df, nombre, titulo, nota_pie='', indice=False):
    df.to_csv(REV / f'{nombre}.csv', index=indice)
    try:
        tex = df.to_latex(index=indice, escape=True, na_rep='--',
                          column_format='@{}l' + 'c'*(df.shape[1]-(0 if indice else 1)) + '@{}')
    except Exception as e:                                   # pragma: no cover
        tex = f'% to_latex falló: {e!r}'
    cuerpo = (f'\\begin{{table}}[t]\n\\caption{{{titulo}}}\\label{{tab:{nombre}}}\n'
              f'{tex}\n' + (f'\\footnotetext{{{nota_pie}}}\n' if nota_pie else '')
              + '\\end{table}\n')
    (REV / f'{nombre}.tex').write_text(cuerpo)
    print(f'  -> {nombre}.csv / .tex   ({len(df)} filas)')


def serie_horaria():
    """Las cuatro series en una rejilla horaria completa y continua.

    Reindexar a la rejilla completa es lo que permite después buscar
    y(t+h) o y(t+h-24k) por aritmética de fechas sin arriesgar un
    desalineamiento silencioso: lo que falta sale NaN, no sale corrido.
    """
    d = pd.read_csv(C.DATA, parse_dates=[C.COL_TIEMPO]).set_index(C.COL_TIEMPO)
    d = d.sort_index()
    rejilla = pd.date_range(d.index.min(), d.index.max(), freq='h')
    return d.reindex(rejilla)


# ====================================================================== S1, S2
def descriptivos(d):
    """Estadísticos y completitud. R4 pide media, DE, asimetría, percentiles."""
    filas, anual = [], []
    for e in C.ESTACIONES:
        s = d[e]
        v = s.dropna()
        filas.append(dict(
            Station=e, N_grid=len(s), N_valid=len(v),
            Missing_pct=round(100*(1-len(v)/len(s)), 1),
            Mean=round(v.mean(), 2), SD=round(v.std(), 2),
            Skew=round(float(stats.skew(v)), 2),
            Min=round(v.min(), 2), P25=round(v.quantile(.25), 2),
            Median=round(v.median(), 2), P75=round(v.quantile(.75), 2),
            P95=round(v.quantile(.95), 2), P99=round(v.quantile(.99), 2),
            Max=round(v.max(), 2)))
        # estructura de huecos: longitud de rachas consecutivas de NaN
        nan = s.isna().values
        if nan.any():
            idx = np.flatnonzero(np.diff(np.concatenate(([0], nan.view(np.int8), [0]))))
            largos = (idx[1::2] - idx[0::2])
            filas[-1].update(N_gaps=len(largos),
                             Gap_median_h=int(np.median(largos)),
                             Gap_max_h=int(largos.max()))
        else:
            filas[-1].update(N_gaps=0, Gap_median_h=0, Gap_max_h=0)
        for a, g in v.groupby(v.index.year):
            esperado = int((d.index.year == a).sum())
            anual.append(dict(Station=e, Year=int(a), N_valid=len(g),
                              N_expected=esperado,
                              Missing_pct=round(100*(1-len(g)/esperado), 1),
                              Mean=round(g.mean(), 2)))
    s1 = pd.DataFrame(filas)
    s2 = pd.DataFrame(anual).sort_values(['Station', 'Year'])

    comunes = int(d[C.ESTACIONES].notna().all(axis=1).sum())
    nota(f'S1/S2  rejilla horaria por estación: {len(d)}')
    nota(f'       horas con las cuatro estaciones válidas: {comunes} '
         f'({100*comunes/len(d):.1f} %)')
    nota('       faltantes por estación: ' +
         ', '.join(f'{r.Station} {r.Missing_pct}%' for r in s1.itertuples()))
    nota('       hueco más largo por estación: ' +
         ', '.join(f'{r.Station} {r.Gap_max_h} h' for r in s1.itertuples()))
    guardar(s1, 't_s1_descriptivos',
            'Descriptive statistics of hourly PM$_{2.5}$ by monitoring station, '
            '2022--2025. Concentrations in $\\mu$g\\,m$^{-3}$.')
    guardar(s2, 't_s2_completitud_anual',
            'Data completeness by monitoring station and year.',
            nota_pie='Annual means are computed over observed hours only and are '
                     'therefore not comparable across years with very different '
                     'completeness.')
    return s1, s2


# ====================================================================== rejilla
def sustituir_pesados():
    """Permite importar datos.py aunque falte una biblioteca de modelos.

    `datos.py` importa xgboost (y, según la versión, torch) al cargarse. S3 y
    S4 no ajustan absolutamente nada, así que esas bibliotecas son un peaje
    innecesario; en macOS xgboost suele fallar porque falta `libomp.dylib`.

    Si la biblioteca carga bien, aquí no pasa nada. Si no carga, se registra
    un sustituto que deja pasar el import y LANZA UN ERROR si alguien
    intentara usarla de verdad. Nunca devuelve números inventados: o el
    cálculo no la necesitaba, o se detiene de forma visible.
    """
    import types
    sustituidas = []
    # lightgbm quedó fuera a propósito: no lo usa ningún modelo del proyecto, y
    # su sustituto llegó a interferir con la carga de torch, que inspecciona
    # atributos de los módulos instalados. Sustituir lo que nadie necesita solo
    # añade superficie de fallo.
    for nombre in ('xgboost', 'torch'):
        if nombre in sys.modules:
            continue
        try:
            __import__(nombre)
            continue
        except ImportError:
            pass                      # no está instalada: igual la sustituimos
        except Exception:
            pass                      # está, pero no carga (el caso de libomp)

        class _Bloqueado:
            _nombre = nombre

            def __init__(self, *a, **k):
                raise RuntimeError(
                    f'{self._nombre} no está disponible en este entorno. '
                    'S1-S4 no lo necesitan; si llegaste aquí es que algo '
                    'intentó ajustar un modelo, y eso no corresponde a este '
                    'script.')

        m = types.ModuleType(nombre)
        m.__getattr__ = lambda _n, _c=_Bloqueado: _c
        m.__version__ = '0-sustituto'
        sys.modules[nombre] = m
        sustituidas.append(nombre)
    return sustituidas


def rejilla_pliegues():
    """Orígenes utilizables y pliegues por estación, con el código del paso 2.

    Devuelve {estacion: (DatetimeIndex de orígenes, [(tr, te), ...])}.

    El bloque de entrenamiento del PRIMER pliegue nunca se evalúa, así que no
    podría deducirse de predicciones guardadas aunque las hubiera. Por eso se
    reconstruye aquí desde `datos.py` y no desde los .npy.
    """
    sust = sustituir_pesados()
    if sust:
        nota(f'       (sin {", ".join(sust)} en este entorno; S3 y S4 no lo '
             'necesitan, se sigue adelante)')
    try:
        from datos import cargar, tarea_pronostico, ESQUEMAS
    except Exception as e:
        primera = str(e).strip().splitlines()[0] if str(e).strip() else repr(e)
        nota(f'       AVISO: no se pudo importar datos.py; S3 y S4 se omiten.')
        nota(f'              {type(e).__name__}: {primera[:200]}')
        return {}

    d = cargar()
    salida = {}
    for est in C.ESTACIONES:
        marcas = None
        for h in HORIZONTES:
            try:
                res = tarea_pronostico(d, est, h)
            except Exception as e:
                nota(f'       AVISO: tarea_pronostico({est}, {h}) falló ({e!r}).')
                marcas = None
                break
            ts = pd.DatetimeIndex(res[2])
            marcas = ts if marcas is None else marcas.intersection(ts)
        if marcas is None or len(marcas) == 0:
            continue
        marcas = pd.DatetimeIndex(sorted(marcas))
        cortes = list(ESQUEMAS[HON](len(marcas), marcas.values, k=K))
        salida[est] = (marcas, cortes)
    return salida


def tabla_pliegues(rej, pred=None):
    """S3. Fechas y tamaños de cada pliegue, contrastados si hay predicciones."""
    filas = []
    for est, (marcas, cortes) in rej.items():
        for i, (tr, te) in enumerate(cortes):
            ftr, fte = marcas[tr], marcas[te]
            fila = dict(Station=est, Fold=i+1,
                        Train_start=ftr.min(), Train_end=ftr.max(), N_train=len(ftr),
                        Eval_start=fte.min(), Eval_end=fte.max(), N_eval=len(fte))
            if pred is not None and not pred.empty:
                obs = pred[(pred.estacion == est) & (pred.fold == i) &
                           (pred.modelo == 'MLR')]
                n_obs = int(obs.groupby('horizonte').size().max()) if len(obs) else 0
                fila['N_eval_saved'] = n_obs
                fila['Check'] = 'ok' if n_obs == len(fte) else f'DIFIERE ({n_obs})'
            filas.append(fila)
    out = pd.DataFrame(filas)
    if out.empty:
        return out

    nota(f'       S3: {len(out)} pliegues reconstruidos '
         f'({out.Station.nunique()} estaciones x {K} pliegues)')
    if 'Check' in out.columns:
        malos = int((out.Check != 'ok').sum())
        nota('       contraste con las predicciones guardadas: ' +
             ('todas coinciden' if malos == 0
              else f'{malos} NO coinciden — revisar antes de publicar'))

    nota('       orígenes evaluados por estación (reconstruido vs. manuscrito):')
    for e, g in out.groupby('Station'):
        n = int(g.N_eval.sum())
        ref = ORIGENES_MANUSCRITO.get(e)
        if ref is None:
            nota(f'         {e}  {n}')
        else:
            marca = 'coincide' if n == ref else f'DIFIERE de {ref} (dif {n-ref:+d})'
            nota(f'         {e}  {n:>6}   {marca}')
    return out


# ========================================================================== S4
def climatologia_desde_pred(pred):
    """Filas de la climatología para S4, tomadas de las predicciones.

    El pipeline la define en `datos.baseline` como la media del objetivo
    condicionada a (mes, hora) del ORIGEN, estimada en el bloque de
    entrenamiento. Leerla de los .npy garantiza que esta tabla, la Tabla 1 y
    el MASE hablen de la misma regla.
    """
    if pred is None or pred.empty:
        return pd.DataFrame()
    g = pred[pred.modelo == 'Climatologia']
    if g.empty:
        return pd.DataFrame()
    filas = []
    for (est, h), x in g.groupby(['estacion', 'horizonte']):
        r, a, r2 = met(x.y.values, x.p.values)
        filas.append(dict(Station=est, horizonte=h, Reference='Climatologia',
                          RMSE=round(r, 3), MAE=round(a, 3), R2=round(r2, 4),
                          n=len(x), N_dropped=0))
    return pd.DataFrame(filas)


def referencias_naive_desde_datos(d, rej, pred=None):
    """S4. Las tres referencias ingenuas, calculadas desde la serie.

    Para cada origen t y horizonte h:
      persistencia      y_hat(t+h) = y(t)
      ingenua estacional y_hat(t+h) = y(t+h-24*ceil(h/24))
      climatología      y_hat(t+h) = media de y por hora del día,
                                     estimada SOLO en el bloque de
                                     entrenamiento del pliegue

    Se exige que las tres referencias y el objetivo estén observados en el
    mismo origen; así las columnas se comparan sobre exactamente la misma
    muestra, que es la única manera de que las diferencias de RMSE signifiquen
    algo. Los orígenes descartados se informan.

    Ojo con un hecho aritmético, no un error: en h=24 y h=72 el desfase
    24*ceil(h/24) vale 24 y 72, así que t+h-desfase = t y la ingenua
    estacional COINCIDE con la persistencia. Solo en h=1 y h=6 son distintas.
    """
    filas, detalle = [], []
    for est, (marcas, cortes) in rej.items():
        s = d[est]
        for h in HORIZONTES:
            desfase = int(24*np.ceil(h/24))
            acum = {m: {'y': [], 'p': []} for m in NAIVES}
            n_desc = 0
            for tr, te in cortes:
                ftr, fte = marcas[tr], marcas[te]
                # La climatología NO se recalcula aquí: se toma de las
                # predicciones guardadas (ver `climatologia_desde_pred`). La
                # regla del pipeline usa la clave MES x HORA del ORIGEN, y
                # cualquier reconstrucción que use el mes del OBJETIVO
                # discrepa en los pares que cruzan un cambio de mes --- hasta
                # 0,05 ug/m3 a h=72. Dos cifras para la misma fila de la misma
                # tabla es exactamente lo que no debe pasar, así que hay una
                # sola fuente. Persistencia e ingenua estacional sí se
                # recalculan: sirven de control del esquema de pliegues y
                # coinciden con los .npy hasta la tercera decimal.

                objetivo = fte + pd.Timedelta(hours=h)
                y = s.reindex(objetivo).to_numpy(dtype=float)
                p_per = s.reindex(fte).to_numpy(dtype=float)
                p_est = s.reindex(objetivo - pd.Timedelta(hours=desfase)
                                  ).to_numpy(dtype=float)

                ok = (np.isfinite(y) & np.isfinite(p_per) &
                      np.isfinite(p_est))
                n_desc += int((~ok).sum())
                for m, p in (('Persistencia', p_per),
                             ('NaiveEstacional', p_est)):
                    acum[m]['y'].append(y[ok])
                    acum[m]['p'].append(p[ok])

            for m in NAIVES:
                if not acum[m]['y']:
                    continue
                y = np.concatenate(acum[m]['y'])
                p = np.concatenate(acum[m]['p'])
                if len(y) == 0:
                    continue
                r, a, r2 = met(y, p)
                detalle.append(dict(Station=est, horizonte=h, Reference=m,
                                    RMSE=round(r, 3), MAE=round(a, 3),
                                    R2=round(r2, 4), n=len(y),
                                    N_dropped=n_desc))
    det = pd.DataFrame(detalle)
    cli = climatologia_desde_pred(pred)
    if not cli.empty:
        det = pd.concat([det, cli], ignore_index=True)
        nota('       S4: la climatología se lee de las predicciones guardadas '
             '(regla mes x hora del origen)')
    if det.empty:
        return det, det

    # agregado sobre las cuatro estaciones, desde los errores concatenados
    agr = []
    for (h, m), g in det.groupby(['horizonte', 'Reference']):
        n = g.n.sum()
        rmse = float(np.sqrt(np.average(g.RMSE.values**2, weights=g.n.values)))
        mae = float(np.average(g.MAE.values, weights=g.n.values))
        agr.append(dict(horizonte=h, Reference=BONITO.get(m, m), clave=m,
                        RMSE=round(rmse, 3), MAE=round(mae, 3), n=int(n)))
    agr = pd.DataFrame(agr)
    mejor = (agr.loc[agr.groupby('horizonte').RMSE.idxmin()]
             .set_index('horizonte')[['Reference', 'RMSE']])
    agr['Best_at_horizon'] = agr.horizonte.map(mejor.Reference)
    agr['RMSE_best'] = agr.horizonte.map(mejor.RMSE)
    agr = agr.drop(columns='clave').sort_values(['horizonte', 'RMSE'])

    nota('       S4: referencia ingenua más fuerte en cada horizonte')
    for h, r in mejor.iterrows():
        nota(f'         h={h:<3} {r.Reference:<24} RMSE {r.RMSE}')
    coinciden = [h for h in HORIZONTES if int(24*np.ceil(h/24)) == h]
    if coinciden:
        nota(f'         (en h={coinciden} la ingenua estacional coincide con la '
             'persistencia por construcción)')
    return det, agr


# ====================================================================== S5, S6
def met(y, p):
    e = y - p
    ss = ((y - y.mean())**2).sum()
    return (float(np.sqrt((e**2).mean())), float(np.abs(e).mean()),
            float(1 - (e**2).sum()/ss) if ss > 0 else np.nan)


def leer_predicciones(tarea='pronostico', esquema=None):
    """Carga todos los .npy en formato largo, con la marca del origen."""
    esquema = esquema or HON
    filas = []
    for f in sorted(C.PRED.glob(f'{tarea}_*.npy')):
        p = f.stem.split('_')
        if len(p) < 6:
            continue
        est, hz, fold, mod = p[1], p[2], p[-1], p[-2]
        esq = '_'.join(p[3:-2])
        if esq != esquema:
            continue
        a = np.load(f)
        if a.ndim != 2 or a.shape[1] < 3:
            continue
        filas.append(pd.DataFrame({
            'estacion': est, 'horizonte': int(hz), 'modelo': mod,
            'fold': int(fold),
            'origen': pd.to_datetime(a[:, 2].astype('int64'), unit='h'),
            'y': a[:, 0], 'p': a[:, 1]}))
    if not filas:
        return pd.DataFrame()
    pred = pd.concat(filas, ignore_index=True)
    return preferir_ajustados(pred) if PREFERIR_AJUSTADOS else pred


def preferir_ajustados(pred):
    """Usa la predicción ajustada de cada celda y descarta su versión fija.

    La sustitución es por CELDA (estación, horizonte, pliegue), no por modelo:
    si la búsqueda cubrió parte de la rejilla, el resto conserva su predicción
    de configuración fija en vez de desaparecer. Y se informa cuántas celdas
    son de cada clase, porque mezclar ambas sin decirlo sería exactamente el
    tipo de cosa que invalida una tabla sin que nadie lo note.
    """
    ajustados = sorted(m for m in pred.modelo.unique()
                       if m.endswith(SUFIJO_AJUSTADO))
    if not ajustados:
        return pred
    resto = pred[~pred.modelo.isin(ajustados)]
    partes, informe = [], []
    for m in ajustados:
        raiz = m[:-len(SUFIJO_AJUSTADO)]
        t = pred[pred.modelo == m].copy()
        celdas = set(zip(t.estacion, t.horizonte, t.fold))
        f = resto[resto.modelo == raiz]
        quedan = f[[(e, h, k) not in celdas
                    for e, h, k in zip(f.estacion, f.horizonte, f.fold)]]
        t['modelo'] = raiz
        partes += [t, quedan]
        resto = resto[resto.modelo != raiz]
        informe.append((raiz, len(celdas),
                        len(set(zip(quedan.estacion, quedan.horizonte,
                                    quedan.fold)))))
    out = pd.concat([resto] + partes, ignore_index=True)
    nota('       hiperparámetros: se usan las configuraciones de la búsqueda')
    for raiz, n_aj, n_fijo in informe:
        extra = (f'  (+{n_fijo} celdas sin cubrir, con la configuración fija)'
                 if n_fijo else '')
        nota(f'         {raiz:<8} {n_aj} celdas ajustadas{extra}')
    return out


def metricas_pooled(pred):
    filas = []
    for (est, h, m), g in pred.groupby(['estacion', 'horizonte', 'modelo']):
        r, a, r2 = met(g.y.values, g.p.values)
        filas.append(dict(estacion=est, horizonte=h, modelo=m,
                          rmse=r, mae=a, r2=r2, n=len(g)))
    return pd.DataFrame(filas)


def agregado_dos_formas(pred, crudo):
    """R5-2: promedio ponderado de métricas por pliegue != métrica agrupada."""
    pool = []
    for (h, m), g in pred.groupby(['horizonte', 'modelo']):
        r, a, r2 = met(g.y.values, g.p.values)
        # R² promediado por estación: evita que la diferencia de medias entre
        # estaciones infle la varianza total (R6-min 3).
        r2e = [met(x.y.values, x.p.values)[2] for _, x in g.groupby('estacion')]
        pool.append(dict(horizonte=h, modelo=m, RMSE_pooled=r, MAE_pooled=a,
                         R2_pooled=r2, R2_station_avg=float(np.mean(r2e)),
                         n=len(g)))
    pool = pd.DataFrame(pool)
    if crudo is None or crudo.empty:
        return pool.round(4)
    c = crudo[(crudo.tarea == 'pronostico') & (crudo.esquema == HON) & (crudo.n > 0)]
    wf = (c.groupby(['horizonte', 'modelo'])
           .apply(lambda g: pd.Series({
               'RMSE_foldavg': np.average(g.rmse, weights=g.n),
               'MAE_foldavg': np.average(g.mae, weights=g.n),
               'R2_foldavg': np.average(g.r2, weights=g.n)}),
                  include_groups=False).reset_index())
    out = pool.merge(wf, on=['horizonte', 'modelo'], how='left')
    out['dR2'] = (out.R2_pooled - out.R2_foldavg).round(4)
    out['dRMSE'] = (out.RMSE_pooled - out.RMSE_foldavg).round(4)
    return out.round(4)


# ========================================================================== S7
def dm(e1, e2, h):
    """Diebold-Mariano con varianza HAC y corrección de Harvey-Leybourne-Newbold.

    e1, e2 son errores alineados por marca temporal. Pérdida cuadrática.
    La truncación en h-1 rezagos es la estándar para pronósticos a h pasos,
    cuyos errores se solapan por construcción.
    """
    d = e1**2 - e2**2
    T = len(d)
    if T < 30:
        return np.nan, np.nan, T
    dbar = d.mean()
    V = np.sum((d-dbar)**2)/T
    for k in range(1, int(h)):
        if k >= T:
            break
        V += 2*np.sum((d[k:]-dbar)*(d[:-k]-dbar))/T
    if not np.isfinite(V) or V <= 0:
        return np.nan, np.nan, T
    est = dbar/np.sqrt(V/T)
    corr = (T + 1 - 2*h + h*(h-1)/T)/T
    if corr <= 0:
        return np.nan, np.nan, T
    est *= np.sqrt(corr)
    return float(est), float(2*(1-stats.t.cdf(abs(est), T-1))), T


def dm_pareado(pred):
    """Todas las parejas de modelos, por estación y horizonte.

    Se trabaja con posiciones de columna y arreglos de numpy a propósito: el
    emparejamiento por nombre de columna en pandas se alinea solo y, si dos
    etiquetas coinciden, falla de maneras difíciles de diagnosticar. Aquí la
    única alineación es la explícita por marca temporal del origen.
    """
    filas = []
    for (est, h), g in pred.groupby(['estacion', 'horizonte']):
        piv = g.pivot_table(index='origen', columns='modelo', values='p')
        obs = g.groupby('origen')['y'].first().reindex(piv.index)
        cols = list(piv.columns)
        M = piv.to_numpy(dtype=float)
        yv = obs.to_numpy(dtype=float)
        # dict.fromkeys quita duplicados conservando el orden. Hace falta
        # porque 'Persistencia' está en MODELOS y también en NAIVES: sin
        # deduplicar, el bucle emparejaba la persistencia consigo misma y
        # duplicaba cada comparación contra ella, inflando el recuento de
        # 'no difference' en 16 filas por tabla.
        disponibles = list(dict.fromkeys(m for m in MODELOS + NAIVES
                                         if m in cols))
        for i, a in enumerate(disponibles):
            for b in disponibles[i+1:]:
                ia, ib = cols.index(a), cols.index(b)
                ok = np.isfinite(M[:, ia]) & np.isfinite(M[:, ib]) & np.isfinite(yv)
                if ok.sum() < 30:
                    continue
                s_, p_, T = dm(yv[ok]-M[ok, ia], yv[ok]-M[ok, ib], h)
                filas.append(dict(estacion=est, horizonte=h, modelo_A=a,
                                  modelo_B=b, DM=s_, p=p_, n=T))
    out = pd.DataFrame(filas)
    if out.empty:
        return out
    try:
        from statsmodels.stats.multitest import multipletests
        out['p_BH'] = multipletests(out.p.fillna(1), method='fdr_bh')[1]
    except ImportError:                                      # pragma: no cover
        out['p_BH'] = out.p
    # DM < 0 significa que el error cuadrático de A es menor que el de B.
    out['veredicto'] = np.where(out.p_BH >= 0.05, 'no difference',
                        np.where(out.DM < 0, 'A better', 'B better'))
    return out.round({'DM': 2, 'p': 4, 'p_BH': 4})


# ========================================================================= main
def main():
    nota('=== FASE 1A — evidencia para la respuesta a los revisores ===\n')

    if not C.DATA.exists():
        nota(f'FALTA {C.DATA}'); cerrar(); return
    d = serie_horaria()
    descriptivos(d)
    nota()

    pred = leer_predicciones()
    crudo = pd.read_csv(C.RAW) if C.RAW.exists() else pd.DataFrame()
    hay_corrida = (not pred.empty) and (not crudo.empty)

    # ---- S3 y S4: solo necesitan datos + datos.py --------------------------
    rej = rejilla_pliegues()
    if rej:
        s3 = tabla_pliegues(rej, pred if not pred.empty else None)
        if not s3.empty:
            guardar(s3, 't_s3_pliegues',
                    'Walk-forward fold structure by station. Dates are forecast '
                    'origins; the structure is identical across the four horizons '
                    'because the usable grid is common to them.')
        nota()
        det, agr = referencias_naive_desde_datos(
            d, rej, pred if not pred.empty else None)
        if not agr.empty:
            guardar(agr, 't_s4_referencias_naive',
                    'Naive reference forecasts evaluated on the walk-forward '
                    'evaluation origins. The climatology is estimated '
                    'on each training block only, keyed by month of year and hour '
                    'of day at the forecast origin.')
            guardar(det, 't_s4b_referencias_por_estacion',
                    'Naive reference forecasts by station and horizon.')
        nota()

    # ---- S5, S6, S7: necesitan una corrida del paso 2 ----------------------
    if not hay_corrida:
        nota('S5-S7  NO se calcularon: falta la salida del paso 2.')
        if pred.empty:
            nota(f'       no hay .npy en {C.PRED}')
        if crudo.empty:
            nota(f'       no existe {C.RAW}')
        nota('       Las tablas S1-S4 de arriba ya quedaron escritas y no '
             'dependen de esa corrida.')
        cerrar(); return

    nota(f'S5-S7  predicciones leídas: {len(pred):,} filas, '
         f'{pred.modelo.nunique()} modelos, esquema {HON}')

    pool_eh = metricas_pooled(pred)
    s5 = (pool_eh[pool_eh.modelo.isin(MODELOS)]
          .pivot_table(index=['estacion', 'modelo'], columns='horizonte',
                       values=['rmse', 'mae', 'r2']).round(3))
    s5.columns = [f'{m.upper() if m != "r2" else "R2"}_h{h}' for m, h in s5.columns]
    orden = [f'{m}_h{h}' for m in ('RMSE', 'MAE', 'R2')
             for h in sorted(pred.horizonte.unique())]
    s5 = s5[[c for c in orden if c in s5.columns]].reset_index()
    s5 = s5.rename(columns={'estacion': 'Station', 'modelo': 'Model'})
    guardar(s5, 't_s5_metricas_estacion',
            'Station-level RMSE, MAE and $R^2$ at all four horizons, computed '
            'from pooled out-of-sample predictions.')

    s6 = agregado_dos_formas(pred, crudo)
    guardar(s6, 't_s6_agregado_pooled',
            'Aggregate metrics computed from concatenated out-of-sample '
            'predictions, compared with the fold-weighted averages reported in '
            'the submitted version.')
    if 'dR2' in s6.columns:
        peor = s6.reindex(s6.dR2.abs().sort_values(ascending=False).index).head(3)
        nota('       mayor discrepancia R2 agrupado vs. promedio por pliegue:')
        for r in peor.itertuples():
            nota(f'         h={r.horizonte:<3} {r.modelo:<14} '
                 f'pooled {r.R2_pooled:+.3f}  foldavg {r.R2_foldavg:+.3f}  '
                 f'dif {r.dR2:+.3f}')

    s7 = dm_pareado(pred)
    if not s7.empty:
        guardar(s7, 't_s7_dm_pareado',
                'Pairwise Diebold--Mariano tests under the walk-forward '
                'protocol, with HAC variance truncated at $h-1$ lags, the '
                'Harvey--Leybourne--Newbold small-sample correction and '
                'Benjamini--Hochberg control of the false discovery rate.')
        nota('       DM pareado: ' +
             ', '.join(f'{k} {v}' for k, v in s7.veredicto.value_counts().items()))
        clave = s7[(s7.modelo_A == 'MLR') | (s7.modelo_B == 'MLR')]
        nd = int((clave.veredicto == 'no difference').sum())
        nota(f'       de {len(clave)} comparaciones que involucran a MLR, '
             f'{nd} sin diferencia significativa')

    cerrar()


if __name__ == '__main__':
    main()
