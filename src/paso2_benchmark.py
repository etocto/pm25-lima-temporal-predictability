"""PASO 2 — Grilla experimental: esquemas x modelos x estaciones x horizontes.

Es el paso costoso. Guarda resultados de forma incremental y es REANUDABLE:
si se interrumpe, al volver a lanzarlo continúa donde quedó.

    python src/paso2_benchmark.py --perfil rapido     # verificación, ~20 min
    python src/paso2_benchmark.py --perfil medio      # ~3.5-4 h
    python src/paso2_benchmark.py --perfil completo   # ~9-11 h
    python src/paso2_benchmark.py --perfil medio --reiniciar

SARIMA recibe un trato aparte: opera sobre la serie horaria indexada, no sobre
la matriz tabular, y UN SOLO AJUSTE sirve para todos los horizontes (el
pronóstico a h pasos se obtiene propagando el estado filtrado). Por eso su
bucle es esquema-primero en lugar de horizonte-primero.
"""
import os

# Los hilos se fijan ANTES de importar numpy, sklearn o torch: estas variables
# solo tienen efecto si están puestas cuando el runtime numérico se carga.
# En macOS con Anaconda conviven dos copias de OpenMP (la de MKL y la de
# PyTorch). Si sklearn lanza su paralelismo por hilos con torch ya importado,
# el proceso puede quedarse en interbloqueo: vivo, sin error y sin avanzar.
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import sys, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from datos import (cargar, tarea_pronostico, tarea_espacial, ESQUEMAS,
                   ajustar_predecir, baseline, BASELINES, metricas)

ap = argparse.ArgumentParser()
ap.add_argument('--perfil', default=C.PERFIL_POR_DEFECTO, choices=list(C.PERFILES))
ap.add_argument('--reiniciar', action='store_true', help='descarta resultados previos')
args = ap.parse_args()
P = C.PERFILES[args.perfil]
print(f'Perfil: {args.perfil}')
for k, v in P.items():
    print(f'  {k:18} {v}')
print()

if P['usar_recurrentes']:
    from modelo_recurrente import ajustar_predecir_recurrente, TORCH_OK, CELDAS
    if not TORCH_OK:
        sys.exit('PyTorch no está instalado. Usa --perfil medio o instala torch.')
# Brazo estadístico: ARIMA(24,0,0) o SARIMA(2,0,1)(1,0,1,24), según
# config.MODELO_ESTADISTICO. La etiqueta con la que se registran los
# resultados es la misma cadena, de modo que ambos pueden coexistir en
# resultados_crudos.csv sin pisarse.
ESTADISTICO = str(getattr(C, 'MODELO_ESTADISTICO', 'SARIMA')).upper()

# Esquemas que realmente se ejecutan. Se respeta el orden de ESQUEMAS para que
# los nombres de archivo y el orden de las tablas no cambien.
_act = getattr(C, 'ESQUEMAS_ACTIVOS', None)
ESQ_ACTIVOS = [e for e in ESQUEMAS if (_act is None or e in _act)]
_desconocidos = [e for e in (_act or []) if e not in ESQUEMAS]
if _desconocidos:
    sys.exit(f'ESQUEMAS_ACTIVOS nombra esquemas inexistentes: {_desconocidos}. '
             f'Disponibles: {list(ESQUEMAS)}')
print(f'Esquemas: {", ".join(ESQ_ACTIVOS)}'
      + ('' if len(ESQ_ACTIVOS) == len(ESQUEMAS)
         else f'  (de {len(ESQUEMAS)} disponibles)'))
if P['usar_sarima']:
    if ESTADISTICO == 'ARIMA':
        import modelo_arima as modelo_estadistico
    else:
        import modelo_sarima as modelo_estadistico
    print(f'Modelo estadístico: {ESTADISTICO}\n')

# ------------------------------------------------------------- reanudación
filas, hechas = [], set()
if C.RAW.exists() and not args.reiniciar:
    prev = pd.read_csv(C.RAW)
    filas = prev.to_dict('records')
    hechas = {(r['tarea'], r['estacion'], r['horizonte'], r['esquema'],
               r['modelo'], r['fold']) for r in filas}
    print(f'Reanudando: {len(hechas)} celdas ya calculadas.\n')

d = cargar()
t0 = time.time()
guardar = lambda: pd.DataFrame(filas).to_csv(C.RAW, index=False)


def registrar(tarea, est, h, esquema, modelo, fold, n_train, y, p, ts):
    """Guarda métricas y el vector y/pred/marca-temporal del pliegue."""
    if p is None:
        mt = dict(rmse=np.nan, mae=np.nan, r2=np.nan, n=0)
    else:
        ok = ~np.isnan(p) & ~np.isnan(y)
        if ok.sum() < 10:
            mt = dict(rmse=np.nan, mae=np.nan, r2=np.nan, n=0)
        else:
            mt = metricas(y[ok], p[ok])
            # 3a columna: la MARCA TEMPORAL del origen de pronóstico, en horas
            # desde la época. Es la única clave válida para alinear las series
            # de error entre modelos: la posición dentro del pliegue no sirve,
            # porque dos modelos pueden descartar observaciones distintas.
            #
            # La conversión pasa por datetime64[h] a propósito. Dividir el
            # entero interno entre nanosegundos-por-hora sería frágil: pandas 2
            # entrega el índice en [ns] y pandas 3 en [us], así que en pandas 3
            # todas las marcas colapsarían al mismo valor y la alineación
            # emparejaría filas equivocadas sin producir ningún error.
            horas = np.asarray(ts[ok], dtype='datetime64[h]').astype('int64')
            np.save(C.PRED / f'{tarea}_{est}_{h}_{esquema}_{modelo}_{fold}.npy',
                    np.column_stack([y[ok], p[ok], horas]))
    filas.append(dict(tarea=tarea, estacion=est, horizonte=h, esquema=esquema,
                      modelo=modelo, fold=fold, n_train=n_train, **mt))
    hechas.add((tarea, est, h, esquema, modelo, fold))


LENTOS = ('RF', 'XGBoost', 'LSTM', 'GRU')


def ejecutar(tarea, est, h, X, y, t, seq, aux, esquema, modelos):
    """Modelos tabulares y baselines, para un (tarea, estación, horizonte)."""
    pliegues = ESQUEMAS[esquema](len(y), t, k=P['k'])
    print(f'  -> {tarea} {est} h={h} {esquema}: {len(pliegues)} pliegues x '
          f'{len(modelos)} modelos', flush=True)
    for i, (tr, te) in enumerate(pliegues):
        for m in modelos:
            if (tarea, est, h, esquema, m, i) in hechas:
                continue
            # Aviso ANTES de ajustar los modelos costosos: si el proceso se
            # cuelga, el log dice exactamente en cuál, en vez de quedarse mudo
            # hasta que termine el esquema entero.
            if m in LENTOS:
                print(f'       pliegue {i} · {m} (n_train={len(tr)})...', flush=True)
            try:
                if m in BASELINES[tarea]:
                    p = baseline(m, aux[tr], y[tr], aux[te], tarea)
                elif m in ('LSTM', 'GRU'):
                    p = ajustar_predecir_recurrente(m, seq[tr], X[tr][:, -6:], y[tr],
                                                    seq[te], X[te][:, -6:])
                else:
                    p = ajustar_predecir(m, X[tr], y[tr], X[te])
            except Exception as e:
                print(f'  ERROR {tarea}/{est}/h{h}/{esquema}/{m}/{i}: {e!r}', flush=True)
                p = None
            registrar(tarea, est, h, esquema, m, i, len(tr), y[te], p, t[te])
        guardar()
    print(f'  [{time.time()-t0:7.0f}s] OK {tarea} {est} h={h} {esquema}', flush=True)


def ejecutar_sarima(est, esquema, serie, cache):
    """Modelo estadístico: un ajuste por pliegue sirve para todos los horizontes."""
    H = P['horizontes']
    for i in range(len(cache[H[0]]['folds'])):
        pend = [h for h in H if ('pronostico', est, h, esquema, ESTADISTICO, i) not in hechas]
        if not pend:
            continue
        # Todos los horizontes comparten la misma rejilla temporal (ver
        # `comunes` más abajo), así que sus pliegues son idénticos y basta
        # tomar los del primero como referencia.
        href = H[0]
        tr, te = cache[href]['folds'][i]
        ts_tr = pd.DatetimeIndex(cache[href]['t'][tr])
        ts_te = pd.DatetimeIndex(cache[href]['t'][te])
        print(f'       {ESTADISTICO.lower()} {esquema} pliegue {i} '
              f'(n_train={len(tr)})...', flush=True)
        try:
            pred = modelo_estadistico.predecir(serie, ts_tr, ts_te, pend,
                                               max_obs=P.get('sarima_max_obs'))
        except Exception as e:
            print(f'  ERROR {ESTADISTICO.lower()} {est}/{esquema}/{i}: {e!r}',
                  flush=True)
            pred = {h: None for h in pend}
        for h in pend:
            # Objetivo real y_{t+h} tomado del diseño de ESE horizonte.
            objetivo = pd.Series(cache[h]['y'], index=pd.DatetimeIndex(cache[h]['t']))
            yv = objetivo.reindex(ts_te).values
            registrar('pronostico', est, h, esquema, ESTADISTICO, i,
                      len(tr), yv, pred[h], ts_te.values)
        guardar()
    print(f'  [{time.time()-t0:7.0f}s] {ESTADISTICO.lower()} {est} {esquema}',
          flush=True)


# ---------------------------------------------------- Tarea 1: pronóstico
if 'pronostico' in P['tareas']:
    for est in P['estaciones']:
        cache = {}
        for h in P['horizontes']:
            X, y, t, seq, _, aux = tarea_pronostico(d, est, h)
            cache[h] = dict(X=X, y=y, t=t, seq=seq, aux=aux)

        # Rejilla temporal COMÚN a todos los horizontes. Sin esto, cada
        # horizonte descarta filas distintas (y_{t+h} recorta más cola cuanto
        # mayor es h) y los pliegues dejan de ser el mismo conjunto de
        # instantes, con lo que los modelos no serían comparables entre
        # horizontes ni con SARIMA, que se ajusta una sola vez para todos.
        comunes = None
        for h in P['horizontes']:
            ts = pd.DatetimeIndex(cache[h]['t'])
            comunes = ts if comunes is None else comunes.intersection(ts)
        for h in P['horizontes']:
            ts = pd.DatetimeIndex(cache[h]['t'])
            m = ts.isin(comunes)
            for k_ in ('X', 'y', 't', 'seq', 'aux'):
                if cache[h][k_] is not None:
                    cache[h][k_] = cache[h][k_][m]
        print(f'  {est}: rejilla común de {len(comunes)} instantes '
              f'(horizontes {P["horizontes"]})', flush=True)

        modelos = list(P['modelos']) + BASELINES['pronostico']
        for h in P['horizontes']:
            c = cache[h]
            mods = list(modelos)
            if P['usar_recurrentes'] and h in C.HORIZONTES_RECURRENTES:
                mods += list(CELDAS)
            for esq in ESQ_ACTIVOS:
                ejecutar('pronostico', est, h, c['X'], c['y'], c['t'],
                         c['seq'], c['aux'], esq, mods)

        if P['usar_sarima']:
            serie = d[est]
            for esq in ESQ_ACTIVOS:
                for h in P['horizontes']:
                    cache[h]['folds'] = ESQUEMAS[esq](len(cache[h]['y']),
                                                      cache[h]['t'], k=P['k'])
                ejecutar_sarima(est, esq, serie, cache)

# ------------------------------------------ Tarea 2: reconstrucción espacial
if 'espacial' in P['tareas']:
    for est in P['estaciones']:
        X, y, t, _, _, aux = tarea_espacial(d, est)
        modelos = [m for m in P['modelos'] if m in C.MODELOS_ESPACIAL] \
                  + BASELINES['espacial']
        for esq in ESQ_ACTIVOS:
            ejecutar('espacial', est, 0, X, y, t, None, aux, esq, modelos)

guardar()
print(f'\nTERMINADO en {time.time()-t0:.0f}s — {len(filas)} filas en {C.RAW}')
