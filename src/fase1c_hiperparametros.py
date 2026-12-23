"""FASE 1C — Búsqueda anidada de hiperparámetros, la que el §2.4 ya declara.

    python3 src/fase1c_hiperparametros.py            # todo
    python3 src/fase1c_hiperparametros.py --sin-recurrentes   # sin LSTM/GRU
    python3 src/fase1c_hiperparametros.py --estaciones STA    # una estación

Es reanudable: guarda después de cada celda y, al relanzarlo, salta lo hecho.
Cortarlo con Ctrl+C no pierde nada.

Qué hace, exactamente lo que afirma el manuscrito:

  Dentro de CADA bloque de entrenamiento del origen móvil, el tramo terminal
  cronológico (el 25 % final) se aparta como validación interna. Cada
  configuración candidata se ajusta sobre las observaciones anteriores y se
  puntúa en ese tramo. La que minimiza el RMSE interno se reajusta sobre el
  bloque de entrenamiento COMPLETO y produce el pronóstico del bloque de
  evaluación.

Ninguna observación del bloque de evaluación interviene en la selección. Eso
es lo que hace que la búsqueda no introduzca fuga, y es la razón de que la
validación interna sea terminal y cronológica en vez de aleatoria: una
partición aleatoria dentro del entrenamiento dejaría cada punto de validación
rodeado de sus vecinos temporales y la selección se haría sobre un problema
más fácil que el real.

Qué NO se ajusta, y por qué:

- MLR es mínimos cuadrados ordinarios: no tiene hiperparámetros libres.
- El orden de ARIMA se fija a priori en 24 para abarcar el ciclo diurno
  completo. Buscarlo costaría unas horas por un parámetro cuya elección ya
  está argumentada, y el manuscrito debe decir eso en vez de insinuar que se
  buscó.

Salidas en `outputs/`:

  predicciones/pronostico_<est>_<h>_<esq>_<modelo>-tuned_<pliegue>.npy
  resultados_hp.csv              una fila por celda, con la configuración elegida
  revision/t_c1_configuraciones  qué se eligió y con qué frecuencia
  revision/t_c2_fijo_vs_ajustado métricas agrupadas, fijo frente a ajustado
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from fase1a_revision import (guardar, nota, reg, met, leer_predicciones,
                             rejilla_pliegues, REV, HON, HORIZONTES)

FRAC_INTERNA = 0.25        # tramo terminal del entrenamiento que valida
CRUDO_HP = C.OUT / 'resultados_hp.csv'

# Rejillas de búsqueda. Deliberadamente pequeñas y centradas en los ejes que
# gobiernan la capacidad de cada familia: para los árboles, cuántos y cuán
# profundos; para las redes, el ancho del estado oculto y el paso de
# aprendizaje. Una rejilla grande sobre cuatro estaciones, cuatro horizontes
# y cinco pliegues no cabría en un presupuesto razonable, y el objetivo aquí
# no es exprimir cada modelo sino comprobar si la configuración fija
# penalizaba a alguno.
REJILLAS = {
    'RF': [dict(rf_arboles=a, rf_hoja_min=l)
           for a, l in itertools.product((60, 200), (2, 10))],
    'XGBoost': [dict(xgb_iter=n, xgb_lr=lr, xgb_prof=p)
                # n y lr se mueven juntos: más iteraciones con paso menor es
                # la combinación que tiene sentido, no su producto cartesiano.
                for (n, lr) in ((300, 0.05), (800, 0.02))
                for p in (4, 6)],
    'LSTM': [dict(rec_oculto=o, rec_lr=lr)
             for o, lr in itertools.product((32, 64), (1e-3, 3e-4))],
    'GRU': [dict(rec_oculto=o, rec_lr=lr)
            for o, lr in itertools.product((32, 64), (1e-3, 3e-4))],
}
RECURRENTES = ('LSTM', 'GRU')
H_REC = list(getattr(C, 'HORIZONTES_RECURRENTES', [1, 24, 72]))

t0 = time.time()


def marca(txt):
    print(f'  [{time.time()-t0:7.0f}s] {txt}', flush=True)


def aplicar(cfg):
    """Escribe la configuración en C.HP.

    `datos.construir` y `modelo_recurrente.ajustar_predecir_recurrente` leen
    `C.HP` en el momento de la llamada, así que mutarlo es la forma de
    inyectar la configuración sin tocar el código del proyecto. Se restaura
    siempre, para que una celda no contamine la siguiente.
    """
    previo = {k: C.HP[k] for k in cfg}
    C.HP.update(cfg)
    return previo


def ajustar(modelo, X, seq, y, tr, te, rec):
    from datos import ajustar_predecir
    if modelo in RECURRENTES:
        return rec(modelo, seq[tr], X[tr][:, -6:], y[tr], seq[te], X[te][:, -6:])
    return ajustar_predecir(modelo, X[tr], y[tr], X[te])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sin-recurrentes', action='store_true')
    ap.add_argument('--sin-xgboost', action='store_true',
                    help='ajusta solo RF entre los tabulares')
    ap.add_argument('--estaciones', nargs='*', default=None)
    ap.add_argument('--reiniciar', action='store_true')
    ap.add_argument('--solo-tablas', action='store_true',
                    help='no ajusta nada: rehace C1 y C2 desde '
                         'resultados_hp.csv y las predicciones guardadas')
    args = ap.parse_args()

    # VERIFICACIÓN PREVIA, antes de tocar nada. `fase1a.sustituir_pesados`
    # registra sustitutos de xgboost y torch cuando no cargan, para que las
    # fases que no ajustan modelos puedan seguir adelante. Aquí sí ajustamos:
    # un sustituto convertiría un fallo de biblioteca en horas de cómputo
    # perdidas o, peor, en números que parecen válidos. Importar las de verdad
    # ANTES de que nada las sustituya es lo que lo impide, porque el sustituto
    # respeta lo que ya esté en sys.modules.
    if not args.sin_xgboost and not args.solo_tablas:
      try:
        import xgboost  # noqa: F401
      except Exception as e:
        sys.exit(f'XGBoost no carga en este entorno: {type(e).__name__}: '
                 f'{str(e).strip().splitlines()[0][:160]}\n'
                 'La búsqueda lo necesita de verdad. En macOS suele faltar '
                 'libomp. Arréglalo, o corre con --sin-xgboost.')


    if args.solo_tablas:
        # Rehace las tablas sin reajustar: todo lo que necesitan son
        # resultados_hp.csv y los .npy. Util tras corregir el codigo de las
        # tablas, y en un entorno donde xgboost o torch no cargan.
        if not CRUDO_HP.exists():
            sys.exit(f'No existe {CRUDO_HP}. Corre antes la busqueda.')
        hp = pd.read_csv(CRUDO_HP)
        print(f'Solo tablas: {len(hp)} celdas leidas de resultados_hp.csv\n')
        return tablas(hp)

    from datos import cargar, tarea_pronostico
    rec = None
    modelos = [] if args.sin_xgboost else ['RF', 'XGBoost']
    if args.sin_xgboost:
        modelos = ['RF']
    if not args.sin_recurrentes:
        try:
            import torch  # noqa: F401  (igual que arriba: la real, no un sustituto)
            from modelo_recurrente import ajustar_predecir_recurrente, TORCH_OK
            if TORCH_OK:
                rec = ajustar_predecir_recurrente
                modelos += list(RECURRENTES)
            else:
                sys.exit('modelo_recurrente informa TORCH_OK=False. Corre con '
                         '--sin-recurrentes si quieres seguir sin LSTM ni GRU.')
        except SystemExit:
            raise
        except Exception as e:
            sys.exit(f'PyTorch no carga: {type(e).__name__}: '
                     f'{str(e).strip().splitlines()[0][:160]}\n'
                     'Corre con --sin-recurrentes si quieres seguir sin ellos.')

    rej = rejilla_pliegues()
    if not rej:
        sys.exit('No se pudo reconstruir la rejilla de pliegues.')
    estaciones = args.estaciones or [e for e in C.ESTACIONES if e in rej]

    filas, hechas = [], set()
    if CRUDO_HP.exists() and not args.reiniciar:
        prev = pd.read_csv(CRUDO_HP)
        filas = prev.to_dict('records')
        hechas = {(r['estacion'], r['horizonte'], r['modelo'], r['fold'])
                  for r in filas}
        print(f'Reanudando: {len(hechas)} celdas ya hechas.\n')

    n_cfg = sum(len(REJILLAS[m]) for m in modelos)
    print(f'Modelos a ajustar: {", ".join(modelos)}')
    print(f'Configuraciones por celda: {n_cfg}')
    print(f'Validación interna: {FRAC_INTERNA:.0%} terminal del entrenamiento\n')

    d = cargar()
    for est in estaciones:
        marcas, cortes = rej[est]
        for h in HORIZONTES:
            X, y, t, seq, _, _ = tarea_pronostico(d, est, h)
            pos = pd.Series(np.arange(len(t)), index=pd.DatetimeIndex(t))
            idx = pos.reindex(marcas).to_numpy()
            if np.isnan(idx).any():
                print(f'  aviso: {est} h={h} no cubre la rejilla común; se omite')
                continue
            idx = idx.astype(int)
            Xm, ym = X[idx], y[idx]
            seqm = seq[idx] if seq is not None else None
            horas = marcas.values.astype('datetime64[h]').astype('int64')

            for modelo in modelos:
                if modelo in RECURRENTES and h not in H_REC:
                    continue
                for i, (tr, te) in enumerate(cortes):
                    if (est, h, modelo, i) in hechas:
                        continue
                    # Partición interna: tramo TERMINAL del entrenamiento.
                    corte = int(round(len(tr)*(1-FRAC_INTERNA)))
                    itr, ival = tr[:corte], tr[corte:]
                    if len(ival) < 50 or len(itr) < 200:
                        print(f'  aviso: {est} h={h} {modelo} pliegue {i}: '
                              'entrenamiento muy corto para validar; se omite')
                        continue

                    puntajes = []
                    for cfg in REJILLAS[modelo]:
                        previo = aplicar(cfg)
                        try:
                            pv = ajustar(modelo, Xm, seqm, ym, itr, ival, rec)
                            r = float(np.sqrt(np.mean((ym[ival]-pv)**2)))
                        except Exception as e:
                            print(f'  ERROR {est}/h{h}/{modelo}/{i}/{cfg}: {e!r}',
                                  flush=True)
                            r = np.inf
                        finally:
                            C.HP.update(previo)
                        puntajes.append(r)

                    k = int(np.argmin(puntajes))
                    mejor = REJILLAS[modelo][k]
                    if not np.isfinite(puntajes[k]):
                        print(f'  ERROR {est}/h{h}/{modelo}/{i}: '
                              'ninguna configuración ajustó; se omite')
                        continue

                    # Reajuste con la elegida sobre el bloque COMPLETO.
                    previo = aplicar(mejor)
                    try:
                        p = ajustar(modelo, Xm, seqm, ym, tr, te, rec)
                    except Exception as e:
                        print(f'  ERROR refit {est}/h{h}/{modelo}/{i}: {e!r}')
                        C.HP.update(previo)
                        continue
                    C.HP.update(previo)

                    ok = np.isfinite(p) & np.isfinite(ym[te])
                    r, a, r2 = met(ym[te][ok], np.asarray(p)[ok])
                    np.save(C.PRED / f'pronostico_{est}_{h}_{HON}_{modelo}-tuned_{i}.npy',
                            np.column_stack([ym[te], p, horas[te]]))
                    filas.append(dict(
                        estacion=est, horizonte=h, modelo=modelo, fold=i,
                        n_train=len(tr), n_inner_val=len(ival), n=int(ok.sum()),
                        rmse=r, mae=a, r2=r2,
                        rmse_interno=round(puntajes[k], 4),
                        rmse_interno_peor=round(float(max(
                            x for x in puntajes if np.isfinite(x))), 4),
                        config=json.dumps(mejor, sort_keys=True)))
                    pd.DataFrame(filas).to_csv(CRUDO_HP, index=False)
                    hechas.add((est, h, modelo, i))
                    marca(f'{est} h={h:<3} {modelo:<8} pliegue {i}  '
                          f'-> {mejor}  RMSE {r:.3f}')

    if not filas:
        print('\nNo se produjo ninguna celda nueva.')
        return
    tablas(pd.DataFrame(filas))


def tablas(hp):
    """C1: qué se eligió. C2: ¿cambió algo frente a la configuración fija?"""
    reg.clear()
    nota('=== FASE 1C — búsqueda anidada de hiperparámetros ===\n')

    # ---------------- C1: frecuencia de cada configuración ----------------
    filas = []
    for (m, h), g in hp.groupby(['modelo', 'horizonte']):
        for cfg, gg in g.groupby('config'):
            filas.append(dict(Model=m, Horizon_h=h, Configuration=cfg,
                              N_cells=len(gg),
                              Share_pct=round(100*len(gg)/len(g), 1)))
    c1 = pd.DataFrame(filas).sort_values(['Model', 'Horizon_h', 'N_cells'],
                                         ascending=[True, True, False])
    nota('C1   configuración más elegida por modelo y horizonte')
    for (m, h), g in c1.groupby(['Model', 'Horizon_h']):
        b = g.iloc[0]
        total = int(g.N_cells.sum())      # celdas reales, no un recuento fijo
        nota(f'       {m:<8} h={h:<3} {b.Configuration}  '
             f'({b.N_cells} de {total} celdas = {b.Share_pct}%)')
    nota('')
    estables = c1[c1.Share_pct >= 50]
    nota(f'       {len(estables)} de {c1.groupby(["Model","Horizon_h"]).ngroups} '
         'combinaciones modelo-horizonte eligen la misma configuración en más '
         'de la mitad de las celdas')
    guardar(c1, 't_c1_configuraciones',
            'Hyperparameter configurations selected by the nested temporal '
            'search, by model and horizon, with the number of station--fold '
            'cells selecting each.')

    # ---------------- C2: ajustado frente a fijo ----------------
    # OJO: aquí hacen falta AMBAS versiones. leer_predicciones() aplica por
    # defecto preferir_ajustados(), que renombra '<modelo>-tuned' a '<modelo>'
    # y descarta la versión fija; con eso la columna 'fixed' acababa
    # conteniendo las predicciones ajustadas y la comparación se hacía contra
    # sí misma, de modo que dRMSE nunca se calculaba. Se desactiva la
    # preferencia solo para esta lectura.
    import fase1a_revision as _F1A
    _prev = _F1A.PREFERIR_AJUSTADOS
    _F1A.PREFERIR_AJUSTADOS = False
    try:
        pred = leer_predicciones()
    finally:
        _F1A.PREFERIR_AJUSTADOS = _prev
    if pred.empty:
        nota('\nC2 omitida: no hay predicciones guardadas.')
    else:
        # La comparación se restringe a las celdas que la búsqueda cubrió. Si
        # se corrió parcialmente —una estación, un horizonte—, comparar el
        # ajustado de esas celdas contra el fijo de TODAS mediría la
        # diferencia entre estaciones, no el efecto de la búsqueda.
        cubiertas = {(r.estacion, r.horizonte, r.modelo, r.fold)
                     for r in hp.itertuples()}
        filas = []
        for h in sorted(hp.horizonte.unique()):
            for m in sorted(hp.modelo.unique()):
                fila = dict(horizonte=h, Model=m)
                for etiq, nombre in (('fixed', m), ('tuned', f'{m}-tuned')):
                    g = pred[(pred.horizonte == h) & (pred.modelo == nombre)]
                    g = g[[(e, hh, m, f) in cubiertas for e, hh, f
                           in zip(g.estacion, g.horizonte, g.fold)]]
                    if g.empty:
                        continue
                    r, a, r2 = met(g.y.to_numpy(float), g.p.to_numpy(float))
                    fila[f'RMSE_{etiq}'] = round(r, 3)
                    fila[f'MAE_{etiq}'] = round(a, 3)
                    fila[f'R2_{etiq}'] = round(r2, 4)
                    fila[f'n_{etiq}'] = len(g)
                if 'RMSE_fixed' in fila and 'RMSE_tuned' in fila:
                    fila['dRMSE'] = round(fila['RMSE_tuned']-fila['RMSE_fixed'], 3)
                    fila['dRMSE_pct'] = round(
                        100*fila['dRMSE']/fila['RMSE_fixed'], 2)
                filas.append(fila)
        c2 = pd.DataFrame(filas)
        nota('\nC2   RMSE agrupado: configuración fija -> ajustada '
             '(negativo = la búsqueda mejora)')
        for r in c2.itertuples():
            if hasattr(r, 'dRMSE') and pd.notna(getattr(r, 'dRMSE', None)):
                nota(f'       h={r.horizonte:<3} {r.Model:<8} '
                     f'{r.RMSE_fixed:7.3f} -> {r.RMSE_tuned:7.3f}  '
                     f'({r.dRMSE:+.3f}, {r.dRMSE_pct:+.2f} %)')
        if 'dRMSE' in c2.columns:
            mej = c2.dRMSE.dropna()
            nota(f'\n       la búsqueda mejora en {int((mej < 0).sum())} de '
                 f'{len(mej)} combinaciones modelo-horizonte; '
                 f'cambio mediano {mej.median():+.3f} µg/m3 '
                 f'({c2.dRMSE_pct.dropna().median():+.2f} %)')
        guardar(c2, 't_c2_fijo_vs_ajustado',
                'Pooled performance with the fixed configuration and with the '
                'configuration selected by the nested temporal search. '
                'Negative differences indicate that the search improved on the '
                'fixed setting.')

    (REV / 'resumen_fase1c.txt').write_text('\n'.join(reg) + '\n')
    nota(f'\nTodo en {REV}')


if __name__ == '__main__':
    main()
