"""Fase 3 - MASE contra la ingenua estacional (observacion R6-2).

El revisor 6 pide MASE calculado contra la ingenua estacional para que las
cifras de destreza sean comparables ENTRE horizontes. Eso solo se consigue si
el denominador NO depende del horizonte, asi que se usa el de Hyndman y
Koehler: la MAE dentro de la muestra de la ingenua estacional a UN paso
(m = 24 h), estimada en el bloque de entrenamiento de cada pliegue.

    Q(estacion, pliegue) = media |y_t - y_{t-24}| en el bloque de
                           entrenamiento de ese pliegue

    MASE(h, modelo) = media de |y - p| / Q(estacion, pliegue) sobre todos los
                      origenes evaluados

Q se estima solo con datos anteriores a cada origen evaluado, de modo que el
indicador queda libre de fuga igual que el resto de la evaluacion. MASE = 1
significa el error de la ingenua estacional a un paso dentro de muestra.

El lector de predicciones replica el de fase1a_revision.py (incluida la
sustitucion por las configuraciones de la busqueda de hiperparametros) y se
VERIFICA contra t_s6_agregado_pooled.csv: si la MAE agrupada que sale de aqui
no coincide con la de la Tabla 1, el script se detiene en vez de publicar una
tabla que no case con las demas.

Uso:  python src/fase3_mase.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / 'src'))

import config as C                      # noqa: E402

REV = Path(C.OUT) / 'revision'
HON = getattr(C, 'ESQUEMA_HONESTO', 'walk_forward')
SUFIJO_AJUSTADO = '-tuned'
M = 24                                  # periodo estacional, en horas
TOL = 5e-4                              # tolerancia del contraste con t_s6


def nota(t=''):
    print(t, flush=True)


# --------------------------------------------------------------- predicciones
def leer_predicciones(tarea='pronostico', esquema=HON):
    """Carga los .npy en formato largo. Mismo formato que fase1a_revision."""
    filas = []
    for f in sorted(Path(C.PRED).glob(f'{tarea}_*.npy')):
        p = f.stem.split('_')
        if len(p) < 6 or '_'.join(p[3:-2]) != esquema:
            continue
        a = np.load(f)
        if a.ndim != 2 or a.shape[1] < 3:
            continue
        filas.append(pd.DataFrame({
            'estacion': p[1], 'horizonte': int(p[2]), 'modelo': p[-2],
            'fold': int(p[-1]),
            'origen': pd.to_datetime(a[:, 2].astype('int64'), unit='h'),
            'y': a[:, 0], 'p': a[:, 1]}))
    if not filas:
        return pd.DataFrame()
    return preferir_ajustados(pd.concat(filas, ignore_index=True))


def preferir_ajustados(pred):
    """Por CELDA (estacion, horizonte, pliegue): la ajustada desplaza a la fija."""
    ajustados = sorted(m for m in pred.modelo.unique()
                       if m.endswith(SUFIJO_AJUSTADO))
    if not ajustados:
        return pred
    resto, partes = pred[~pred.modelo.isin(ajustados)], []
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
        nota(f'      {raiz:<8} {len(celdas)} celdas ajustadas'
             + (f'  (+{len(set(zip(quedan.estacion, quedan.horizonte, quedan.fold)))}'
                ' con configuracion fija)' if len(quedan) else ''))
    return pd.concat([resto] + partes, ignore_index=True)


def verificar_contra_tabla1(pred):
    """La MAE agrupada de aqui debe ser la de t_s6_agregado_pooled.csv."""
    f = REV / 't_s6_agregado_pooled.csv'
    if not f.exists():
        nota(f'      AVISO: no esta {f.name}; no se puede contrastar.')
        return True
    t6 = pd.read_csv(f)[['horizonte', 'modelo', 'MAE_pooled']]
    mia = (pred.assign(ae=(pred.y - pred.p).abs())
               .groupby(['horizonte', 'modelo']).ae.mean().reset_index()
               .rename(columns={'ae': 'MAE_aqui'}))
    cmp = t6.merge(mia, on=['horizonte', 'modelo'], how='inner')
    cmp['dif'] = (cmp.MAE_pooled - cmp.MAE_aqui).abs()
    mal = cmp[cmp.dif > TOL]
    nota(f'      contraste con la Tabla 1: {len(cmp)} celdas comparadas, '
         f'{len(mal)} discrepan')
    if len(mal):
        nota(mal.to_string(index=False))
        return False
    return True


# -------------------------------------------------------------- denominadores
def serie_por_estacion():
    d = pd.read_csv(C.DATA)
    col = d.columns[0]
    d[col] = pd.to_datetime(d[col])
    d = d.set_index(col).sort_index()
    d = d.reindex(pd.date_range(d.index.min(), d.index.max(), freq='h'))
    return {e: d[e] for e in C.ESTACIONES if e in d.columns}


def denominadores(series, pliegues):
    filas = []
    for _, r in pliegues.iterrows():
        s = series.get(r.Station)
        if s is None:
            continue
        bloque = s.loc[pd.Timestamp(r.Train_start):pd.Timestamp(r.Train_end)]
        dif = (bloque - bloque.shift(M)).abs().dropna()
        filas.append(dict(Station=r.Station, fold=int(r.Fold) - 1,
                          Q=float(dif.mean()), n_Q=int(len(dif)),
                          Train_start=r.Train_start, Train_end=r.Train_end))
    return pd.DataFrame(filas)


def main():
    nota('=' * 72)
    nota('FASE 3 - MASE contra la ingenua estacional (R6-2)')
    nota('=' * 72)

    nota('[1/4] Predicciones guardadas')
    pred = leer_predicciones()
    if pred.empty:
        nota('      ERROR: no hay predicciones de pronostico.')
        return 1
    nota(f'      {len(pred):,} filas  |  '
         f'{", ".join(sorted(pred.modelo.unique()))}')
    if not verificar_contra_tabla1(pred):
        nota('      ERROR: las predicciones no reproducen la Tabla 1. Se aborta.')
        return 1

    nota('[2/4] Bloques de entrenamiento por pliegue')
    fp = REV / 't_s3_pliegues.csv'
    if not fp.exists():
        nota(f'      ERROR: falta {fp}. Corre antes fase1a_revision.py.')
        return 1
    pl = pd.read_csv(fp)
    nota(f'      {len(pl)} pliegues')

    nota('[3/4] Denominador Q (MAE ingenua estacional a un paso, en el tren)')
    Q = denominadores(serie_por_estacion(), pl)
    if Q.empty or Q.Q.isna().any():
        nota('      ERROR: no se pudo estimar Q en algun pliegue.')
        return 1
    for e, g in Q.groupby('Station'):
        nota(f'      {e}: ' + ', '.join(f'{v:.3f}'
                                        for v in g.sort_values("fold").Q))
    Q.to_csv(REV / 't_s8_denominador_mase.csv', index=False)

    nota('[4/4] MASE agrupado')
    d = pred.merge(Q[['Station', 'fold', 'Q']], how='left',
                   left_on=['estacion', 'fold'], right_on=['Station', 'fold'])
    if d.Q.isna().any():
        nota(f'      AVISO: {int(d.Q.isna().sum())} filas sin Q; se descartan.')
        d = d.dropna(subset=['Q'])
    d['ae_esc'] = (d.y - d.p).abs() / d.Q

    tot = (d.groupby(['horizonte', 'modelo'])
             .agg(MASE=('ae_esc', 'mean'), n=('ae_esc', 'size')).reset_index())
    est = (d.groupby(['horizonte', 'modelo', 'estacion'])
             .ae_esc.mean().unstack('estacion').reset_index())
    out = (tot.merge(est, on=['horizonte', 'modelo'], how='left')
              .sort_values(['horizonte', 'MASE']).round(4))
    out.to_csv(REV / 't_s8_mase.csv', index=False)

    nota()
    nota('MASE (menor es mejor; 1 = ingenua estacional a un paso en el tren).')
    nota('Comparable ENTRE horizontes porque el denominador no depende de h:')
    nota()
    nota(out.pivot(index='modelo', columns='horizonte',
                   values='MASE').to_string())
    nota()
    nota(f'Escrito: {REV / "t_s8_mase.csv"}')
    nota(f'         {REV / "t_s8_denominador_mase.csv"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
