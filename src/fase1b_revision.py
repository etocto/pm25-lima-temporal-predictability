"""FASE 1B — Estructura temporal, episodios y sensibilidad logarítmica.

    python3 src/fase1b_revision.py

Seis tablas en `outputs/revision/`, CSV y fragmento LaTeX. Cinco no ajustan
nada; solo la sexta reajusta, y únicamente MLR, que es una regresión por
mínimos cuadrados y cuesta segundos.

  B1  perfil diurno y estacional ................ R4-3i, R5-5
  B2  autocorrelación hasta 168 rezagos .......... §4.1, R1-4
  B3  periodograma de Lomb-Scargle ............... §4.1  <-- el decisivo
  B4  evaluación condicionada a episodios ........ R1-2, R4-4ii, R6-5
  B5  error estratificado por concentración ...... R4-4ii, R6-5
  B6  sensibilidad a la transformación logarítmica  R5-4, R6-6

Por qué B3 es el decisivo. El §4.1 explica el máximo de error de la
persistencia a 6 h diciendo que seis horas son un cuarto del ciclo diurno, de
modo que el origen y el objetivo caen en fases opuestas del ciclo. Esa
explicación exige que la estructura periódica dominante sea de 24 h. Si
apareciera una componente semidiurna fuerte, de 12 h, el argumento del cuarto
de ciclo cambiaría de sentido: seis horas serían media componente, es decir la
antifase exacta de la semidiurna. El periodograma lo dirime.

Se usa Lomb-Scargle y no la FFT porque la serie tiene huecos de hasta 2 859 h.
Lomb-Scargle está construido para muestreo irregular: usa solo las horas
observadas y no exige rellenar nada. Rellenar para poder aplicar una FFT
introduciría precisamente la estructura artificial que el artículo denuncia.

Sobre los umbrales de B4, con una advertencia que debe ir también al
manuscrito. El ECA peruano (50 µg/m³) y la guía de la OMS (15 µg/m³) son
normas de media de 24 horas, no de valor horario. Aplicar su cifra a valores
horarios NO es una evaluación de cumplimiento normativo; es un proxy
operativo de alerta, y así hay que llamarlo. Por eso se informan además dos
umbrales derivados de los propios datos, P90 y P95 de las observaciones
evaluadas, que no requieren ninguna interpretación regulatoria.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

from fase1a_revision import (guardar, nota, reg, met, leer_predicciones,
                             rejilla_pliegues, serie_horaria, sustituir_pesados,
                             REV, HON, HORIZONTES, MODELOS, NAIVES, BONITO)

# Umbrales. Ver la advertencia de la cabecera: los dos primeros son el VALOR
# NUMÉRICO de normas de 24 h aplicado a datos horarios, no una evaluación de
# cumplimiento. Los dos últimos salen de los propios datos.
UMBRALES_FIJOS = {'WHO 24-h AQG value (15)': 15.0,
                  'Peruvian 24-h ECA value (50)': 50.0}
ESTACIONES_ANIO = {12: 'DJF (summer)', 1: 'DJF (summer)', 2: 'DJF (summer)',
                   3: 'MAM (autumn)', 4: 'MAM (autumn)', 5: 'MAM (autumn)',
                   6: 'JJA (winter)', 7: 'JJA (winter)', 8: 'JJA (winter)',
                   9: 'SON (spring)', 10: 'SON (spring)', 11: 'SON (spring)'}


# ========================================================================== B1
def perfiles(d):
    """Perfil por hora del día y por estación del año, en cada estación."""
    filas = []
    for e in C.ESTACIONES:
        s = d[e].dropna()
        for hh, g in s.groupby(s.index.hour):
            filas.append(dict(Station=e, Grouping='Hour of day', Level=int(hh),
                              N=len(g), Mean=round(g.mean(), 2),
                              Median=round(g.median(), 2), SD=round(g.std(), 2),
                              P95=round(g.quantile(.95), 2)))
    diurno = pd.DataFrame(filas)

    filas = []
    for e in C.ESTACIONES:
        s = d[e].dropna()
        est = pd.Series(s.index.month, index=s.index).map(ESTACIONES_ANIO)
        for nom, g in s.groupby(est.values):
            filas.append(dict(Station=e, Season=nom, N=len(g),
                              Mean=round(g.mean(), 2),
                              Median=round(g.median(), 2), SD=round(g.std(), 2),
                              P95=round(g.quantile(.95), 2)))
    anual = pd.DataFrame(filas).sort_values(['Station', 'Season'])

    nota('B1   amplitud del ciclo diurno (máx - mín de la media horaria):')
    for e in C.ESTACIONES:
        g = diurno[diurno.Station == e]
        hmax = int(g.loc[g.Mean.idxmax(), 'Level'])
        hmin = int(g.loc[g.Mean.idxmin(), 'Level'])
        nota(f'       {e}  {g.Mean.max()-g.Mean.min():5.2f} µg/m3   '
             f'máximo a las {hmax:02d}:00, mínimo a las {hmin:02d}:00')
    return diurno, anual


# ========================================================================== B2
def autocorrelacion(d, max_lag=168):
    """ACF por pares completos: cada rezago usa las horas en que AMBOS extremos
    están observados. Con huecos de meses, rellenar o truncar sesgaría; esto
    informa además cuántos pares sostienen cada cifra."""
    clave = [1, 2, 3, 6, 12, 18, 24, 36, 48, 72, 120, 168]
    filas = []
    for e in C.ESTACIONES:
        v = d[e].to_numpy(dtype=float)
        for L in clave:
            a, b = v[:-L], v[L:]
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() < 100:
                continue
            x, y = a[ok], b[ok]
            r = float(np.corrcoef(x, y)[0, 1])
            filas.append(dict(Station=e, Lag_h=L, ACF=round(r, 4),
                              N_pairs=int(ok.sum())))
    out = pd.DataFrame(filas)

    # ¿en qué rezago la ACF toca su primer mínimo? Si el ciclo diurno domina,
    # debería estar cerca de 12 h (media vuelta del ciclo de 24 h).
    nota('\nB2   ACF: primer mínimo y valor en los rezagos que discute el §4.1')
    for e in C.ESTACIONES:
        g = out[out.Station == e].set_index('Lag_h').ACF
        dentro = g.loc[[L for L in clave if L <= 24]]
        nota(f'       {e}  mínimo en lag {int(dentro.idxmin()):>3} h '
             f'({dentro.min():+.3f})   lag6 {g.get(6, np.nan):+.3f}   '
             f'lag12 {g.get(12, np.nan):+.3f}   lag24 {g.get(24, np.nan):+.3f}')
    return out


# ========================================================================== B3
def periodograma(d, periodos=None):
    """Lomb-Scargle sobre las horas observadas. Devuelve la potencia en los
    periodos de interés y los picos dominantes."""
    from scipy.signal import lombscargle
    if periodos is None:
        # rejilla fina entre 2 h y 30 días
        periodos = np.concatenate([np.arange(2, 48, 0.05),
                                   np.arange(48, 720, 0.5)])
    w = 2*np.pi/periodos
    filas, picos = [], []
    for e in C.ESTACIONES:
        s = d[e].dropna()
        t = (s.index - s.index[0]).total_seconds().to_numpy()/3600.0
        y = s.to_numpy(dtype=float)
        y = y - y.mean()
        P = lombscargle(t, y, w, normalize=True)

        # picos locales ordenados por potencia
        loc = np.flatnonzero((P[1:-1] > P[:-2]) & (P[1:-1] > P[2:])) + 1
        top = loc[np.argsort(P[loc])[::-1]][:6]
        for j in sorted(top, key=lambda k: -P[k]):
            picos.append(dict(Station=e, Period_h=round(float(periodos[j]), 2),
                              Power=round(float(P[j]), 4)))
        for pr in (8, 12, 24, 24*7, 24*182.6):
            k = int(np.argmin(np.abs(periodos - pr)))
            filas.append(dict(Station=e, Period_h=round(pr, 1),
                              Power=round(float(P[k]), 4)))
    interes = pd.DataFrame(filas)
    picos = pd.DataFrame(picos)

    nota('\nB3   periodograma de Lomb-Scargle: tres picos dominantes')
    for e in C.ESTACIONES:
        g = picos[picos.Station == e].head(3)
        nota(f'       {e}  ' + '   '.join(f'{r.Period_h:g} h ({r.Power:.3f})'
                                          for r in g.itertuples()))
    nota('       potencia en 12 h frente a 24 h (prueba del §4.1):')
    for e in C.ESTACIONES:
        g = interes[interes.Station == e].set_index('Period_h').Power
        p12, p24 = float(g.get(12.0, np.nan)), float(g.get(24.0, np.nan))
        veredicto = ('la componente de 24 h domina' if p24 > p12 else
                     'ATENCIÓN: la semidiurna de 12 h supera a la de 24 h')
        nota(f'       {e}  P12 {p12:.4f}   P24 {p24:.4f}   -> {veredicto}')
    return interes, picos


# ====================================================================== B4, B5
def contingencia(y, p, u):
    """POD, FAR, CSI y sesgo de frecuencia para el umbral u."""
    a = int(np.sum((y >= u) & (p >= u)))      # aciertos
    b = int(np.sum((y < u) & (p >= u)))       # falsas alarmas
    c = int(np.sum((y >= u) & (p < u)))       # no detectados
    dd = int(np.sum((y < u) & (p < u)))
    pod = a/(a+c) if (a+c) else np.nan        # prob. de detección
    far = b/(a+b) if (a+b) else np.nan        # razón de falsas alarmas
    csi = a/(a+b+c) if (a+b+c) else np.nan    # índice crítico de éxito
    sesgo = (a+b)/(a+c) if (a+c) else np.nan
    return dict(Hits=a, False_alarms=b, Misses=c, Correct_negatives=dd,
                N_obs_events=a+c, POD=pod, FAR=far, CSI=csi, Freq_bias=sesgo)


def episodios(pred):
    """B4: desempeño en episodios, por modelo, horizonte y umbral."""
    filas = []
    for h, gh in pred.groupby('horizonte'):
        yref = gh[gh.modelo == gh.modelo.iloc[0]]
        obs = gh.groupby(['estacion', 'origen']).y.first()
        umbrales = dict(UMBRALES_FIJOS)
        umbrales[f'P90 of observations ({obs.quantile(.90):.1f})'] = float(obs.quantile(.90))
        umbrales[f'P95 of observations ({obs.quantile(.95):.1f})'] = float(obs.quantile(.95))
        for m, g in gh.groupby('modelo'):
            if m not in MODELOS + NAIVES:
                continue
            y, p = g.y.to_numpy(float), g.p.to_numpy(float)
            ok = np.isfinite(y) & np.isfinite(p)
            for nom, u in umbrales.items():
                r = contingencia(y[ok], p[ok], u)
                filas.append(dict(horizonte=h, Model=BONITO.get(m, m),
                                  Threshold=nom, **r))
    out = pd.DataFrame(filas)
    for c in ('POD', 'FAR', 'CSI', 'Freq_bias'):
        out[c] = out[c].round(3)

    nota('\nB4   CSI del mejor modelo en cada horizonte y umbral')
    for (h, u), g in out.groupby(['horizonte', 'Threshold']):
        g = g.dropna(subset=['CSI'])
        if g.empty:
            continue
        b = g.loc[g.CSI.idxmax()]
        nota(f'       h={h:<3} {u:<32} {b.Model:<24} CSI {b.CSI:.3f}  '
             f'POD {b.POD:.3f}  FAR {b.FAR:.3f}  (eventos {int(b.N_obs_events)})')
    return out


def por_banda(pred):
    """B5: error en bandas de concentración observada."""
    bordes = [0, 10, 20, 30, 50, 75, np.inf]
    etiq = ['<10', '10-20', '20-30', '30-50', '50-75', '>=75']
    filas = []
    for (h, m), g in pred.groupby(['horizonte', 'modelo']):
        if m not in MODELOS:
            continue
        banda = pd.cut(g.y, bordes, labels=etiq, right=False)
        for b, gg in g.groupby(banda, observed=True):
            if len(gg) < 50:
                continue
            e = gg.y.to_numpy(float) - gg.p.to_numpy(float)
            # Bias = media(y - p). POSITIVO significa que el modelo predice
            # por DEBAJO de lo observado, es decir SUBESTIMA. La convención
            # contraria es igual de común, así que la columna se nombra para
            # que no haya que adivinarla.
            filas.append(dict(horizonte=h, Model=BONITO.get(m, m), Band=str(b),
                              N=len(gg), Bias_obs_minus_pred=round(float(e.mean()), 3),
                              RMSE=round(float(np.sqrt((e**2).mean())), 3),
                              MAE=round(float(np.abs(e).mean()), 3)))
    out = pd.DataFrame(filas)
    # La banda más alta que tenga datos suficientes en los cuatro horizontes.
    # No se fija en '>=75' a ciegas: si no hay bastantes episodios tan altos,
    # informar una fila vacía sería peor que informar la banda de abajo.
    alta = next((b for b in reversed(etiq)
                 if out[out.Band == b].horizonte.nunique() == len(HORIZONTES)), None)
    if alta is None:
        nota('\nB5   ninguna banda alta tiene datos en los cuatro horizontes')
    else:
        nota(f'\nB5   media de (observado - predicho) en la banda {alta} µg/m3;'
             ' POSITIVO = el modelo SUBESTIMA')
        for h, gg in out[out.Band == alta].groupby('horizonte'):
            nota(f'       h={h:<3} ' + '  '.join(
                f'{r.Model[:7]} {r.Bias_obs_minus_pred:+.1f}'
                for r in gg.itertuples()))
    return out


# ========================================================================== B6
def sensibilidad_log(rej):
    """B6: MLR ajustado sobre log1p(y) frente a MLR sobre y.

    Es el único cálculo de esta fase que reajusta, y reajusta solo MLR, que es
    mínimos cuadrados ordinarios. La predicción se devuelve a la escala
    original con expm1 antes de medir, porque comparar errores en escalas
    distintas no significaría nada.

    La transformación NO corrige el sesgo de retransformación: E[exp(X)] no es
    exp(E[X]). Por eso se informa también el sesgo medio, que es donde ese
    efecto se ve.
    """
    try:
        from datos import cargar, tarea_pronostico, ajustar_predecir
    except Exception as e:
        nota(f'\nB6   omitida: no se pudo importar datos.py ({type(e).__name__})')
        return pd.DataFrame()

    d = cargar()
    acum = {}
    for est, (marcas, cortes) in rej.items():
        for h in HORIZONTES:
            X, y, t, _, _, _ = tarea_pronostico(d, est, h)
            pos = pd.Series(np.arange(len(t)), index=pd.DatetimeIndex(t))
            idx = pos.reindex(marcas).to_numpy()
            if np.isnan(idx).any():
                nota(f'       aviso: {est} h={h} tiene orígenes de la rejilla '
                     'común fuera de su propio diseño; se omite')
                continue
            idx = idx.astype(int)
            Xm, ym = X[idx], y[idx]
            for tr, te in cortes:
                for nombre, fwd, inv in (('MLR', lambda v: v, lambda v: v),
                                         ('MLR-log', np.log1p, np.expm1)):
                    p = inv(ajustar_predecir('MLR', Xm[tr], fwd(ym[tr]), Xm[te]))
                    k = acum.setdefault((h, nombre), {'y': [], 'p': []})
                    k['y'].append(ym[te]); k['p'].append(p)

    filas = []
    for (h, nombre), v in sorted(acum.items()):
        yy, pp = np.concatenate(v['y']), np.concatenate(v['p'])
        ok = np.isfinite(yy) & np.isfinite(pp)
        r, a, r2 = met(yy[ok], pp[ok])
        # Diagnóstico de cola. expm1 es convexa: un error moderado en escala
        # logarítmica se convierte en un disparate en la escala original. Sin
        # estas columnas, un RMSE enorme no deja distinguir entre "el modelo
        # es malo en todas partes" y "el modelo es bueno salvo en un puñado
        # de predicciones que explotan al destransformar".
        err = np.abs(yy[ok]-pp[ok])
        filas.append(dict(horizonte=h, Model=nombre, RMSE=round(r, 3),
                          MAE=round(a, 3), MedAE=round(float(np.median(err)), 3),
                          P99_abs_err=round(float(np.quantile(err, .99)), 2),
                          Max_pred=round(float(pp[ok].max()), 1),
                          N_pred_gt_2x_obs_max=int((pp[ok] > 2*yy[ok].max()).sum()),
                          R2=round(r2, 4),
                          Bias_obs_minus_pred=round(float((yy[ok]-pp[ok]).mean()), 3),
                          n=int(ok.sum())))
    out = pd.DataFrame(filas)
    if out.empty:
        return out
    nota('\nB6   MLR sobre y frente a MLR sobre log1p(y), todo agrupado')
    for h, g in out.groupby('horizonte'):
        g = g.set_index('Model')
        if {'MLR', 'MLR-log'} <= set(g.index):
            l = g.loc['MLR-log']
            nota(f'       h={h:<3} RMSE {g.loc["MLR","RMSE"]:7.3f} -> {l.RMSE:8.3f}'
                 f'   MedAE {g.loc["MLR","MedAE"]:6.3f} -> {l.MedAE:6.3f}'
                 f'   max pred {l.Max_pred:9.1f}'
                 f'   predicciones >2x el máximo observado: {int(l.N_pred_gt_2x_obs_max)}')
    return out


# ========================================================================== B7
def descomponer_persistencia(pred):
    """B7: por qué el error de la persistencia NO crece con el horizonte.

    Para una serie estacionaria, el error cuadrático medio de la persistencia
    a h pasos es

        E[(y_{t+h} - y_t)^2] = 2 sigma^2 (1 - rho(h))

    donde sigma es la desviación típica y rho(h) la autocorrelación en el
    rezago h. La identidad es exacta, no una aproximación: reproduce el RMSE
    observado hasta el redondeo, y sirve precisamente por eso. Separa el error
    en dos factores y permite ver CUÁL de los dos manda.

    Si sigma apenas cambia entre horizontes y rho(h) no es monótona, entonces
    la no monotonía del error de la persistencia es, literalmente, la no
    monotonía de la autocorrelación. El §4.1 podría dejar de apoyarse en un
    argumento de fase —seis horas como cuarto de ciclo— y apoyarse en una
    identidad verificable.
    """
    filas = []
    for (est, h), g in pred[pred.modelo == 'Persistencia'].groupby(
            ['estacion', 'horizonte']):
        y = g.y.to_numpy(float)       # y_{t+h}
        x = g.p.to_numpy(float)       # y_t, que es lo que predice la persistencia
        ok = np.isfinite(y) & np.isfinite(x)
        y, x = y[ok], x[ok]
        if len(y) < 100:
            continue
        # Descomposición EXACTA, sin suponer estacionariedad:
        #   E[(y-x)^2] = var(y) + var(x) - 2 rho sd_x sd_y + (media_y - media_x)^2
        # La versión de libro, 2 sigma^2 (1 - rho), supone varianza y media
        # iguales en t y en t+h. Aquí no lo suponemos: con huecos y deriva
        # interanual esas igualdades no se cumplen, y la diferencia llegaba a
        # 1,5 µg/m3, que es justo el tipo de holgura que un revisor pide
        # explicar. Con la forma exacta el control cierra en cero.
        sx, sy = float(np.std(x)), float(np.std(y))
        rho = float(np.corrcoef(x, y)[0, 1])
        dmu = float(y.mean() - x.mean())
        ecm = sy**2 + sx**2 - 2*rho*sx*sy + dmu**2
        filas.append(dict(Station=est, Horizon_h=h, N=len(y),
                          SD_origin=round(sx, 3), SD_target=round(sy, 3),
                          ACF=round(rho, 4), Mean_shift=round(dmu, 3),
                          RMSE_from_identity=round(float(np.sqrt(ecm)), 3),
                          RMSE_observed=round(float(np.sqrt(((y-x)**2).mean())), 3)))
    out = pd.DataFrame(filas)
    if out.empty:
        return out
    out['Abs_diff'] = (out.RMSE_from_identity - out.RMSE_observed).abs().round(3)

    nota('\nB7   el error de la persistencia, descompuesto en sigma y ACF')
    nota('       (si sigma es plana y la ACF no lo es, la no monotonía es la de la ACF)')
    for est, g in out.groupby('Station'):
        g = g.set_index('Horizon_h')
        nota(f'       {est}  SD ' + ' '.join(f'h{h}={g.loc[h,"SD_target"]:5.2f}'
                                              for h in g.index)
             + '   ACF ' + ' '.join(f'h{h}={g.loc[h,"ACF"]:+.3f}' for h in g.index))
    peor = out.Abs_diff.max()
    nota(f'       control: la identidad reproduce el RMSE observado con un '
         f'error máximo de {peor:.3f} µg/m3')
    return out


# ========================================================================= main
def main():
    reg.clear()
    nota('=== FASE 1B — estructura temporal, episodios y escala ===\n')
    if not C.DATA.exists():
        nota(f'FALTA {C.DATA}'); return
    d = serie_horaria()

    b1a, b1b = perfiles(d)
    guardar(b1a, 't_b1a_perfil_diurno',
            'Diurnal profile of hourly PM$_{2.5}$ by monitoring station.')
    guardar(b1b, 't_b1b_perfil_estacional',
            'Seasonal profile of hourly PM$_{2.5}$ by monitoring station. '
            'Seasons are austral.')

    b2 = autocorrelacion(d)
    guardar(b2, 't_b2_acf',
            'Autocorrelation of hourly PM$_{2.5}$ at selected lags, computed '
            'over pairwise-complete observations.')

    b3a, b3b = periodograma(d)
    guardar(b3a, 't_b3a_periodograma_interes',
            'Lomb--Scargle power at the periods discussed in the text.')
    guardar(b3b, 't_b3b_periodograma_picos',
            'Six strongest Lomb--Scargle peaks by monitoring station.')

    sustituir_pesados()
    rej = rejilla_pliegues()

    pred = leer_predicciones()
    if pred.empty:
        nota('\nB4-B5 omitidas: no hay predicciones en outputs/predicciones/.')
    else:
        b4 = episodios(pred)
        guardar(b4, 't_b4_episodios',
                'Episode-conditional performance. The WHO and Peruvian values '
                'are 24-h standards applied here to hourly values as an '
                'operational alert proxy, not as a compliance assessment.')
        b7 = descomponer_persistencia(pred)
        if not b7.empty:
            guardar(b7, 't_b7_persistencia_acf',
                    'Decomposition of the persistence forecast error into the '
                    'standard deviation of the series and its autocorrelation '
                    'at each horizon, using the exact identity '
                    '$E[(y_{t+h}-y_t)^2]=\\sigma_{t+h}^2+\\sigma_t^2'
                    '-2\\rho(h)\\sigma_t\\sigma_{t+h}+\\Delta\\mu^2$.')
        b5 = por_banda(pred)
        guardar(b5, 't_b5_error_por_banda',
                'Forecast error stratified by observed concentration band '
                '($\\mu$g\\,m$^{-3}$). Bias is the mean of observed minus '
                'predicted, so a POSITIVE value means the model underestimates.')

    if rej:
        b6 = sensibilidad_log(rej)
        if not b6.empty:
            guardar(b6, 't_b6_sensibilidad_log',
                    'Sensitivity of Multiple Linear Regression to a '
                    'logarithmic transformation of the response. Predictions '
                    'are back-transformed before the metrics are computed.')

    (REV / 'resumen_fase1b.txt').write_text('\n'.join(reg) + '\n')
    nota(f'\nTodo en {REV}')
    print(f'\nResumen de consola en {REV / "resumen_fase1b.txt"}')


if __name__ == '__main__':
    main()
