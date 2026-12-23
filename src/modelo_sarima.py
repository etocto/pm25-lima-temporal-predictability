"""SARIMA como modelo estadístico convencional, vía SARIMAX en espacio de estados.

Cuatro decisiones de diseño que conviene tener presentes:

1. NO se imputa. SARIMAX es un modelo de espacio de estados: el filtro de Kalman
   trata las horas faltantes como observaciones no disponibles y propaga el
   estado a través de ellas. Rellenar los huecos con un imputador transversal
   (tipo MICE) degrada la estimación — medido en estos datos: infla la varianza
   de innovación ~32 % y hunde el coeficiente autorregresivo de 0.577 a 0.357.

2. Un solo ajuste sirve para TODOS los horizontes. El pronóstico a h pasos desde
   cada origen se obtiene propagando el estado filtrado h veces con la matriz de
   transición. Verificado contra `res.forecast()` con error ~1e-15.

3. Separación estricta entre PARÁMETROS y ESTADO. Los parámetros se estiman solo
   con el pliegue de entrenamiento. El estado se refiltra después con las
   observaciones realmente disponibles hasta cada origen. Eso no es fuga: los
   parámetros ya están fijos, y es exactamente lo que hacen los modelos
   tabulares, cuyos retardos en un origen de prueba son observaciones reales.
   Sin esta separación el filtro atraviesa el bloque de prueba a ciegas y
   revierte a la media (R^2 ~ 0), lo que sería una comparación injusta.

4. Se usa el estado FILTRADO, que en el instante t solo incorpora observaciones
   hasta t. SARIMA nunca mira el futuro, sea cual sea el esquema de partición.
   El modo 'suavizado' (config.SARIMA_MODO) activa la variante de interpolación,
   que sí usa observaciones posteriores; sirve como demostración suplementaria.
"""
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

warnings.filterwarnings('ignore')
from statsmodels.tsa.statespace.sarimax import SARIMAX


def _construir(serie):
    return SARIMAX(serie,
                   order=C.SARIMA_ORDEN,
                   seasonal_order=C.SARIMA_ORDEN_ESTACIONAL,
                   trend=C.SARIMA_TENDENCIA,
                   enforce_stationarity=C.SARIMA_ENFORCE,
                   enforce_invertibility=C.SARIMA_ENFORCE)


def _ajustar(serie):
    """Estima SARIMAX sobre la serie enmascarada (NaN = no disponible)."""
    res = _construir(serie).fit(disp=False, maxiter=C.SARIMA_MAXITER)
    # Guarda de estabilidad: si la matriz de transición tiene radio espectral
    # >= 1, propagar el estado h pasos diverge y las predicciones no significan
    # nada. Preferimos registrar la celda como fallida antes que emitir basura.
    # (Sin enforce_stationarity se midió un radio de 1.070 frente a 0.999 con él.)
    T = res.filter_results.transition[:, :, 0]
    radio = float(np.max(np.abs(np.linalg.eigvals(T))))
    if not np.isfinite(radio) or radio >= 1.0:
        raise ValueError(f'transición inestable (radio espectral={radio:.4f})')
    return res


def _propagar(res, h):
    """y_hat_{t+h} para todo t, propagando el estado filtrado h pasos."""
    ss = res.filter_results
    Tm = ss.transition[:, :, 0]
    Zm = ss.design[:, :, 0]
    cm = ss.state_intercept[:, 0]
    obs_int = (ss.obs_intercept[0, 0] if ss.obs_intercept.shape[1] == 1
               else ss.obs_intercept[0, :])

    x = ss.filtered_state.copy()          # (k_states, nobs)
    for _ in range(h):
        x = Tm @ x + cm[:, None]
    return (Zm @ x).ravel() + obs_int


def _estimar(res):
    """Estimación del nivel en cada t usando TODA la muestra (modo interpolación)."""
    ss = res.smoother_results if hasattr(res, 'smoother_results') else res.filter_results
    Zm = ss.design[:, :, 0]
    obs_int = (ss.obs_intercept[0, 0] if ss.obs_intercept.shape[1] == 1
               else ss.obs_intercept[0, :])
    return (Zm @ ss.smoothed_state).ravel() + obs_int


def predecir(serie_horaria, ts_train, ts_test, horizontes, modo=None,
             max_obs=None):
    """Ajusta una vez y devuelve {h: predicciones alineadas con ts_test}.

    serie_horaria : pd.Series sobre la rejilla horaria completa (con NaN)
    ts_train      : marcas temporales del pliegue de entrenamiento
    ts_test       : marcas temporales de los orígenes de pronóstico
    horizontes    : lista de h
    """
    modo = modo or C.SARIMA_MODO
    idx = serie_horaria.index
    tr = pd.DatetimeIndex(ts_train)
    te = pd.DatetimeIndex(ts_test)

    # Enmascarar: solo las marcas del pliegue de entrenamiento quedan observadas.
    obs = pd.Series(np.nan, index=idx)
    obs.loc[tr] = serie_horaria.loc[tr].values

    # Ventana de trabajo: debe cubrir el entrenamiento Y todos los orígenes de
    # prueba, porque el filtro necesita recorrer hasta cada origen para tener
    # allí el estado desde el que se propaga.
    ini = min(tr.min(), te.min())
    fin = max(tr.max(), te.max()) + pd.Timedelta(hours=max(horizontes))
    obs = obs.loc[ini:fin]

    # Recorte por costo, POR LA IZQUIERDA y contando observaciones válidas, no
    # filas. Recortar por longitud sería un error: en origen móvil el
    # entrenamiento está al principio de la ventana y el recorte se quedaría
    # con puro bloque de prueba enmascarado (cero observaciones).
    tope = max_obs or C.SARIMA_MAX_OBS
    if tope:
        val = np.flatnonzero(obs.notna().values)
        if len(val) > tope:
            obs = obs.iloc[val[len(val) - tope]:]

    # Nunca recortar más allá del primer origen de prueba: el filtro necesita
    # llegar hasta él. En esquemas donde el bloque de prueba precede al
    # entrenamiento (bloques contiguos, un-año-fuera) el recorte lo dejaría fuera.
    if obs.index[0] > te.min():
        obs = pd.Series(np.nan, index=idx).loc[te.min():fin]
        dentro = tr[tr >= te.min()]
        obs.loc[dentro] = serie_horaria.loc[dentro].values

    n_val = int(obs.notna().sum())
    if n_val < C.SARIMA_MIN_OBS:
        raise ValueError(f'muy pocas observaciones para SARIMA: {n_val}')

    # --- (1) PARÁMETROS: estimados SOLO con el pliegue de entrenamiento ---
    res_fit = _ajustar(obs)

    # --- (2) ESTADO: se refiltra con las observaciones REALMENTE disponibles ---
    real = serie_horaria.loc[obs.index[0]:obs.index[-1]]
    res = _construir(real).filter(res_fit.params)

    pos = pd.Series(np.arange(len(real)), index=real.index)

    salida = {}
    for h in horizontes:
        if modo == 'suavizado':
            # Interpolación: estima y_{t+h} usando toda la muestra, incluidas
            # observaciones POSTERIORES. Variante de fuga, suplementaria.
            est = _estimar(res)
            k = pos.reindex(te + pd.Timedelta(hours=h)).values
        else:
            # Pronóstico honesto: estado filtrado en t, propagado h pasos.
            est = _propagar(res, h)
            k = pos.reindex(te).values

        p = np.full(len(te), np.nan)
        ok = ~pd.isna(k)
        p[ok] = est[k[ok].astype(int)]
        p[~np.isfinite(p)] = np.nan
        salida[h] = p
    return salida
