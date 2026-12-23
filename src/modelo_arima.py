"""ARIMA(24,0,0) como modelo estadístico convencional, en espacio de estados.

Reemplazo directo de `modelo_sarima`: misma firma de `predecir`, mismas cuatro
decisiones de diseño, mismo tratamiento de los huecos. Lo que cambia es la
especificación y, con ella, el costo y la estabilidad numérica.

Por qué AR(24) y no una especificación estacional explícita:

- Un polinomio autorregresivo de orden 24 abarca el ciclo diurno completo, de
  modo que la dependencia de 24 horas está DENTRO del modelo; no hace falta un
  término estacional separado para capturarla. El coeficiente del rezago 24 es
  directamente interpretable como la persistencia de la hora del día.

- Es numéricamente plácido. La especificación estacional (2,0,1)(1,0,1,24)
  requiere optimizar una verosimilitud con partes de media móvil, y en estos
  datos llegó a devolver un radio espectral de 1.070 sin restringir las raíces,
  con lo que propagar el estado a h pasos diverge. AR(24) estimado con un
  arranque de Yule-Walker converge en pocas iteraciones.

- Es mucho más barato. Un AR puro no tiene superficie de verosimilitud con
  mesetas de MA, así que `ARIMA_MAXITER` puede ser 10 en lugar de 50. Medido
  sobre una serie sintética con 10 % de huecos: subir de 10 a 50 iteraciones
  cambia el RMSE en la cuarta cifra significativa en los cuatro horizontes y
  cuesta un 65 % más de tiempo.

Una advertencia sobre el arranque de Yule-Walker, para no venderlo de más: en
esa misma prueba no aportó ni velocidad ni precisión frente al arranque por
defecto de statsmodels. Se conserva porque es barato y puede ayudar en series
peor condicionadas, pero NO debe describirse en el manuscrito como una pieza
de diseño que mejore el ajuste. Si al correr sobre los datos reales el
registro de DIAGNOSTICO no muestra diferencia, dilo así.

La especificación estacional NO se descarta: se conserva en `modelo_sarima.py`
y se activa poniendo `MODELO_ESTADISTICO = 'SARIMA'` en config.py, para
documentar en material suplementario que no mejora el resultado.

Las cuatro decisiones heredadas, que conviene tener presentes:

1. NO se imputa. El filtro de Kalman trata las horas faltantes como
   observaciones no disponibles y propaga el estado a través de ellas.

2. Un solo ajuste sirve para TODOS los horizontes. El pronóstico a h pasos
   desde cada origen se obtiene propagando el estado filtrado h veces con la
   matriz de transición.

3. Separación estricta entre PARÁMETROS y ESTADO. Los parámetros se estiman
   solo con el pliegue de entrenamiento. El estado se refiltra después con las
   observaciones realmente disponibles hasta cada origen. Eso no es fuga: los
   parámetros ya están fijos, y es exactamente lo que hacen los modelos
   tabulares, cuyos retardos en un origen de prueba son observaciones reales.

4. Se usa el estado FILTRADO, que en el instante t solo incorpora observaciones
   hasta t. El modo 'suavizado' activa la variante de interpolación, que sí usa
   observaciones posteriores; sirve como demostración suplementaria de fuga.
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
from statsmodels.regression.linear_model import yule_walker

ORDEN = getattr(C, 'ARIMA_ORDEN', (24, 0, 0))
TENDENCIA = getattr(C, 'ARIMA_TENDENCIA', 'c')
MAXITER = getattr(C, 'ARIMA_MAXITER', 10)
MAX_OBS = getattr(C, 'ARIMA_MAX_OBS', 8760)
MIN_OBS = getattr(C, 'ARIMA_MIN_OBS', 500)
ENFORCE = getattr(C, 'ARIMA_ENFORCE', True)
MODO = getattr(C, 'ARIMA_MODO', 'filtrado')

# Un registro por ajuste: convergencia, iteraciones, radio espectral. Lo lee
# paso2 al terminar para dejar constancia en outputs/, de modo que la carta de
# respuesta pueda afirmar algo verificable sobre la estimación.
DIAGNOSTICO = []


def _construir(serie):
    return SARIMAX(serie,
                   order=ORDEN,
                   trend=TENDENCIA,
                   enforce_stationarity=ENFORCE,
                   enforce_invertibility=ENFORCE)


def _arranque(serie, mod):
    """Punto de partida por Yule-Walker, para que la MLE converja en pocas
    iteraciones.

    Yule-Walker se calcula sobre las observaciones disponibles tratadas como
    contiguas. Eso es una APROXIMACIÓN: los huecos reales rompen la contigüidad,
    así que las autocovarianzas quedan ligeramente sesgadas. No importa, porque
    esto es solo un arranque —la verosimilitud exacta, que sí trata los huecos
    correctamente vía Kalman, es la que fija el resultado—. Si algo falla, se
    devuelve None y statsmodels usa su arranque por defecto.
    """
    p = ORDEN[0]
    v = serie.dropna().values.astype(float)
    if len(v) < max(10*p, MIN_OBS):
        return None
    try:
        mu = v.mean()
        rho, sigma = yule_walker(v - mu, order=p, method='mle')
        sp = np.concatenate(([mu*(1 - rho.sum())] if TENDENCIA == 'c' else [],
                             rho, [max(float(sigma)**2, 1e-8)]))
        if sp.shape[0] != len(mod.start_params) or not np.all(np.isfinite(sp)):
            return None
        return sp
    except Exception:
        return None


def _ajustar(serie):
    """Estima el AR sobre la serie enmascarada (NaN = no disponible)."""
    mod = _construir(serie)
    sp = _arranque(serie, mod)
    try:
        res = mod.fit(start_params=sp, disp=False, maxiter=MAXITER)
    except Exception:
        res = mod.fit(disp=False, maxiter=MAXITER)

    # Guarda de estabilidad: si la matriz de transición tiene radio espectral
    # >= 1, propagar el estado h pasos diverge y las predicciones no significan
    # nada. Preferimos registrar la celda como fallida antes que emitir basura.
    T = res.filter_results.transition[:, :, 0]
    radio = float(np.max(np.abs(np.linalg.eigvals(T))))
    if not np.isfinite(radio) or radio >= 1.0:
        raise ValueError(f'transición inestable (radio espectral={radio:.4f})')

    # Registro de diagnóstico. Con 26 parámetros la verosimilitud rara vez
    # marca convergencia formal dentro de un presupuesto corto de iteraciones,
    # y conviene poder decirlo con datos en la carta de respuesta: medido sobre
    # una serie sintética con 10 % de huecos, pasar de 10 a 50 iteraciones
    # cambia el RMSE en la cuarta cifra significativa en los cuatro horizontes.
    # Se informa, no se esconde.
    rv = getattr(res, 'mle_retvals', None) or {}
    DIAGNOSTICO.append(dict(
        arranque_yw=sp is not None,
        convergido=bool(rv.get('converged', False)),
        iteraciones=int(rv.get('iterations', rv.get('nit', -1)) or -1),
        radio_espectral=round(radio, 5),
        loglike=float(res.llf) if np.isfinite(res.llf) else np.nan,
        n_obs=int(serie.notna().sum())))
    d = DIAGNOSTICO[-1]
    print(f'         arima: n={d["n_obs"]} radio={d["radio_espectral"]:.4f} '
          f'conv={d["convergido"]} iter={d["iteraciones"]} '
          f'YW={"si" if d["arranque_yw"] else "no"}', flush=True)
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
    """Estimación del nivel en cada t usando TODA la muestra (interpolación)."""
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
    modo = modo or MODO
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
    tope = max_obs or MAX_OBS
    if tope:
        val = np.flatnonzero(obs.notna().values)
        if len(val) > tope:
            obs = obs.iloc[val[len(val) - tope]:]

    # Nunca recortar más allá del primer origen de prueba: el filtro necesita
    # llegar hasta él.
    if obs.index[0] > te.min():
        obs = pd.Series(np.nan, index=idx).loc[te.min():fin]
        dentro = tr[tr >= te.min()]
        obs.loc[dentro] = serie_horaria.loc[dentro].values

    n_val = int(obs.notna().sum())
    if n_val < MIN_OBS:
        raise ValueError(f'muy pocas observaciones para ARIMA: {n_val}')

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
