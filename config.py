"""Configuración central del proyecto.

Todo lo que se ajusta con frecuencia vive aquí. Los scripts de src/ no
contienen rutas ni parámetros codificados.
"""
from pathlib import Path

# ------------------------------------------------------------------ rutas
BASE    = Path(__file__).resolve().parent
DATA    = BASE / 'data' / 'PM25_SBJ_STA_SMP_SJL_2022-2025.csv'
OUT     = BASE / 'outputs'
TAB     = OUT / 'tablas'
FIG     = OUT / 'figuras'
PRED    = OUT / 'predicciones'      # vectores y/pred por pliegue
RAW     = OUT / 'resultados_crudos.csv'
for p in (OUT, TAB, FIG, PRED):
    p.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ datos
ESTACIONES = ['SBJ', 'STA', 'SMP', 'SJL']
COL_TIEMPO = 'FECHA_HORA'

# ------------------------------------------------- ingeniería de variables
RETARDOS   = [0, 1, 2, 3, 6, 12, 24, 48, 72, 168]   # incluye t (lag 0)
VENTANAS   = [6, 24, 168]                            # media y desv. móviles
EMBARGO    = 168                                     # horas, para purged k-fold
VENTANA_REC = 24                                     # horas de entrada a LSTM/GRU

# ===================================================================
#  MODELOS  —  taxonomía del manuscrito
# ===================================================================
# Brazo estadístico activo. 'ARIMA' es el que reporta el manuscrito:
# ARIMA(24,0,0), un polinomio autorregresivo que abarca el ciclo diurno
# completo. 'SARIMA' activa la especificación estacional explícita
# (2,0,1)(1,0,1,24), que se conserva para el chequeo suplementario que
# documenta que no mejora el resultado. Ambos escriben bajo su propia
# etiqueta, así que sus resultados conviven en resultados_crudos.csv.
MODELO_ESTADISTICO = 'ARIMA'

FAMILIAS = {
    'Baseline':         ['Persistencia'],
    'Estadístico':      [MODELO_ESTADISTICO],
    'Machine Learning': ['MLR', 'RF', 'XGBoost'],
    'Deep Learning':    ['LSTM', 'GRU'],
}
ORDEN_MODELOS = [m for fam in FAMILIAS.values() for m in fam]

# Referencias ingenuas adicionales, para material suplementario.
# Cuestan cómputo despreciable y cierran la objeción de que no se
# descartó la inercia de la serie. Ponlo en False para excluirlas.
INCLUIR_BASELINES_SECUNDARIOS = True
BASELINES_SECUNDARIOS = ['NaiveEstacional', 'Climatologia']

# Modelos aplicables a la tarea de reconstrucción espacial. El modelo
# estadístico, LSTM y GRU quedan fuera: la entrada es contemporánea, sin
# estructura secuencial.
MODELOS_ESPACIAL = ['MLR', 'RF', 'XGBoost']

# ------------------------------------------------- perfiles de ejecución
# Elige uno con:  python run_all.py --perfil medio
# Tiempos calibrados sobre un MacBook Pro con Apple Silicon (medido: el
# perfil 'rapido' tardó 1146 s, de los cuales ~1130 s fueron SARIMA).
PERFILES = {
    # ~20 min. Verifica que todo funciona antes de invertir tiempo.
    'rapido': dict(
        estaciones=['STA'],
        horizontes=[1, 24],
        modelos=['MLR', 'XGBoost'],
        usar_sarima=True,
        usar_recurrentes=False,
        sarima_max_obs=4380,          # 6 meses: mantiene la verificación corta
        k=3,
        tareas=['pronostico'],
    ),
    # ~3.5-4 h. Resultados preliminares defendibles.
    'medio': dict(
        estaciones=['SBJ', 'STA', 'SMP', 'SJL'],
        horizontes=[1, 24],
        modelos=['MLR', 'RF', 'XGBoost'],
        usar_sarima=True,
        usar_recurrentes=False,
        sarima_max_obs=8760,          # 1 año
        k=5,
        tareas=['pronostico', 'espacial'],
    ),
    # ~9-11 h. La grilla del manuscrito. Conviene lanzarlo de noche; es
    # reanudable, así que puedes cortarlo y retomarlo. El costo se reparte
    # casi por mitades entre SARIMA y las redes recurrentes.
    'completo': dict(
        estaciones=['SBJ', 'STA', 'SMP', 'SJL'],
        horizontes=[1, 6, 24, 72],
        modelos=['MLR', 'RF', 'XGBoost'],
        usar_sarima=True,
        usar_recurrentes=True,
        sarima_max_obs=8760,          # 1 año de entrenamiento por ajuste.
                                      # Con 8760 observaciones horarias sobran
                                      # grados de libertad para 7 parámetros y
                                      # cuesta la mitad que la ventana de 2 años.
        k=5,
        tareas=['pronostico', 'espacial'],
    ),
}
PERFIL_POR_DEFECTO = 'medio'

# Horizontes en los que se entrenan LSTM y GRU (son los modelos más costosos).
HORIZONTES_RECURRENTES = [1, 6, 24, 72]

# ===================================================================
#  ARIMA(24,0,0)  —  el brazo estadístico del manuscrito
# ===================================================================
# Un AR de orden 24 abarca el ciclo diurno completo, de modo que la
# dependencia de 24 h está dentro del modelo sin necesidad de un término
# estacional separado. El coeficiente del rezago 24 es interpretable como la
# persistencia de la hora del día.
ARIMA_ORDEN      = (24, 0, 0)
ARIMA_TENDENCIA  = 'c'

# Presupuesto de iteraciones. NO es arbitrario: medido sobre una serie
# sintética con 10 % de huecos, pasar de 10 a 50 iteraciones cambia el RMSE en
# la cuarta cifra significativa en los cuatro horizontes y cuesta 65 % más de
# tiempo. Con 26 parámetros el optimizador rara vez marca convergencia formal;
# el modelo registra ese hecho en lugar de ocultarlo.
ARIMA_MAXITER    = 10

ARIMA_MAX_OBS    = 8760     # 1 año por ajuste; controla el costo
ARIMA_MIN_OBS    = 500
ARIMA_ENFORCE    = True     # raíces dentro de la región estacionaria
ARIMA_MODO       = 'filtrado'   # ver SARIMA_MODO abajo


# ===================================================================
#  SARIMA  —  especificación estacional, para el chequeo suplementario
# ===================================================================
SARIMA_ORDEN            = (2, 0, 1)
SARIMA_ORDEN_ESTACIONAL = (1, 0, 1, 24)
SARIMA_TENDENCIA        = 'c'
SARIMA_MAXITER          = 50
SARIMA_MAX_OBS          = 17520    # 2 años; controla el costo por ajuste
SARIMA_MIN_OBS          = 500

# Restringe las raíces del polinomio AR dentro de la región estacionaria.
# NO lo pongas en False: sin la restricción el optimizador puede devolver un
# radio espectral > 1 y la propagación del estado a h pasos diverge
# (medido: radio 1.070 sin restricción frente a 0.999 con ella).
SARIMA_ENFORCE          = True

# 'filtrado'  -> pronóstico honesto: el estado en t solo usa datos hasta t.
#                SARIMA nunca mira el futuro, sea cual sea el esquema.
# 'suavizado' -> interpolación: estima y_{t+h} usando toda la muestra de
#                entrenamiento, incluidas observaciones posteriores.
#                Variante de fuga, para el análisis suplementario.
SARIMA_MODO = 'filtrado'

# ------------------------------------------------------------ hiperparámetros
# Fijos a propósito: optimizarlos por esquema introduciría un segundo canal
# de fuga (selección de modelo sobre el pliegue de prueba).
HP = dict(
    rf_arboles=60, rf_hoja_min=2,
    xgb_iter=300, xgb_lr=0.05, xgb_prof=6, xgb_submuestra=0.8,
    rec_oculto=32, rec_cabeza=32, rec_lr=1e-3,
    rec_lote=512, rec_epocas=60, rec_paciencia=8,
)

# ------------------------------------------------------------ reproducibilidad
SEMILLA = 0
N_JOBS  = 4           # núcleos para RF/XGBoost. Deliberadamente NO es -1:
                      # con PyTorch cargado en el mismo proceso, el paralelismo
                      # por hilos de sklearn puede entrar en interbloqueo con el
                      # OpenMP de torch en macOS. Súbelo si tu máquina lo tolera.
BOOT_B  = 2000        # réplicas del bootstrap de bloques
BOOT_L  = 168         # longitud de bloque (horas)
ALFA    = 0.05

# ------------------------------------------------- esquemas que se ejecutan
# El manuscrito enviado a Scientific Reports usa SOLO walk_forward. Los otros
# cinco esquemas (holdout_aleatorio, kfold_aleatorio, blocked_cv,
# purged_kfold, loyo) pertenecen al estudio de fuga de validación y no aportan
# ni una cifra al artículo, pero multiplican el costo de la grilla por seis.
# Pon None para volver a ejecutarlos todos.
ESQUEMAS_ACTIVOS = ['walk_forward']

# ---------------------------------------------------- esquema de referencia
# Protocolo temporalmente honesto contra el que se mide el optimismo.
ESQUEMA_HONESTO = 'walk_forward'
