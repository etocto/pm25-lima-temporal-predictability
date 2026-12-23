"""Las tres figuras del manuscrito, en inglés, desde las métricas agrupadas.

    python3 src/figuras_manuscrito.py

Escribe en `outputs/figuras/` y, con los mismos nombres que espera el .tex:

    fig2_horizon.pdf      exactitud frente al horizonte (RMSE y R2)
    fig3_improvement.pdf  destreza frente a la mejor referencia ingenua
    fig4_series.pdf       episodio de una semana en STA, pronóstico a 24 h

De cada una se guarda además un .png a 200 ppp para revisarla en pantalla sin
abrir el PDF. El .tex referencia los .pdf.

Decisiones de diseño, por si hay que defenderlas:

1. El eje de horizontes es CATEGÓRICO, no logarítmico. Solo hay cuatro
   horizontes; un eje continuo insinúa una curva que no se midió e invita a
   interpolar entre 24 y 72 h, donde no hay datos.

2. La persistencia va en gris y discontinua, no en un color de serie. No es
   un modelo más: es la referencia contra la que se mide todo lo demás, y
   separarla visualmente evita que el lector la compare como a un competidor.
   Deja además seis ranuras de color para los seis modelos ajustados, lo que
   mejora la separación entre ellos.

3. Cada serie lleva color, marcador y patrón de línea propios. La redundancia
   no es decorativa: la revista se imprime en escala de grises, y un lector
   con deficiencia de visión cromática debe poder leer la figura. La paleta
   está validada para protanopía, deuteranopía y tritanopía.

4. Nada de doble eje. RMSE y R2 van en paneles separados.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import matplotlib.dates as mdates

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

REV = C.OUT / 'revision'
FIG = C.FIG
FIG.mkdir(parents=True, exist_ok=True)

H = [1, 6, 24, 72]
ETIQ_H = ['1 h', '6 h', '24 h', '72 h']

TINTA = '#191919'       # texto principal
TINTA2 = '#666666'      # texto secundario, ejes, rejilla
REJILLA = '#e3e3e3'

# Paleta categórica validada (ver cabecera). Orden fijo, nunca ciclado.
ESTILO = {
    'Persistencia': dict(nombre='Persistence',   color=TINTA2,    ls=(0, (5, 3)), m='o'),
    'ARIMA':        dict(nombre='ARIMA',         color='#257de0', ls='-',  m='s'),
    'MLR':          dict(nombre='MLR',           color='#f47230', ls='-',  m='D'),
    'RF':           dict(nombre='Random Forest', color='#00b894', ls='-',  m='^'),
    'XGBoost':      dict(nombre='XGBoost',       color='#f2a600', ls='-',  m='v'),
    'LSTM':         dict(nombre='LSTM',          color='#ee7fac', ls='-',  m='P'),
    'GRU':          dict(nombre='GRU',           color='#008a17', ls='-',  m='X'),
}
ORDEN = list(ESTILO)

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 9,
    'axes.labelsize': 9.5, 'axes.titlesize': 10,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8.5,
    'axes.edgecolor': TINTA2, 'axes.labelcolor': TINTA,
    'xtick.color': TINTA2, 'ytick.color': TINTA2, 'text.color': TINTA,
    'axes.linewidth': 0.7, 'lines.linewidth': 2.0, 'lines.markersize': 5.5,
    'figure.dpi': 110, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})


def limpiar(ax, eje_y=True):
    """Ejes recesivos: sin marco superior ni derecho, rejilla tenue detrás."""
    for lado in ('top', 'right'):
        ax.spines[lado].set_visible(False)
    if eje_y:
        ax.grid(axis='y', color=REJILLA, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.7)


def guardar(fig, nombre):
    for ext, kw in (('pdf', {}), ('png', dict(dpi=200))):
        fig.savefig(FIG / f'{nombre}.{ext}', **kw)
    plt.close(fig)
    print(f'  -> {nombre}.pdf  /  {nombre}.png')


def cargar_agregado():
    f = REV / 't_s6_agregado_pooled.csv'
    if not f.exists():
        sys.exit(f'FALTA {f}. Corre antes src/fase1a_revision.py.')
    d = pd.read_csv(f)
    return d[d.modelo.isin(ORDEN)]


# ========================================================================= fig2
def fig_horizonte(agg):
    """Exactitud frente al horizonte: RMSE y R2, eje categórico."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    x = np.arange(len(H))

    for ax, col, etiq in ((axes[0], 'RMSE_pooled', 'RMSE ($\\mu$g m$^{-3}$)'),
                          (axes[1], 'R2_pooled', '$R^2$')):
        for m in ORDEN:
            e = ESTILO[m]
            g = agg[agg.modelo == m].set_index('horizonte')
            y = [g[col].get(h, np.nan) for h in H]
            # Los recurrentes no se evaluaron en h=6: la línea se interrumpe
            # en vez de interpolar sobre un hueco que no se midió.
            ax.plot(x, y, color=e['color'], ls=e['ls'], marker=e['m'],
                    label=e['nombre'], zorder=3,
                    markeredgecolor='white', markeredgewidth=0.6)
        ax.set_xticks(x); ax.set_xticklabels(ETIQ_H)
        ax.set_xlabel('Forecast horizon')
        ax.set_ylabel(etiq)
        ax.set_xlim(-0.25, len(H)-0.75)
        limpiar(ax)

    axes[1].axhline(0, color=TINTA2, lw=0.7, ls=':', zorder=2)
    # Límites calculados, nunca fijos: si una serie saliera del rango previsto
    # la figura la recortaría en silencio, que es la peor manera de fallar.
    r2 = agg.R2_pooled.dropna()
    axes[1].set_ylim(min(-0.05, r2.min()-0.05), max(1.0, r2.max()+0.05))
    axes[1].yaxis.set_major_locator(MultipleLocator(0.2))

    for ax, t in zip(axes, ('(a)', '(b)')):
        ax.set_title(t, loc='left', color=TINTA, fontweight='bold', pad=6)

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=7, frameon=False,
               bbox_to_anchor=(0.5, -0.09), handlelength=2.4, columnspacing=1.4)
    fig.tight_layout(w_pad=2.2)
    guardar(fig, 'fig2_horizon')


# ========================================================================= fig3
def fig_mejora(agg):
    """Reducción de RMSE frente a la mejor referencia ingenua de cada horizonte."""
    f = REV / 't_s4_referencias_naive.csv'
    if not f.exists():
        sys.exit(f'FALTA {f}. Corre antes src/fase1a_revision.py.')
    s4 = pd.read_csv(f)
    mejor = {h: float(s4[s4.horizonte == h].RMSE.min()) for h in H}
    nombre_mejor = {h: s4.loc[s4[s4.horizonte == h].RMSE.idxmin(), 'Reference']
                    for h in H}

    modelos = [m for m in ORDEN if m != 'Persistencia']
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    x = np.arange(len(H))
    ancho = 0.8/len(modelos)

    valores = {}
    for m in modelos:
        g = agg[agg.modelo == m].set_index('horizonte')
        valores[m] = [100*(mejor[h]-g.RMSE_pooled.get(h, np.nan))/mejor[h]
                      for h in H]
    todos = np.array([v for vs in valores.values() for v in vs], dtype=float)
    fin = todos[np.isfinite(todos)]
    rango = (fin.max() - min(0.0, fin.min())) or 1.0

    for i, m in enumerate(modelos):
        e = ESTILO[m]
        v = valores[m]
        pos = x - 0.4 + ancho*(i+0.5)
        ax.bar(pos, v, ancho*0.86, color=e['color'], label=e['nombre'],
               zorder=3, linewidth=0)
        for px, pv in zip(pos, v):
            if np.isnan(pv):
                ax.text(px, 0.02*rango, 'n/a', ha='center', va='bottom',
                        fontsize=6.5, color=TINTA2, rotation=90, zorder=4)
            else:
                ax.text(px, pv + (0.02 if pv >= 0 else -0.02)*rango,
                        f'{pv:.1f}', ha='center',
                        va='bottom' if pv >= 0 else 'top',
                        fontsize=6.3, color=TINTA2, zorder=4)

    ax.axhline(0, color=TINTA, lw=0.9, zorder=4)
    ax.set_xticks(x)
    corto = {'Persistence': 'persistence', 'Seasonal naive': 'seasonal naive',
             'Hour-of-day climatology': 'climatology'}
    ax.set_xticklabels([f'{e}\nvs {corto.get(nombre_mejor[h], nombre_mejor[h])}'
                        for e, h in zip(ETIQ_H, H)])
    ax.set_xlabel('Forecast horizon, and the strongest naive rule at it')
    ax.set_ylabel('RMSE reduction (%)')
    # Holgura calculada para que las etiquetas de valor quepan dentro del eje.
    ax.set_ylim(min(0.0, fin.min()) - 0.12*rango, fin.max() + 0.12*rango)
    limpiar(ax)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.40), ncol=6,
              frameon=False, columnspacing=1.2, handlelength=1.3,
              handleheight=0.9)
    fig.tight_layout()
    guardar(fig, 'fig3_improvement')


# ========================================================================= fig4
def fig_episodio(est='STA', h=24, dias=7):
    """Una semana de pronósticos a 24 h en STA, contra el instante pronosticado.

    El eje horizontal es el INSTANTE PRONOSTICADO (t+h), no el origen. Es la
    lectura natural —cada punto dice qué se observó y qué se había predicho
    para esa hora— y evita la ambigüedad que un revisor señaló en la versión
    enviada. Con este eje, el retraso de la persistencia se ve tal cual es:
    repite el valor de veinticuatro horas antes.
    """
    esq = getattr(C, 'ESQUEMA_HONESTO', 'walk_forward')
    series = {}
    for m in ('Persistencia', 'MLR', 'XGBoost'):
        trozos = []
        for f in sorted(C.PRED.glob(f'pronostico_{est}_{h}_{esq}_{m}_*.npy')):
            a = np.load(f)
            if a.ndim == 2 and a.shape[1] >= 3:
                trozos.append(pd.DataFrame({
                    'origen': pd.to_datetime(a[:, 2].astype('int64'), unit='h'),
                    'y': a[:, 0], 'p': a[:, 1]}))
        if trozos:
            d = pd.concat(trozos).sort_values('origen')
            d['valido'] = d.origen + pd.Timedelta(hours=h)
            series[m] = d.set_index('valido')
    if 'MLR' not in series:
        print('  aviso: no hay predicciones para la fig. 4; se omite')
        return

    # Ventana: la semana con la concentración observada más alta del último
    # pliegue, que es el periodo genuinamente fuera de muestra más reciente.
    base = series['MLR']
    ult = base.index.max() - pd.Timedelta(days=120)
    cand = base[base.index >= ult]
    centro = cand.y.idxmax()
    # La ventana se centra en el máximo, pero se recorta al tramo con datos:
    # sin esto, un máximo cerca del borde deja medio panel en blanco.
    t0, t1 = base.index.min(), base.index.max()
    ini = max(t0, centro - pd.Timedelta(days=dias/2))
    fin = min(t1, ini + pd.Timedelta(days=dias))
    ini = max(t0, fin - pd.Timedelta(days=dias))

    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    obs = base.loc[ini:fin, 'y']
    ax.plot(obs.index, obs.values, color=TINTA, lw=2.2, label='Observed',
            zorder=5)
    for m in ('Persistencia', 'MLR', 'XGBoost'):
        if m not in series:
            continue
        e = ESTILO[m]
        g = series[m].loc[ini:fin, 'p']
        ax.plot(g.index, g.values, color=e['color'], ls=e['ls'], lw=1.8,
                label=e['nombre'], zorder=4)

    ax.set_xlabel(f'Time of the forecast valid hour (t + {h} h)')
    ax.set_ylabel('PM$_{2.5}$ ($\\mu$g m$^{-3}$)')
    # El eje se ajusta a los datos que realmente hay en la ventana: si el
    # tramo empieza o termina dentro de un hueco, fijar los extremos nominales
    # dejaría franjas vacías que un lector interpretaría como concentración
    # desconocida en vez de como ausencia de registro.
    ini, fin = obs.index.min(), obs.index.max()
    ax.set_xlim(ini, fin)
    # Holgura superior para que la leyenda no se apoye sobre los picos.
    alto = max([obs.max()] + [series[m].loc[ini:fin, 'p'].max()
                              for m in series])
    ax.set_ylim(0, alto*1.28)
    limpiar(ax)
    ax.legend(loc='upper left', ncol=4, frameon=False, handlelength=2.2,
              columnspacing=1.4)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    ax.xaxis.set_major_locator(mdates.DayLocator())
    fig.tight_layout()
    guardar(fig, 'fig4_series')
    print(f'     ventana: {ini:%d %b %Y} a {fin:%d %b %Y}, '
          f'máximo observado {obs.max():.0f} µg/m3')


def main():
    print('=== Figuras del manuscrito (inglés, métricas agrupadas) ===\n')
    agg = cargar_agregado()
    fig_horizonte(agg)
    fig_mejora(agg)
    fig_episodio()
    print(f'\nTodo en {FIG}')
    print('Copia los tres .pdf junto al manuscrito para compilarlo.')


if __name__ == '__main__':
    main()
