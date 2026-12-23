"""PASO 4 — Figuras del manuscrito (PDF vectorial + PNG de control).

    python src/paso4_figuras.py

Paleta validada con verificador de contraste y seguridad para daltonismo:
rampa azul ordinal de 5 pasos para los esquemas (tienen orden natural, de más
permisivo a más estricto) y 4 tonos categóricos para las estaciones.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

# ------------------------------------------------------------------ paleta
RAMPA = ['#86b6ef', '#5598e7', '#2a78d6', '#1c5cab', '#104281']   # ordinal
CAT   = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']              # categórico
TINTA, TINTA2, TENUE = '#0b0b0b', '#52514e', '#898781'
REJILLA, EJE, FONDO = '#e1e0d9', '#c3c2b7', '#fcfcfb'

plt.rcParams.update({
    'figure.facecolor': FONDO, 'axes.facecolor': FONDO, 'savefig.facecolor': FONDO,
    'font.family': 'DejaVu Sans', 'font.size': 8,
    'axes.edgecolor': EJE, 'axes.linewidth': .8, 'axes.labelcolor': TINTA2,
    'xtick.color': TENUE, 'ytick.color': TENUE, 'text.color': TINTA,
    'axes.grid': True, 'grid.color': REJILLA, 'grid.linewidth': .6,
    'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'pdf.fonttype': 42,
})

HON = C.ESQUEMA_HONESTO
ESQ = ['holdout_aleatorio', 'kfold_aleatorio', 'blocked_cv', 'purged_kfold', 'loyo']
ETIQ = {'holdout_aleatorio': 'Retención\naleatoria', 'kfold_aleatorio': '$k$-fold\naleatorio',
        'blocked_cv': 'Bloques\ncontiguos', 'purged_kfold': 'Bloques con\npurga y embargo',
        'loyo': 'Un año\nfuera', 'walk_forward': 'Origen móvil'}
MET = {'NaiveEstacional': 'Naive est.', 'Climatologia': 'Climatología'}


def guardar(fig, nombre):
    fig.savefig(C.FIG / f'{nombre}.pdf', bbox_inches='tight')
    fig.savefig(C.FIG / f'{nombre}.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('  ->', nombre)


opt = pd.read_csv(C.TAB / 'optimismo.csv')
ESQ = [e for e in ESQ if e in set(opt.esquema)]

# ================================ Fig 1 — optimismo por esquema y tarea
tareas = [(t, l) for t, l in [('pronostico', 'Tarea 1: pronóstico'),
                              ('espacial', 'Tarea 2: reconstrucción espacial')]
          if t in set(opt.tarea)]
fig, axes = plt.subplots(1, len(tareas), figsize=(3.7*len(tareas), 3.1), sharey=True,
                         squeeze=False)
axes = axes[0]
rng = np.random.default_rng(C.SEMILLA)
for ax, (tarea, tit) in zip(axes, tareas):
    sub = opt[(opt.tarea == tarea) & opt.esquema.isin(ESQ) & opt.d_r2.notna()]
    bp = ax.boxplot([sub[sub.esquema == e].d_r2.values for e in ESQ],
                    positions=range(len(ESQ)), widths=.6, patch_artist=True,
                    showfliers=False, medianprops=dict(color=FONDO, lw=1.4),
                    whiskerprops=dict(color=EJE, lw=.8),
                    capprops=dict(color=EJE, lw=.8), boxprops=dict(lw=0))
    for caja, c in zip(bp['boxes'], RAMPA):
        caja.set_facecolor(c)
    for i, e in enumerate(ESQ):
        v = sub[sub.esquema == e].d_r2.values
        ax.scatter(np.full(len(v), i) + rng.normal(0, .07, len(v)), v,
                   s=5, color=TINTA, alpha=.28, lw=0, zorder=3)
    ax.axhline(0, color=TINTA2, lw=1.1, zorder=2)
    ax.set_xticks(range(len(ESQ)))
    ax.set_xticklabels([ETIQ[e] for e in ESQ], fontsize=6.5)
    ax.set_title(tit, fontsize=8.5, color=TINTA, pad=6)
    ax.set_axisbelow(True); ax.grid(axis='x', visible=False)
axes[0].set_ylabel('Optimismo  $\\Delta R^2$  vs. origen móvil', fontsize=8)
axes[0].text(.02, .97, 'sobrestima', transform=axes[0].transAxes, va='top',
             fontsize=6.5, color=TINTA2)
axes[0].text(.02, .03, 'subestima', transform=axes[0].transAxes, va='bottom',
             fontsize=6.5, color=TINTA2)
guardar(fig, 'fig1_optimismo')

# ================== Fig 2 — R2 del esquema frente al R2 honesto
fig, axes = plt.subplots(1, len(ESQ), figsize=(1.95*len(ESQ), 2.35),
                         sharex=True, sharey=True, squeeze=False)
axes = axes[0]
base = opt[opt.esquema.isin(ESQ) & opt.r2.notna() & opt.r2_hon.notna()]
lo = float(min(base.r2.min(), base.r2_hon.min(), -.2)) - .05
hi = float(max(base.r2.max(), base.r2_hon.max(), .9)) + .05
for ax, e, c in zip(axes, ESQ, RAMPA):
    s = base[base.esquema == e]
    ax.plot([lo, hi], [lo, hi], color=TENUE, lw=.9, ls=(0, (4, 3)), zorder=1)
    ax.scatter(s.r2_hon, s.r2, s=13, color=c, alpha=.85, lw=.4,
               edgecolor=FONDO, zorder=3)
    ax.set_title(ETIQ[e].replace('\n', ' '), fontsize=7.5, color=TINTA, pad=5)
    ax.text(.05, .93, f'{(s.r2 > s.r2_hon).mean()*100:.0f}% por encima',
            transform=ax.transAxes, fontsize=6.5, color=TINTA2, va='top')
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
    ax.set_xlabel('$R^2$ origen móvil', fontsize=7); ax.set_axisbelow(True)
axes[0].set_ylabel('$R^2$ del esquema', fontsize=7)
guardar(fig, 'fig2_dispersion')


# ============= Fig 3 — diagramas de diferencia crítica (Nemenyi)
def panel_cd(ax, rangos, cd, titulo):
    mods, val = list(rangos.index), rangos.values
    k = len(mods); lo_, hi_ = .8, k + .2
    nfil = int(np.ceil(k/2))
    ax.set_xlim(lo_, hi_); ax.set_ylim(-(nfil*.42 + .3), 1.15); ax.axis('off')
    ax.plot([lo_, hi_], [0, 0], color=TINTA2, lw=1.1)
    for x in range(1, k+1):
        ax.plot([x, x], [0, .16], color=TINTA2, lw=1)
        ax.text(x, .3, str(x), ha='center', fontsize=6.5, color=TENUE)
    orden = np.argsort(val)
    izq, der = orden[:nfil], orden[nfil:][::-1]
    for lado, idxs, xtxt, ha in ((-1, izq, lo_+.05, 'right'), (1, der, hi_-.05, 'left')):
        for j, i in enumerate(idxs):
            y = -.42*(j+1)
            ax.plot([val[i], val[i]], [0, y], color=EJE, lw=.8)
            ax.plot([val[i], lo_+.1 if lado < 0 else hi_-.1], [y, y], color=EJE, lw=.8)
            txt = MET.get(mods[i], mods[i])
            ax.text(xtxt, y, f'{txt} ' if lado < 0 else f' {txt}',
                    ha=ha, va='center', fontsize=6.8, color=TINTA)
    srt = np.sort(val); grupos = []
    for a in range(k):
        b = a
        while b+1 < k and srt[b+1]-srt[a] <= cd:
            b += 1
        if b > a:
            grupos.append((srt[a], srt[b]))
    fus = []
    for g in grupos:
        if not fus or g[1] > fus[-1][1]:
            fus.append(g)
    for j, (a, b) in enumerate(fus):
        ax.plot([a-.03, b+.03], [.55+j*.22]*2, color=TINTA, lw=2.6,
                solid_capstyle='round')
    ax.text(lo_, 1.08, titulo, fontsize=8, color=TINTA, ha='left', va='top')
    ax.text(hi_, 1.08, f'CD = {cd:.2f}', fontsize=6.8, color=TENUE, ha='right', va='top')


f_rk, f_fr = C.TAB / 't4_rangos.csv', C.TAB / 't4_friedman.csv'
if f_rk.exists() and f_fr.exists():
    rk = pd.read_csv(f_rk, index_col=0)
    fr = pd.read_csv(f_fr).set_index('esquema')
    paneles = [e for e in ['kfold_aleatorio', 'holdout_aleatorio', HON] if e in rk.columns]
    if paneles:
        fig, axes = plt.subplots(len(paneles), 1, figsize=(6.6, 1.55*len(paneles)),
                                 squeeze=False)
        for ax, e in zip(axes[:, 0], paneles):
            panel_cd(ax, rk[e].dropna().sort_values(), float(fr.loc[e, 'CD']),
                     ETIQ[e].replace('\n', ' '))
        guardar(fig, 'fig3_diferencia_critica')
else:
    print('  (fig3 omitida: falta t4_rangos.csv — corre el PASO 3 con un perfil mayor)')

# ================================ Fig 4 — deriva temporal
f_psi, f_dep = C.TAB / 'deriva_psi.csv', C.TAB / 'deriva_dependencia.csv'
if f_psi.exists() and f_dep.exists():
    psi = pd.read_csv(f_psi, index_col=0)
    dep = pd.read_csv(f_dep)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.9),
                                 gridspec_kw={'width_ratios': [1, 1.25]})
    cmap = LinearSegmentedColormap.from_list('azules', ['#eef4fd'] + RAMPA)
    M = psi.values
    a1.imshow(M, cmap=cmap, norm=Normalize(0, max(1.05, float(np.nanmax(M)))),
              aspect='auto')
    a1.set_xticks(range(psi.shape[1])); a1.set_xticklabels(psi.columns, fontsize=7)
    a1.set_yticks(range(psi.shape[0])); a1.set_yticklabels(psi.index, fontsize=7)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            a1.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=7,
                    color=FONDO if M[i, j] > .45 else TINTA)
    a1.set_title(f'PSI respecto a {psi.columns[0]}', fontsize=8.5, color=TINTA, pad=6)
    a1.grid(False)
    a1.text(-.4, psi.shape[0]-.25, 'umbral severo: 0,25', fontsize=6.5, color=TENUE)

    for c, est in zip(CAT, dep.estacion.unique()):
        s = dep[dep.estacion == est]
        a2.plot(s.anio, s.r_vecinas, marker='o', ms=4.5, lw=2, color=c,
                markeredgecolor=FONDO, markeredgewidth=.8)
        a2.text(s.anio.values[-1]+.06, s.r_vecinas.values[-1], est, fontsize=7,
                color=TINTA, va='center')
    a2.set_xticks(sorted(dep.anio.unique()))
    a2.set_xlim(min(dep.anio)-.15, max(dep.anio)+.55)
    a2.set_ylabel('$r$ con el promedio de las vecinas', fontsize=7.5)
    a2.set_title('Deriva de la estructura de dependencia', fontsize=8.5,
                 color=TINTA, pad=6)
    a2.set_axisbelow(True); a2.grid(axis='x', visible=False)
    guardar(fig, 'fig4_deriva')
else:
    print('  (fig4 omitida: corre antes el PASO 1)')

print(f'\nFiguras en {C.FIG}')
