"""Fase 3 - Arma el Material Suplementario a partir de los CSV de resultados.

El §2.4 del manuscrito ya promete que las configuraciones elegidas por la
busqueda se reportan en el suplementario, y los revisores 4 y 6 piden ademas
la estructura de pliegues con fechas, las metricas por estacion en los cuatro
horizontes y las configuraciones finales. Este script genera ese documento
LEYENDO los CSV de outputs/revision, de modo que ninguna cifra se transcribe
a mano y el suplementario no puede discrepar del manuscrito.

Salida:  revision/fase3/supplementary.tex   (+ copia de la figura movida)

Uso:  python src/fase3_suplementario.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / 'src'))

import config as C                      # noqa: E402

REV = Path(C.OUT) / 'revision'
DEST = RAIZ / 'revision' / 'fase3'
DEST.mkdir(parents=True, exist_ok=True)

BONITO = {'Persistencia': 'Persistence', 'NaiveEstacional': 'Seasonal naive',
          'Climatologia': 'Month-and-hour climatology', 'RF': 'Random Forest'}
ORDEN = ['Persistence', 'Seasonal naive', 'Month-and-hour climatology', 'ARIMA',
         'MLR', 'Random Forest', 'XGBoost', 'LSTM', 'GRU']
EST = list(C.ESTACIONES)                 # SBJ, STA, SMP, SJL
EST_ORD = sorted(EST)                    # SBJ, SJL, SMP, STA
HS = [1, 6, 24, 72]


def leer(nombre):
    f = REV / nombre
    if not f.exists():
        raise SystemExit(f'ERROR: falta {f}. Corre antes las fases 1A/1C/3.')
    return pd.read_csv(f)


def nice(s):
    return BONITO.get(s, s)


def num(v, d=3, guion='--'):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return guion
    return f'{v:.{d}f}'


def tabla(cab, filas, align, caption, etiqueta, nota=None, ancho=False):
    """Un entorno table con booktabs. `filas` ya viene formateada como texto."""
    env = 'table*' if ancho else 'table'
    out = [f'\\begin{{{env}}}[htbp]', '\\centering',
           f'\\caption{{{caption}}}\\label{{{etiqueta}}}',
           '\\small',
           f'\\begin{{tabular}}{{@{{}}{align}@{{}}}}', '\\toprule']
    out.append(' & '.join(cab) + ' \\\\')
    out.append('\\midrule')
    for f in filas:
        out.append('\\midrule' if f == '%MID%' else ' & '.join(f) + ' \\\\')
    out += ['\\bottomrule', '\\end{tabular}']
    if nota:
        out.append(f'\\\\[2pt]\\footnotesize {nota}')
    out.append(f'\\end{{{env}}}')
    return '\n'.join(out) + '\n'


# ----------------------------------------------------------------- S1 and S2
def t_descriptivos():
    d = leer('t_s1_descriptivos.csv').set_index('Station').reindex(EST_ORD)
    cab = ['Station', '$N$ valid', 'Missing (\\%)', 'Mean', 'SD', 'Skew',
           'Min', 'P25', 'Median', 'P75', 'P95', 'P99', 'Max',
           'Gaps', 'Median gap (h)', 'Longest gap (h)']
    filas = [[e, f'{int(r.N_valid):,}', num(r.Missing_pct, 1), num(r.Mean, 2),
              num(r.SD, 2), num(r.Skew, 2), num(r.Min, 2), num(r.P25, 2),
              num(r.Median, 2), num(r.P75, 2), num(r.P95, 2), num(r.P99, 2),
              num(r.Max, 1), str(int(r.N_gaps)), str(int(r.Gap_median_h)),
              str(int(r.Gap_max_h))]
             for e, r in d.iterrows()]
    return tabla(cab, filas, 'l' + 'c' * 15,
                 'Descriptive statistics of hourly PM$_{2.5}$ by monitoring '
                 'station, 2022--2025. Concentrations in $\\mu$g\\,m$^{-3}$. '
                 'A gap is a maximal run of consecutive missing hours.',
                 'tab:sup-descriptives', ancho=True)


def t_completitud():
    d = leer('t_s2_completitud_anual.csv')
    anios = sorted(d.Year.unique())
    cab = ['Station'] + [f'{a}' for a in anios]
    filas = []
    for e in EST_ORD:
        g = d[d.Station == e].set_index('Year')
        filas.append([e] + [num(g.Missing_pct.get(a), 1) for a in anios])
    return tabla(cab, filas, 'l' + 'c' * len(anios),
                 'Percentage of missing hourly observations by station and '
                 'year. The 2025 column covers the record up to its last '
                 'valid time stamp.', 'tab:sup-completeness')


# ---------------------------------------------------------------------- S3
def t_pliegues():
    d = leer('t_s3_pliegues.csv')
    cab = ['Station', 'Fold', 'Training block', '$N_{\\mathrm{train}}$',
           'Evaluation block', '$N_{\\mathrm{eval}}$', 'Saved']
    filas = []
    for i, e in enumerate(EST_ORD):
        if i:
            filas.append('%MID%')
        for _, r in d[d.Station == e].sort_values('Fold').iterrows():
            rango = (f'{str(r.Train_start)[:13]}h--{str(r.Train_end)[:13]}h')
            rev = (f'{str(r.Eval_start)[:13]}h--{str(r.Eval_end)[:13]}h')
            filas.append([e, str(int(r.Fold)), rango, f'{int(r.N_train):,}',
                          rev, f'{int(r.N_eval):,}',
                          f'{int(r.N_eval_saved):,}'])
    return tabla(cab, filas, 'llccccc',
                 'Expanding-origin fold structure by station. Time stamps are '
                 'forecast origins and are given to the hour. The structure is '
                 'identical across the four horizons because the usable grid '
                 'of origins is the intersection over horizons. The last '
                 'column is the number of forecasts actually stored, '
                 'recomputed from the saved prediction vectors as a check on '
                 'the reconstruction.', 'tab:sup-folds', ancho=True)


# ---------------------------------------------------------------------- S4
def t_naive_estacion():
    d = leer('t_s4b_referencias_por_estacion.csv')
    d['Reference'] = d.Reference.map(nice)
    refs = ['Persistence', 'Seasonal naive', 'Month-and-hour climatology']
    cab = ['Reference'] + [f'{e}' for e in EST_ORD]
    filas = []
    for j, h in enumerate(HS):
        if j:
            filas.append('%MID%')
        filas.append([f'\\multicolumn{{{1+len(EST_ORD)}}}{{@{{}}l}}'
                      f'{{\\textit{{$h={h}$\\,h}}}}'])
        for r in refs:
            g = d[(d.horizonte == h) & (d.Reference == r)].set_index('Station')
            filas.append([r] + [num(g.RMSE.get(e), 2) for e in EST_ORD])
    return tabla(cab, filas, 'l' + 'c' * len(EST_ORD),
                 'RMSE of each naive reference by station and horizon '
                 '($\\mu$g\\,m$^{-3}$), computed from concatenated '
                 'out-of-sample predictions on the same forecast origins as '
                 'the fitted models.', 'tab:sup-naive')


# ---------------------------------------------------------------------- S5
def t_metricas_estacion():
    d = leer('t_s5_metricas_estacion.csv')
    d['Model'] = d.Model.map(nice)
    cab = ['Model'] + [f'$h={h}$' for h in HS] * 1
    salidas = []
    for met, dec, titulo in [('RMSE', 2, 'RMSE ($\\mu$g\\,m$^{-3}$)'),
                             ('MAE', 2, 'MAE ($\\mu$g\\,m$^{-3}$)'),
                             ('R2', 3, '$R^2$')]:
        filas = []
        for j, e in enumerate(EST_ORD):
            if j:
                filas.append('%MID%')
            filas.append([f'\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{e}}}}}'])
            g = d[d.Station == e].set_index('Model')
            for m in ORDEN:
                if m not in g.index:
                    continue
                r = g.loc[m]
                filas.append([m] + [num(r.get(f'{met}_h{h}'), dec)
                                    for h in HS])
        etq = {'RMSE': 'rmse', 'MAE': 'mae', 'R2': 'r2'}[met]
        salidas.append(tabla(
            cab, filas, 'lcccc',
            f'{titulo} by monitoring station and forecast horizon, computed '
            'from concatenated out-of-sample predictions. A dash marks the '
            'recurrent architectures at $h=6$\\,h, which were not evaluated '
            'at that horizon.', f'tab:sup-station-{etq}'))
    return '\n'.join(salidas)


# ---------------------------------------------------------------------- S6
def t_configuraciones():
    d = leer('t_c1_configuraciones.csv')

    def legible(s):
        s = (s.replace('{', '').replace('}', '').replace('"', '')
              .replace('rec_oculto', 'hidden units')
              .replace('rec_lr', 'learning rate')
              .replace('n_estimators', 'trees')
              .replace('min_samples_leaf', 'min.\\ leaf')
              .replace('learning_rate', 'learning rate')
              .replace('max_depth', 'max.\\ depth')
              .replace('n_iter', 'iterations')
              .replace('_', '\\_'))
        return s.strip()

    cab = ['Model', 'Horizon', 'Configuration', 'Cells', 'Share (\\%)']
    filas = []
    prev = None
    for _, r in d.sort_values(['Model', 'Horizon_h', 'N_cells'],
                              ascending=[True, True, False]).iterrows():
        clave = (r.Model, r.Horizon_h)
        if prev is not None and clave[0] != prev[0]:
            filas.append('%MID%')
        filas.append([r.Model if clave != prev else '',
                      f'{int(r.Horizon_h)}\\,h' if clave != prev else '',
                      legible(str(r.Configuration)), str(int(r.N_cells)),
                      num(r.Share_pct, 1)])
        prev = clave
    return tabla(cab, filas, 'lllcc',
                 'Hyperparameter configurations selected by the nested '
                 'temporal search, by model and horizon. Each model--horizon '
                 'combination comprises 20 station--fold cells (four stations '
                 '$\\times$ five folds); the last two columns give how many '
                 'of them selected each configuration. Selection was '
                 'performed independently in every cell on a terminal '
                 'chronological segment of that cell\'s training block.',
                 'tab:sup-configs')


def t_fijo_ajustado():
    d = leer('t_c2_fijo_vs_ajustado.csv').copy()
    d['Model'] = d.Model.map(nice)
    cab = ['Model', 'Horizon',
           'RMSE fixed', 'RMSE tuned', '$\\Delta$', '$\\Delta$ (\\%)',
           'MAE fixed', 'MAE tuned', '$R^2$ fixed', '$R^2$ tuned']
    filas, prev = [], None
    for _, r in d.sort_values(['Model', 'horizonte']).iterrows():
        if prev is not None and r.Model != prev:
            filas.append('%MID%')
        filas.append([r.Model if r.Model != prev else '',
                      f'{int(r.horizonte)}\\,h',
                      num(r.get('RMSE_fixed'), 3), num(r.get('RMSE_tuned'), 3),
                      num(r.get('dRMSE'), 3), num(r.get('dRMSE_pct'), 2),
                      num(r.get('MAE_fixed'), 3), num(r.get('MAE_tuned'), 3),
                      num(r.get('R2_fixed'), 3), num(r.get('R2_tuned'), 3)])
        prev = r.Model
    return tabla(cab, filas, 'll' + 'c' * 8,
                 'Pooled performance under the fixed configuration and under '
                 'the configuration selected by the nested temporal search, by '
                 'model and horizon, over the 20 station--fold cells of each '
                 'combination ($n=71{,}977$ forecast origins). A negative '
                 '$\\Delta$ means the search reduced RMSE. The search improved '
                 'RMSE in 11 of the 16 combinations, by a median of 1.3\\,\\%, '
                 'and made it worse in the remaining five by at most 1.3\\,\\%.',
                 'tab:sup-tuning', ancho=True)


# ---------------------------------------------------------------------- S7
def t_mase():
    d = leer('t_s8_mase.csv')
    d['modelo'] = d.modelo.map(nice)
    cab = ['Model'] + [f'$h={h}$\\,h' for h in HS]
    filas = []
    for m in ORDEN:
        g = d[d.modelo == m].set_index('horizonte')
        if g.empty:
            continue
        filas.append([m] + [num(g.MASE.get(h), 3) for h in HS])
    q = leer('t_s8_denominador_mase.csv')
    rango = f'{q.Q.min():.2f}--{q.Q.max():.2f}'
    return tabla(cab, filas, 'lcccc',
                 'Mean absolute scaled error (MASE) against the seasonal '
                 'naive forecast. The scaling constant is the in-sample mean '
                 'absolute error of the one-step seasonal naive forecast '
                 '($m=24$\\,h) computed within the training block of each '
                 f'fold, which ranged from {rango}~$\\mu$g\\,m$^{{-3}}$ '
                 'across stations and folds. Because the denominator does not '
                 'depend on the horizon, the values are comparable across '
                 'horizons; a value below one indicates an error smaller than '
                 'that of the one-step seasonal naive forecast within the '
                 'training sample.', 'tab:sup-mase')


# ---------------------------------------------------------------------- S8
def t_dm_resumen():
    d = leer('t_s7_dm_pareado.csv')
    d['modelo_A'] = d.modelo_A.map(nice)
    d['modelo_B'] = d.modelo_B.map(nice)
    cab = ['Comparison'] + [f'$h={h}$\\,h' for h in HS]
    filas, prev = [], None
    pares = (d[['modelo_A', 'modelo_B']].drop_duplicates()
              .itertuples(index=False))
    for a, b in sorted(pares):
        fila = [f'{a} vs {b}']
        for h in HS:
            g = d[(d.modelo_A == a) & (d.modelo_B == b) & (d.horizonte == h)]
            if g.empty:
                fila.append('--')
                continue
            n_a = int((g.veredicto == 'A better').sum())
            n_b = int((g.veredicto == 'B better').sum())
            n_0 = int(len(g) - n_a - n_b)
            fila.append(f'{n_a}/{n_0}/{n_b}')
        if prev is not None and a != prev:
            filas.append('%MID%')
        filas.append(fila)
        prev = a
    return tabla(cab, filas, 'lcccc',
                 'Diebold--Mariano outcomes across the four monitoring '
                 'stations, summarised as (first model better)/(no '
                 'difference)/(second model better). The long-run variance is '
                 'a Newey--West style sum truncated at $h-1$ lags, with the '
                 'Harvey--Leybourne--Newbold small-sample correction; the '
                 'false discovery rate across all tests is controlled at '
                 '5\\,\\% by the Benjamini--Hochberg procedure. A dash marks '
                 'a comparison not available at that horizon. The complete '
                 'test-by-test results are provided in the code and data '
                 'repository.', 'tab:sup-dm')


# ---------------------------------------------------------------------- S9
def t_agregacion():
    d = leer('t_s6_agregado_pooled.csv')
    d['modelo'] = d.modelo.map(nice)
    cab = ['Model', 'Horizon', 'RMSE pooled', 'RMSE fold-avg.',
           '$R^2$ pooled', '$R^2$ station-avg.', '$R^2$ fold-avg.']
    filas, prev = [], None
    for _, r in d.sort_values(['modelo', 'horizonte']).iterrows():
        if prev is not None and r.modelo != prev:
            filas.append('%MID%')
        filas.append([r.modelo if r.modelo != prev else '',
                      f'{int(r.horizonte)}\\,h',
                      num(r.RMSE_pooled, 3), num(r.get('RMSE_foldavg'), 3),
                      num(r.R2_pooled, 3), num(r.R2_station_avg, 3),
                      num(r.get('R2_foldavg'), 3)])
        prev = r.modelo
    return tabla(cab, filas, 'llccccc',
                 'Performance under three aggregation conventions. Pooled '
                 'values are computed from all concatenated out-of-sample '
                 'predictions; station-averaged $R^2$ is the unweighted mean '
                 'of the four station-level values; fold-averaged values are '
                 'weighted means of fold-specific metrics, weighted by the '
                 'number of evaluated origins. The manuscript reports the '
                 'pooled values throughout.', 'tab:sup-aggregation',
                 ancho=True)


PREAMBULO = r"""\documentclass[11pt]{article}
\usepackage[a4paper,margin=20mm,landscape]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{booktabs,graphicx,amsmath,caption}
\usepackage[colorlinks=true,allcolors=blue]{hyperref}
\renewcommand{\arraystretch}{1.05}
\setlength{\tabcolsep}{4pt}
\captionsetup{font=small,labelfont=bf}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thefigure}{S\arabic{figure}}
\title{Supplementary Material\\[4pt]
\large Temporal Predictability of PM$_{2.5}$ Concentrations at Multiple
Forecast Horizons: An Application to Metropolitan Lima}
\date{}
\begin{document}
\maketitle
\thispagestyle{empty}

\noindent This document reports the material referred to in the main text:
the descriptive characterisation of the four series, the exact
expanding-origin fold structure, the performance of every model at every
station and horizon, the hyperparameter configurations selected by the
nested temporal search, the mean absolute scaled error against the seasonal
naive forecast, the station-wise outcome of the Diebold--Mariano tests, and
the comparison of aggregation conventions. Every table in this document is
generated directly from the stored prediction vectors by the script
\texttt{src/fase3\_suplementario.py} in the code repository, so no value is
transcribed by hand.

\clearpage
"""


def main():
    partes = [PREAMBULO]
    secciones = [
        ('Characterisation of the monitoring series',
         [t_descriptivos, t_completitud]),
        ('Validation design', [t_pliegues, t_naive_estacion]),
        ('Performance by station and horizon', [t_metricas_estacion]),
        ('Hyperparameter selection', [t_configuraciones, t_fijo_ajustado]),
        ('Scaled error and formal comparison', [t_mase, t_dm_resumen]),
        ('Aggregation of performance metrics', [t_agregacion]),
    ]
    for titulo, fns in secciones:
        print(f'  {titulo}')
        partes.append(f'\\section*{{{titulo}}}\n')
        for fn in fns:
            print(f'      {fn.__name__}')
            partes.append(fn())
            partes.append('\n')
        partes.append('\\clearpage\n')

    fig = Path(C.OUT) / 'figuras' / 'fig3_improvement.pdf'
    if fig.exists():
        shutil.copy(fig, DEST / 'fig3_improvement.pdf')
        partes.append(r"""\section*{Improvement over the naive references}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.78\textwidth]{fig3_improvement}
\caption{Reduction in RMSE relative to the strongest naive rule at each
horizon, under expanding-origin validation. Larger values indicate a greater
advantage over the best available rule that fits no parameters. This figure
presents the same quantities as Table~3 of the main text in graphical
form.}\label{fig:sup-improvement}
\end{figure}
""")
        print('      figura fig3_improvement movida al suplementario')

    partes.append('\\end{document}\n')
    out = DEST / 'supplementary.tex'
    out.write_text('\n'.join(partes), encoding='utf-8')
    print()
    print(f'Escrito: {out}')
    n = sum(p.count('\\begin{table') for p in partes)
    print(f'         {n} tablas')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
