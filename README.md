# Temporal predictability of PM₂.₅ at multiple forecast horizons — Metropolitan Lima

Code and data for the article *Temporal Predictability of PM₂.₅
Concentrations at Multiple Forecast Horizons: An Application to Metropolitan
Lima*.

The study compares seven forecasting approaches — persistence, ARIMA(24,0,0),
multiple linear regression, random forest, XGBoost, LSTM and GRU — for hourly
PM₂.₅ at four SENAMHI monitoring stations in Metropolitan Lima over
2022–2025, at horizons of 1, 6, 24 and 72 hours, under expanding-origin
(walk-forward) validation. Every model uses only the target station's own
concentration history.

Everything reported in the article and in the Supplementary Material is
produced by the scripts in this repository from the data in `data/`. No value
in the manuscript is transcribed by hand.

---

## What is here

```
config.py                  All parameters: stations, horizons, lags, folds, model settings
run_all.py                 Runs the pipeline end to end
src/                       The pipeline and the analysis scripts
data/
  PM25_SBJ_STA_SMP_SJL_2022-2025.csv    Hourly PM2.5, four stations, no imputation
outputs/
  predicciones.tar.gz      Every out-of-sample prediction vector (see below)
  resultados_crudos.csv    Per-fold metrics for every model, station and horizon
  resultados_hp.csv        One row per cell of the nested hyperparameter search
  revision/                Every table in the article and the Supplementary Material (.csv and .tex)
  figuras/                 Figures 2-4 of the article and Figure S1
manuscript/
  supplementary.tex        Source of the Supplementary Material
  supplementary.pdf        Compiled Supplementary Material
```

### The data

`data/PM25_SBJ_STA_SMP_SJL_2022-2025.csv` holds hourly PM₂.₅ concentrations
in µg m⁻³ for San Borja (SBJ), Santa Anita (STA), San Martín de Porres (SMP)
and San Juan de Lurigancho (SJL), on a complete hourly grid of 35,064 time
stamps per station from 1 January 2022 to 31 December 2025.

**Missing hours are empty, not imputed.** This is deliberate and is the point
of the design: no value in this file has been reconstructed. Missingness is
5.1 % at STA, 11.0 % at SBJ, 15.9 % at SMP and 22.7 % at SJL, concentrated in
long interruptions rather than scattered hours — the longest gap is 2,859 h
at SJL. The pipeline handles this by excluding forecast origins, never by
filling them.

The observations are produced and published by the National Meteorology and
Hydrology Service of Peru (SENAMHI) and are available from its air-quality
platform: <https://www.senamhi.gob.pe/main.php?dp=lima&p=calidad_del_aire-estadistica>

### The stored predictions

`outputs/predicciones.tar.gz` (59 MB compressed, 124 MB expanded) contains one
`.npy` file per station, horizon, model and fold. Each is an *n* × 3 array:
observed value, predicted value, and the forecast origin as hours since the
epoch.

The third column matters. Models discard different origins, so aligning error
series by position would pair the wrong rows; everything in this project
aligns by time stamp.

**These files let you verify every number in the article without refitting
anything.** Expand them and the analysis scripts run in minutes instead of
hours:

```bash
tar -xzf outputs/predicciones.tar.gz -C outputs/
```

---

## Installation

```bash
git clone https://github.com/etocto/pm25-lima-temporal-predictability.git
cd pm25-lima-temporal-predictability
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10 or later. PyTorch is needed only for LSTM and GRU; without it,
`--perfil medio` reproduces everything else unchanged.

---

## Reproducing the results

### Option A — verify the published numbers (minutes)

Expand the stored predictions and run the analysis scripts. Nothing is
refitted, so the output must match the article exactly.

```bash
tar -xzf outputs/predicciones.tar.gz -C outputs/

python src/fase1a_revision.py          # Tables 2 and 5, Tables S1-S7, S11-S12
python src/fase1b_revision.py          # Table 6, and the diurnal, ACF and spectral analyses
python src/fase1c_hiperparametros.py --solo-tablas   # Tables S8-S9
python src/fase3_mase.py               # Table 4 and Table S10
python src/figuras_manuscrito.py       # Figures 2-4 and Figure S1
python src/fase3_suplementario.py      # Rebuilds manuscript/supplementary.tex
```

`fase3_mase.py` checks itself: it recomputes the pooled MAE from the stored
predictions and compares it against Table 2 in all 34 cells. If any cell
disagrees it stops rather than writing a table that would contradict the
article.

### Option B — refit everything from the data (about two hours)

```bash
python src/paso2_benchmark.py --perfil completo      # ~25 min
python src/fase1c_hiperparametros.py                 # ~100 min
```

then the analysis scripts of Option A.

`paso2_benchmark.py` resumes: it skips cells already present in
`outputs/resultados_crudos.csv`. Pass `--reiniciar` to discard previous
results and start over.

Exact reproduction of the deep-learning results depends on the BLAS and
PyTorch versions, so LSTM and GRU values may differ in the third decimal.
Everything else is deterministic given `config.SEMILLA`.

---

## Which script produces what

| Script | Produces |
|---|---|
| `paso0_preparar_datos.py` | Builds the four-station series from the raw SENAMHI export |
| `paso2_benchmark.py` | Fits every model on every fold; writes the prediction files and `resultados_crudos.csv` |
| `fase1c_hiperparametros.py` | Nested temporal hyperparameter search; Tables S8-S9. `--solo-tablas` rebuilds the tables without refitting |
| `fase1a_revision.py` | Descriptive statistics, fold structure, naive references, pooled and station-level metrics, Diebold-Mariano tests |
| `fase1b_revision.py` | Diurnal and seasonal profiles, autocorrelation, Lomb-Scargle periodogram, episode detection, error by concentration band, log-transform sensitivity, the persistence identity |
| `fase3_mase.py` | Mean absolute scaled error against the seasonal naive forecast |
| `fase3_suplementario.py` | Assembles the Supplementary Material from the result files |
| `figuras_manuscrito.py` | The three figures of the article and Figure S1 |
| `fase2_referencias.py`, `fase2_bibtex.py` | Bibliographic verification against Crossref and Unpaywall. Not needed to reproduce any result |
| `paso1_deriva.py`, `paso3_analisis.py`, `paso4_figuras.py`, `modelo_sarima.py` | From an earlier study on validation-scheme bias; kept because `config.py` still references them. Not used by this article |

---

## Design decisions worth knowing before you modify anything

**No imputation, anywhere.** A forecast origin enters the evaluation for a
given horizon only when every quantity the models need is observed: the
target, every lag and rolling statistic, and the full recurrent window. This
is what reduces 35,064 time stamps to 16,308–19,405 usable origins per
station. All models at a given station and horizon are evaluated on the same
origins.

**Metrics are pooled, not averaged over folds.** They are computed once from
the concatenated out-of-sample predictions. A weighted mean of fold-specific
RMSE is not the RMSE of the combined sample, and a weighted mean of
fold-specific R² is not a pooled R², because each fold refers its residual
variance to its own response mean. `outputs/revision/t_s6_agregado_pooled.csv`
reports both conventions; at the three-day horizon they differ in sign.

**ARIMA(24,0,0), not SARIMA.** The seasonal pair (1,0,1)₂₄ was poorly
identified on these series — the estimated coefficients were 0.991 and −0.948,
of opposite sign and nearly equal magnitude, so they largely cancelled while
adding twenty-three states. Set `config.MODELO_ESTADISTICO = 'SARIMA'` to run
the seasonal specification instead.

**The grid of origins is common to all four horizons.** Each horizon discards
a different tail, so without the intersection the folds would cover different
instants and the horizons would not be comparable.

**Error series are aligned by time stamp, converted through
`datetime64[h]`.** Dividing the internal integer by nanoseconds-per-hour
breaks silently under pandas 3, which returns microseconds.

---

## Environment notes

These cost real time to find, so they are recorded here.

- **`N_JOBS = 4`, never −1.** On macOS with Anaconda, PyTorch's OpenMP runtime
  and scikit-learn's deadlock against each other. One run of this pipeline sat
  frozen for more than ten hours. `modelo_recurrente.py` also calls
  `torch.set_num_threads(1)` for the same reason.
- **XGBoost on macOS** usually fails to import because `libomp` is missing:
  `brew install libomp`, or use the conda build. `fase1c_hiperparametros.py`
  checks that XGBoost and PyTorch import for real before starting, so that a
  missing library cannot turn into hours of wasted computation or, worse, into
  numbers that look valid.
- **The state-space ARIMA needs `enforce_stationarity=True`.** Without it the
  spectral radius reached 1.070 on one fold and the state propagation diverged
  to an RMSE of order 10¹⁴⁸.

---

## Licence and citation

Code: MIT (`LICENSE`). Data and result files: CC BY 4.0 (`LICENSE-DATA.md`).
The underlying observations remain subject to SENAMHI's terms of use.

If you use this material, please cite the article. `CITATION.cff` holds the
machine-readable record.
