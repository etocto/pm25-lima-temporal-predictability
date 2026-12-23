"""PASO 0 — Construye el CSV de trabajo desde el libro original.

Toma `BASE_DATOS_PM25_2015-2025.xlsx` (hoja 'PM2.5'), recorta al período y a
las estaciones del estudio, y escribe `data/PM25_SBJ_STA_SMP_SJL_2022-2025.csv`.

NO imputa ni rellena: los vacíos quedan como celda vacía. La única
modificación al eje temporal es redondear el desfase de milisegundos que
arrastra el .xlsx (00:00:00.005 -> 00:00:00).

    python src/paso0_preparar_datos.py
    python src/paso0_preparar_datos.py --xlsx ruta/al/libro.xlsx

Solo hace falta si aún no tienes el CSV en data/.
"""
import sys, argparse
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C

ap = argparse.ArgumentParser()
ap.add_argument('--xlsx', default=str(C.BASE / 'data' / 'BASE_DATOS_PM25_2015-2025.xlsx'))
ap.add_argument('--hoja', default='PM2.5')
ap.add_argument('--col-fecha', default='DATOS', help='nombre de la columna de fecha-hora')
ap.add_argument('--desde', default='2022-01-01')
ap.add_argument('--hasta', default='2025-12-31 23:00')
args = ap.parse_args()

origen = Path(args.xlsx)
if not origen.exists():
    sys.exit(f'No encuentro {origen}\n'
             f'Coloca el libro original en data/ o pásalo con --xlsx.')

df = pd.read_excel(origen, sheet_name=args.hoja)
if args.col_fecha not in df.columns:
    sys.exit(f'La hoja no tiene la columna "{args.col_fecha}". '
             f'Columnas disponibles: {list(df.columns)}')

faltan = [e for e in C.ESTACIONES if e not in df.columns]
if faltan:
    sys.exit(f'Faltan columnas de estación en la hoja: {faltan}')

df[args.col_fecha] = pd.to_datetime(df[args.col_fecha]).dt.round('h')
d = (df.loc[df[args.col_fecha].between(args.desde, args.hasta),
            [args.col_fecha] + C.ESTACIONES]
       .rename(columns={args.col_fecha: C.COL_TIEMPO})
       .sort_values(C.COL_TIEMPO))

dup = int(d[C.COL_TIEMPO].duplicated().sum())
esperadas = int((d[C.COL_TIEMPO].max() - d[C.COL_TIEMPO].min()).total_seconds() // 3600) + 1

C.DATA.parent.mkdir(parents=True, exist_ok=True)
d.to_csv(C.DATA, index=False, date_format='%Y-%m-%d %H:%M:%S', na_rep='')

print(f'Escrito: {C.DATA}')
print(f'  filas               {len(d)}   (horas esperadas en el rango: {esperadas})')
print(f'  rango               {d[C.COL_TIEMPO].min()}  ->  {d[C.COL_TIEMPO].max()}')
print(f'  marcas duplicadas   {dup}')
print('\n  % de vacíos por estación y año:')
print(d.set_index(C.COL_TIEMPO)
       .groupby(lambda t: t.year)[C.ESTACIONES]
       .apply(lambda g: (g.isna().mean()*100).round(1)).to_string())
completas = d[C.ESTACIONES].notna().all(axis=1)
print(f'\n  filas con las {len(C.ESTACIONES)} estaciones simultáneas: '
      f'{int(completas.sum())} ({completas.mean()*100:.1f} %)')
