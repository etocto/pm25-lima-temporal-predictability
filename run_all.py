"""Orquestador: ejecuta los cuatro pasos en orden.

    python run_all.py --perfil rapido     # verificación end-to-end, ~3 min
    python run_all.py --perfil medio      # ~30 min
    python run_all.py --perfil completo   # ~2-3 h
    python run_all.py --perfil medio --desde 3   # sólo análisis y figuras

Los pasos 1, 3 y 4 son baratos. El caro es el 2, que además es reanudable:
si lo interrumpes con Ctrl+C, al relanzarlo continúa donde quedó.
"""
import argparse
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
SRC = BASE / 'src'

PASOS = [
    (1, 'paso1_deriva.py',    'Deriva temporal',           False),
    (2, 'paso2_benchmark.py', 'Grilla experimental',       True),
    (3, 'paso3_analisis.py',  'Análisis y pruebas',        False),
    (4, 'paso4_figuras.py',   'Figuras',                   False),
]

ap = argparse.ArgumentParser()
ap.add_argument('--perfil', default=None)
ap.add_argument('--desde', type=int, default=1, help='primer paso a ejecutar (1-4)')
ap.add_argument('--hasta', type=int, default=4, help='último paso a ejecutar (1-4)')
args = ap.parse_args()

for n, script, titulo, acepta_perfil in PASOS:
    if not (args.desde <= n <= args.hasta):
        continue
    cmd = [sys.executable, str(SRC / script)]
    if acepta_perfil and args.perfil:
        cmd += ['--perfil', args.perfil]
    print(f'\n{"="*70}\nPASO {n} — {titulo}\n{"="*70}', flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        sys.exit(f'\nPASO {n} falló (código {r.returncode}). Se detiene aquí.')

print('\nListo. Tablas en outputs/tablas, figuras en outputs/figuras.')
