"""FASE 2 (segunda parte) — entradas BibTeX canónicas, traídas de Crossref.

    python3 src/fase2_bibtex.py

No inventa nada: pide a Crossref el registro oficial de cada DOI en formato
BibTeX y lo escribe tal cual, cambiando solo la clave de cita por la nuestra
para que el .tex siga compilando. Los autores, el volumen, las páginas y el
año salen del editor, no de mi memoria ni de la tuya.

Produce en `revision/fase2/`:

    referencias_nuevas.bib    las candidatas verificadas, listas para pegar
    correcciones.bib          la versión oficial de las entradas con
                              discrepancias reales, para que compares

Qué NO hace: tocar tu `sn-bibliography.bib`. Lo deja todo en archivos aparte
para que decidas tú qué entra y qué no.

Una advertencia sobre el BibTeX de Crossref: viene con el marcado del editor
—`<sub>`, `&amp;`, `$$`— que en LaTeX no compila bien. El script lo limpia y
avisa de cada limpieza, para que puedas revisarla.
"""
import html
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
FASE2 = BASE / 'revision' / 'fase2'
ESPERA = 1.0
AGENTE = 'fase2-bibtex/1.0 (revision de manuscrito)'

# Entradas con discrepancia real detectada en la primera pasada. Las demás
# diferencias eran marcado de Crossref, no errores nuestros.
CORREGIR = {
    'Makridakis2022': '10.1080/01605682.2022.2118629',
}

# Limpiezas del marcado que Crossref arrastra del editor. Cada una se informa.
# El orden importa: las entidades HTML se decodifican ANTES de escapar el
# ampersand, porque si no, "&amp;#304;" —la I con punto del turco— se
# convierte en "\&#304;", que no compila y además pasa desapercibido.
LIMPIEZAS = [
    (r'<sub>(.*?)</sub>', r'$_{\1}$'),
    (r'<sup>(.*?)</sup>', r'$^{\1}$'),
    (r'</?b>|</?i>|</?mml:[^>]*>|<[^>]+>', ''),
    (r'\$\$([^$]+)\$\$', r'$\1$'),
    (r'(?<!\\)&', r'\\&'),          # ampersand suelto, ya sin entidades
]

# Caracteres que pdflatex con codificación T1 no sabe componer. Dejarlos tal
# cual produce un error de compilación o, peor, una letra equivocada en el PDF.
NO_ASCII = {
    '\u0130': r'\.{I}',     # I mayúscula con punto (turco)
    '\u0131': r'\i{}',      # i sin punto (turco)
    '\u2013': '--', '\u2014': '---',
    '\u2018': '`', '\u2019': "'", '\u201c': '``', '\u201d': "''",
    '\u00a0': ' ',
}


def pedir(url):
    for intento in range(1, 4):
        try:
            req = urllib.request.Request(url, headers={
                'User-Agent': AGENTE,
                'Accept': 'application/x-bibtex, text/plain'})
            with urllib.request.urlopen(req, timeout=45) as r:
                return r.read().decode('utf-8', 'replace')
        except urllib.error.HTTPError as e:
            if e.code in (404, 403, 401):
                return None
        except Exception:
            pass
        time.sleep(ESPERA * 2**intento)
    return None


def bibtex(doi, clave):
    """BibTeX canónico del DOI, con nuestra clave de cita."""
    t = pedir('https://api.crossref.org/works/'
              + urllib.parse.quote(doi) + '/transform/application/x-bibtex')
    if not t:
        return None, []
    avisos = []
    # 1) entidades HTML -> carácter real (dos pasadas: Crossref a veces las
    #    entrega doblemente codificadas, como &amp;#304;)
    for _ in range(2):
        nuevo = html.unescape(t)
        if nuevo == t:
            break
        avisos.append('entidades HTML')
        t = nuevo
    # 2) marcado del editor
    for patron, reemplazo in LIMPIEZAS:
        nuevo = re.sub(patron, reemplazo, t)
        if nuevo != t:
            avisos.append(patron)
            t = nuevo
    # 3) caracteres que T1 no compone
    for car, latex in NO_ASCII.items():
        if car in t:
            t = t.replace(car, latex)
            avisos.append(f'{car!r} -> {latex}')
    # 4) lo que quede fuera de ASCII se avisa en vez de pasar en silencio
    resto = sorted({c for c in t if ord(c) > 127})
    if resto:
        avisos.append('REVISAR caracteres no ASCII: '
                      + ' '.join(f'{c}(U+{ord(c):04X})' for c in resto))
    # sustituir la clave que asigna Crossref por la nuestra
    t = re.sub(r'^@(\w+)\{[^,]+,', r'@\1{' + clave + ',', t.strip(), count=1)
    return t.strip() + '\n', avisos


def leer_semilla():
    import csv
    ruta = FASE2 / 'referencias_nuevas.csv'
    if not ruta.exists():
        sys.exit(f'FALTA {ruta}')
    with open(ruta, newline='', encoding='utf-8') as fh:
        return [{k.strip().lower(): (v or '').strip() for k, v in f.items()}
                for f in csv.DictReader(fh)]


def main():
    FASE2.mkdir(parents=True, exist_ok=True)
    print('=== BibTeX canónico desde Crossref ===\n')

    bloques, fallos = [], []
    for fila in leer_semilla():
        clave, doi = fila.get('clave', ''), fila.get('doi', '')
        if not (clave and doi):
            continue
        print(f'  {clave:<24}', end=' ', flush=True)
        t, avisos = bibtex(doi, clave)
        time.sleep(ESPERA)
        if not t:
            fallos.append((clave, doi))
            print('NO se pudo obtener')
            continue
        bloques.append(t)
        print('ok' + (f'  (limpiado marcado: {len(avisos)})' if avisos else ''))

    if bloques:
        salida = FASE2 / 'referencias_nuevas.bib'
        salida.write_text('\n'.join(bloques), encoding='utf-8')
        print(f'\n  -> {salida.name}  ({len(bloques)} entradas)')

    print('\n=== Versión oficial de las entradas con discrepancia real ===\n')
    correcciones = []
    for clave, doi in CORREGIR.items():
        print(f'  {clave:<24}', end=' ', flush=True)
        t, _ = bibtex(doi, clave)
        time.sleep(ESPERA)
        if t:
            correcciones.append(t)
            print('ok')
        else:
            fallos.append((clave, doi))
            print('NO se pudo obtener')
    if correcciones:
        salida = FASE2 / 'correcciones.bib'
        salida.write_text('\n'.join(correcciones), encoding='utf-8')
        print(f'\n  -> {salida.name}  ({len(correcciones)} entradas)')

    if fallos:
        print('\nNo se obtuvieron:')
        for clave, doi in fallos:
            print(f'  {clave:<24} https://doi.org/{doi}')

    print('\nNINGÚN archivo tuyo fue modificado. Revisa los .bib y decide qué '
          'incorporar.')
    for b in bloques + correcciones:
        print('\n' + b.rstrip())


if __name__ == '__main__':
    main()
