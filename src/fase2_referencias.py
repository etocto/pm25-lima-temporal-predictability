"""FASE 2 — verificar las referencias y descargar las de acceso abierto.

    python3 src/fase2_referencias.py --email TU@CORREO            # verifica y descarga
    python3 src/fase2_referencias.py --email TU@CORREO --sin-descargar
    python3 src/fase2_referencias.py --email TU@CORREO --solo BIB1,BIB2

Qué hace, por cada entrada citada del .bib:

1. Pregunta a **Crossref** por el DOI y compara el registro oficial con lo que
   dice tu .bib: título, año, revista, volumen, páginas. Lo que no cuadre sale
   en una hoja aparte. No corrige nada por su cuenta.
2. Pregunta a **Unpaywall** si hay una versión legal de acceso abierto.
3. Si la hay, descarga el PDF a `revision/fase2/pdfs/<clave>.pdf` y comprueba
   que de verdad es un PDF, no una página de error disfrazada.
4. Lo que no se pueda descargar va a la lista de pendientes, con el enlace
   del DOI y el de la página del editor, para que lo bajes tú con el acceso
   institucional.

Salidas en `revision/fase2/`:

    pdfs/<clave>.pdf              los que se pudieron descargar
    referencias_estado.xlsx       tres hojas: descargados, pendientes, discrepancias
    referencias_estado.csv        lo mismo en texto plano, por si no hay openpyxl

Sobre el correo electrónico. Unpaywall exige uno para identificar a quien
consulta; es su política de uso, no un capricho del script. **No lo llevo
escrito a propósito**: tu correo es tuyo, y no corresponde que un script que
no escribiste tú lo mande a un servicio externo sin que lo decidas. Pásalo
con --email. Vale cualquiera tuyo, institucional o personal.

Sobre la cortesía con los servidores: el script espera un segundo entre
consultas y reintenta con espera creciente. Son APIs públicas y gratuitas
mantenidas por organizaciones sin fines de lucro; machacarlas estaría feo y
además te bloquearían la IP.
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
FASE2 = BASE / 'revision' / 'fase2'
PDFS = FASE2 / 'pdfs'
ESPERA = 1.0          # segundos entre consultas
INTENTOS = 3
TIEMPO_LIMITE = 45    # segundos por petición

AGENTE = ('fase2-referencias/1.0 (revision de manuscrito; '
          'contacto en el parametro mailto)')


# ------------------------------------------------------------------ utilidades
def pedir(url, email=None, binario=False):
    """GET con reintentos y espera creciente. Devuelve bytes o None."""
    for intento in range(1, INTENTOS + 1):
        try:
            req = urllib.request.Request(url, headers={
                'User-Agent': AGENTE,
                'Accept': 'application/pdf,*/*' if binario else 'application/json',
            })
            with urllib.request.urlopen(req, timeout=TIEMPO_LIMITE) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            # 404 y 403 no mejoran reintentando; 429 y 5xx sí pueden.
            if e.code in (404, 403, 401):
                return None
            espera = ESPERA * 2**intento
        except Exception:
            espera = ESPERA * 2**intento
        if intento < INTENTOS:
            time.sleep(espera)
    return None


def _bloque(texto, inicio):
    """Contenido del bloque {...} que abre en `inicio`, contando llaves.

    Hace falta contar: los títulos del .bib llevan llaves dentro, como
    {XGB}oost o PM$_{2.5}$, y una expresión regular no voraz los cortaría en
    la primera llave de cierre. El efecto sería silencioso y venenoso —
    títulos truncados que luego no coinciden con Crossref y producen
    discrepancias inventadas.
    """
    nivel = 0
    for k in range(inicio, len(texto)):
        if texto[k] == '{':
            nivel += 1
        elif texto[k] == '}':
            nivel -= 1
            if nivel == 0:
                return texto[inicio + 1:k], k + 1
    return texto[inicio + 1:], len(texto)


def _limpiar(v):
    """Quita llaves de agrupación y espacios sobrantes, sin tocar el resto."""
    return re.sub(r'\s+', ' ', v.replace('{', '').replace('}', '')).strip()


def leer_bib(ruta):
    """Extrae clave, DOI y campos de cada entrada del .bib."""
    texto = ruta.read_text(encoding='utf-8', errors='replace')
    entradas = []
    for m in re.finditer(r'@(\w+)\s*\{', texto):
        cuerpo, _ = _bloque(texto, m.end() - 1)
        corte = cuerpo.find(',')
        if corte < 0:
            continue
        clave = cuerpo[:corte].strip()
        resto, pos = cuerpo[corte + 1:], 0
        campos = {}
        while True:
            c = re.compile(r'(\w+)\s*=\s*').search(resto, pos)
            if not c:
                break
            k, pos = c.group(1).lower(), c.end()
            if pos < len(resto) and resto[pos] == '{':
                valor, pos = _bloque(resto, pos)
            elif pos < len(resto) and resto[pos] == '"':
                fin = resto.find('"', pos + 1)
                valor, pos = resto[pos + 1:fin], fin + 1
            else:
                fin = resto.find(',', pos)
                fin = len(resto) if fin < 0 else fin
                valor, pos = resto[pos:fin], fin
            campos[k] = _limpiar(valor)
        entradas.append(dict(clave=clave, tipo=m.group(1), **campos))
    return entradas


def citadas(ruta_tex):
    """Claves realmente citadas en el manuscrito."""
    if not ruta_tex.exists():
        return None
    tex = ruta_tex.read_text(encoding='utf-8', errors='replace')
    claves = set()
    for m in re.findall(r'\\cite[tp]?\*?(?:\[[^\]]*\])*\{([^}]+)\}', tex):
        claves |= {c.strip() for c in m.split(',')}
    return claves


def normalizar(t):
    return re.sub(r'[^a-z0-9]+', ' ', (t or '').lower()).strip()


# ------------------------------------------------------------------ servicios
def crossref(doi):
    d = pedir(f'https://api.crossref.org/works/{urllib.parse.quote(doi)}')
    if not d:
        return None
    try:
        m = json.loads(d)['message']
    except Exception:
        return None
    fecha = (m.get('published-print') or m.get('published-online')
             or m.get('issued') or {})
    partes = (fecha.get('date-parts') or [[None]])[0]
    return dict(
        titulo=(m.get('title') or [''])[0],
        anio=partes[0] if partes else None,
        revista=(m.get('container-title') or [''])[0],
        volumen=m.get('volume', ''), numero=m.get('issue', ''),
        paginas=m.get('page', ''), tipo=m.get('type', ''),
        editorial=m.get('publisher', ''),
        url=m.get('URL', f'https://doi.org/{doi}'),
        n_autores=len(m.get('author', []) or []),
        primer_autor=((m.get('author') or [{}])[0].get('family', '')),
    )


def unpaywall(doi, email):
    d = pedir(f'https://api.unpaywall.org/v2/{urllib.parse.quote(doi)}'
              f'?email={urllib.parse.quote(email)}')
    if not d:
        return None
    try:
        j = json.loads(d)
    except Exception:
        return None
    mejor = j.get('best_oa_location') or {}
    # Unpaywall devuelve además TODAS las copias abiertas que conoce, y la
    # "mejor" a menudo es la del editor, que publica una página y no un PDF
    # directo. Las copias en repositorios institucionales sí suelen dar el PDF.
    # Mirar solo best_oa_location dejaba fuera referencias que estaban
    # legalmente disponibles a un clic de distancia.
    candidatas = []
    for loc in ([mejor] + list(j.get('oa_locations') or [])):
        if not loc:
            continue
        for u in (loc.get('url_for_pdf'), loc.get('url')):
            if u and u not in candidatas and (
                    loc.get('url_for_pdf') == u or u.lower().endswith('.pdf')):
                candidatas.append(u)
    return dict(
        es_oa=bool(j.get('is_oa')),
        estado_oa=j.get('oa_status', ''),
        url_pdf=candidatas[0] if candidatas else '',
        urls=candidatas,
        url_pagina=mejor.get('url_for_landing_page') or '',
        licencia=mejor.get('license') or '',
        version=mejor.get('version') or '',
        alojado=mejor.get('host_type') or '',
    )


def descargar_pdf(url, destino):
    """Descarga y comprueba que es un PDF de verdad.

    La comprobación no es paranoia: muchos editores devuelven 200 con una
    página de inicio de sesión cuando el PDF está detrás de un muro. Guardar
    eso como .pdf dejaría un archivo que parece correcto en el listado y no
    abre, que es peor que no tenerlo.
    """
    datos = pedir(url, binario=True)
    if not datos:
        return False, 'sin respuesta'
    if not datos.startswith(b'%PDF'):
        cabeza = datos[:200].decode('utf-8', 'replace').strip().replace('\n', ' ')
        return False, f'no es un PDF (empieza por: {cabeza[:60]!r})'
    if len(datos) < 20_000:
        return False, f'PDF sospechosamente pequeño ({len(datos)} bytes)'
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_bytes(datos)
    return True, f'{len(datos)/1_048_576:.2f} MB'


# ------------------------------------------------------------------ principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--email', required=True,
                    help='tu correo, exigido por la API de Unpaywall')
    ap.add_argument('--bib', default=str(BASE / 'revision' / 'fase1c' /
                                         'sn-bibliography.bib'))
    ap.add_argument('--tex', default=str(BASE / 'revision' / 'fase1c' /
                                         'manuscript.tex'))
    ap.add_argument('--sin-descargar', action='store_true',
                    help='solo verifica y lista; no baja ningún PDF')
    ap.add_argument('--solo', default=None,
                    help='claves separadas por comas, para probar con pocas')
    ap.add_argument('--todas', action='store_true',
                    help='incluye las entradas del .bib que no se citan')
    ap.add_argument('--extra', default=str(FASE2 / 'referencias_nuevas.csv'),
                    help='CSV de referencias candidatas que aún no están en el '
                         '.bib (columnas: clave, doi, title). Se verifican y '
                         'descargan igual que las demás.')
    args = ap.parse_args()

    if '@' not in args.email or '.' not in args.email.split('@')[-1]:
        sys.exit('El correo no parece válido. Unpaywall lo rechazaría.')

    bib = Path(args.bib)
    if not bib.exists():
        sys.exit(f'FALTA {bib}')
    entradas = leer_bib(bib)
    usadas = citadas(Path(args.tex))
    if usadas is not None and not args.todas:
        entradas = [e for e in entradas if e['clave'] in usadas]
    # Candidatas que todavía no están en el .bib. Algunas llevan un DOI que es
    # una conjetura razonable pero no está confirmado: la consulta a Crossref
    # ES la verificación, porque devuelve el título real de ese DOI y la hoja
    # de discrepancias delata si no es el artículo que creíamos.
    extra = Path(args.extra)
    if extra.exists():
        import csv as _csv
        with open(extra, newline='', encoding='utf-8') as fh:
            nuevas = [{k.strip().lower(): (v or '').strip()
                       for k, v in fila.items()} for fila in _csv.DictReader(fh)]
        nuevas = [n for n in nuevas if n.get('clave')]
        print(f'Candidatas nuevas leídas de {extra.name}: {len(nuevas)}')
        entradas += nuevas

    if args.solo:
        pedidas = {c.strip() for c in args.solo.split(',')}
        entradas = [e for e in entradas if e['clave'] in pedidas]

    FASE2.mkdir(parents=True, exist_ok=True)
    print(f'Entradas a revisar: {len(entradas)}')
    print(f'Descarga de PDF: {"NO" if args.sin_descargar else "sí, a " + str(PDFS)}')
    print(f'Espera entre consultas: {ESPERA:.0f} s\n')

    descargados, pendientes, discrepancias = [], [], []
    fallos_crossref = 0      # para distinguir "DOIs malos" de "no hay red"
    for i, e in enumerate(entradas, 1):
        clave, doi = e['clave'], e.get('doi', '')
        print(f'[{i:>2}/{len(entradas)}] {clave:<22}', end=' ', flush=True)
        if not doi:
            pendientes.append(dict(Clave=clave, DOI='', Motivo='sin DOI en el .bib',
                                   Titulo=e.get('title', ''), Enlace='',
                                   Busqueda=f'https://www.google.com/search?q='
                                            + urllib.parse.quote(e.get('title', ''))))
            print('sin DOI')
            continue

        cr = crossref(doi)
        if cr is not None:
            fallos_crossref = 0
        time.sleep(ESPERA)
        if cr is None:
            pendientes.append(dict(Clave=clave, DOI=doi,
                                   Motivo='Crossref no reconoce el DOI',
                                   Titulo=e.get('title', ''),
                                   Enlace=f'https://doi.org/{doi}', Busqueda=''))
            print('DOI no resuelto en Crossref')
            fallos_crossref += 1
            # Si fallan los primeros cinco seguidos, lo que no funciona es la
            # conexión, no los DOIs. Seguir produciría una lista de
            # "pendientes" con todas las referencias dentro: un resultado que
            # parece un diagnóstico y no lo es. Mejor parar y decirlo.
            if fallos_crossref >= 5 and len(descargados) == 0:
                sys.exit(
                    '\nSe cayeron los cinco primeros DOIs en Crossref y no se '
                    'resolvió ninguno.\nEso casi siempre significa que este '
                    'equipo no alcanza api.crossref.org (red, proxy o '
                    'cortafuegos),\nno que las referencias estén mal. '
                    'Compruébalo abriendo en el navegador:\n'
                    '  https://api.crossref.org/works/10.3390/atmos10070373\n'
                    'y vuelve a lanzar el script cuando responda.')
            continue

        # --- cotejo con el .bib ---
        for campo, nuestro, oficial in (
                ('titulo', e.get('title', ''), cr['titulo']),
                ('anio', e.get('year', ''), str(cr['anio'] or '')),
                ('revista', e.get('journal', '') or e.get('booktitle', ''),
                 cr['revista']),
                ('volumen', e.get('volume', ''), cr['volumen']),
                ('paginas', e.get('pages', ''), cr['paginas'])):
            a, b = normalizar(nuestro), normalizar(oficial)
            if not a or not b:
                continue
            igual = a == b or (campo == 'titulo' and (a in b or b in a))
            if campo == 'paginas':
                igual = normalizar(a.replace('--', '-')) == normalizar(b.replace('--', '-'))
            if not igual:
                discrepancias.append(dict(Clave=clave, Campo=campo,
                                          En_el_bib=nuestro, En_Crossref=oficial,
                                          DOI=doi))

        up = unpaywall(doi, args.email)
        time.sleep(ESPERA)
        if up is None:
            pendientes.append(dict(Clave=clave, DOI=doi,
                                   Motivo='Unpaywall no responde para este DOI',
                                   Titulo=cr['titulo'],
                                   Enlace=cr['url'], Busqueda=''))
            print('Unpaywall sin respuesta')
            continue

        destino = PDFS / f'{clave}.pdf'
        if destino.exists() and destino.stat().st_size > 20_000:
            descargados.append(dict(Clave=clave, DOI=doi, Titulo=cr['titulo'],
                                    Revista=cr['revista'], Anio=cr['anio'],
                                    Archivo=f'pdfs/{clave}.pdf',
                                    Estado_OA=up['estado_oa'],
                                    Licencia=up['licencia'],
                                    Version=up['version'], Enlace=up['url_pdf']))
            print('ya estaba descargado')
            continue

        if not up['es_oa'] or not up['urls']:
            pendientes.append(dict(
                Clave=clave, DOI=doi,
                Motivo=('sin versión de acceso abierto'
                        if not up['es_oa'] else
                        'acceso abierto sin PDF directo (solo página)'),
                Titulo=cr['titulo'], Revista=cr['revista'], Anio=cr['anio'],
                Enlace=cr['url'],
                Enlace_alterno=up['url_pagina'],
                Estado_OA=up['estado_oa']))
            print(f'pendiente ({up["estado_oa"] or "closed"})')
            continue

        if args.sin_descargar:
            descargados.append(dict(Clave=clave, DOI=doi, Titulo=cr['titulo'],
                                    Revista=cr['revista'], Anio=cr['anio'],
                                    Archivo='(no descargado)',
                                    Estado_OA=up['estado_oa'],
                                    Licencia=up['licencia'],
                                    Version=up['version'], Enlace=up['url_pdf']))
            print(f'descargable ({up["estado_oa"]})')
            continue

        # Se prueban todas las copias abiertas por orden, no solo la primera.
        for n, u in enumerate(up['urls'], 1):
            ok, detalle = descargar_pdf(u, destino)
            time.sleep(ESPERA)
            if ok:
                if n > 1:
                    detalle += f', copia {n} de {len(up["urls"])}'
                break
        if ok:
            descargados.append(dict(Clave=clave, DOI=doi, Titulo=cr['titulo'],
                                    Revista=cr['revista'], Anio=cr['anio'],
                                    Archivo=f'pdfs/{clave}.pdf',
                                    Estado_OA=up['estado_oa'],
                                    Licencia=up['licencia'],
                                    Version=up['version'], Enlace=up['url_pdf']))
            print(f'descargado ({detalle})')
        else:
            pendientes.append(dict(Clave=clave, DOI=doi,
                                   Motivo=f'la descarga falló: {detalle}',
                                   Titulo=cr['titulo'], Revista=cr['revista'],
                                   Anio=cr['anio'], Enlace=cr['url'],
                                   Enlace_alterno=up['url_pdf'],
                                   Estado_OA=up['estado_oa']))
            print(f'falló ({detalle})')

    guardar(descargados, pendientes, discrepancias)


def guardar(descargados, pendientes, discrepancias):
    import csv
    hojas = [('descargados', descargados), ('pendientes', pendientes),
             ('discrepancias', discrepancias)]

    print('\n' + '='*62)
    print(f'  descargados:   {len(descargados)}')
    print(f'  pendientes:    {len(pendientes)}')
    print(f'  discrepancias: {len(discrepancias)}')
    print('='*62)

    for nombre, filas in hojas:
        ruta = FASE2 / f'referencias_{nombre}.csv'
        if not filas:
            ruta.write_text('', encoding='utf-8')
            continue
        cols = []
        for f in filas:
            for k in f:
                if k not in cols:
                    cols.append(k)
        with open(ruta, 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(filas)
        print(f'  -> {ruta.name}  ({len(filas)} filas)')

    try:
        import pandas as pd
        xlsx = FASE2 / 'referencias_estado.xlsx'
        with pd.ExcelWriter(xlsx, engine='openpyxl') as x:
            for nombre, filas in hojas:
                df = pd.DataFrame(filas if filas else [{'(vacío)': ''}])
                df.to_excel(x, sheet_name=nombre, index=False)
                hoja = x.sheets[nombre]
                for col in hoja.columns:
                    ancho = max((len(str(c.value)) for c in col if c.value), default=10)
                    hoja.column_dimensions[col[0].column_letter].width = min(ancho + 2, 70)
        print(f'  -> {xlsx.name}  (tres hojas)')
    except ImportError:
        print('  (sin pandas/openpyxl: solo se escribieron los CSV)')

    if pendientes:
        print('\nPendientes de descarga manual:')
        for p in pendientes:
            print(f'  {p["Clave"]:<22} {p.get("Motivo","")}')
            print(f'  {"":<22} {p.get("Enlace","")}')


if __name__ == '__main__':
    main()
