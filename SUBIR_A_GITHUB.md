# Cómo subirlo a GitHub desde la carpeta de Drive

El repositorio está armado y probado aquí mismo:

```
…/data_pm25/proyecto_fuga_validacion_pm25/repo_pm25/
```

82 archivos, 61 MB. Nombre: **`pm25-lima-temporal-predictability`**, que es el
que ya figura en el manuscrito y en `CITATION.cff`.

Se sube **desde esta misma carpeta**. Comprobado antes de escribir esto: los
82 archivos están materializados en el disco, ninguno quedó solo en la nube,
así que `git add` no va a colgarse descargando nada.

---

## 1. Pausa la sincronización de Drive

Icono de Google Drive en la barra de menú → engranaje → **Pausar
sincronización**.

Esto es la única precaución que importa. Git escribe muchos archivos pequeños
dentro de `.git` y los reescribe enseguida; si Drive los sincroniza a la vez,
el repositorio puede quedar inconsistente. Con la sincronización pausada
durante los dos minutos que dura la operación, el riesgo desaparece.

(La advertencia sobre archivos `.lock` que aparecía en una versión anterior de
esta nota **no aplica**: era una restricción del acceso remoto que uso yo, no
de tu Terminal. En tu sesión tienes permisos completos.)

## 2. Inicializa y haz el primer commit

```bash
cd "/Users/esteban.tocto/Library/CloudStorage/GoogleDrive-estocan@gmail.com/Mi unidad/Capacitacion2026/data_pm25/proyecto_fuga_validacion_pm25/repo_pm25"

git init -b main
git add .
git commit -m "Code and data for the PM2.5 multi-horizon predictability study"
```

Si `git commit` se queja de que no sabe quién eres:

```bash
git config --global user.name "Esteban Tocto Cano"
git config --global user.email "estocan@gmail.com"
```

y repite el commit.

## 3. Crea el repositorio en GitHub y sube

Comprueba si tienes la herramienta de línea de comandos:

```bash
gh --version
```

**Si responde con un número de versión:**

```bash
gh auth login
gh repo create pm25-lima-temporal-predictability --public --source=. --remote=origin --push
```

**Si no la tienes** (y no quieres instalarla con `brew install gh`):

1. Entra en <https://github.com/new>.
2. Nombre: `pm25-lima-temporal-predictability`. Visibilidad: **Public**.
3. **No marques** «Add a README file», «Add .gitignore» ni «Choose a
   license». Los tres ya están en la carpeta, y marcarlos crea un commit en
   el remoto que hace fallar el primer `push`.
4. Crea el repositorio y ejecuta:

```bash
git remote add origin https://github.com/etocto/pm25-lima-temporal-predictability.git
git push -u origin main
```

## 4. Reanuda la sincronización de Drive

Cuando el `push` haya terminado. A partir de ahí Drive guardará también la
carpeta `.git`, que es lo que quieres: tu repositorio queda respaldado en la
nube además de en GitHub.

---

## Lo que vas a ver y no es un problema

**Un aviso por `outputs/predicciones.tar.gz` (59 MB).** GitHub avisa a partir
de 50 MB y rechaza a partir de 100. Con 59 MB el push funciona; el aviso es
informativo.

**La primera subida tarda unos minutos** por ese archivo. No la interrumpas.

**`.git` ocupará espacio en tu Drive**, aproximadamente otros 61 MB. Si eso te
estorba, la alternativa es tener el repositorio fuera de Drive; pero con el
espacio que manejas no debería importar.

---

## Comprobaciones al terminar

```bash
git log --oneline
git status          # debe decir "nothing to commit, working tree clean"
```

Y en el navegador: que el README se vea en la portada y que
`outputs/predicciones.tar.gz` aparezca en la lista de archivos.

---

## Trabajo futuro desde Drive

Cada vez que vuelvas a hacer `commit` o `push` desde esta carpeta, pausa Drive
antes y reanúdalo después. Son dos clics y evita el único problema real de
tener un repositorio git dentro de una carpeta sincronizada.

---

## Si decides ponerle DOI después

Entra en <https://zenodo.org>, inicia sesión con GitHub, activa el
repositorio en la pestaña de GitHub, y luego en GitHub crea una *release*
(`v1.0.0`). Zenodo archiva esa versión y emite un DOI permanente. Pásame el
DOI y cambio una línea del manuscrito: la declaración de disponibilidad de
código citaría el DOI en vez de la URL, que es lo que prefieren los editores
porque un repositorio puede cambiar y un DOI no.

---

## Verificación que ya hice

Copié el repositorio a una carpeta limpia, **borré las tablas de
resultados**, descomprimí las predicciones y corrí la ruta que documenta el
README:

- `fase1a_revision.py` reconstruyó la estructura de pliegues y la contrastó
  contra las predicciones guardadas: **los veinte coinciden**, y los orígenes
  evaluados por estación salen exactos (SBJ 18 265, SJL 16 308, SMP 17 999,
  STA 19 405), que son las cifras del artículo.
- `fase3_mase.py` pasó su autocontrol: **36 celdas comparadas contra la
  Tabla 2, ninguna discrepa**.
- Las diez tablas que esa ruta regenera salieron **byte a byte idénticas** a
  las que van dentro del repositorio.

Lo que no probé ahí: `fase1b_revision.py`, que necesita más memoria de la que
tenía el entorno de prueba, y `fase1c_hiperparametros.py`, que exige xgboost y
torch reales. Las dos corren bien en tu Mac, como viste hoy.
