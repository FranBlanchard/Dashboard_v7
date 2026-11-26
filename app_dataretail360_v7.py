"""
DataRetail360 · App de dashboards por departamento + chat de IA + accesibilidad
-------------------------------------------------------------------------------
- Vistas del Departamento de Ventas y del Departamento de Operaciones (KPIs, filtros y gráficos).
- Capa semántica (capa_semantica.yaml + semantica.py): define UNA vez cada KPI, dimensión, sinónimo y regla.
  Los KPI de las vistas y las respuestas del chat se calculan con esas fórmulas.
- Chat con tus datos: la IA traduce la pregunta a {métricas, dimensiones, filtros} usando solo la capa
  semántica; el código calcula las cifras. Nunca muestra datos personales de clientes (Ley 19.628 y
  Ley 21.719) ni detalles técnicos de la base.
- Dashboard completo: el HTML que exporta el notebook Dashboard_DataRetail360_v7.ipynb.
- Drill-down: haz clic en una barra (categoría, campaña, sucursal…) y se abre su detalle, bajando por las
  jerarquías de la capa semántica (categoría > subcategoría > producto; zona > región > comuna > sucursal).
- Gráfico de campana = barras + curva + puntos (graficos.py). El chat lo dibuja siempre que pidan
  "campana", "curva", "Gauss" o "distribución", aunque no detallen qué quieren ver.
- Panel de Accesibilidad: paletas para daltonismo, doble codificación, alto contraste, tema claro/oscuro
  y resumen + tabla bajo cada gráfico. Se aplica a todas las secciones.

Cómo ejecutarlo (en la terminal de VS Code, dentro de esta carpeta):
    pip install -U streamlit plotly pandas numpy anthropic pyyaml
    streamlit run app_dataretail360_v7.py

Archivos que deben estar en la MISMA carpeta:
    dataretail360.db              la base de datos
    capa_semantica.yaml           la capa semántica (KPI, dimensiones, sinónimos, reglas)
    semantica.py                  el motor que calcula con la capa semántica
    graficos.py                   el gráfico de campana (barras + curva + puntos) y el drill-down del HTML
    logo_dataretail360.png        el logo de la empresa
    clave api dashboard.txt       tu API key de Anthropic (o escríbela en la barra lateral)
    dashboard_dataretail360.html  (opcional) el dashboard exportado desde el notebook
"""
import base64
import csv
import json
import os
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
import streamlit.components.v1 as components

try:
    import anthropic
except ImportError:
    anthropic = None

import graficos
from semantica import PREGUNTAS_VALIDACION, CapaSemantica, ErrorSemantico, validar

CARPETA = Path(__file__).parent
RUTA_DB = CARPETA / "dataretail360.db"
ARCHIVO_CLAVE = CARPETA / "clave api dashboard.txt"
ARCHIVO_HTML = CARPETA / "dashboard_dataretail360.html"
ARCHIVO_LOGO = CARPETA / "logo_dataretail360.png"
ARCHIVO_CAPA = CARPETA / "capa_semantica.yaml"
ARCHIVO_LOG = CARPETA / "registro_chat_privado.csv"   # detalle técnico: queda SOLO en tu carpeta, nunca en pantalla

C = dict(azul="#2a78d6", gris="#B4B2A9", tinta="#0b0b0b", tinta2="#52514e")
PALETA = ["#2a78d6", "#e8743b", "#19a979", "#945ecf", "#ed4a7b", "#13a4b4", "#bf399e", "#6c8893"]
ESCALA = ["#e8f0fb", "#9cc0ee", "#2a78d6", "#123f7a"]   # escala continua por defecto (claro → oscuro)

MSG_PERSONAL = ("**Esa información es personal y no se comparte.** Datos de clientes individuales como RUT, nombre, "
                "dirección, correo o teléfono están protegidos por la ley de protección de datos personales "
                "(Ley 19.628 y Ley 21.719). Puedo ayudarte con cifras agregadas: por canal, categoría, sucursal, "
                "región, segmento o mes.")
MSG_TECNICO = ("No pude responder esa pregunta con confianza. Prueba reformulándola, por ejemplo indicando "
               "el período, el canal, la categoría o la sucursal.")
NOTA_WEB = "La venta **web** puede ser por **E-commerce** o por **App**; **Web** es la suma de ambos."

PUEDE = """**Puedo:**
- Ventas, margen (%), descuentos, devoluciones, boletas y ticket promedio.
- Cortes por mes, semana, día, sucursal, zona, región, comuna, canal, categoría, producto, marca, campaña y segmento.
- Rankings, comparaciones, tendencias y participación (%).
- Inventario: quiebres de stock, rotación, stock por sucursal.
- Clientes **agregados** (cuántos por segmento o región).
- Gráficos: barras, líneas, áreas, torta, dona, calor, treemap, mapa, dispersión, burbujas, embudo, **histograma, caja, violín y **campana** (barras + curva + puntos: basta decir "campana", "curva" o "distribución"), con los colores que pidas.
- En el Dashboard: **haz clic en una barra** para ver su detalle (productos, sucursales, meses…).
- Preguntas de seguimiento ("¿y en diciembre?") y descarga de la tabla.

**No puedo:**
- Datos personales de un cliente (RUT, nombre, dirección, correo, teléfono).
- Modificar o borrar datos.
- Datos que no existen: 2024, metas, competencia, clima.
- Comparar con 2018 en serio (solo hay jun–dic de un archivo antiguo).
- Pronósticos del futuro: solo muestro lo que ya ocurrió.
- Mostrar consultas, tablas o detalles técnicos de la base.
- Indicadores que no están en la capa semántica (mira la sección **Capa semántica**)."""

# ---------------------------------------------------------------------------
# 1 · Reglas de privacidad (se aplican ANTES y DESPUÉS de consultar)
# ---------------------------------------------------------------------------
PATRON_PERSONAL = re.compile(
    r"\brut\b|\bnombres?\b.*\bclientes?\b|\bclientes?\b.*\bnombres?\b|\bcorreos?\b|\bemails?\b|\bmail\b|"
    r"tel[eé]fono|celular del|direcci[oó]n|domicilio|d[oó]nde vive|qui[eé]n(es)? (es|son|compr)|"
    r"datos personales|cliente_hash", re.IGNORECASE)
COLUMNAS_PERSONALES = re.compile(r"(^|_)(rut|email|correo|telefono|direccion)(_|$)|nombre_cliente|cliente_hash|cliente_key",
                                 re.IGNORECASE)
def es_pregunta_personal(pregunta):
    return bool(PATRON_PERSONAL.search(pregunta))


def menciona_web(pregunta):
    return bool(re.search(r"\bweb\b|p[aá]gina|online|en l[ií]nea|internet", pregunta, re.IGNORECASE))


# ---------------------------------------------------------------------------
# 2 · Base de datos y capa semántica.
#     La conexión es de SOLO LECTURA. Todas las cifras se calculan con las fórmulas de capa_semantica.yaml:
#     la IA nunca ve la base, solo la capa (métricas, dimensiones, sinónimos y reglas).
# ---------------------------------------------------------------------------
def conectar():
    return sqlite3.connect(f"file:{RUTA_DB}?mode=ro", uri=True)


@st.cache_resource(show_spinner=False)
def cargar_capa(ruta, modificado):
    """Se vuelve a leer sola si editas el YAML (cambia la fecha de modificación)."""
    capa = CapaSemantica(ruta, RUTA_DB)
    capa.valores()
    return capa


CAPA = (cargar_capa(str(ARCHIVO_CAPA), ARCHIVO_CAPA.stat().st_mtime)
        if RUTA_DB.exists() and ARCHIVO_CAPA.exists() else None)

TIPOS = ["barra", "barra_horizontal", "barra_apilada", "linea", "area", "torta", "dona", "dispersion", "burbuja",
         "calor", "treemap", "mapa", "embudo", "histograma", "campana", "caja", "violin", "cifra", "tabla"]
DISTRIBUCION = {"histograma", "campana", "caja", "violin"}   # necesitan los valores individuales, no un resumen

SYSTEM_SEMANTICO = CAPA.prompt_ia(TIPOS) if CAPA else ""   # la IA recibe la capa semántica completa

SYSTEM_RESPUESTA = """Eres un analista de negocio de DataRetail 360 que conversa con un consultor.
Te doy una pregunta, el gráfico que YA se está mostrando en pantalla y los datos del resultado (completos o resumidos).
Responde en español de Chile, en 1 a 4 frases, con las cifras clave tal como aparecen en los datos.
El gráfico ya se muestra debajo de tu respuesta: nunca digas que no puedes graficar; comenta lo que se ve.
Si el gráfico es una campana, explica en lenguaje simple qué muestran las barras, la curva y los puntos, y si los
datos se parecen o no a una campana (por ejemplo, muchas compras chicas y pocas muy grandes).
Nunca menciones SQL, consultas, tablas, columnas, bases de datos ni cómo se calculó. No inventes cifras."""


# ---------------------------------------------------------------------------
# 3 · Funciones de apoyo
# ---------------------------------------------------------------------------
def leer_clave():
    texto = os.environ.get("ANTHROPIC_API_KEY", "")
    if not texto.strip() and ARCHIVO_CLAVE.exists():
        crudo = ARCHIVO_CLAVE.read_bytes()
        for codificacion in ("utf-8-sig", "utf-16", "latin-1"):
            try:
                texto = crudo.decode(codificacion)
                if "sk-ant-" in texto or codificacion == "latin-1":
                    break
            except UnicodeDecodeError:
                continue
    m = re.search(r"sk-ant-[A-Za-z0-9_\-]+", texto)
    return m.group(0) if m else "".join(texto.split()).strip("'\"")


def llamar_claude(cliente, modelo, system, mensajes):
    r = cliente.messages.create(model=modelo, max_tokens=16000, system=system, messages=mensajes)
    if r.stop_reason == "refusal":
        raise RuntimeError("El modelo declinó la solicitud.")
    texto = "".join(b.text for b in r.content if b.type == "text").strip()
    if not texto:
        raise RuntimeError(f"Respuesta sin texto (stop_reason={r.stop_reason}).")
    return texto


def extraer_plan(texto):
    """Lee el bloque ```json``` que devuelve la IA (métricas, dimensiones, filtros, gráfico). Si está mal, devuelve {}."""
    m = re.search(r"```json\s*(.*?)```", texto, re.DOTALL | re.IGNORECASE) or re.search(r"(\{.*\})", texto, re.DOTALL)
    try:
        spec = json.loads(m.group(1)) if m else {}
    except (ValueError, TypeError):
        return {}
    return spec if isinstance(spec, dict) else {}


NOMBRES = {"categoria": "Categoría", "subcategoria": "Subcategoría", "campana": "Campaña", "region": "Región",
           "region_venta": "Región", "dias_en_quiebre": "Días en quiebre", "rotacion": "Rotación", "anio": "Año",
           "venta_neta": "Venta neta", "margen_bruto": "Margen bruto ($)", "margen_pct": "Margen %", "mes": "Mes",
           "tasa_devolucion_pct": "Tasa de devolución %", "ticket_promedio": "Ticket promedio", "boletas": "Boletas",
           "segmento_cliente": "Segmento", "comuna_venta": "Comuna", "zona_comercial": "Zona comercial",
           "dia_semana": "Día", "semana": "Semana", "nro_boleta": "N° boleta", "ticket": "Ticket"}
if CAPA:   # nombres de negocio tomados de la capa semántica
    NOMBRES.update({k: v["nombre"] for k, v in {**CAPA.metricas, **CAPA.dimensiones}.items()})
MESES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
DIAS = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]


def etiqueta(col):
    return NOMBRES.get(col.lower(), col.replace("_pct", " %").replace("_", " ").strip().capitalize())


def num(v, dec=0):
    return f"{v:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def formatear(col, v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "–"
    if isinstance(v, np.generic):
        v = v.item()
    if not isinstance(v, (int, float)):
        return str(v)
    c = col.lower()
    formato = CAPA.metricas[c]["formato"] if CAPA and c in CAPA.metricas else None
    if formato == "porcentaje":   # las métricas % de la capa ya vienen de 0 a 100
        return f"{num(v, 1)}%"
    if formato in ("numero", "dias"):
        return num(v, 0 if float(v).is_integer() else 2)
    if c == "mes" and 1 <= v <= 12:
        return MESES[int(v) - 1]
    if c in ("anio", "semana", "nro_boleta"):
        return str(int(v))
    if re.search(r"pct|porcentaje|tasa", c):
        return f"{num(v * 100 if abs(v) <= 1 else v, 1)}%"
    if re.search(r"venta|margen|monto|costo|descuento|devol|ticket|bruta|neta|ingreso", c):
        if abs(v) >= 1e8:
            return f"${num(v / 1e6, 0)} M"
        if abs(v) >= 1e6:
            return f"${num(v / 1e6, 1)} M"
        return f"${num(v, 0)}"
    return num(v, 0 if float(v).is_integer() else 2)


def tabla_formateada(df):
    out = df.copy()
    for c in out.columns:
        out[c] = [formatear(c, v.item() if hasattr(v, "item") else v) for v in df[c]]
    return out.rename(columns=etiqueta)


def estilo(fig, titulo, alto=440):
    fig.update_layout(template="plotly_white", height=alto, title=titulo, separators=",.",
                      margin=dict(l=10, r=40, t=60, b=10), legend_title_text="",
                      font=dict(family="Inter, Arial, sans-serif", color=C["tinta2"]))
    return fig


def grafico_auto(df):
    """Respaldo si la IA no mandó ficha de gráfico: línea (por mes) o barras (ranking). None = mejor tabla."""
    numericas = [c for c in df.select_dtypes("number").columns if c.lower() not in ("anio",)]
    if len(df) < 2 or len(df) > 60 or not numericas:
        return None
    valor = [c for c in numericas if c.lower() not in ("mes", "semana")]
    if not valor:
        return None
    valor = valor[0]
    tiempo = next((c for c in df.columns if c.lower() in ("mes", "semana")), None)
    if tiempo and len(df.columns) == 2:
        d = df.sort_values(tiempo)
        fig = go.Figure(go.Scatter(x=[formatear(tiempo, m) for m in d[tiempo]], y=d[valor], mode="lines+markers",
                                   line=dict(color=C["azul"], width=2.5), marker_size=7,
                                   text=[formatear(valor, v) for v in d[valor]], hovertemplate="%{x}: %{text}<extra></extra>"))
        return estilo(fig, etiqueta(valor), 380)
    texto = [c for c in df.columns if c not in df.select_dtypes("number").columns]
    if len(texto) != 1:
        return None
    d = df.iloc[::-1]   # la 1ª fila (la respuesta) queda arriba
    fig = go.Figure(go.Bar(x=d[valor], y=d[texto[0]].astype(str), orientation="h",
                           marker_color=[C["azul"] if i == len(d) - 1 or str(n) == "Web" else C["gris"]
                                         for i, n in enumerate(d[texto[0]])],
                           text=[formatear(valor, v) for v in d[valor]], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{text}<extra></extra>"))
    fig.update_xaxes(visible=False)
    return estilo(fig, etiqueta(valor), max(260, 90 + 30 * len(df)))


# ---------------------------------------------------------------------------
# 4 · Dibujar el gráfico que pidió la IA.
#     La IA solo entrega una FICHA (tipo, columnas, colores): el código que dibuja es siempre este,
#     así que nunca se ejecuta código generado por la IA.
# ---------------------------------------------------------------------------
HEX = re.compile(r"^#[0-9a-fA-F]{6}$")


def dibujar(df, spec):
    tipo = str(spec.get("tipo", "")).lower().strip()
    if tipo not in TIPOS:
        return grafico_auto(df)
    if tipo in ("cifra", "tabla"):
        return None

    def col(clave):
        v = spec.get(clave)
        return v if isinstance(v, str) and v in df.columns else None

    x, y, z, color, tamano = col("x"), col("y"), col("z"), col("color"), col("tamano")
    colores = [c for c in (spec.get("colores") or []) if isinstance(c, str) and HEX.match(c)]
    discreta = colores or PALETA
    continua = colores if len(colores) >= 2 else ESCALA
    titulo = re.sub(r"<[^>]*>|[<>]", "", str(spec.get("titulo") or "")).strip()[:120]

    d = df.copy()
    orden = {}
    for c in d.columns:   # meses y días con nombre y en su orden natural
        if c.lower() == "mes" and d[c].dropna().between(1, 12).all() and tipo not in DISTRIBUCION:
            d[c] = [MESES[int(m) - 1] for m in d[c]]
            orden[c] = MESES
        elif c.lower() == "dia_semana":
            orden[c] = [x_ for x_ in DIAS if x_ in set(d[c])]
    etiquetas = {c: etiqueta(c) for c in d.columns}
    comun = dict(labels=etiquetas, category_orders=orden)
    numericas = list(df.select_dtypes("number").columns)
    if not titulo:
        titulo = etiqueta(y or x or (numericas[0] if numericas else ""))

    if tipo in ("barra", "barra_horizontal", "barra_apilada", "linea", "area", "embudo"):
        if not (x and y):
            return grafico_auto(df)
        if tipo == "barra_horizontal":
            orden.setdefault(x, list(dict.fromkeys(d[x].astype(str))))
            d[x] = d[x].astype(str)
            fig = px.bar(d, x=y, y=x, color=color, orientation="h", color_discrete_sequence=discreta, **comun)
            if not color and not colores:   # resalta la primera fila (la respuesta) y la fila Web
                fig.update_traces(marker_color=[C["azul"] if i == 0 or v == "Web" else C["gris"]
                                                for i, v in enumerate(d[x])],
                                  text=[formatear(y, v) for v in d[y]], textposition="outside", cliponaxis=False)
                fig.update_xaxes(visible=False)
            fig.update_yaxes(autorange="reversed")
            return estilo(fig, titulo, max(300, 100 + 28 * d[x].nunique()))
        if tipo in ("barra", "barra_apilada"):
            fig = px.bar(d, x=x, y=y, color=color, barmode="stack" if tipo == "barra_apilada" else "group",
                         color_discrete_sequence=discreta, **comun)
        elif tipo == "embudo":
            fig = px.funnel(d, x=y, y=x, color=color, color_discrete_sequence=discreta, **comun)
        elif tipo == "area":
            fig = px.area(d, x=x, y=y, color=color, color_discrete_sequence=discreta, **comun)
        else:
            fig = px.line(d, x=x, y=y, color=color, markers=True, color_discrete_sequence=discreta, **comun)
        return estilo(fig, titulo)

    if tipo in ("torta", "dona"):
        if not (x and y):
            return grafico_auto(df)
        fig = px.pie(d, names=x, values=y, hole=0.5 if tipo == "dona" else 0, color_discrete_sequence=discreta, **comun)
        fig.update_traces(textinfo="percent+label", sort=False)
        return estilo(fig, titulo)

    if tipo == "treemap":
        if not (x and y):
            return grafico_auto(df)
        ruta = [px.Constant("Total")] + ([color] if color and color != x else []) + [x]
        fig = px.treemap(d, path=ruta, values=y, color=y, color_continuous_scale=continua, labels=etiquetas)
        fig.update_layout(coloraxis_showscale=False)
        fig.update_traces(texttemplate="%{label}<br>%{percentRoot:.1%}")
        return estilo(fig, titulo, 500)

    if tipo == "calor":
        valor = z or y
        filas, columnas = (y, x) if z else (color, x)
        if not (valor and filas and columnas) or valor == filas:
            return grafico_auto(df)
        tabla = d.pivot_table(index=filas, columns=columnas, values=valor, aggfunc="sum")
        if filas in orden:
            tabla = tabla.reindex([v for v in orden[filas] if v in tabla.index])
        if columnas in orden:
            tabla = tabla.reindex(columns=[v for v in orden[columnas] if v in tabla.columns])
        fig = px.imshow(tabla, color_continuous_scale=continua, aspect="auto",
                        labels=dict(x=etiqueta(columnas), y=etiqueta(filas), color=etiqueta(valor)))
        fig.update_xaxes(type="category" if tabla.shape[1] <= 20 else "linear", side="bottom")
        return estilo(fig, titulo, max(380, 120 + 40 * tabla.shape[0]))

    if tipo == "mapa":
        lat = next((c for c in df.columns if c.lower().startswith("lat")), None)
        lon = next((c for c in df.columns if c.lower().startswith(("lon", "lng"))), None)
        valor = y or next((c for c in numericas if c not in (lat, lon)), None)
        if not (lat and lon and valor):
            return grafico_auto(df)
        d = d.dropna(subset=[lat, lon])
        nuevo = hasattr(px, "scatter_map")   # Plotly 5.24+ usa scatter_map; versiones antiguas, scatter_mapbox
        mapa = px.scatter_map if nuevo else px.scatter_mapbox
        extra = {} if nuevo else {"mapbox_style": "carto-positron"}
        fig = mapa(d, lat=lat, lon=lon, size=valor, color=valor, hover_name=x, size_max=35, zoom=4,
                   color_continuous_scale=continua, labels=etiquetas, **extra)
        return estilo(fig, titulo, 560)

    if tipo in ("dispersion", "burbuja"):
        if not (x and y):
            return grafico_auto(df)
        nombre = next((c for c in df.columns if c not in numericas), None)
        fig = px.scatter(d, x=x, y=y, color=color, size=tamano if tipo == "burbuja" else None, hover_name=nombre,
                         color_discrete_sequence=discreta, **comun)
        return estilo(fig, titulo)

    # --- Distribuciones ---
    valor = (x if tipo in ("histograma", "campana") else y) or x or y
    if valor not in numericas:
        valor = next((c for c in numericas if c.lower() not in ("nro_boleta", "anio", "mes", "semana")), None)
    if not valor:
        return grafico_auto(df)
    grupo = color if tipo in ("histograma", "campana") else (x if x != valor else color)
    if grupo and d[grupo].nunique() > 12:
        grupo = None

    if tipo == "histograma":
        fig = px.histogram(d, x=valor, color=grupo, nbins=40, barmode="overlay" if grupo else "relative",
                           opacity=0.75 if grupo else 1, color_discrete_sequence=discreta, **comun)
        fig.update_layout(yaxis_title="Cantidad", bargap=0.03)
        return estilo(fig, titulo)

    if tipo == "campana":   # barras + curva + puntos (graficos.py)
        nombre_caso = col("etiqueta")
        unidad = {"sucursal": "sucursales", "producto": "productos", "comuna": "comunas", "region": "regiones",
                  "marca": "marcas", "subcategoria": "subcategorías", "fecha": "días", "semana": "semanas",
                  "mes": "meses"}.get(nombre_caso, "compras")
        fig, resumen = graficos.campana(d[valor].astype(float), etiquetas=d[nombre_caso].astype(str) if nombre_caso else None,
                                        grupos=d[grupo].astype(str) if grupo else None, nombre_valor=etiqueta(valor),
                                        unidad=unidad, formato=lambda v: formatear(valor, v), colores=discreta)
        fig.layout.meta = {"resumen": resumen}
        estilo(fig, titulo + "<br><span style='font-size:12px;color:#77756f'>"
               + graficos.explicacion_campana(unidad) + "</span>", 520)
        fig.update_layout(margin=dict(t=80, b=90), legend=dict(orientation="h", x=0, xanchor="left", y=-0.2, yanchor="top"))
        return fig

    if tipo == "caja":
        fig = px.box(d, x=grupo, y=valor, color=grupo, points=False, color_discrete_sequence=discreta, **comun)
    else:
        fig = px.violin(d, x=grupo, y=valor, color=grupo, box=True, points=False,
                        color_discrete_sequence=discreta, **comun)
    fig.update_layout(showlegend=False)
    return estilo(fig, titulo)


def datos_para_resumen(df, tabla):
    """Lo que lee la IA para redactar: la tabla completa si es razonable; si es enorme, un resumen estadístico."""
    if len(df) <= 400:
        return tabla.to_csv(index=False, sep=";")
    partes = [f"Son {num(len(df))} filas (una por unidad). Resumen estadístico:"]
    for c in df.select_dtypes("number").columns:
        if c.lower() in ("nro_boleta", "anio"):
            continue
        s = df[c].dropna()
        partes.append(f"- {etiqueta(c)}: media {formatear(c, s.mean())}, mediana {formatear(c, s.median())}, "
                      f"desviación {formatear(c, s.std())}, mínimo {formatear(c, s.min())}, máximo {formatear(c, s.max())}, "
                      f"percentil 25 {formatear(c, s.quantile(.25))}, percentil 75 {formatear(c, s.quantile(.75))}")
    for c in df.columns:
        if c not in df.select_dtypes("number").columns and df[c].nunique() <= 12:
            partes.append(f"- Filas por {etiqueta(c)}: " + ", ".join(f"{k}: {num(v)}" for k, v in df[c].value_counts().items()))
    return "\n".join(partes)


def registrar(pregunta, plan, estado, detalle=""):
    nuevo = not ARCHIVO_LOG.exists()
    try:
        with open(ARCHIVO_LOG, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            if nuevo:
                w.writerow(["fecha_hora", "pregunta", "estado", "plan_semantico", "detalle"])
            w.writerow([f"{datetime.now():%Y-%m-%d %H:%M:%S}", pregunta, estado, plan, detalle])
    except OSError:
        pass   # el registro es solo para auditoría; nunca debe romper el chat


# ---------------------------------------------------------------------------
# 5 · El flujo de una pregunta
# ---------------------------------------------------------------------------
def traducir(pregunta, historial, cliente, modelo, depto=""):
    """La IA traduce la pregunta a un plan {metricas, dimensiones, filtros, orden, limite, grafico} usando la capa."""
    previas = [m for m in historial if m["role"] == "user"][-4:]
    planes = [m["respuesta"].get("plan") for m in historial if m["role"] == "assistant" and m.get("respuesta", {}).get("plan")]
    contexto = ""
    if depto:
        contexto += f"El usuario trabaja en el {depto}.\n"
    if previas:
        contexto += "Preguntas anteriores de la conversación:\n- " + "\n- ".join(m["content"] for m in previas) + "\n"
    if planes:
        contexto += "JSON de la última respuesta (para preguntas de seguimiento):\n" + json.dumps(planes[-1], ensure_ascii=False) + "\n"
    salida = llamar_claude(cliente, modelo, SYSTEM_SEMANTICO, [{"role": "user", "content": contexto + "\nPregunta: " + pregunta}])
    return extraer_plan(salida)


def responder(pregunta, historial, cliente, modelo, depto=""):
    """Devuelve un dict con: texto, tabla (DataFrame formateado), fig, nota, csv, plan, entendido."""
    if es_pregunta_personal(pregunta):
        registrar(pregunta, "", "bloqueada_personal")
        return {"texto": MSG_PERSONAL}
    if CAPA is None:
        return {"texto": "Falta el archivo **capa_semantica.yaml** en la carpeta de la app."}
    try:
        plan = traducir(pregunta, historial, cliente, modelo, depto)
    except Exception as e:
        registrar(pregunta, "", "error_ia", f"{type(e).__name__}: {e}")
        return {"texto": f"No pude conectarme con la IA en este momento ({type(e).__name__}). Revisa tu conexión o tu API key."}
    plan_txt = json.dumps(plan, ensure_ascii=False)
    error = str(plan.get("error", "")).lower()
    if "personal" in error:
        registrar(pregunta, plan_txt, "bloqueada_personal_ia")
        return {"texto": MSG_PERSONAL}
    if error or not plan:
        registrar(pregunta, plan_txt, "no_respondible")
        return {"texto": "No tengo datos para responder eso. Puedo ayudarte con ventas, margen, devoluciones, "
                         "campañas, clientes agregados por segmento e inventario. Mira la lista **¿Qué puedo preguntar?** "
                         "en la barra lateral."}

    # Regla "grafico_campana" de la capa: campana / curva / distribución = barras + curva + puntos, aunque la IA lo olvide
    plan = CAPA.aplicar_regla_campana(pregunta, plan)
    plan_txt = json.dumps(plan, ensure_ascii=False)

    # Regla web de la capa: si la pregunta habla de web, se aplica aunque la IA lo olvide
    if menciona_web(pregunta):
        plan["web"] = True
        dims = plan.get("dimensiones") or plan.get("dimension") or []
        dims = [dims] if isinstance(dims, str) else list(dims)
        if "canal" not in dims and "boleta" not in dims:
            plan["dimensiones"] = dims + ["canal"]
    try:
        ficha = CAPA.ficha_grafico(plan)
        df = CAPA.consultar(plan=plan, coordenadas=ficha["tipo"] == "mapa")
        entendido = CAPA.describir_plan(plan)
        normal = CAPA.normalizar_plan(plan)
    except ErrorSemantico as e:
        registrar(pregunta, plan_txt, "fuera_de_la_capa", str(e))
        return {"texto": f"{e} Prueba reformulando la pregunta con otro indicador o corte."}
    except Exception as e:
        registrar(pregunta, plan_txt, "error_ejecucion", f"{type(e).__name__}: {e}")
        return {"texto": MSG_TECNICO}
    if any(COLUMNAS_PERSONALES.search(c) for c in df.columns):
        registrar(pregunta, plan_txt, "bloqueada_columnas_personales")
        return {"texto": MSG_PERSONAL}
    if df.empty or df[normal["metricas"]].isna().all().all():
        registrar(pregunta, plan_txt, "sin_filas")
        return {"texto": "No encontré datos para esa combinación. Prueba con otro período o filtro."}
    df = df.drop(columns=["boleta"], errors="ignore")   # el número de boleta nunca se muestra

    nota = NOTA_WEB if normal["web"] else None
    try:
        fig = dibujar(df, ficha)
    except Exception as e:   # si la ficha no calza con los datos, se usa el gráfico automático
        registrar(pregunta, plan_txt, "grafico_respaldo", f"{type(e).__name__}: {e}")
        fig = grafico_auto(df)
    tabla = tabla_formateada(df.head(5000).drop(columns=["latitud", "longitud"], errors="ignore"))
    registrar(pregunta, plan_txt, "ok", f"{len(df)} filas")
    tipo_txt = str(ficha.get("tipo") or "automático") if fig is not None else "ninguno (se muestra una tabla)"
    if fig is not None and ficha.get("tipo") == "campana":
        tipo_txt = ("campana: barras (cuántos casos hay en cada rango), curva normal (la campana ideal con el mismo "
                    "promedio y desviación), línea punteada (forma real de los datos) y un punto por cada caso. "
                    "Resumen calculado: " + str((fig.layout.meta or {}).get("resumen", "")).replace("**", ""))
    try:
        texto = llamar_claude(cliente, modelo, SYSTEM_RESPUESTA, [{"role": "user", "content":
            f"Pregunta: {pregunta}\n\nCómo se interpretó: {entendido}\n\nGráfico mostrado: {tipo_txt}\n\n"
            f"Datos:\n{datos_para_resumen(df, tabla)}" + (f"\nAclaración obligatoria: {NOTA_WEB}" if nota else "")}])
    except Exception:
        texto = "Este es el resultado:"
    descarga = df.drop(columns=["latitud", "longitud"], errors="ignore").rename(columns=etiqueta).to_csv(
        index=False, sep=";", decimal=",").encode("utf-8-sig")
    return {"texto": texto, "tabla": tabla, "fig": fig, "nota": nota, "csv": descarga, "filas": len(df),
            "plan": {k: v for k, v in plan.items() if k != "web"}, "entendido": entendido}


def mostrar_respuesta(r, clave_msg):
    st.markdown(r["texto"])
    if r.get("entendido"):
        st.caption(f"Cómo entendí tu pregunta: {r['entendido']}")
    if r.get("nota"):
        st.info(r["nota"])
    if r.get("fig") is not None:
        st.plotly_chart(accesible(r["fig"]), width="stretch", config={"displaylogo": False}, key=f"graf_{clave_msg}", theme=None)
    if r.get("tabla") is not None:
        if len(r["tabla"]) == 1 and len(r["tabla"].columns) == 1:
            st.metric(r["tabla"].columns[0], r["tabla"].iat[0, 0])
        else:
            with st.expander("Ver tabla", expanded=r.get("fig") is None):
                if r.get("filas", 0) > len(r["tabla"]):
                    st.caption(f"Se muestran las primeras {num(len(r['tabla']))} de {num(r['filas'])} filas. "
                               "La descarga trae todas.")
                st.dataframe(r["tabla"], hide_index=True, width="stretch")
    if r.get("csv"):
        st.download_button("Descargar tabla (CSV)", r["csv"], file_name="resultado_dataretail360.csv",
                           mime="text/csv", key=f"csv_{clave_msg}")


# ---------------------------------------------------------------------------
# 6 · Accesibilidad: paletas para daltonismo, doble codificación, alto contraste, tema claro/oscuro
#     y resumen + tabla bajo cada gráfico. Se aplica a TODOS los gráficos (vistas y chat).
# ---------------------------------------------------------------------------
PALETAS = {
    "Normal": None,
    "Daltonismo rojo-verde (protanopia / deuteranopia)": dict(
        series=["#1170aa", "#fc7d0b", "#5fa2ce", "#c85200", "#57606c", "#a3cce9", "#ffbc79", "#7b848f"],
        neutro="#c8d0d9", alerta="#c85200", escala="Cividis"),
    "Daltonismo azul-amarillo (tritanopia)": dict(
        series=["#0c7c84", "#d7263d", "#3d3d3d", "#f49ac2", "#7fd1d6", "#9e9e9e", "#8c1c2b", "#2fb3bb"],
        neutro="#cfcfcf", alerta="#d7263d", escala=["#fff0f3", "#f49ac2", "#d7263d", "#5c0a17"]),
    "Escala de grises": dict(
        series=["#1a1a1a", "#7a7a7a", "#b0b0b0", "#4d4d4d", "#9a9a9a", "#2e2e2e", "#c8c8c8", "#636363"],
        neutro="#d3d3d3", alerta="#1a1a1a", escala=["#f2f2f2", "#000000"]),
}
SIMBOLOS = ["circle", "square", "diamond", "triangle-up", "x", "star", "cross", "pentagon"]
GUIONES = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]
PATRONES = ["", "/", ".", "x", "\\", "+", "-", "|"]
INDICE_NORMAL = {c.lower(): i for i, c in enumerate(PALETA)}
# Colores que usa el notebook en el HTML exportado (azul, naranjo, aqua, amarillo, magenta, verde, violeta)
INDICE_NORMAL.update({c: i for i, c in enumerate(["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"])})


def opciones():
    s = st.session_state
    return dict(paleta=s.get("acc_paleta", "Normal"), doble=s.get("acc_doble", True), contraste=s.get("acc_contraste", False),
                oscuro=s.get("acc_tema", "Claro") == "Oscuro", resumen=s.get("acc_resumen", True))


def _recolorear(color, i, pal):
    if not isinstance(color, str):
        return color
    c = color.lower()
    if c == C["gris"].lower():
        return pal["neutro"]
    if c in ("#c0392b", "#e8743b", "#e34948") and i == -1:   # color de alerta en barras resaltadas
        return pal["alerta"]
    if c in INDICE_NORMAL:
        return pal["series"][INDICE_NORMAL[c] % len(pal["series"])]
    return pal["series"][max(i, 0) % len(pal["series"])]


def ultimo(valores):
    """Último valor de una serie, aunque venga comprimida (formato binario de Plotly 6 en el HTML)."""
    try:
        if isinstance(valores, dict) and "bdata" in valores:
            return np.frombuffer(base64.b64decode(valores["bdata"]), dtype=valores["dtype"])[-1].item()
        return valores[-1] if valores is not None and len(valores) else None
    except Exception:
        return None


def accesible(fig):
    """Devuelve una COPIA del gráfico con las opciones de accesibilidad elegidas en el panel derecho."""
    o = opciones()
    fig = go.Figure(fig)
    pal = PALETAS.get(o["paleta"])
    texto = "#ffffff" if o["oscuro"] else ("#000000" if o["contraste"] else C["tinta2"])
    borde = "#ffffff" if o["oscuro"] else "#000000"
    lineas = [t for t in fig.data if t.type == "scatter" and "lines" in (t.mode or "lines")]
    barras = [t for t in fig.data if t.type in ("bar", "histogram")]

    for i, t in enumerate(fig.data):
        # 1) Colores seguros para daltonismo
        if pal:
            m = getattr(t, "marker", None)
            try:
                tiene_color = m is not None and m.color is not None
            except AttributeError:   # torta y treemap usan marker.colors
                tiene_color = False
            if tiene_color:
                if isinstance(m.color, str):
                    m.color = _recolorear(m.color, i, pal)
                elif all(isinstance(c, str) for c in m.color):
                    m.color = [_recolorear(c, -1, pal) for c in m.color]
            if t.type == "pie":
                n = len(t.labels) if t.labels is not None else 8
                t.marker.colors = [pal["series"][j % len(pal["series"])] for j in range(n)]
            if t.type == "treemap" and t.marker.colors is not None and not isinstance(t.marker.colors[0], (int, float)):
                t.marker.colors = [_recolorear(c, j, pal) for j, c in enumerate(t.marker.colors)]
            if hasattr(t, "line") and t.line is not None and isinstance(getattr(t.line, "color", None), str):
                t.line.color = _recolorear(t.line.color, i, pal)
            if t.type in ("heatmap",) and t.coloraxis is None:
                t.colorscale = pal["escala"]
        # 2) Doble codificación: forma, trazo, patrón y etiqueta directa además del color
        if o["doble"]:
            if t.type == "scatter" and t.meta not in ("puntos", "clic"):   # los puntos de la campana se dejan chicos
                largo = len(t.x) if t.x is not None and not isinstance(t.x, dict) else 0
                if "lines" in (t.mode or "lines"):
                    if t.line.dash is None:
                        t.line.dash = GUIONES[lineas.index(t) % len(GUIONES)] if len(lineas) > 1 else "solid"
                    if largo <= 60:   # una curva de 300 puntos con marcadores se vuelve una mancha
                        t.mode = "lines+markers"
                if largo <= 60 and (t.marker.size is None or isinstance(t.marker.size, (int, float))):
                    t.marker.symbol = SIMBOLOS[i % len(SIMBOLOS)]
                    t.marker.size = max(t.marker.size or 0, 9)
            elif t.type in ("bar", "histogram"):
                if len(barras) > 1:
                    forma = PATRONES[barras.index(t) % len(PATRONES)]
                elif isinstance(getattr(t.marker, "color", None), (list, tuple)):
                    resaltado = [c for c in t.marker.color if c not in (C["gris"], (pal or {}).get("neutro"))]
                    forma = ["/" if c in resaltado else "" for c in t.marker.color]
                else:
                    forma = ""
                t.marker.pattern = dict(shape=forma, fillmode="overlay", fgcolor=borde, size=10,
                                        fgopacity=0.3 if t.text is not None else 0.45)
            elif t.type == "pie":
                n = len(t.labels) if t.labels is not None else 8
                t.marker.pattern = dict(shape=[PATRONES[j % len(PATRONES)] for j in range(n)], fillmode="overlay",
                                        fgcolor=borde, fgopacity=0.4)
                t.textinfo = "label+percent"
        # 3) Alto contraste: trazos gruesos y bordes marcados
        if o["contraste"]:
            if t.type == "scatter" and "lines" in (t.mode or ""):
                t.line.width = 4
            if t.type in ("bar", "histogram", "pie", "box", "violin", "treemap"):
                t.marker.line = dict(color=borde, width=1.5)

    # Etiquetas directas al final de cada línea (no hay que mirar la leyenda para saber qué línea es cuál)
    if o["doble"] and len(lineas) > 1 and all(t.name and len(t.name) <= 25 for t in lineas):
        for t in lineas:
            x_fin, y_fin = ultimo(t.x), ultimo(t.y)
            if x_fin is not None and y_fin is not None:
                fig.add_annotation(x=x_fin, y=y_fin, text=f"<b>{t.name}</b>", showarrow=False, xanchor="right",
                                   yanchor="bottom", yshift=8, font=dict(color=t.line.color or texto, size=12))

    if pal and fig.frames:   # gráficos animados: cada cuadro trae sus propios colores
        for cuadro in fig.frames:
            for i, t in enumerate(cuadro.data or []):
                try:
                    if isinstance(t.marker.color, str):
                        t.marker.color = _recolorear(t.marker.color, i, pal)
                except AttributeError:
                    pass
    if pal:
        fig.update_layout(colorway=pal["series"])
        if fig.layout.coloraxis is not None and fig.layout.coloraxis.colorscale is not None:
            fig.update_layout(coloraxis_colorscale=pal["escala"])
    if o["oscuro"]:
        fig.update_layout(template="plotly_dark", paper_bgcolor="#0e1117", plot_bgcolor="#0e1117")
        fig.update_xaxes(gridcolor="#3a3f4b", linecolor="#8a8f99")
        fig.update_yaxes(gridcolor="#3a3f4b", linecolor="#8a8f99")
        fig.update_traces(selector=dict(type="bar"), textfont_color="#ffffff")
    fig.update_layout(font_color=texto, title_font_color=texto, legend_font_color=texto)
    if any(t.type == "bar" and t.orientation == "h" for t in fig.data):
        fig.update_yaxes(showgrid=False)   # la grilla no debe tachar las etiquetas de las barras
    if o["contraste"]:
        fig.update_layout(font_size=15, title_font_size=19, margin_t=(fig.layout.margin.t or 80) + 20,
                          height=(fig.layout.height or 450) + 20)
        grilla = "#9a9a9a" if not o["oscuro"] else "#bbbbbb"
        fig.update_xaxes(gridcolor=grilla, linecolor=borde, tickfont_color=texto)
        fig.update_yaxes(gridcolor=grilla, linecolor=borde, tickfont_color=texto)
    if (o["contraste"] or o["oscuro"]) and fig.layout.title.text:   # el subtítulo gris pasa a color de texto
        fig.update_layout(title_text=re.sub(r"color:\s*#(77756f|52514e)", f"color:{texto}", fig.layout.title.text))
    return fig


def css_accesibilidad():
    o = opciones()
    reglas = []
    if o["oscuro"]:
        reglas.append("""
  .stApp, [data-testid="stHeader"], [data-testid="stBottomBlockContainer"], [data-testid="stBottom"] > div {background:#0e1117 !important;}
  [data-testid="stSidebar"] {background:#161a23 !important;}
  .stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp span, .stApp summary,
  [data-testid="stMetricValue"], [data-testid="stMetricLabel"], [data-testid="stCaptionContainer"],
  [data-testid="stMarkdownContainer"] {color:#f2f2f2 !important;}
  [data-testid="stExpander"] details, [data-testid="stVerticalBlockBorderWrapper"] {border-color:#3a3f4b !important;}
  .stApp input, .stApp textarea, [data-baseweb="select"] > div {background:#1c212c !important; color:#f2f2f2 !important;}
  .stApp button, [data-testid="stSidebar"] button {background:#1c212c !important; color:#f2f2f2 !important; border-color:#5a6070 !important;}
  .stApp button p, .stApp button span {color:#f2f2f2 !important;}""")
    if o["contraste"]:
        reglas.append("""
  .stApp p, .stApp li, .stApp label, [data-testid="stCaptionContainer"] {font-weight:500;}
  [data-testid="stMetricValue"] {font-weight:700;}
  .stApp :focus-visible {outline:3px solid #ffbf00 !important; outline-offset:2px;}""" +
                      ("" if o["oscuro"] else """
  .stApp p, .stApp li, .stApp label, [data-testid="stCaptionContainer"], [data-testid="stMetricLabel"] {color:#000 !important;}"""))
    if reglas:
        st.markdown("<style>" + "".join(reglas) + "\n</style>", unsafe_allow_html=True)


def panel_accesibilidad():
    with st.container(border=True):
        st.markdown("#### Accesibilidad")
        st.selectbox("Paleta de colores", list(PALETAS), key="acc_paleta",
                     help="Paletas probadas para los tipos más comunes de daltonismo. «Escala de grises» simula ver sin color.")
        st.toggle("Doble codificación", value=True, key="acc_doble",
                  help="Además del color: formas en los puntos, tipos de línea, patrones en barras y etiquetas directas.")
        st.toggle("Alto contraste", value=False, key="acc_contraste",
                  help="Texto más oscuro y grande, trazos gruesos, bordes y foco visible.")
        st.radio("Tema", ["Claro", "Oscuro"], key="acc_tema", horizontal=True)
        st.toggle("Resumen y tabla bajo cada gráfico", value=True, key="acc_resumen",
                  help="Texto que describe el gráfico y la tabla con los mismos datos, para lectores de pantalla.")
        st.caption("Se aplica a todos los gráficos de las dos vistas y del chat.")


def mostrar(fig, clave, resumen=None, datos=None, clic=False):
    """Dibuja el gráfico. Con clic=True, un clic en una barra la selecciona (para el drill-down) y se devuelve el evento."""
    extra = dict(on_select="rerun", selection_mode="points") if clic else {}
    evento = st.plotly_chart(accesible(fig), width="stretch", config={"displaylogo": False}, key=clave, theme=None, **extra)
    if opciones()["resumen"] and (resumen or datos is not None):
        with st.expander("Resumen y datos de este gráfico"):
            if resumen:
                st.markdown(resumen)
            if datos is not None:
                st.dataframe(datos, hide_index=True, width="stretch")
    return evento


# ---------------------------------------------------------------------------
# 6b · Drill-down: clic en CUALQUIER gráfico → detalle de lo elegido, con la ruta visible
#      (Categoría: Tecnología > Subcategoría: Computación) y bajando por las jerarquías de la capa semántica.
# ---------------------------------------------------------------------------
DETALLE = {   # cortes que se pueden abrir desde un clic, según la familia del indicador
    "ventas": ["categoria", "subcategoria", "producto", "sucursal", "canal", "campana", "mes"],
    "inventario": ["categoria", "producto", "sucursal", "mes"],
}
EXTRA = {"venta_neta": "margen_pct", "dias_en_quiebre": "tasa_quiebre_pct", "tasa_devolucion_pct": "venta_neta",
         "rotacion": "cobertura_dias", "tasa_quiebre_pct": "dias_en_quiebre", "unidades_vendidas_inv": "unidades_recibidas"}
COLOR_DRILL = {"venta_neta": "#2a78d6", "dias_en_quiebre": "#c0392b", "tasa_quiebre_pct": "#c0392b",
               "tasa_devolucion_pct": "#e8743b"}
INVISIBLE = dict(mode="markers", marker=dict(size=34, opacity=0, symbol="square"), hoverinfo="none",
                 showlegend=False, meta="clic")   # capa invisible para poder hacer clic en celdas y cajas


def siguiente_nivel(dim):
    """El nivel de abajo en la jerarquía de la capa (categoría → subcategoría → producto)."""
    for niveles in CAPA.jerarquias.values():
        if dim in niveles and niveles.index(dim) + 1 < len(niveles):
            return niveles[niveles.index(dim) + 1]
    return None


def jerarquia_de(dim):
    return next(((k, v) for k, v in CAPA.jerarquias.items() if dim in v), (None, None))


def punto_elegido(evento):
    """El primer punto del clic (dict con x, y, curve_number, point_index…) o None."""
    try:
        puntos = evento.selection.points if evento else []
    except AttributeError:
        puntos = []
    return puntos[0] if puntos else None


def seleccionado(evento, valores):
    """Nombre de la barra en la que se hizo clic (o None)."""
    p = punto_elegido(evento)
    if not p:
        return None
    i = p.get("point_index", p.get("point_number"))
    valores = list(valores)
    if isinstance(i, int) and 0 <= i < len(valores):
        return valores[i]
    nombre = p.get("y") if isinstance(p.get("y"), str) else p.get("x")
    return nombre if nombre in valores else None


def cerrar_detalle(clave):
    st.session_state.pop(clave, None)   # borra la selección del gráfico: el detalle se cierra


def texto_metrica(m, v):
    if m == "dias_en_quiebre":
        return f"{num(v)} días"
    if m in ("rotacion",):
        return num(v, 2)
    if m == "cobertura_dias":
        return f"{num(v, 1)} días"
    if m in ("unidades_recibidas", "unidades_vendidas_inv", "boletas"):
        return num(v)
    return formatear(m, v)


def valor_legible(dim, v):
    return MESES[int(v) - 1] if dim == "mes" else str(v)


def mostrar_ruta(ruta, ver):
    """Ruta visible: Categoría: Tecnología > Subcategoría: Computación, y la jerarquía con el nivel actual marcado."""
    st.markdown("**Ruta:** " + " > ".join(f"{CAPA.nombre(d)}: **{valor_legible(d, v)}**" for d, v in ruta))
    nombre_j, niveles = jerarquia_de(ver)
    if niveles:
        st.caption(f"Jerarquía de { {'geografia': 'geografía'}.get(nombre_j, nombre_j)}: " + " > ".join(f"**[{CAPA.nombre(n)}]**" if n == ver else CAPA.nombre(n)
                                                           for n in niveles) + " · estás viendo el nivel entre corchetes")


def detalle(clave_origen, elegido, filtros, metrica, nivel=1, ruta=()):
    """Panel de detalle de lo elegido con un clic. elegido = {dimensión: valor}, ej. {"mes": 3, "canal": "App"}.
    Si el corte elegido tiene un nivel más abajo en la jerarquía, sus barras también se pueden abrir."""
    familia = CAPA.metricas[metrica]["fuente"]
    ruta = tuple(ruta) + tuple(elegido.items())
    f = {**filtros, **{d: [v] for d, v in elegido.items()}}
    with st.container(border=True):
        cab, boton = st.columns([6, 1])
        with cab:
            st.markdown(f"#### Detalle de {' / '.join(valor_legible(d, v) for d, v in elegido.items())}")
        boton.button("Cerrar", key=f"cerrar_{clave_origen}", on_click=cerrar_detalle, args=(clave_origen,), width="stretch")
        extra = EXTRA.get(metrica)
        mets = [metrica] + ([extra] if extra and CAPA.metricas[extra]["fuente"] == familia else [])
        indicadores = mets + ([m for m in ("boletas", "ticket_promedio") if m not in mets] if familia == "ventas" else [])
        k = kpi(indicadores, f)
        for col, m in zip(st.columns(len(indicadores)), indicadores):
            col.metric(CAPA.nombre(m), texto_metrica(m, k[m]))

        fijo = lambda d: isinstance(f.get(d), list) and len(f[d]) == 1   # ya está elegido un solo valor
        opciones_ver = [d for d in DETALLE[familia] if not fijo(d)]
        # primero: el nivel que sigue en la jerarquía de lo último que se eligió
        sig = next((siguiente_nivel(d) for d, _ in reversed(ruta) if siguiente_nivel(d) in opciones_ver), None)
        if sig is None and "categoria" in opciones_ver:
            sig = "categoria"
        opciones_ver = ([sig] if sig else []) + [d for d in opciones_ver if d != sig]
        ver = st.segmented_control("Ver por", opciones_ver, default=opciones_ver[0], format_func=CAPA.nombre,
                                   key=f"ver_{clave_origen}_{nivel}") or opciones_ver[0]
        mostrar_ruta(ruta, ver)
        puede_bajar = nivel < 4   # cualquier barra del detalle se puede abrir (hasta 4 niveles)
        if ver == "mes":
            df = calcular(mets, ["mes"], f)
            nombres = [MESES[int(m) - 1] for m in df.mes]
            fig = go.Figure(go.Bar(x=nombres, y=df[metrica], marker_color=COLOR_DRILL.get(metrica, C["azul"]),
                                   text=[texto_metrica(metrica, v) for v in df[metrica]], textposition="outside",
                                   cliponaxis=False, hovertemplate="%{x}: %{text}<br>Clic para ver su detalle<extra></extra>"))
            fig.update_yaxes(visible=False, range=[0, (df[metrica].max() or 1) * 1.2])
            alto = 360
        else:
            df = calcular(mets, [ver], f, orden={"por": metrica, "dir": "desc"}, limite=15)
            nombres = df[ver].astype(str).tolist()
            color = COLOR_DRILL.get(metrica, C["azul"])
            textos = [texto_metrica(metrica, v) + (f" · {CAPA.nombre(extra)} {texto_metrica(extra, e)}" if len(mets) > 1 else "")
                      for v, e in zip(df[metrica], df[mets[-1]])]
            fig = go.Figure(go.Bar(y=nombres, x=df[metrica], orientation="h",
                                   marker_color=[color] + [C["gris"]] * (len(df) - 1), text=textos,
                                   textposition="outside", cliponaxis=False,
                                   hovertemplate="%{y}: %{text}" + ("<br>Clic para ver su detalle" if puede_bajar else "")
                                   + "<extra></extra>"))
            fig.update_yaxes(autorange="reversed")
            fig.update_xaxes(visible=False, range=[0, (df[metrica].max() or 1) * 1.9])
            alto = max(300, 100 + 30 * len(df))
        titulo = f"{CAPA.nombre(metrica)} por {CAPA.nombre(ver).lower()}"
        sub = ("Primeros 15, de mayor a menor" if ver != "mes" else "Mes a mes") + (
            " · clic en una barra para seguir bajando" if puede_bajar else "")
        valores_clic = df.mes.astype(int).tolist() if ver == "mes" else nombres
        clave = f"drill_{clave_origen}_{nivel}_{ver}"
        evento = mostrar(leyenda_arriba(fig, titulo, sub, alto), clave,
                         f"Detalle por {CAPA.nombre(ver).lower()}. "
                         + extremos(nombres, df[metrica], lambda v: texto_metrica(metrica, v)),
                         tabla_formateada(df), clic=puede_bajar)
    if puede_bajar:
        hijo = seleccionado(evento, valores_clic)
        if hijo:
            detalle(clave, {ver: hijo}, f, metrica, nivel + 1, ruta)


def barras_con_detalle(fig, clave, valores, resumen=None, datos=None):
    """Gráfico de barras en el que cada barra se puede abrir con un clic. Devuelve la barra elegida (o None);
    el panel de detalle se dibuja después, a todo el ancho, con detalle()."""
    elegido = seleccionado(mostrar(fig, clave, resumen, datos, clic=True), valores)
    if not elegido:
        st.caption("Clic en una barra para ver su detalle.")
    return elegido


def grafico_con_detalle(fig, clave, traducir, resumen=None, datos=None, aviso="Clic en un punto para ver su detalle."):
    """Cualquier gráfico: traducir(punto) convierte el clic en {dimensión: valor} (o None)."""
    p = punto_elegido(mostrar(fig, clave, resumen, datos, clic=True))
    elegido = traducir(p) if p else None
    if not elegido:
        st.caption(aviso)
    return elegido


def mes_de(etiqueta_mes):
    return MESES.index(etiqueta_mes) + 1 if etiqueta_mes in MESES else None


def detalle_rango(clave_origen, tickets, rango, filtros):
    """Clic en la campana: las compras de ese rango de monto, por canal, categoría, sucursal o mes."""
    a, b = rango
    ids = set(tickets.boleta[(tickets.ticket >= a) & (tickets.ticket <= b)])
    with st.container(border=True):
        cab, boton = st.columns([6, 1])
        cab.markdown(f"#### Compras entre {formatear('venta_neta', a)} y {formatear('venta_neta', b)}")
        boton.button("Cerrar", key=f"cerrar_{clave_origen}", on_click=cerrar_detalle, args=(clave_origen,), width="stretch")
        c1, c2 = st.columns(2)
        sub = tickets[tickets.boleta.isin(ids)]
        c1.metric("Compras en este rango", num(len(sub)), f"{num(len(sub) / max(len(tickets), 1) * 100, 1)}% del total",
                  delta_color="off")
        c2.metric("Venta neta del rango", formatear("venta_neta", sub.ticket.sum()))
        ver = st.segmented_control("Ver por", ["canal", "categoria", "sucursal", "mes"], default="canal",
                                   format_func=CAPA.nombre, key=f"ver_{clave_origen}") or "canal"
        st.markdown(f"**Ruta:** Compras entre: **{formatear('venta_neta', a)} y {formatear('venta_neta', b)}** > "
                    f"{CAPA.nombre(ver)}")
        lineas = calcular(["venta_neta"], ["boleta", ver], filtros)
        g = lineas[lineas.boleta.isin(ids)].groupby(ver).agg(compras=("boleta", "nunique"), venta=("venta_neta", "sum"))
        g = g.sort_index() if ver == "mes" else g.sort_values("compras", ascending=False).head(15)
        nombres = [MESES[int(m) - 1] for m in g.index] if ver == "mes" else [str(n) for n in g.index]
        fig = go.Figure(go.Bar(y=nombres, x=g.compras, orientation="h", marker_color=[C["azul"]] + [C["gris"]] * (len(g) - 1),
                               text=[f"{num(c)} compras · {formatear('venta_neta', v)}" for c, v in zip(g.compras, g.venta)],
                               textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{text}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(visible=False, range=[0, (g.compras.max() or 1) * 1.8])
        mostrar(leyenda_arriba(fig, f"Compras de este rango por {CAPA.nombre(ver).lower()}", "Cantidad de compras y su venta neta",
                               max(300, 100 + 30 * len(g))), f"rango_{clave_origen}_{ver}",
                f"Compras del rango por {CAPA.nombre(ver).lower()}. " + extremos(nombres, g.compras, lambda v: f"{num(v)} compras"))


PATRON_FIG = re.compile(r'(<script type="application/json" data-fig="[^"]+">)(.*?)(</script>)', re.DOTALL)


@st.cache_data(show_spinner=False, max_entries=6)
def html_accesible(ruta, modificado, ajustes):
    """Toma el HTML exportado y vuelve a dibujar cada gráfico con los ajustes de accesibilidad.
    `modificado` y `ajustes` solo sirven para que la caché se renueve cuando cambian."""
    html = Path(ruta).read_text(encoding="utf-8")
    if not PATRON_FIG.search(html):
        return html, False

    def cambiar(m):
        try:
            fig = accesible(pio.from_json(m.group(2), skip_invalid=True))
            return m.group(1) + fig.to_json().replace("</", "<\\/") + m.group(3)
        except Exception:
            return m.group(0)   # si un gráfico no se puede convertir, queda como estaba

    html = PATRON_FIG.sub(cambiar, html)
    o = dict(ajustes)
    pal = PALETAS.get(o["paleta"])
    activo = pal["series"][0] if pal else C["azul"]
    css = f".tab.activo {{ background:{activo} !important; border-color:{activo} !important; }} .ia h3, .cifra {{ color:{activo} !important; }}"
    if o["oscuro"]:
        css += """
  body, nav { background:#0e1117 !important; color:#f2f2f2 !important; }
  header p, .nota, details { color:#c9ccd3 !important; }
  .tarjeta, .ia { background:#0e1117 !important; border-color:#3a3f4b !important; }
  .tab { background:#1c212c !important; color:#f2f2f2 !important; border-color:#5a6070 !important; }
  .tab.activo { color:#ffffff !important; }
  nav { border-color:#3a3f4b !important; }
  .tabla th, .tabla td { border-color:#3a3f4b !important; }
  .aviso { background:#2a2410 !important; } pre { background:#1c212c !important; }"""
    if o["contraste"]:
        css += f"""
  body {{ font-size:105%; }} header p, .nota, details, .tab {{ color:{'#ffffff' if o['oscuro'] else '#000000'} !important; font-weight:500; }}
  .tab {{ border:2px solid {'#ffffff' if o['oscuro'] else '#000000'} !important; }}
  .tarjeta, .ia {{ border:2px solid {'#bbbbbb' if o['oscuro'] else '#555555'} !important; }}
  :focus-visible {{ outline:3px solid #ffbf00 !important; outline-offset:2px; }}"""
    html = html.replace("</head>", f"<style>{css}\n</style></head>", 1)
    return html, True


def extremos(nombres, valores, fmt):
    """«Mayor: X (valor). Menor: Y (valor).» para un resumen accesible."""
    pares = sorted(zip(valores, nombres), key=lambda p: p[0], reverse=True)
    if not pares:
        return ""
    return f"Mayor: **{pares[0][1]}** ({fmt(pares[0][0])}). Menor: **{pares[-1][1]}** ({fmt(pares[-1][0])})."


# ---------------------------------------------------------------------------
# 7 · Vistas por departamento (gráficos fijos, calculados desde la base al abrir la app)
# ---------------------------------------------------------------------------
COLOR_CANAL = {"Tienda física": "#2a78d6", "E-commerce": "#e8743b", "App": "#19a979", "Web": "#945ecf"}


@st.cache_data(show_spinner=False)
def _calcular(metricas, dimensiones, filtros_json, orden_json, limite):
    return CAPA.consultar(list(metricas), list(dimensiones), json.loads(filtros_json),
                          json.loads(orden_json) if orden_json else None, limite)


def calcular(metricas, dimensiones=(), filtros=None, orden=None, limite=None):
    """Cada cifra de las vistas sale de la capa semántica (mismas fórmulas que el chat y el notebook)."""
    return _calcular(tuple(metricas), tuple(dimensiones), json.dumps(filtros or {}, ensure_ascii=False, sort_keys=True),
                     json.dumps(orden, ensure_ascii=False) if orden else "", limite)


def kpi(metricas, filtros=None):
    fila = calcular(metricas, (), filtros)
    return {m: (fila[m].iloc[0] if len(fila) and pd.notna(fila[m].iloc[0]) else 0) for m in metricas}


def leyenda_arriba(fig, titulo, subtitulo="", alto=420):
    """Estilo común: título con subtítulo, leyenda horizontal bajo el título, márgenes automáticos."""
    texto = f"{titulo}<br><span style='font-size:12px;color:#77756f'>{subtitulo}</span>" if subtitulo else titulo
    leyenda = sum(1 for t in fig.data if t.showlegend is not False) > 1 and fig.layout.showlegend is not False
    # El título va arriba del todo y la leyenda en su propia franja entre el título y el gráfico: nunca se tocan.
    fig.update_layout(template="plotly_white", height=alto + (40 if leyenda else 0), separators=",.",
                      title=dict(text=texto, x=0, xanchor="left", y=1, yref="container", yanchor="top", pad=dict(t=12)),
                      margin=dict(l=10, r=20, t=(78 if subtitulo else 55) + (55 if leyenda else 0), b=10), legend_title_text="",
                      legend=dict(orientation="h", x=0, xanchor="left", y=1.02, yanchor="bottom"),
                      font=dict(family="Inter, Arial, sans-serif", color=C["tinta2"]))
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


def filtro_meses(clave):
    desde, hasta = st.select_slider("Período 2025", options=list(range(1, 13)), value=(1, 12),
                                    format_func=lambda m: MESES[m - 1], key=clave)
    return desde, hasta


def vista_ventas():
    st.caption("Venta, canales, categorías, ticket, margen y campañas.")
    c1, c2 = st.columns([2, 3])
    with c1:
        desde, hasta = filtro_meses("meses_ventas")
    canales_todos = ["Tienda física", "E-commerce", "App"]
    with c2:
        canales = st.multiselect("Canales", canales_todos, default=canales_todos, key="canales_ventas") or canales_todos
    f = {"mes": {"desde": desde, "hasta": hasta}, "canal": canales}   # filtros en lenguaje de la capa semántica

    # KPI calculados con las fórmulas de capa_semantica.yaml
    k = kpi(["venta_neta", "boletas", "ticket_promedio", "margen_pct", "descuento_pct"], f)
    cols = st.columns(5)
    for col, m in zip(cols, k):
        col.metric(CAPA.metricas[m]["nombre"], formatear(m, k[m]) if m != "boletas" else num(k[m]),
                   help=CAPA.metricas[m]["formula"])

    mensual = calcular(["venta_neta"], ["mes", "canal"], f)
    mensual["Mes"] = [MESES[i - 1] for i in mensual.mes]
    mensual["Venta ($ M)"] = mensual.venta_neta / 1e6
    izq, der = st.columns(2)
    with izq:
        fig = px.line(mensual, x="Mes", y="Venta ($ M)", color="canal", markers=True, color_discrete_map=COLOR_CANAL,
                      labels={"canal": "Canal"}, category_orders={"canal": canales_todos})
        fig.update_yaxes(tickprefix="$", ticksuffix=" M", tickformat=",.0f", rangemode="tozero", title="")
        fig.update_xaxes(title="")
        fig.update_traces(hovertemplate="%{x}: $%{y:,.0f} M<br>Clic para ver su detalle")
        tot = mensual.groupby("Mes", sort=False).venta_neta.sum()
        series = [t.name for t in fig.data]
        mes_canal = lambda p: {"mes": mes_de(p.get("x")), "canal": series[p.get("curve_number", 0)]} if mes_de(p.get("x")) else None
        linea_elegida = grafico_con_detalle(
                leyenda_arriba(fig, "Venta neta mensual por canal", "Millones de pesos · clic en un punto para ver su detalle"),
                "v_mensual", mes_canal,
                f"Línea por canal con la venta de cada mes. Mes con más venta total: **{tot.idxmax()}** "
                f"({formatear('venta_neta', tot.max())}); con menos: **{tot.idxmin()}** ({formatear('venta_neta', tot.min())}).",
                mensual.pivot(index="Mes", columns="canal", values="venta_neta").reindex(
                    [m for m in MESES if m in set(mensual.Mes)]).map(lambda v: formatear("venta_neta", v)).reset_index())
    with der:
        mensual["Participación"] = mensual.venta_neta / mensual.groupby("mes").venta_neta.transform("sum")
        fig = px.bar(mensual, x="Mes", y="Participación", color="canal", color_discrete_map=COLOR_CANAL,
                     category_orders={"canal": canales_todos},
                     text=[f"{v:.0%}" for v in mensual.Participación])
        fig.update_yaxes(tickformat=".0%", range=[0, 1], title="")   # eje de 0% a 100%
        fig.update_xaxes(title="")
        fig.update_traces(textposition="inside", insidetextanchor="middle", textangle=0, textfont_size=11,
                          hovertemplate="%{x}: %{y:.1%}<br>Clic para ver su detalle")
        prom = mensual.groupby("canal").Participación.mean().sort_values(ascending=False)
        series = [t.name for t in fig.data]
        mix_elegido = grafico_con_detalle(
                leyenda_arriba(fig, "Mix de canales", "% de la venta neta de cada mes · clic en una barra para ver su detalle"),
                "v_mix", lambda p: {"mes": mes_de(p.get("x")), "canal": series[p.get("curve_number", 0)]} if mes_de(p.get("x")) else None,
                "Barras apiladas al 100%. Participación promedio por mes: "
                + ", ".join(f"**{c}** {num(v * 100, 1)}%" for c, v in prom.items()) + ".",
                mensual.pivot(index="Mes", columns="canal", values="Participación").reindex(
                    [m for m in MESES if m in set(mensual.Mes)]).map(lambda v: f"{num(v * 100, 1)}%").reset_index(),
                aviso="Clic en una barra para ver su detalle.")
    if linea_elegida:
        detalle("v_mensual", linea_elegida, f, "venta_neta")
    if mix_elegido:
        detalle("v_mix", mix_elegido, f, "venta_neta")

    izq, der = st.columns(2)
    with izq:
        cat = calcular(["venta_neta", "margen_pct"], ["categoria"], f)
        fig = go.Figure(go.Bar(y=cat.categoria, x=cat.venta_neta / 1e6, orientation="h", marker_color=C["azul"],
                               text=[f"${num(v / 1e6)} M · margen {num(mg, 1)}%" for v, mg in zip(cat.venta_neta, cat.margen_pct)],
                               textposition="outside", cliponaxis=False, hovertemplate="%{y}: $%{x:,.0f} M<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(visible=False, range=[0, cat.venta_neta.max() / 1e6 * 2.0])
        cat_elegida = barras_con_detalle(
                leyenda_arriba(fig, "Venta y margen por categoría", "Venta neta en millones y margen bruto % · clic para ver el detalle", 380),
                "v_cat", cat.categoria,
                "Venta neta por categoría. " + extremos(cat.categoria, cat.venta_neta, lambda v: formatear("venta_neta", v))
                + " Margen más alto: **" + cat.loc[cat.margen_pct.idxmax(), "categoria"] + "**.",
                tabla_formateada(cat))
    with der:
        camp = calcular(["venta_neta"], ["campana"], {**f, "campana": {"excluir": ["Sin campaña"]}}, limite=8)
        fig = go.Figure(go.Bar(y=camp.campana, x=camp.venta_neta / 1e6, orientation="h",
                               marker_color=[C["azul"]] + [C["gris"]] * (len(camp) - 1),
                               text=[f"${num(v / 1e6)} M" for v in camp.venta_neta], textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}: $%{x:,.0f} M<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(visible=False, range=[0, (camp.venta_neta.max() if len(camp) else 1) / 1e6 * 1.3])
        camp_elegida = barras_con_detalle(
                leyenda_arriba(fig, "Campañas con más venta", "Venta neta en millones de pesos · clic para ver el detalle", 380),
                "v_camp", camp.campana,
                "Ranking de campañas por venta neta. " + extremos(camp.campana, camp.venta_neta, lambda v: formatear("venta_neta", v)),
                tabla_formateada(camp))
    if cat_elegida:
        detalle("v_cat", {"categoria": cat_elegida}, f, "venta_neta")
    if camp_elegida:
        detalle("v_camp", {"campana": camp_elegida}, f, "venta_neta")

    tickets = calcular(["venta_neta"], ["boleta", "canal"], f).rename(columns={"venta_neta": "ticket"})
    tope = tickets.ticket.quantile(0.98)
    izq, der = st.columns(2)
    with izq:
        fig = px.box(tickets[tickets.ticket <= tope], x="canal", y="ticket", color="canal", points=False,
                     color_discrete_map=COLOR_CANAL, labels={"canal": "", "ticket": ""})
        fig.update_yaxes(tickprefix="$", tickformat=",.0f")
        fig.update_layout(showlegend=False)
        for c, g in tickets[tickets.ticket <= tope].groupby("canal"):   # capa invisible: un clic en la caja la abre
            qs = g.ticket.quantile([.05, .25, .5, .75, .95]).tolist()
            fig.add_trace(go.Scatter(x=[c] * len(qs), y=qs, **INVISIBLE))
        caja_elegida = grafico_con_detalle(
                leyenda_arriba(fig, "¿Cuánto gasta cada cliente por compra?",
                               "Total por boleta según canal (se omite el 2% más alto) · clic en una caja", 430), "v_ticket",
                lambda p: {"canal": p.get("x")} if p.get("x") in COLOR_CANAL else None,
                "Cajas: la línea central es la mediana y la caja va del 25% al 75% de las boletas.",
                tickets.groupby("canal").ticket.describe(percentiles=[.25, .5, .75])[["count", "25%", "50%", "75%", "mean"]]
                .rename(columns={"count": "Boletas", "25%": "Percentil 25", "50%": "Mediana", "75%": "Percentil 75", "mean": "Promedio"})
                .apply(lambda col: [num(v) if col.name == "Boletas" else formatear("ticket", v) for v in col])
                .reset_index().rename(columns={"canal": "Canal"}), aviso="Clic en una caja para ver su detalle.")
    with der:   # campana: barras + curva + puntos
        fig, resumen = graficos.campana(tickets.ticket[tickets.ticket > 0], unidad="compras", nombre_valor="Total por compra",
                                        formato=lambda v: formatear("venta_neta", v), recorte=0.98, alto=430)
        fig.update_layout(xaxis_title=None, yaxis_title=None)
        bordes = fig.layout.meta["bordes"]
        def rango_de(p):
            x = p.get("x")
            if not isinstance(x, (int, float)):
                return None
            i = next((j for j in range(len(bordes) - 1) if bordes[j] <= x <= bordes[j + 1]), None)
            return None if i is None else (bordes[i], bordes[i + 1])
        rango = grafico_con_detalle(
                leyenda_arriba(fig, "La campana del ticket por compra",
                               "Barras: compras por rango · Curva: campana ideal · Puntos: cada compra · clic en una barra", 430),
                "v_campana", rango_de,
                resumen + " La curva azul es la campana que tendrían los datos si fueran simétricos; la línea punteada "
                "es la forma real. Como no calzan, el promedio no representa a la compra típica: conviene mirar la mediana.",
                aviso="Clic en una barra o un punto para ver esas compras.")
    if caja_elegida:
        detalle("v_ticket", caja_elegida, f, "venta_neta")
    if rango:
        detalle_rango("v_campana", tickets, rango, f)


def vista_operaciones():
    st.caption("Inventario, quiebres de stock, rotación, cobertura, sucursales y devoluciones.")
    sucursales_todas = calcular(["dias_en_quiebre"], ["sucursal"]).sucursal.sort_values().tolist()
    c1, c2 = st.columns([2, 3])
    with c1:
        desde, hasta = filtro_meses("meses_ops")
    with c2:
        sucursales = st.multiselect("Sucursales", sucursales_todas, default=sucursales_todas, key="suc_ops") or sucursales_todas
    f = {"mes": {"desde": desde, "hasta": hasta}, "sucursal": sucursales}   # filtros en lenguaje de la capa semántica

    # KPI calculados con las fórmulas de capa_semantica.yaml
    k = kpi(["dias_en_quiebre", "tasa_quiebre_pct", "rotacion", "cobertura_dias"], f)
    k.update(kpi(["tasa_devolucion_pct"], f))
    cols = st.columns(5)
    cols[0].metric("Días producto en quiebre", num(k["dias_en_quiebre"]), help=CAPA.metricas["dias_en_quiebre"]["formula"])
    cols[1].metric("Tasa de quiebre", f"{num(k['tasa_quiebre_pct'], 1)}%", help=CAPA.metricas["tasa_quiebre_pct"]["formula"])
    cols[2].metric("Rotación promedio", num(k["rotacion"], 2), help=CAPA.metricas["rotacion"]["formula"])
    cols[3].metric("Cobertura promedio", f"{num(k['cobertura_dias'], 1)} días", help=CAPA.metricas["cobertura_dias"]["formula"])
    cols[4].metric("Tasa de devolución", f"{num(k['tasa_devolucion_pct'], 1)}%",
                   help=CAPA.metricas["tasa_devolucion_pct"]["formula"])

    izq, der = st.columns(2)
    with izq:
        suc = calcular(["dias_en_quiebre"], ["sucursal"], f).rename(columns={"dias_en_quiebre": "dias"})
        fig = go.Figure(go.Bar(y=suc.sucursal, x=suc.dias, orientation="h",
                               marker_color=["#c0392b"] + [C["gris"]] * (len(suc) - 1),
                               text=[num(v) for v in suc.dias], textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}: %{x:,.0f} días<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(visible=False, range=[0, (suc.dias.max() or 1) * 1.2])
        suc_elegida = barras_con_detalle(
                leyenda_arriba(fig, "Días en quiebre por sucursal", "Suma de días producto sin stock · clic para ver el detalle",
                               max(360, 110 + 30 * len(suc))), "o_suc", suc.sucursal,
                "Días producto sin stock por sucursal. " + extremos(suc.sucursal, suc.dias, lambda v: f"{num(v)} días"),
                tabla_formateada(suc.rename(columns={"dias": "dias_en_quiebre"})))
    with der:
        calor = calcular(["tasa_quiebre_pct"], ["sucursal", "mes"], f).rename(columns={"tasa_quiebre_pct": "quiebre_pct"})
        tabla = calor.pivot(index="sucursal", columns="mes", values="quiebre_pct")
        tabla = tabla.loc[tabla.mean(axis=1).sort_values(ascending=False).index]
        tabla.columns = [MESES[m - 1] for m in tabla.columns]
        fig = px.imshow(tabla, color_continuous_scale=["#fff5f0", "#fcae91", "#fb6a4a", "#a50f15"], aspect="auto",
                        text_auto=".0f", labels=dict(x="", y="", color="% quiebre"))
        fig.update_traces(hovertemplate="%{y} · %{x}: %{z:.1f}% en quiebre<extra></extra>")
        fig.update_xaxes(tickangle=-45, side="bottom", tickfont_size=10)
        celdas = tabla.stack().reset_index()   # capa invisible: un clic en una celda la abre
        fig.add_trace(go.Scatter(x=celdas.iloc[:, 1], y=celdas.iloc[:, 0], **INVISIBLE))
        celda = grafico_con_detalle(
                leyenda_arriba(fig, "¿Cuándo y dónde falta stock?", "% de días en quiebre por sucursal y mes · clic en una celda",
                               max(360, 110 + 30 * len(tabla))), "o_calor",
                lambda p: {"sucursal": p.get("y"), "mes": mes_de(p.get("x"))} if mes_de(p.get("x")) else None,
                "Cada celda muestra el % de días en quiebre (el número está escrito en la celda). "
                f"Celda más alta: **{tabla.stack().idxmax()[0]}** en **{tabla.stack().idxmax()[1]}** "
                f"({num(tabla.stack().max(), 1)}%).",
                tabla.map(lambda v: f"{num(v, 1)}%").reset_index().rename(columns={"sucursal": "Sucursal"}),
                aviso="Clic en una celda para ver su detalle.")
    if suc_elegida:
        detalle("o_suc", {"sucursal": suc_elegida}, f, "dias_en_quiebre")
    if celda:
        detalle("o_calor", celda, f, "tasa_quiebre_pct")

    izq, der = st.columns(2)
    with izq:
        flujo = calcular(["unidades_recibidas", "unidades_vendidas_inv"], ["mes"], f).rename(
            columns={"unidades_recibidas": "recibidas", "unidades_vendidas_inv": "vendidas"})
        flujo["Mes"] = [MESES[i - 1] for i in flujo.mes]
        fig = go.Figure([go.Bar(x=flujo.Mes, y=flujo.recibidas, name="Unidades recibidas", marker_color=C["gris"]),
                         go.Scatter(x=flujo.Mes, y=flujo.vendidas, name="Unidades vendidas", mode="lines+markers",
                                    line=dict(color=C["azul"], width=3))])
        fig.update_yaxes(tickformat=",.0f", rangemode="tozero")
        mes_flujo = grafico_con_detalle(
                leyenda_arriba(fig, "Abastecimiento vs venta", "Unidades por mes · clic en un mes para ver su detalle", 380), "o_flujo",
                lambda p: {"mes": mes_de(p.get("x"))} if mes_de(p.get("x")) else None,
                f"Barras: unidades recibidas; línea: unidades vendidas. En el período se recibieron **{num(flujo.recibidas.sum())}** "
                f"y se vendieron **{num(flujo.vendidas.sum())}** unidades.",
                flujo[["Mes", "recibidas", "vendidas"]].rename(columns={"recibidas": "Recibidas", "vendidas": "Vendidas"})
                .assign(Recibidas=lambda d: d.Recibidas.map(num), Vendidas=lambda d: d.Vendidas.map(num)),
                aviso="Clic en un mes para ver su detalle.")
    with der:
        cat = calcular(["rotacion", "cobertura_dias"], ["categoria"], f).rename(columns={"cobertura_dias": "cobertura"})
        fig = go.Figure(go.Bar(y=cat.categoria, x=cat.rotacion, orientation="h", marker_color=C["azul"],
                               text=[f"{num(r, 2)} · stock para {num(c, 0)} días" for r, c in zip(cat.rotacion, cat.cobertura)],
                               textposition="outside", cliponaxis=False, hovertemplate="%{y}: rotación %{x:.2f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(visible=False, range=[0, (cat.rotacion.max() or 1) * 1.8])
        rot_elegida = barras_con_detalle(
                leyenda_arriba(fig, "Rotación por categoría", "Mayor rotación = el stock se vende más rápido · clic para ver el detalle", 380),
                "o_rot", cat.categoria,
                "Rotación promedio por categoría. " + extremos(cat.categoria, cat.rotacion, lambda v: num(v, 2)),
                cat.assign(rotacion=cat.rotacion.map(lambda v: num(v, 2)), cobertura=cat.cobertura.map(lambda v: f"{num(v)} días"))
                .rename(columns={"categoria": "Categoría", "rotacion": "Rotación", "cobertura": "Cobertura"}))
    if mes_flujo:
        detalle("o_flujo", mes_flujo, f, "unidades_vendidas_inv")
    if rot_elegida:
        detalle("o_rot", {"categoria": rot_elegida}, f, "rotacion")

    izq, der = st.columns(2)
    with izq:
        devs = calcular(["tasa_devolucion_pct"], ["sucursal"], f).rename(columns={"tasa_devolucion_pct": "tasa"})
        promedio = k["tasa_devolucion_pct"]
        fig = go.Figure(go.Bar(y=devs.sucursal, x=devs.tasa, orientation="h",
                               marker_color=["#e8743b" if t > promedio else C["gris"] for t in devs.tasa],
                               text=[f"{num(t, 1)}%" + (" ▲" if t > promedio else "") for t in devs.tasa], textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(visible=False, range=[0, (devs.tasa.max() or 1) * 1.25])
        dev_elegida = barras_con_detalle(
                leyenda_arriba(fig, "Tasa de devolución por sucursal",
                               f"▲ = sobre el promedio ({num(promedio, 1)}%) · clic para ver el detalle",
                               max(360, 110 + 30 * len(devs))), "o_dev", devs.sucursal,
                f"Promedio: {num(promedio, 1)}%. " + extremos(devs.sucursal, devs.tasa, lambda v: f"{num(v, 1)}%")
                + f" Sobre el promedio: {', '.join(devs.sucursal[devs.tasa > promedio]) or 'ninguna'}.",
                devs.assign(tasa=devs.tasa.map(lambda v: f"{num(v, 1)}%"), sobre_promedio=["Sí" if t > promedio else "No" for t in devs.tasa])
                .rename(columns={"sucursal": "Sucursal", "tasa": "Tasa de devolución", "sobre_promedio": "Sobre el promedio"}))
    with der:
        top = calcular(["dias_en_quiebre"], ["producto", "categoria"], f, limite=10)
        st.markdown("**Productos con más días sin stock**")
        ev = st.dataframe(tabla_formateada(top), hide_index=True, width="stretch", key="o_top",
                          on_select="rerun", selection_mode="single-row")
        filas = ev.selection.rows if ev and hasattr(ev, "selection") else []
        prod_elegido = top.producto.iloc[filas[0]] if filas else None
        if not prod_elegido:
            st.caption("Clic en una fila (casilla de la izquierda) para ver el detalle del producto.")
    if dev_elegida:
        detalle("o_dev", {"sucursal": dev_elegida}, {"mes": f["mes"]}, "tasa_devolucion_pct")
    if prod_elegido:
        detalle("o_top", {"producto": prod_elegido}, f, "dias_en_quiebre")

@st.cache_data(show_spinner=False)
def validacion_base(_modificado):
    return validar(CAPA)


def vista_capa(clave, modelo):
    """La capa semántica en lenguaje de negocio: KPI, dimensiones, jerarquías, reglas, ajustes y validación."""
    st.caption("Diccionario único del negocio: cada indicador se define una sola vez y lo usan las vistas, "
               "el chat y el notebook. La IA solo traduce la pregunta a indicador, corte y filtro; las cifras "
               "se calculan con estas definiciones.")
    st.subheader("Catálogo de indicadores (KPI)")
    st.dataframe(CAPA.catalogo(), hide_index=True, width="stretch")

    izq, der = st.columns([3, 2])
    with izq:
        st.subheader("Cortes disponibles")
        filas = []
        for k, d in CAPA.dimensiones.items():
            if k == "boleta":
                continue
            vals = CAPA.valores(k)
            filas.append({"Corte": d["nombre"], "También se le dice": ", ".join(map(str, d.get("sinonimos", []))),
                          "Ventas": "Sí" if d["columnas"].get("ventas") else "No",
                          "Inventario": "Sí" if d["columnas"].get("inventario") else "No",
                          "Valores": (", ".join(map(str, vals[:6])) + (f" y {len(vals) - 6} más" if len(vals) > 6 else ""))
                          if vals else "–"})
        st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")
    with der:
        st.subheader("Jerarquías")
        for k, niveles in CAPA.jerarquias.items():
            st.markdown(f"- **{k.capitalize()}:** " + " > ".join(CAPA.nombre(n) for n in niveles))
        st.subheader("Reglas de negocio")
        nombres_regla = {"web": "Web", "margen": "Margen", "boletas": "Compras", "periodo": "Período",
                         "grafico_campana": "Gráfico de campana", "drill_down": "Clic en una barra",
                         "calor_semana": "Calor por semana", "stock_semiaditivo": "Stock", "privacidad": "Privacidad"}
        for r in CAPA.reglas:
            st.markdown(f"- **{nombres_regla.get(r['id'], r['id'])}:** {' '.join(str(r['regla']).split())}")

    if CAPA.graficos:
        st.subheader("Catálogo de gráficos")
        st.caption("Qué dibuja cada tipo y con qué palabras se pide en el chat.")
        st.dataframe(CAPA.catalogo_graficos(), hide_index=True, width="stretch")

    st.subheader("Ajustes hechos a la capa")
    st.caption("Errores o ambigüedades de la IA que se corrigieron cambiando la capa, no el código.")
    st.dataframe(pd.DataFrame([{"Versión": a["version"], "Problema": " ".join(a["problema"].split()),
                                "Causa": a["causa"], "Ajuste": a["ajuste"], "Resultado": a["resultado"]}
                               for a in CAPA.ajustes]), hide_index=True, width="stretch")

    st.subheader("Validación contra cálculo manual")
    st.caption("Cada pregunta se responde con la capa semántica y, por separado, con un cálculo manual sobre "
               "las filas de venta e inventario. Si la capa está bien definida, ambos números coinciden.")
    st.dataframe(validacion_base(ARCHIVO_CAPA.stat().st_mtime), hide_index=True, width="stretch")
    if st.button("Probar también con la IA", help="La IA traduce cada pregunta y se compara con la traducción esperada."):
        if anthropic is None or not clave:
            st.warning("Para esta prueba se necesita la API key de Anthropic (barra lateral).")
        else:
            cliente = anthropic.Anthropic(api_key=clave)
            planes = {}
            with st.spinner("La IA está traduciendo las preguntas…"):
                for q in PREGUNTAS_VALIDACION:
                    try:
                        planes[q["pregunta"]] = traducir(q["pregunta"], [], cliente, modelo)
                    except Exception:
                        planes[q["pregunta"]] = {}
            resultado = validar(CAPA, planes)
            st.dataframe(resultado, hide_index=True, width="stretch")
            registrar("validacion_ia", json.dumps(planes, ensure_ascii=False), "validacion",
                      " | ".join(resultado["¿Coincide?"]))


# ---------------------------------------------------------------------------
# 8 · Pantalla
# ---------------------------------------------------------------------------
def icono():
    """Ícono de la pestaña del navegador: el símbolo del logo (sin el texto)."""
    try:
        from PIL import Image
        logo = Image.open(ARCHIVO_LOGO)
        return logo.crop((0, 0, logo.height, logo.height))
    except Exception:
        return None


st.set_page_config(page_title="DataRetail360", page_icon=icono(), layout="wide",
                   menu_items={"Get help": None, "Report a bug": None, "About": "DataRetail360 · Dashboard 2025"})

# Sin botón "Deploy": modo visor (oculta el menú de desarrollador) + CSS por si la versión de Streamlit lo ignora.
# Además se crea .streamlit/config.toml junto a este archivo para que quede fijo desde el próximo inicio.
try:
    st.set_option("client.toolbarMode", "viewer")
except Exception:
    pass
try:
    config = CARPETA / ".streamlit" / "config.toml"
    if not config.exists():
        config.parent.mkdir(exist_ok=True)
        config.write_text('[client]\ntoolbarMode = "viewer"\n\n[server]\nheadless = true\n\n'
                          '[browser]\ngatherUsageStats = false\n', encoding="utf-8")
except OSError:
    pass
st.markdown("""<style>
  [data-testid="stAppDeployButton"], .stAppDeployButton, [data-testid="stDeployButton"] {display: none !important;}
</style>""", unsafe_allow_html=True)

if not RUTA_DB.exists():
    st.error(f"No encuentro **dataretail360.db**. Cópiala en la misma carpeta que este archivo:\n\n`{CARPETA}`")
    st.stop()
if CAPA is None:
    st.error(f"No encuentro **capa_semantica.yaml**. Cópiala en la misma carpeta que este archivo:\n\n`{CARPETA}`")
    st.stop()

DEPTOS = {"Ventas": "Departamento de Ventas", "Operaciones": "Departamento de Operaciones"}
EJEMPLOS = {
    "Departamento de Ventas": ["¿Cuánto se vendió en web en 2025?", "¿Qué categoría tiene menor margen?",
                               "Gráfico de campana del ticket",
                               "Gráfico de calor en tonos rosas de la venta por semana durante el año"],
    "Departamento de Operaciones": ["¿Qué sucursal tiene más días sin stock?", "¿Qué productos tienen menor rotación?",
                                    "Calor de días en quiebre por sucursal y mes en tonos rojos",
                                    "¿Qué sucursal tiene la mayor tasa de devolución?"],
}

if ARCHIVO_LOGO.exists():
    st.logo(str(ARCHIVO_LOGO), size="large")
depto = DEPTOS[st.sidebar.radio("Vista del departamento", list(DEPTOS), key="depto")]
st.sidebar.divider()
st.sidebar.subheader("IA de Anthropic")
clave = leer_clave()
if clave:
    st.sidebar.success("API key cargada desde tu carpeta.")
else:
    clave = st.sidebar.text_input("API key de Anthropic", type="password",
                                  help="También puedes guardarla en «clave api dashboard.txt» junto a este archivo.").strip()
modelo = st.sidebar.selectbox("Modelo", ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"], index=0)
if st.sidebar.button("Nueva conversación"):
    st.session_state.mensajes = []
with st.sidebar.expander("¿Qué puedo preguntar?"):
    st.markdown(PUEDE)
st.sidebar.caption("Los datos personales de clientes (RUT, nombre, dirección, contacto) nunca se muestran: "
                   "Ley 19.628 y Ley 21.719.")

principal, derecha = st.columns([4, 1.15], gap="medium")
with derecha:   # barra lateral derecha: accesibilidad
    panel_accesibilidad()
css_accesibilidad()

with principal:
    if ARCHIVO_LOGO.exists():   # fondo blanco para que el logo se lea también en tema oscuro
        logo_b64 = base64.b64encode(ARCHIVO_LOGO.read_bytes()).decode()
        st.markdown(f'<div style="display:inline-block;background:#ffffff;border-radius:10px;padding:8px 14px;'
                    f'margin-bottom:4px"><img src="data:image/png;base64,{logo_b64}" alt="DataRetail360" '
                    f'style="height:64px;display:block"></div>', unsafe_allow_html=True)
    st.title(f"{depto} · 2025")
    # Se dibuja solo la sección elegida (no pestañas ocultas): así los gráficos siempre miden bien sus textos.
    seccion = st.segmented_control("Sección", ["Dashboard", "Chat con tus datos", "Capa semántica",
                                               "Dashboard completo (HTML)"],
                                   default="Dashboard", key="seccion", label_visibility="collapsed") or "Dashboard"

    if seccion == "Dashboard":
        if depto == "Departamento de Ventas":
            vista_ventas()
        else:
            vista_operaciones()

    elif seccion == "Capa semántica":
        vista_capa(clave, modelo)

    elif seccion == "Dashboard completo (HTML)":
        if ARCHIVO_HTML.exists():
            with st.spinner("Aplicando los ajustes de accesibilidad al dashboard…"):
                html, adaptado = html_accesible(str(ARCHIVO_HTML), ARCHIVO_HTML.stat().st_mtime,
                                                tuple(sorted(opciones().items())))
            if not adaptado:
                st.warning("Este HTML se exportó con un notebook antiguo, así que no puede usar los ajustes de "
                           "accesibilidad. Ejecuta **Dashboard_DataRetail360_v7.ipynb** completo para exportarlo de nuevo.")
            components.html(html, height=1100, scrolling=True)
        else:
            st.info("Exporta el dashboard desde el notebook (sección 7) para verlo aquí.")

    else:
        if "mensajes" not in st.session_state:
            st.session_state.mensajes = []

        if not st.session_state.mensajes:
            st.markdown("Hazme una pregunta y, si quieres, dime qué gráfico y qué colores usar. Por ejemplo:")
            ejemplos = EJEMPLOS[depto]
            columnas = st.columns(len(ejemplos))
            for col, ej in zip(columnas, ejemplos):
                if col.button(ej, width="stretch"):
                    st.session_state.pendiente = ej

        for i, m in enumerate(st.session_state.mensajes):
            with st.chat_message(m["role"]):
                if m["role"] == "user":
                    st.markdown(m["content"])
                else:
                    mostrar_respuesta(m["respuesta"], i)

        pregunta = st.chat_input("Escribe tu pregunta…") or st.session_state.pop("pendiente", None)
        if pregunta:
            with st.chat_message("user"):
                st.markdown(pregunta)
            with st.chat_message("assistant"):
                if anthropic is None:
                    r = {"texto": "Falta instalar la librería de IA: en la terminal ejecuta `pip install anthropic` y reinicia."}
                elif not clave:
                    r = {"texto": "Ingresa tu API key de Anthropic en la barra lateral para empezar."}
                else:
                    with st.spinner("Buscando en los datos…"):
                        r = responder(pregunta, st.session_state.mensajes, anthropic.Anthropic(api_key=clave), modelo, depto)
                mostrar_respuesta(r, len(st.session_state.mensajes) + 1)
            st.session_state.mensajes += [{"role": "user", "content": pregunta},
                                          {"role": "assistant", "content": r["texto"], "respuesta": r}]
