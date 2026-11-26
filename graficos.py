"""
DataRetail360 · Gráficos compartidos (app y notebook)
-----------------------------------------------------
1. campana(): gráfico de campana = BARRAS + CURVA + PUNTOS.
     - Barras: cuántos casos caen en cada rango de valores (histograma).
     - Curva normal: la "campana ideal" que tendrían los datos con el mismo promedio y la misma
       desviación. Sirve de referencia: si las barras se parecen a la curva, los datos son "normales".
     - Curva real (punteada): la forma suavizada de los datos de verdad. Si se aleja de la campana,
       los datos están cargados hacia un lado (por ejemplo, muchas compras chicas y pocas muy grandes).
     - Puntos (franja bajo las barras): cada caso individual (una compra, una sucursal, un producto).
       Muestran dónde cae cada caso y dejan ver los valores atípicos. Pasa el mouse para ver cuál es.
     - Banda sombreada: promedio ± 1 desviación (donde "debería" estar ~68% de los casos en una campana).
2. JS_DRILL: código JavaScript para el drill-down en el HTML exportado (clic en una barra → su detalle).
   La app de Streamlit no lo necesita: allí el clic se lee con st.plotly_chart(on_select="rerun").
"""
import numpy as np
import plotly.graph_objects as go

PALETA = ["#2a78d6", "#e8743b", "#19a979", "#945ecf", "#ed4a7b", "#13a4b4", "#bf399e", "#6c8893"]
TINTA2 = "#52514e"


def _num(v, dec=0):
    return f"{v:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _pesos(v):
    if abs(v) >= 1e8:
        return f"${_num(v / 1e6, 0)} M"
    if abs(v) >= 1e6:
        return f"${_num(v / 1e6, 1)} M"
    return f"${_num(v, 0)}"


def _paso_redondo(x):
    """Paso 1, 2 o 5 × 10^n para que las marcas del eje sean números redondos (y enteros)."""
    if x <= 1:
        return 1
    base = 10 ** np.floor(np.log10(x))
    return next(m * base for m in (1, 2, 5, 10) if m * base >= x)


def _kde(v, xs):
    """Curva real suavizada (estimación de densidad con núcleo gaussiano, regla de Silverman)."""
    if len(v) > 4000:
        v = np.random.default_rng(7).choice(v, 4000, replace=False)
    desv = v.std()
    iqr = np.subtract(*np.percentile(v, [75, 25]))
    h = 0.9 * min(desv, iqr / 1.34 if iqr > 0 else desv) * len(v) ** -0.2
    if not h or h <= 0:
        return np.zeros_like(xs)
    z = (xs[:, None] - v[None, :]) / h
    return np.exp(-0.5 * z ** 2).sum(axis=1) / (len(v) * h * np.sqrt(2 * np.pi))


def campana(valores, etiquetas=None, grupos=None, nombre_valor="Valor", unidad="casos", formato=None,
            colores=None, titulo=None, max_puntos=1500, recorte=0.99, nbins=40, alto=480, curva_real=True):
    """Barras + curva + puntos.

    valores      lista/array de números (una cifra por caso: por compra, por sucursal, por producto…)
    etiquetas    nombre de cada caso (opcional): aparece al pasar el mouse sobre su punto
    grupos       grupo de cada caso (opcional, ej. canal): una campana por grupo, hasta 4
    unidad       cómo se llama cada caso en plural ("compras", "sucursales", "productos")
    formato      función número → texto (por defecto pesos chilenos)
    recorte      si hay muchos casos, se dibuja hasta ese percentil (las estadísticas usan TODOS los datos)
    Devuelve (fig, resumen) donde resumen es un texto en lenguaje de negocio.
    """
    fmt = formato or _pesos
    colores = list(colores or PALETA)
    v_todos = np.asarray(valores, dtype=float)
    ok = ~np.isnan(v_todos)
    etq = np.asarray(etiquetas if etiquetas is not None else [""] * len(v_todos), dtype=object)[ok]
    grp = np.asarray(grupos if grupos is not None else [None] * len(v_todos), dtype=object)[ok]
    v_todos = v_todos[ok]
    nombres_grupo = list(dict.fromkeys(grp.tolist()))
    if len(nombres_grupo) > 4:   # más de 4 campanas encimadas no se leen
        grp = np.array([None] * len(v_todos), dtype=object)
        nombres_grupo = [None]

    # Rango a dibujar: con muchos casos, se omite la cola extrema para que la campana se vea
    lo, hi = float(v_todos.min()), float(v_todos.max())
    recortado = False
    if len(v_todos) >= 200 and recorte and recorte < 1:
        tope = float(np.quantile(v_todos, recorte))
        if tope < hi:
            hi, recortado = tope, True
    if hi <= lo:
        hi = lo + 1
    bordes = np.linspace(lo, hi, (nbins if len(v_todos) >= 60 else max(6, int(np.sqrt(len(v_todos))) + 2)) + 1)
    ancho = bordes[1] - bordes[0]
    centros = (bordes[:-1] + bordes[1:]) / 2
    xs = np.linspace(lo, hi, 300)

    fig = go.Figure()
    alto_max = 1
    filas = []
    for i, g in enumerate(nombres_grupo):
        m = grp == g if g is not None else np.ones(len(v_todos), bool)
        v, e = v_todos[m], etq[m]
        if len(v) < 3:
            continue
        tono = colores[i % len(colores)]
        media, desv, mediana = v.mean(), v.std(ddof=1), np.median(v)
        sufijo = f" · {g}" if g is not None else ""
        cuenta, _ = np.histogram(v[(v >= lo) & (v <= hi)], bins=bordes)
        alto_max = max(alto_max, cuenta.max())
        # 1) Barras: cuántos casos hay en cada rango
        fig.add_trace(go.Bar(x=centros, y=cuenta, width=ancho * 0.94, marker_color=tono,
                             opacity=0.55 if len(nombres_grupo) > 1 else 0.8, name=f"Barras: {unidad} por rango{sufijo}",
                             customdata=np.c_[[fmt(a) for a in bordes[:-1]], [fmt(b) for b in bordes[1:]]],
                             hovertemplate="Entre %{customdata[0]} y %{customdata[1]}: %{y:,.0f} " + unidad + "<extra></extra>"))
        # 2) Curva normal (campana ideal) en la misma escala que las barras
        escala = len(v) * ancho
        if desv > 0:
            normal = np.exp(-0.5 * ((xs - media) / desv) ** 2) / (desv * np.sqrt(2 * np.pi)) * escala
            fig.add_trace(go.Scatter(x=xs, y=normal, mode="lines", line=dict(color=tono, width=3, dash="solid"),
                                     name=f"Curva normal (campana ideal){sufijo}", hoverinfo="skip"))
        # 3) Curva real de los datos (punteada)
        if curva_real and len(v) >= 30:   # con pocos casos la curva real exagera
            real = _kde(v, xs) * escala
            fig.add_trace(go.Scatter(x=xs, y=real, mode="lines", line=dict(color=TINTA2 if len(nombres_grupo) == 1 else tono,
                                                                               width=2, dash="dot"),
                                     name=f"Forma real de los datos{sufijo}", hoverinfo="skip"))
        filas.append((g, v, e, tono, media, desv, mediana))

    # 4) Puntos: cada caso, en una franja bajo las barras (uno por grupo); con muchos casos, una muestra al azar
    rng = np.random.default_rng(42)
    franja = alto_max * 0.16
    for j, (g, v, e, tono, media, desv, mediana) in enumerate(filas):
        idx = np.arange(len(v))
        if len(idx) > max_puntos:
            idx = rng.choice(idx, max_puntos, replace=False)
        idx = idx[(v[idx] >= lo) & (v[idx] <= hi)]
        centro = -franja * (j + 0.75)
        y = centro + (rng.random(len(idx)) - 0.5) * franja * 0.7
        texto = [f"{e[k]}: {fmt(v[k])}" if e[k] not in (None, "") else fmt(v[k]) for k in idx]
        fig.add_trace(go.Scatter(x=v[idx], y=y, mode="markers", meta="puntos",
                                 marker=dict(color=tono, size=6 if len(idx) > 300 else 9, opacity=0.5 if len(idx) > 300 else 0.85,
                                             line=dict(width=0.5, color="white")),
                                 name=f"Puntos: cada {SINGULAR.get(unidad, 'caso')}{' · ' + str(g) if g is not None else ''}",
                                 text=texto, hovertemplate="%{text}<extra></extra>"))
        # Promedio y banda de ±1 desviación
        fig.add_vline(x=media, line_dash="dash", line_color=tono, line_width=1.5)
        if len(filas) == 1 and desv > 0:
            fig.add_vrect(x0=max(lo, media - desv), x1=min(hi, media + desv), fillcolor=tono, opacity=0.07, line_width=0)

    fig.update_layout(meta={"bordes": [float(b) for b in bordes]})   # rangos de las barras (para el clic)
    fig.update_layout(barmode="overlay", bargap=0, separators=",.", hovermode="closest", height=alto,
                      title=titulo, xaxis_title=nombre_valor, yaxis_title=f"Cantidad de {unidad}",
                      legend=dict(orientation="h", x=0, xanchor="left", y=-0.18, yanchor="top"), margin=dict(b=90))
    abajo = -franja * (len(filas) + 0.3)
    paso = _paso_redondo(alto_max / 4)
    marcas = list(np.arange(0, alto_max * 1.12, paso))
    fig.update_yaxes(range=[abajo, alto_max * 1.12], zeroline=True, zerolinecolor="#d6d4cc", tickmode="array",
                     tickvals=marcas, ticktext=[_num(t) for t in marcas])
    # Eje x con números redondos escritos en el formato de negocio ($204.000, $1,6 M, 12 días…)
    paso_x = _paso_redondo((hi - lo) / 6) if hi - lo > 6 else 1
    marcas_x = [t for t in np.arange(np.floor(lo / paso_x) * paso_x, hi + paso_x, paso_x) if lo - paso_x / 2 <= t <= hi + paso_x / 2]
    fig.update_xaxes(tickmode="array", tickvals=marcas_x, ticktext=["0" if t == 0 else fmt(t) for t in marcas_x])

    # Resumen en lenguaje de negocio (lo usa el subtítulo, el texto accesible y la IA)
    partes = []
    for g, v, e, tono, media, desv, mediana in filas:
        dentro = ((v >= media - desv) & (v <= media + desv)).mean() * 100
        quien = f"**{g}**: " if g is not None else ""
        sesgo = ("simétricos (la campana calza bien)" if abs(media - mediana) <= 0.1 * desv else
                 "cargados hacia valores bajos, con algunos casos muy altos que suben el promedio" if media > mediana else
                 "cargados hacia valores altos")
        partes.append(f"{quien}{_num(len(v))} {unidad}; promedio {fmt(media)}, mediana {fmt(mediana)}, "
                      f"desviación {fmt(desv)}. El {_num(dentro)}% está entre {fmt(max(media - desv, v.min()))} y "
                      f"{fmt(media + desv)} (promedio ± 1 desviación). Los datos están {sesgo}.")
    resumen = " ".join(partes)
    if recortado:
        resumen += f" Para que se vea la forma se omite el {_num((1 - recorte) * 100)}% de valores más altos (sobre {fmt(hi)})."
    if any(len(v) > max_puntos for _, v, *_ in filas):
        resumen += f" Los puntos son una muestra al azar de {_num(max_puntos)} {unidad}."
    return fig, resumen


SINGULAR = {"compras": "compra", "sucursales": "sucursal", "productos": "producto", "comunas": "comuna",
            "regiones": "región", "marcas": "marca", "subcategorías": "subcategoría", "días": "día", "semanas": "semana",
            "meses": "mes", "casos": "caso"}


def explicacion_campana(unidad="casos"):
    """Cómo leer el gráfico, en una línea (va como subtítulo)."""
    return (f"Barras: cuántos casos hay en cada rango · Curva: la campana ideal con el mismo promedio · "
            f"Puntos: cada {SINGULAR.get(unidad, unidad)} · Línea vertical: promedio")


# =====================================================================================
# Drill-down en el HTML exportado (sin servidor): el gráfico lleva en layout.meta un árbol
#   {"drill": {"titulo": "...", "nombres": [...], "valores": [...], "textos": [...], "hijos": {nombre: nodo}}}
# Al hacer clic en una barra que tiene hijos, se dibuja su detalle; el botón "Volver" sube un nivel.
# =====================================================================================
def nodo_drill(titulo, nombres, valores, textos, hijos=None, eje=""):
    return {"titulo": titulo, "nombres": [str(n) for n in nombres], "valores": [float(v) for v in valores],
            "textos": [str(t) for t in textos], "hijos": hijos or {}, "eje": eje}


def barras_drill(arbol, color="#2a78d6", gris="#B4B2A9", alto=420):
    """Barras horizontales (primer nivel del árbol) que se pueden abrir con un clic en el HTML."""
    fig = go.Figure(go.Bar(y=arbol["nombres"], x=arbol["valores"], orientation="h", text=arbol["textos"],
                           textposition="outside", cliponaxis=False,
                           marker_color=[color if n in arbol["hijos"] else gris for n in arbol["nombres"]],
                           hovertemplate="%{y}: %{text}<br>Clic para ver el detalle<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(visible=False, range=[0, max(arbol["valores"] or [1]) * 1.45])
    fig.update_layout(title=arbol["titulo"], height=alto, meta={"drill": arbol, "color": color, "gris": gris},
                      margin=dict(l=10, r=20, t=80, b=10))
    return fig


# Se ejecuta una vez por gráfico con drill (div = el contenedor del gráfico ya dibujado por Plotly)
JS_DRILL = r"""
function activarDrill(div) {
  var meta = (div.layout && div.layout.meta) || {};
  if (!meta.drill || div.dataset.drill) return;
  div.dataset.drill = '1';
  var pila = [meta.drill];
  var barra = document.createElement('div');
  barra.style.cssText = 'display:flex;gap:10px;align-items:center;font:13px Inter,Arial,sans-serif;color:#52514e;margin:2px 8px 6px;';
  var volver = document.createElement('button');
  volver.textContent = 'Volver';
  volver.style.cssText = 'border:1px solid #d6d4cc;background:#fff;border-radius:999px;padding:4px 12px;cursor:pointer;font:inherit;';
  var ruta = document.createElement('span');
  barra.appendChild(volver); barra.appendChild(ruta);
  div.parentNode.insertBefore(barra, div);
  function pintar() {
    var n = pila[pila.length - 1];
    var max = Math.max.apply(null, n.valores.concat([1]));
    var conHijos = Object.keys(n.hijos).length > 0;   // en el último nivel se destaca solo el mayor
    var colores = n.nombres.map(function (x, i) { return (conHijos ? n.hijos[x] : i === 0) ? meta.color : meta.gris; });
    Plotly.react(div, [{type: 'bar', orientation: 'h', y: n.nombres, x: n.valores, text: n.textos,
      textposition: 'outside', cliponaxis: false, marker: {color: colores},
      hovertemplate: '%{y}: %{text}' + (Object.keys(n.hijos).length ? '<br>Clic para ver el detalle' : '') + '<extra></extra>'}],
      Object.assign({}, div.layout, {title: {text: n.titulo, x: 0.01, xanchor: 'left'},
        height: Math.max(320, 110 + 30 * n.nombres.length),
        yaxis: Object.assign({}, div.layout.yaxis, {autorange: 'reversed', type: 'category'}),
        xaxis: Object.assign({}, div.layout.xaxis, {visible: false, range: [0, max * 1.45], autorange: false})}));
    volver.style.visibility = pila.length > 1 ? 'visible' : 'hidden';
    ruta.textContent = pila.length > 1 ? 'Ruta: ' + pila.map(function (p) { return p.eje || 'Total'; }).join(' > ')
                                       : 'Haz clic en una barra para ver su detalle';
  }
  volver.onclick = function () { if (pila.length > 1) { pila.pop(); pintar(); } };
  div.on('plotly_click', function (ev) {
    var nombre = ev.points[0].y, n = pila[pila.length - 1];
    if (n.hijos[nombre]) { pila.push(n.hijos[nombre]); pintar(); }
  });
  pintar();
}
"""


# =====================================================================================
# Detalle al hacer clic en CUALQUIER gráfico del HTML (sin servidor)
# -------------------------------------------------------------------------------------
# agregar_detalle(fig, df, claves) precalcula, para cada elemento del gráfico (una barra, un punto, una celda),
# el desglose de las filas que lo forman: "Ver por" categoría, sucursal, canal, mes... En la jerarquía de producto
# se puede seguir bajando con clics: Categoría > Subcategoría > Producto. Todo queda dentro de la figura
# (layout.meta.detalle) y JS_DETALLE lo dibuja en un panel bajo el gráfico, con la ruta visible.
# =====================================================================================
NOMBRES_DIM = {"categoria": "Categoría", "subcategoria": "Subcategoría", "producto": "Producto", "sucursal": "Sucursal",
               "canal": "Canal", "mes": "Mes", "campana": "Campaña", "zona_comercial": "Zona comercial",
               "region_venta": "Región", "comuna_venta": "Comuna", "segmento_cliente": "Segmento"}
JERARQUIA = ["categoria", "subcategoria", "producto"]
VISTAS = ["categoria", "subcategoria", "producto", "sucursal", "canal", "mes", "campana"]
MESES_CORTOS = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]


def orden_vistas(fijas, columnas, vistas=VISTAS):
    """Qué cortes ofrecer y en qué orden: primero el nivel que sigue en la jerarquía de producto."""
    nivel_jer = max([JERARQUIA.index(c) for c in fijas if c in JERARQUIA], default=-1)
    siguiente = JERARQUIA[nivel_jer + 1] if nivel_jer + 1 < len(JERARQUIA) else None
    orden = ([siguiente] if siguiente else []) + [c for c in vistas if c not in JERARQUIA]
    orden += [c for c in JERARQUIA if JERARQUIA.index(c) > nivel_jer + 1]
    return [c for c in dict.fromkeys(orden) if c in columnas and c not in fijas], siguiente


def nodo_detalle(df, ruta, valor="venta_neta", formato=None, profundidad=3, vistas=VISTAS, tope=15):
    """Desglose de un conjunto de filas. ruta = [["Categoría", "Tecnología"], ...] (lo que ya se eligió)."""
    fmt = formato or _pesos
    total = df[valor].sum()
    fijas = [c for c in vistas if c in df.columns and df[c].nunique() <= 1]
    orden, siguiente = orden_vistas(fijas, df.columns, vistas)
    vistas_out = {}
    for c in orden:
        g = df.groupby(c)[valor].sum()
        if len(g) < 2 and c != siguiente:
            continue
        if c == "mes":
            g = g.sort_index()
            nombres = [MESES_CORTOS[int(m) - 1] for m in g.index]
        else:
            g = g.sort_values(ascending=False).head(tope)
            nombres = [str(n) for n in g.index]
        hijos = {}
        if c == siguiente and profundidad > 1:   # se puede seguir bajando por la jerarquía
            for n, k in zip(nombres, g.index):
                hijos[n] = nodo_detalle(df[df[c] == k], ruta + [[NOMBRES_DIM.get(c, c), n]], valor, fmt,
                                        profundidad - 1, vistas, tope)
        vistas_out[NOMBRES_DIM.get(c, c)] = {
            "nombres": nombres, "valores": [float(v) for v in g.values],
            "textos": [f"{fmt(v)} · {_num(v / total * 100 if total else 0, 1)}%" for v in g.values], "hijos": hijos}
    return {"ruta": ruta, "total": fmt(total), "vistas": vistas_out,
            "niveles": [NOMBRES_DIM[c] for c in JERARQUIA], "nivel": NOMBRES_DIM[siguiente] if siguiente else None}


def agregar_detalle(fig, df, claves, valor="venta_neta", formato=None, profundidad=3, rango=None, nombre_valor="Venta neta"):
    """claves = {clave_del_clic: (ruta, máscara de filas)}. La clave es lo que trae el clic: la etiqueta de la barra,
    el nombre del punto, "x|serie" (mes y canal de una línea) o "y|x" (celda de un mapa de calor).
    rango = bordes de las barras de una campana o histograma: el clic se traduce al número de rango ("0", "1"...)."""
    nodos = {}
    for clave, (ruta, mascara) in claves.items():
        sub = df[mascara]
        if len(sub):
            nodos[str(clave)] = nodo_detalle(sub, [list(r) for r in ruta], valor, formato, profundidad)
    meta = dict(fig.layout.meta) if isinstance(fig.layout.meta, dict) else {}
    meta["detalle"] = {"nodos": nodos, "rango": rango, "valor": nombre_valor}
    fig.update_layout(meta=meta)
    return fig


JS_DETALLE = r'''
function activarDetalle(div) {
  var meta = (div.layout && div.layout.meta) || {};
  if (!meta.detalle || div.dataset.detalle) return;
  div.dataset.detalle = '1';
  var D = meta.detalle, azul = '#2a78d6', gris = '#B4B2A9';
  var aviso = document.createElement('div');
  aviso.style.cssText = 'font:13px Inter,Arial,sans-serif;color:#52514e;margin:4px 10px;';
  aviso.textContent = 'Haz clic en cualquier barra, punto o celda para ver su detalle.';
  var panel = document.createElement('div');
  panel.style.cssText = 'display:none;border-top:1px solid #e3e1da;margin-top:8px;padding:10px 10px 4px;font:13px Inter,Arial,sans-serif;color:#0b0b0b;';
  div.parentNode.insertBefore(aviso, div.nextSibling);
  div.parentNode.insertBefore(panel, aviso.nextSibling);
  var pila = [], vista = null;
  function boton(txt, activo) {
    var b = document.createElement('button');
    b.textContent = txt;
    b.style.cssText = 'border:1px solid ' + (activo ? azul : '#d6d4cc') + ';background:' + (activo ? azul : '#fff') +
      ';color:' + (activo ? '#fff' : '#52514e') + ';border-radius:999px;padding:4px 12px;margin:2px 4px 2px 0;cursor:pointer;font:inherit;';
    return b;
  }
  function esc(t) { var e = document.createElement('span'); e.textContent = String(t); return e.innerHTML; }
  function pintar() {
    var n = pila[pila.length - 1];
    var nombresVista = Object.keys(n.vistas);
    if (!vista || !n.vistas[vista]) vista = nombresVista[0];
    panel.innerHTML = '';
    var cab = document.createElement('div');
    cab.style.cssText = 'display:flex;flex-wrap:wrap;gap:8px;align-items:center;';
    if (pila.length > 1) {
      var v = boton('Volver');
      v.onclick = function () { pila.pop(); vista = null; pintar(); };
      cab.appendChild(v);
    }
    var c = boton('Cerrar');
    c.onclick = function () { panel.style.display = 'none'; pila = []; };
    cab.appendChild(c);
    var ruta = document.createElement('div');
    ruta.innerHTML = '<b>Ruta:</b> ' + n.ruta.map(function (r) { return esc(r[0]) + ': <b>' + esc(r[1]) + '</b>'; }).join(' &gt; ') +
      ' &middot; ' + esc(D.valor) + ' ' + esc(n.total);
    cab.appendChild(ruta);
    panel.appendChild(cab);
    if (n.nivel) {
      var niv = document.createElement('div');
      niv.style.cssText = 'margin:6px 0;color:#52514e;';
      niv.innerHTML = 'Jerarquía de producto: ' + n.niveles.map(function (x) {
        return x === n.nivel ? '<b style="color:' + azul + '">[' + esc(x) + ']</b>' : esc(x);
      }).join(' &gt; ');
      panel.appendChild(niv);
    }
    var vb = document.createElement('div');
    vb.style.margin = '6px 0';
    vb.appendChild(document.createTextNode('Ver por: '));
    nombresVista.forEach(function (nv) {
      var b = boton(nv, nv === vista);
      b.onclick = function () { vista = nv; pintar(); };
      vb.appendChild(b);
    });
    panel.appendChild(vb);
    var datos = n.vistas[vista];
    var g = document.createElement('div');
    panel.appendChild(g);
    var conHijos = Object.keys(datos.hijos).length > 0;
    var max = Math.max.apply(null, datos.valores.concat([1]));
    var esMes = vista === 'Mes';
    var traza = {type: 'bar', text: datos.textos, textposition: 'outside', cliponaxis: false,
      marker: {color: datos.nombres.map(function (x, i) { return (conHijos || i === 0) ? azul : gris; })},
      hovertemplate: (esMes ? '%{x}' : '%{y}') + ': %{text}' + (conHijos ? '<br>Clic para bajar un nivel' : '') + '<extra></extra>'};
    if (esMes) { traza.x = datos.nombres; traza.y = datos.valores; }
    else { traza.orientation = 'h'; traza.y = datos.nombres; traza.x = datos.valores; }
    var lay = {height: esMes ? 320 : Math.max(260, 80 + 28 * datos.nombres.length), margin: {l: 10, r: 30, t: 36, b: 30},
      title: {text: esc(D.valor) + ' por ' + esc(vista.toLowerCase()) + (conHijos ? ' · clic en una barra para bajar un nivel' : ''),
              font: {size: 14}, x: 0.01, xanchor: 'left'},
      paper_bgcolor: 'white', plot_bgcolor: 'white', separators: ',.', font: {family: 'Inter, Arial, sans-serif', color: '#52514e'}};
    if (esMes) { lay.yaxis = {visible: false, range: [0, max * 1.25]}; lay.xaxis = {type: 'category'}; }
    else { lay.xaxis = {visible: false, range: [0, max * 1.6]}; lay.yaxis = {autorange: 'reversed', type: 'category', automargin: true}; }
    Plotly.newPlot(g, [traza], lay, {displaylogo: false, responsive: true}).then(function () {
      g.on('plotly_click', function (ev) {
        var nombre = esMes ? ev.points[0].x : ev.points[0].y;
        if (datos.hijos[nombre]) { pila.push(datos.hijos[nombre]); vista = null; pintar(); }
      });
    });
  }
  function clave(pt) {
    var c = [];
    if (D.rango) {
      var x = Number(pt.x), b = D.rango;
      for (var i = 0; i < b.length - 1; i++) { if (x >= b[i] && x <= b[i + 1]) { c.push(String(i)); break; } }
    }
    var nombre = pt.data && pt.data.name;
    if (nombre !== undefined) { c.push(pt.x + '|' + nombre); c.push(pt.y + '|' + nombre); }
    c.push(pt.y + '|' + pt.x, pt.label, pt.hovertext, pt.y, pt.x, pt.text);
    if (pt.customdata !== undefined) c.push(Array.isArray(pt.customdata) ? pt.customdata[0] : pt.customdata);
    for (var j = 0; j < c.length; j++) { if (c[j] !== undefined && c[j] !== null && D.nodos[String(c[j])]) return String(c[j]); }
    return null;
  }
  div.on('plotly_click', function (ev) {
    var k = clave(ev.points[0]);
    if (!k) return;
    pila = [D.nodos[k]]; vista = null; panel.style.display = 'block'; pintar();
    panel.scrollIntoView({behavior: 'smooth', block: 'nearest'});
  });
}
'''
