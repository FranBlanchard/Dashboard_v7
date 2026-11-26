"""
DataRetail360 · Motor de la capa semántica
------------------------------------------
Lee capa_semantica.yaml y calcula cualquier métrica del catálogo, cortada por las dimensiones
y filtros que se pidan. Lo usan la app (KPIs de las vistas y chat de IA) y el notebook.

Cómo trabaja con la IA:
  1. La IA recibe SOLO la capa semántica (métricas, dimensiones, sinónimos, valores y reglas),
     nunca la base de datos.
  2. La IA traduce la pregunta a un JSON:
        {"metricas": ["venta_neta"], "dimensiones": ["mes"], "filtros": {"canal": ["Web"]},
         "orden": {"por": "venta_neta", "dir": "desc"}, "limite": 10,
         "grafico": {"tipo": "linea", "colores": [], "titulo": "..."}}
  3. Este módulo valida el JSON contra la capa, arma la consulta con las fórmulas del YAML
     y calcula los números. La IA no escribe consultas ni calcula cifras.
"""
import re
import sqlite3
import unicodedata
from pathlib import Path

import pandas as pd
import yaml

MESES_NOMBRE = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre",
                "octubre", "noviembre", "diciembre"]
DIMENSIONES_TIEMPO = ("anio", "trimestre", "mes", "semana", "fecha")
DIMENSIONES_NUMERICAS = ("anio", "trimestre", "mes", "semana")
CANALES_WEB = ["E-commerce", "App"]
PALABRAS_WEB = {"web", "online", "internet", "digital", "pagina", "pagina web", "canal digital", "en linea"}
TOPE_FILAS = 100000


class ErrorSemantico(Exception):
    """Pregunta que la capa no puede responder. El mensaje está en lenguaje de negocio."""


def sin_tildes(texto):
    t = unicodedata.normalize("NFKD", str(texto))
    return "".join(c for c in t if not unicodedata.combining(c)).lower().strip()


class CapaSemantica:
    def __init__(self, ruta_yaml, ruta_db):
        self.ruta_yaml = Path(ruta_yaml)
        self.ruta_db = Path(ruta_db)
        with open(self.ruta_yaml, encoding="utf-8") as f:
            self.capa = yaml.safe_load(f)
        self.metricas = self.capa["metricas"]
        self.dimensiones = self.capa["dimensiones"]
        self.fuentes = self.capa["fuentes"]
        self.uniones = self.capa.get("uniones", {})
        self.reglas = self.capa.get("reglas", [])
        self.ajustes = self.capa.get("ajustes", [])
        self.jerarquias = self.capa.get("jerarquias", {})
        self.graficos = self.capa.get("graficos", {})
        self.anio_defecto = int(self.capa.get("periodo_por_defecto", {}).get("anio", 2025))
        self._valores = None

    # ------------------------------------------------------------------ base de datos
    def conectar(self):
        """Conexión de solo lectura: desde aquí es imposible modificar la base."""
        return sqlite3.connect(f"file:{self.ruta_db.as_posix()}?mode=ro", uri=True)

    def valores(self, dim=None):
        """Valores válidos de cada dimensión de texto (para la IA y para corregir mayúsculas o tildes)."""
        if self._valores is None:
            self._valores = {}
            with self.conectar() as con:
                for d, info in self.dimensiones.items():
                    if d in DIMENSIONES_NUMERICAS or d in ("fecha", "boleta"):
                        continue
                    vistos = []
                    for fuente, expr in info["columnas"].items():
                        if not expr:
                            continue
                        union = self._union_de(d, fuente)
                        sql = (f"SELECT DISTINCT {expr} FROM {self.fuentes[fuente]['tabla']} t {union} "
                               f"WHERE t.anio = ? ORDER BY 1")
                        for (v,) in con.execute(sql, (self.anio_defecto,)):
                            if v is not None and v not in vistos:
                                vistos.append(v)
                    orden = info.get("orden")
                    self._valores[d] = [v for v in orden if v in vistos] if orden else sorted(vistos, key=sin_tildes)
        return self._valores if dim is None else self._valores.get(dim, [])

    # ------------------------------------------------------------------ nombres de negocio
    def nombre(self, clave):
        if clave in self.metricas:
            return self.metricas[clave]["nombre"]
        if clave in self.dimensiones:
            return self.dimensiones[clave]["nombre"]
        return {"latitud": "Latitud", "longitud": "Longitud"}.get(clave, clave)

    def _union_de(self, dim, fuente):
        req = self.dimensiones[dim].get("requiere")
        if isinstance(req, dict):
            req = req.get(fuente)
        return self.uniones[req]["sql"] if req else ""

    # ------------------------------------------------------------------ validar el plan de la IA
    def normalizar_plan(self, plan):
        """Revisa el JSON (de la IA o del código) contra la capa. Devuelve un plan limpio o lanza ErrorSemantico."""
        if not isinstance(plan, dict):
            raise ErrorSemantico("No entendí la pregunta.")
        lista = lambda v: [v] if isinstance(v, str) else list(v or [])
        metricas = lista(plan.get("metricas", plan.get("metrica")))
        dimensiones = lista(plan.get("dimensiones", plan.get("dimension")))
        filtros = plan.get("filtros", plan.get("filtro")) or {}
        if not metricas:
            raise ErrorSemantico("No identifiqué qué indicador quieres ver.")
        malas = [m for m in metricas if m not in self.metricas]
        if malas:
            raise ErrorSemantico("Ese indicador no está en el catálogo: " + ", ".join(malas) + ".")
        malas = [d for d in dimensiones if d not in self.dimensiones]
        if malas:
            raise ErrorSemantico("No puedo cortar los datos por: " + ", ".join(malas) + ".")
        if not isinstance(filtros, dict):
            raise ErrorSemantico("No entendí los filtros de la pregunta.")
        web = False
        limpios = {}
        for d, cond in filtros.items():
            if d not in self.dimensiones:
                raise ErrorSemantico(f"No puedo filtrar por {d}.")
            cond, es_web = self._normalizar_condicion(d, cond)
            web = web or es_web
            limpios[d] = cond
        if bool(plan.get("web")):
            web = True
        if web and "canal" not in limpios:   # regla web: E-commerce + App
            limpios["canal"] = {"en": CANALES_WEB}
        orden = plan.get("orden") or {}
        if isinstance(orden, str):
            orden = {"por": orden}
        por = orden.get("por")
        if por not in metricas + dimensiones:
            por = None
        try:
            limite = max(1, min(int(plan.get("limite")), TOPE_FILAS)) if plan.get("limite") else None
        except (TypeError, ValueError):
            limite = None
        grafico = plan.get("grafico") if isinstance(plan.get("grafico"), dict) else {}
        return {"metricas": list(dict.fromkeys(metricas)), "dimensiones": list(dict.fromkeys(dimensiones)),
                "filtros": limpios, "orden": {"por": por, "dir": "asc" if str(orden.get("dir", "")).lower() == "asc" else "desc"},
                "limite": limite, "grafico": grafico, "web": web}

    def _normalizar_valor(self, d, v):
        if d in DIMENSIONES_NUMERICAS:
            if d == "mes" and isinstance(v, str) and sin_tildes(v)[:3] in [m[:3] for m in MESES_NOMBRE]:
                return [m[:3] for m in MESES_NOMBRE].index(sin_tildes(v)[:3]) + 1
            try:
                return int(v)
            except (TypeError, ValueError):
                raise ErrorSemantico(f"El valor «{v}» no es válido para {self.nombre(d)}.")
        if d == "fecha":
            return str(v)[:10]
        validos = self.valores(d)
        if not validos:
            return str(v)
        mapa = {sin_tildes(x): x for x in validos}
        if sin_tildes(v) in mapa:
            return mapa[sin_tildes(v)]
        parecidos = [x for x in validos if sin_tildes(v) in sin_tildes(x)]
        if len(parecidos) == 1:
            return parecidos[0]
        raise ErrorSemantico(f"No encontré «{v}» en {self.nombre(d)}. Opciones: {', '.join(map(str, validos[:25]))}.")

    def _normalizar_condicion(self, d, cond):
        """Formatos aceptados: valor | [valores] | {"en": [...]} | {"excluir": [...]} | {"desde": a, "hasta": b}."""
        if not isinstance(cond, dict):
            cond = {"en": cond if isinstance(cond, list) else [cond]}
        es_web = False
        salida = {}
        for clave in ("en", "excluir"):
            if clave in cond:
                vals = cond[clave] if isinstance(cond[clave], list) else [cond[clave]]
                if d == "canal" and clave == "en" and any(sin_tildes(v) in PALABRAS_WEB for v in vals):
                    es_web = True
                    vals = [v for v in vals if sin_tildes(v) not in PALABRAS_WEB] + CANALES_WEB
                salida[clave] = list(dict.fromkeys(self._normalizar_valor(d, v) for v in vals))
        for clave in ("desde", "hasta"):
            if cond.get(clave) is not None:
                salida[clave] = self._normalizar_valor(d, cond[clave])
        if not salida:
            raise ErrorSemantico(f"No entendí el filtro de {self.nombre(d)}.")
        return salida, es_web

    # ------------------------------------------------------------------ armar y ejecutar
    def _sql_fuente(self, fuente, metricas, dimensiones, filtros, coordenadas=False):
        tabla = self.fuentes[fuente]["tabla"]
        uniones, select, grupos, where, params = [], [], [], [], []
        for d in dimensiones:
            expr = self.dimensiones[d]["columnas"].get(fuente)
            if not expr:
                raise ErrorSemantico(f"{self.metricas[metricas[0]]['nombre']} no se puede cortar por "
                                     f"{self.nombre(d)}.")
            u = self._union_de(d, fuente)
            if u and u not in uniones:
                uniones.append(u)
            select.append(f"{expr} AS {d}")
            grupos.append(expr)
        if coordenadas and "comuna" in dimensiones and fuente == "ventas":
            c = self.dimensiones["comuna"]["coordenadas"]
            uniones.append(self.uniones[c["requiere"]]["sql"])
            select += [f"MAX({c['latitud']}) AS latitud", f"MAX({c['longitud']}) AS longitud"]
        for m in metricas:
            select.append(f"{self.metricas[m]['sql']} AS {m}")
        if "anio" not in filtros and "anio" not in dimensiones:
            filtros = {**filtros, "anio": {"en": [self.anio_defecto]}}
        for d, cond in filtros.items():
            expr = self.dimensiones[d]["columnas"].get(fuente)
            if not expr:
                raise ErrorSemantico(f"{self.metricas[metricas[0]]['nombre']} no se puede filtrar por {self.nombre(d)}.")
            u = self._union_de(d, fuente)
            if u and u not in uniones:
                uniones.append(u)
            if cond.get("en"):
                where.append(f"{expr} IN ({','.join('?' * len(cond['en']))})")
                params += cond["en"]
            if cond.get("excluir"):
                where.append(f"{expr} NOT IN ({','.join('?' * len(cond['excluir']))})")
                params += cond["excluir"]
            if cond.get("desde") is not None:
                where.append(f"{expr} >= ?")
                params.append(cond["desde"])
            if cond.get("hasta") is not None:
                where.append(f"{expr} <= ?")
                params.append(cond["hasta"])
        sql = f"SELECT {', '.join(select)}\nFROM {tabla} t {' '.join(uniones)}"
        if where:
            sql += "\nWHERE " + " AND ".join(where)
        if grupos:
            sql += "\nGROUP BY " + ", ".join(grupos)
        return sql + f"\nLIMIT {TOPE_FILAS}", params

    def consultas(self, plan, coordenadas=False):
        """Las consultas que se ejecutarían (solo para el registro técnico privado)."""
        p = self.normalizar_plan(plan)
        por_fuente = {}
        for m in p["metricas"]:
            por_fuente.setdefault(self.metricas[m]["fuente"], []).append(m)
        return {f: self._sql_fuente(f, ms, p["dimensiones"], p["filtros"], coordenadas) for f, ms in por_fuente.items()}

    def _ejecutar(self, p, coordenadas=False):
        por_fuente = {}
        for m in p["metricas"]:
            por_fuente.setdefault(self.metricas[m]["fuente"], []).append(m)
        partes = []
        with self.conectar() as con:
            for fuente, ms in por_fuente.items():
                sql, params = self._sql_fuente(fuente, ms, p["dimensiones"], p["filtros"], coordenadas)
                partes.append(pd.read_sql(sql, con, params=params))
        df = partes[0]
        for otra in partes[1:]:   # métricas de ventas e inventario en la misma tabla
            df = df.merge(otra, on=p["dimensiones"], how="outer") if p["dimensiones"] else pd.concat([df, otra], axis=1)
        return df

    def consultar(self, metricas=None, dimensiones=(), filtros=None, orden=None, limite=None, web=False,
                  coordenadas=False, plan=None):
        """Calcula métricas del catálogo. Devuelve un DataFrame con columnas = ids de dimensiones y métricas."""
        if plan is None:
            plan = {"metricas": metricas, "dimensiones": list(dimensiones), "filtros": filtros or {},
                    "orden": orden, "limite": limite, "web": web}
        p = self.normalizar_plan(plan)
        df = self._ejecutar(p, coordenadas)
        # Regla web: la fila "Web" se calcula con la misma fórmula sobre E-commerce + App (no se suman porcentajes)
        if p["web"] and "canal" in p["dimensiones"] and not df.empty:
            otras = [d for d in p["dimensiones"] if d != "canal"]
            pw = {**p, "dimensiones": otras, "filtros": {**p["filtros"], "canal": {"en": CANALES_WEB}}}
            fila = self._ejecutar(pw, coordenadas)
            fila["canal"] = "Web"
            df = pd.concat([df, fila[df.columns]], ignore_index=True)
        return self._ordenar(df, p)

    def _ordenar(self, df, p):
        dims, mets = p["dimensiones"], p["metricas"]
        por = p["orden"]["por"]
        if por:
            df = df.sort_values(por, ascending=p["orden"]["dir"] == "asc", kind="stable")
        elif dims and dims[0] in DIMENSIONES_TIEMPO + ("dia_semana",):
            claves = [d for d in dims if d in DIMENSIONES_TIEMPO]
            if "dia_semana" in dims:
                orden_dias = self.dimensiones["dia_semana"].get("orden", [])
                df = df.assign(_o=df["dia_semana"].map({v: i for i, v in enumerate(orden_dias)}))
                claves = claves + ["_o"]
            df = df.sort_values(claves, kind="stable").drop(columns="_o", errors="ignore")
        elif dims and mets and "boleta" not in dims:
            df = df.sort_values(mets[0], ascending=False, kind="stable")
        if p["web"] and "canal" in dims:   # la fila Web siempre al final de su grupo
            df = df.sort_values("canal", key=lambda s: s.eq("Web"), kind="stable")
        if p["limite"]:
            df = df.head(p["limite"])
        return df.reset_index(drop=True)

    def kpi(self, metricas, filtros=None):
        """Valores totales de una lista de KPI: {id: valor}."""
        df = self.consultar(metricas, (), filtros)
        return {m: (df[m].iloc[0] if len(df) else None) for m in metricas}

    # ------------------------------------------------------------------ explicar en lenguaje de negocio
    def describir_plan(self, plan):
        """Cómo se entendió la pregunta, sin nombres técnicos. Ej.: 'Venta neta por Mes · Canal: Web · Año 2025'."""
        p = self.normalizar_plan(plan)
        txt = ", ".join(self.nombre(m) for m in p["metricas"])
        otras = [self.nombre(d) for d in p["dimensiones"] if d != "boleta"]
        if "boleta" in p["dimensiones"]:
            txt += " de cada compra" + (", según " + " y ".join(otras) if otras else "")
        elif otras:
            txt += " por " + " y ".join(otras)
        partes = [txt]
        filtros = dict(p["filtros"])
        if "anio" not in filtros and "anio" not in p["dimensiones"]:
            partes.append(f"Año {self.anio_defecto}")
        for d, c in filtros.items():
            if d == "canal" and p["web"] and c.get("en") == CANALES_WEB:
                partes.append("Canal: Web (E-commerce + App)")
                continue
            fmt = (lambda v: MESES_NOMBRE[int(v) - 1].capitalize()) if d == "mes" else str
            t = []
            if c.get("en"):
                t.append(", ".join(fmt(v) for v in c["en"]))
            if c.get("excluir"):
                t.append("sin " + ", ".join(fmt(v) for v in c["excluir"]))
            if c.get("desde") is not None or c.get("hasta") is not None:
                t.append(f"{fmt(c.get('desde', '…'))} a {fmt(c.get('hasta', '…'))}")
            partes.append(f"{self.nombre(d)}: {' '.join(t)}")
        if p["limite"]:
            partes.append(f"primeros {p['limite']}")
        return " · ".join(partes)

    def ficha_grafico(self, plan):
        """Convierte el plan en la ficha de gráfico que usa la app (x, y, z, color, tamano por id)."""
        p = self.normalizar_plan(plan)
        g = p["grafico"]
        tipo = str(g.get("tipo") or "").lower()
        dims = [d for d in p["dimensiones"] if d != "boleta"]
        mets = p["metricas"]
        ficha = {"tipo": tipo, "colores": g.get("colores") or [], "titulo": g.get("titulo") or ""}
        if tipo == "calor":
            ficha.update(x=dims[0] if dims else None, y=dims[1] if len(dims) > 1 else None, z=mets[0])
        elif tipo in ("dispersion", "burbuja"):
            ficha.update(x=mets[0], y=mets[1] if len(mets) > 1 else None, tamano=mets[2] if len(mets) > 2 else None,
                         color=dims[1] if len(dims) > 1 else None)
        elif tipo in ("histograma", "campana"):
            if "boleta" in p["dimensiones"] or not dims:   # cada punto = una compra; el corte (si hay) agrupa
                ficha.update(x=mets[0], color=dims[0] if dims else None)
            else:                                           # cada punto = una sucursal, un producto, etc.
                ficha.update(x=mets[0], etiqueta=dims[0], color=dims[1] if len(dims) > 1 else None)
        elif tipo in ("caja", "violin"):
            ficha.update(y=mets[0], x=dims[0] if dims else None)
        else:
            ficha.update(x=dims[0] if dims else None, y=mets[0], color=dims[1] if len(dims) > 1 else None)
        return ficha

    # ------------------------------------------------------------------ regla "grafico_campana" en el código
    def pide_campana(self, pregunta):
        """True si la pregunta pide una campana con las palabras del catálogo de gráficos (campana, curva, Gauss…).
        "Campaña" (con ñ) es otra cosa: es una dimensión y no activa la regla."""
        t = sin_tildes(str(pregunta).replace("ñ", "nn").replace("Ñ", "nn"))
        if re.search(r"\bgauss|\bcurva\b", t):
            return True
        if re.search(r"\bcampana\b", t):
            # "por campana", "qué campana" o el nombre de una campaña = la persona quiso decir campaña (sin ñ)
            nombres = [sin_tildes(v) for v in self.valores("campana") if sin_tildes(v) != "sin campana"]
            es_campanna = (re.search(r"\b(por|cada|que|cual|cuales|mejor|peor|segun|otra|toda[s]?) campanas?\b", t)
                           and not re.search(r"(grafico|forma|tipo|curva) (de |en |tipo )?campana|campana de (gauss|la distribucion)", t))
            return not es_campanna and not any(n in t for n in nombres)
        return bool(re.search(r"\bdistribu(cion|ye|yen)\b", t)) and not re.search(r"\b(caja|boxplot|violin|histograma)\b", t)

    def aplicar_regla_campana(self, pregunta, plan):
        """Si piden campana/curva/distribución, el gráfico es SIEMPRE campana (barras + curva + puntos),
        aunque la IA haya elegido otro tipo o no haya puesto una cifra por caso."""
        if not isinstance(plan, dict) or plan.get("error") or not self.pide_campana(pregunta):
            return plan
        plan = dict(plan)
        g = dict(plan.get("grafico") or {})
        g["tipo"] = "campana"
        plan["grafico"] = g
        lista = lambda v: [v] if isinstance(v, str) else list(v or [])
        dims = lista(plan.get("dimensiones", plan.get("dimension")))
        mets = [m for m in lista(plan.get("metricas", plan.get("metrica"))) if m in self.metricas]
        familia = self.metricas[mets[0]]["fuente"] if mets else "ventas"
        # Sin un corte que dé muchos casos, cada punto es una compra (ventas) o un producto (inventario)
        pocos = {"canal", "categoria", "segmento", "zona_comercial", "anio", "trimestre"}
        if not dims or all(d in pocos for d in dims):
            if familia == "ventas":
                plan["dimensiones"] = ["boleta"] + [d for d in dims if d != "boleta"]
                if mets and mets[0] in ("ticket_promedio",):   # el ticket de una compra es su venta neta
                    plan["metricas"] = ["venta_neta"]
            else:
                plan["dimensiones"] = ["producto"] + dims
            plan.pop("limite", None)
        return plan

    def catalogo_graficos(self):
        """Tabla del catálogo de gráficos en lenguaje de negocio."""
        return pd.DataFrame([{"Gráfico": g["nombre"], "Qué dibuja": " ".join(str(g["dibuja"]).split()),
                              "Cuándo usarlo": g["cuando_usar"], "Se pide diciendo": ", ".join(map(str, g.get("sinonimos", [])))}
                             for g in self.graficos.values()])

    # ------------------------------------------------------------------ lo que recibe la IA
    def prompt_ia(self, tipos_grafico):
        """Instrucciones para la IA construidas SOLO desde la capa semántica (sin tablas ni columnas)."""
        etiqueta_fuente = {"ventas": "ventas", "inventario": "inventario"}
        lin = ["Eres el traductor de preguntas del dashboard de DataRetail 360 "
               "(retail chileno de tecnología y hogar).",
               "Tu única tarea: traducir la pregunta del usuario a un JSON usando SOLO la capa semántica de abajo.",
               "No calculas cifras ni escribes consultas: el sistema calcula con las fórmulas oficiales de la capa.",
               "", "## Métricas (usa el id exacto)"]
        for k, m in self.metricas.items():
            lin.append(f"- {k}: {m['nombre']}. {m['descripcion']} Familia: {etiqueta_fuente[m['fuente']]}. "
                       f"Sinónimos: {', '.join(map(str, m.get('sinonimos', [])))}. {m.get('interpretacion', '')}")
        lin += ["", "## Dimensiones (para cortar y filtrar; usa el id exacto)"]
        for k, d in self.dimensiones.items():
            disp = [f for f, e in d["columnas"].items() if e]
            txt = (f"- {k}: {d['nombre']}. Disponible en: {', '.join(disp)}. "
                   f"Sinónimos: {', '.join(map(str, d.get('sinonimos', [])))}.")
            vals = self.valores(k)
            if vals:
                txt += " Valores: " + " | ".join(map(str, vals)) + "."
            if d.get("nota"):
                txt += " " + d["nota"]
            lin.append(txt)
        lin += ["", "## Jerarquías (para profundizar)"]
        lin += [f"- {k}: {' > '.join(v)}" for k, v in self.jerarquias.items()]
        if self.graficos:
            lin += ["", "## Catálogo de gráficos (grafico.tipo según las palabras del usuario)"]
            lin += [f"- {k}: {g['nombre']}. Dibuja: {' '.join(str(g['dibuja']).split())} Cuándo: {g['cuando_usar']} "
                    f"Palabras que lo piden: {', '.join(map(str, g.get('sinonimos', [])))}." for k, g in self.graficos.items()]
        lin += ["", "## Reglas de negocio (obligatorias)"]
        lin += [f"- {r['id']}: {' '.join(str(r['regla']).split())}" for r in self.reglas]
        lin += ["", "## Cómo armar el JSON",
                f"- Sin año en la pregunta: no pongas filtro de año (el sistema usa {self.anio_defecto} completo).",
                "- Una métrica de familia inventario solo se corta por dimensiones disponibles en inventario.",
                "- Filtros: {\"dimension\": [valores]} o {\"dimension\": {\"desde\": a, \"hasta\": b}} "
                "o {\"dimension\": {\"excluir\": [valores]}}. Mes va de 1 a 12. Usa los valores tal como aparecen arriba.",
                "- Web, online, internet, página o digital: filtros {\"canal\": [\"Web\"]} y dimensión canal; "
                "el sistema muestra E-commerce, App y la suma Web.",
                "- Ranking (\"¿qué X vende más?\"): dimensión X y orden por la métrica (desc para más, asc para menos).",
                "- Evolución en el tiempo: dimensión mes o semana (el sistema la ordena).",
                "- Distribuciones (histograma, campana, caja, violín, \"distribución del ticket\"): dimensión boleta "
                "(una cifra por compra) más un grupo opcional, ej. [\"boleta\", \"canal\"], con métrica venta_neta.",
                "- Campana, curva, Gauss o distribución sin otro tipo: grafico.tipo campana (el sistema dibuja barras + "
                "curva + puntos). Si piden la campana \"por sucursal\" o \"por producto\", dimensión sucursal o producto "
                "(cada punto es uno de ellos), sin límite.",
                "- Mapa: dimensión comuna y tipo mapa.",
                "- Calor por semana: dimensiones [\"semana\", \"dia_semana\"], tipo calor.",
                "- Preguntas de seguimiento (\"¿y en diciembre?\"): reutiliza el JSON anterior y cambia solo lo pedido.",
                f"- grafico.tipo: uno de {', '.join(tipos_grafico)}. Si el usuario pide un tipo, úsalo. "
                "Si no: tiempo → linea, ranking → barra_horizontal, participación → dona, dos dimensiones → calor, "
                "un solo número → cifra.",
                "- grafico.colores: si el usuario pide colores, tradúcelos a 3-5 hex (de claro a oscuro para calor); si no, [].",
                "", "## Respuesta",
                "Responde SOLO con un bloque ```json``` así:",
                "```json",
                "{\"metricas\": [\"venta_neta\"], \"dimensiones\": [\"mes\"], \"filtros\": {\"canal\": [\"Web\"]}, "
                "\"orden\": {\"por\": \"venta_neta\", \"dir\": \"desc\"}, \"limite\": null, "
                "\"grafico\": {\"tipo\": \"linea\", \"colores\": [], \"titulo\": \"Venta web por mes\"}}",
                "```",
                "Si piden datos de un cliente individual (RUT, nombre, correo, teléfono, dirección): {\"error\": \"personal\"}",
                "(Ley 19.628 y Ley 21.719). Si la capa no tiene cómo responder (metas, 2024, competencia, clima, "
                "pronósticos): {\"error\": \"no_disponible\"}"]
        return "\n".join(lin)

    def catalogo(self):
        """Tabla del catálogo de KPI en lenguaje de negocio (para mostrar en pantalla, sin fórmulas técnicas)."""
        filas = [{"KPI": m["nombre"], "Qué mide": m["descripcion"], "Cómo se calcula": m["formula"],
                  "Nivel de detalle": m["granularidad"], "Filtro por defecto": m["filtros_por_defecto"],
                  "Cómo leerlo": m["interpretacion"], "También se le dice": ", ".join(map(str, m.get("sinonimos", [])))}
                 for m in self.metricas.values()]
        return pd.DataFrame(filas)


# =====================================================================================
# Formato de cifras en lenguaje de negocio (según el "formato" de cada métrica en la capa)
# =====================================================================================
def _num(v, dec=0):
    return f"{v:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def formato_valor(capa, metrica, v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "–"
    v = float(v)
    fmt = capa.metricas[metrica]["formato"]
    if fmt == "moneda":
        return f"${_num(v / 1e6, 1)} M" if abs(v) >= 1e6 else f"${_num(v)}"
    if fmt == "porcentaje":
        return f"{_num(v, 1)}%"
    if fmt == "dias":
        return f"{_num(v, 0 if v.is_integer() else 1)} días"
    return _num(v, 0 if v.is_integer() else 2)


# =====================================================================================
# Validación: preguntas de negocio respondidas con la capa vs. un cálculo manual independiente
# (el cálculo manual usa pandas sobre las filas, sin las fórmulas del YAML)
# =====================================================================================
def _fila(df, col, valor):
    return df[df[col] == valor].iloc[0] if col in df and (df[col] == valor).any() else None


PREGUNTAS_VALIDACION = [
    {"pregunta": "¿Cuánto se vendió en web en 2025?",
     "plan": {"metricas": ["venta_neta"], "dimensiones": ["canal"], "filtros": {"canal": ["Web"]},
              "grafico": {"tipo": "barra_horizontal"}},
     "metrica": "venta_neta", "elegir": "web", "etiqueta": "canal",
     "manual": lambda v, i: ("Web", v[v.canal.isin(["E-commerce", "App"])].venta_neta.sum())},
    {"pregunta": "¿Qué categoría tiene menor margen?",
     "plan": {"metricas": ["margen_pct"], "dimensiones": ["categoria"], "orden": {"por": "margen_pct", "dir": "asc"},
              "grafico": {"tipo": "barra_horizontal"}},
     "metrica": "margen_pct", "elegir": "min", "etiqueta": "categoria",
     "manual": lambda v, i: (lambda g: (g.idxmin(), g.min()))(
         100 * v.groupby("categoria").margen_bruto.sum() / v.groupby("categoria").venta_neta.sum())},
    {"pregunta": "¿Cuál es el ticket promedio de la App?",
     "plan": {"metricas": ["ticket_promedio"], "filtros": {"canal": ["App"]}, "grafico": {"tipo": "cifra"}},
     "metrica": "ticket_promedio", "elegir": "total", "etiqueta": None,
     "manual": lambda v, i: ("App", v[v.canal == "App"].venta_neta.sum() / v[v.canal == "App"].nro_boleta.nunique())},
    {"pregunta": "¿Qué mes tuvo más venta neta?",
     "plan": {"metricas": ["venta_neta"], "dimensiones": ["mes"], "grafico": {"tipo": "linea"}},
     "metrica": "venta_neta", "elegir": "max", "etiqueta": "mes",
     "manual": lambda v, i: (lambda g: (g.idxmax(), g.max()))(v.groupby("mes").venta_neta.sum())},
    {"pregunta": "¿Qué sucursal tiene más días sin stock?",
     "plan": {"metricas": ["dias_en_quiebre"], "dimensiones": ["sucursal"], "grafico": {"tipo": "barra_horizontal"}},
     "metrica": "dias_en_quiebre", "elegir": "max", "etiqueta": "sucursal",
     "manual": lambda v, i: (lambda g: (g.idxmax(), g.max()))(i.groupby("sucursal").dias_en_quiebre.sum())},
]


def _respuesta(df, q):
    """La respuesta de una tabla de resultados: (etiqueta, valor)."""
    m, col = q["metrica"], q["etiqueta"]
    if df is None or df.empty or m not in df:
        return None, None
    if q["elegir"] == "web":
        f = _fila(df, "canal", "Web")
        return ("Web", f[m]) if f is not None else ("Web", df[m].sum() if "canal" not in df else None)
    if q["elegir"] == "total" or col not in df:
        return None, (df[m].iloc[0] if len(df) == 1 else None)
    f = df.loc[df[m].idxmin()] if q["elegir"] == "min" else df.loc[df[m].idxmax()]
    return f[col], f[m]


def datos_manuales(capa):
    with capa.conectar() as con:
        v = pd.read_sql(f"SELECT canal, categoria, mes, nro_boleta, venta_neta, margen_bruto "
                        f"FROM {capa.fuentes['ventas']['tabla']} WHERE anio = ?", con, params=(capa.anio_defecto,))
        i = pd.read_sql(f"SELECT sucursal, dias_en_quiebre FROM {capa.fuentes['inventario']['tabla']} WHERE anio = ?",
                        con, params=(capa.anio_defecto,))
    return v, i


def _mostrar_etiqueta(q, e):
    if q["etiqueta"] == "mes" and e is not None and str(e).isdigit():
        return MESES_NOMBRE[int(e) - 1].capitalize()
    return "" if e is None else str(e)


def validar(capa, planes_ia=None):
    """Tabla de validación. planes_ia (opcional): {pregunta: plan que devolvió la IA} para revisar también la traducción."""
    v, i = datos_manuales(capa)
    filas = []
    for q in PREGUNTAS_VALIDACION:
        plan = (planes_ia or {}).get(q["pregunta"], q["plan"])
        fila = {"Pregunta": q["pregunta"]}
        try:
            fila["Cómo la entendió la capa"] = capa.describir_plan(plan)
            e_capa, val_capa = _respuesta(capa.consultar(plan=plan), q)
        except ErrorSemantico as e:
            fila["Cómo la entendió la capa"] = f"No se pudo: {e}"
            e_capa, val_capa = None, None
        e_man, val_man = q["manual"](v, i)
        if q["elegir"] == "total":
            e_capa = e_man if val_capa is not None else None
        ok = (val_capa is not None and str(e_capa) == str(e_man)
              and abs(float(val_capa) - float(val_man)) <= 1e-6 * max(1.0, abs(float(val_man))))
        fila["Resultado con la capa"] = (f"{_mostrar_etiqueta(q, e_capa)}: {formato_valor(capa, q['metrica'], val_capa)}"
                                         if val_capa is not None else "–")
        fila["Cálculo manual"] = f"{_mostrar_etiqueta(q, e_man)}: {formato_valor(capa, q['metrica'], val_man)}"
        fila["¿Coincide?"] = "Sí" if ok else "No"
        if planes_ia is not None:
            esperado, dado = capa.normalizar_plan(q["plan"]), None
            try:
                dado = capa.normalizar_plan(plan)
            except ErrorSemantico:
                pass
            igual = dado is not None and all(
                sorted(dado[k]) == sorted(esperado[k]) if isinstance(esperado[k], list) else dado[k] == esperado[k]
                for k in ("metricas", "filtros"))
            fila["Traducción de la IA"] = "Correcta" if igual else "Distinta a la esperada"
        filas.append(fila)
    return pd.DataFrame(filas)
