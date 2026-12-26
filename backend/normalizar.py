"""Convierte la tabla de un ensayo de otro equipo o formato al formato FIME del laboratorio.

Formato FIME: fila 1 con M1, M2…; fila 2 con los nombres (Tiempo, Fuerza, Desplazamiento, Tension, Deformacion); fila 3
con las unidades (seg, N, mm, N/mm2, %) y los datos desde la fila 4.
La conversión no inventa datos: si faltan la tensión o la deformación y no hay geometría, pide el área y la longitud.
"""
import csv
import io
import re
import unicodedata

import numpy as np
import pandas as pd

CANON = {"t": ("Tiempo", "seg"), "f": ("Fuerza", "N"), "d": ("Desplazamiento", "mm"), "s": ("Tension", "N/mm2"),
         "e": ("Deformacion", "%")}
ORDER = ("t", "f", "d", "s", "e")
FACTOR = {"t": {"s": 1, "seg": 1, "sec": 1, "ms": 1e-3, "min": 60, "h": 3600},
          "f": {"n": 1, "kn": 1e3},
          "d": {"mm": 1, "m": 1e3, "cm": 10, "um": 1e-3},
          "s": {"mpa": 1, "n/mm2": 1, "kpa": 1e-3, "pa": 1e-6, "gpa": 1e3},
          "e": {"%": 1, "mm/mm": 100, "m/m": 100}}
UNIT = re.compile(r"(s|sec|seg|ms|min|h|n|kn|mm|cm|m|um|mpa|kpa|pa|gpa|n/mm2|%|mm/mm|m/m|1/mpa|1/pa|-)")
# nombre de columna -> variable; el primer patrón que coincide gana
NAMES = [("J", r"compl|^j\b|^d\(t\)|^d$"), ("G", r"modulo|modulus|^e\(t\)|^g\(t\)"),
         ("t", r"^(tiempo|time|elapsed|t)\b"), ("f", r"^(fuerza|force|load|carga)\b"),
         ("s", r"^(tension|esfuerzo|stress|sigma)\b"), ("e", r"^(deformacion|strain|epsilon)\b"),
         ("d", r"^(desplazamiento|displacement|extension|crosshead|deflectometer|deflexion|elongation|alargamiento|"
               r"stroke|position|posicion|cabezal|extensometro|extensometer)\b")]
DIRECT = ("deflectometer", "deflexion", "extensometro", "extensometer")  # medición directa: se prefiere al cabezal
BRACKET = re.compile(r"[\[(]([^\])]*)[\])]")


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()
    return re.sub(r"\s+", " ", s.replace("²", "2"))


def _num(v):
    if isinstance(v, str):
        v = v.strip().replace(",", ".")
    try:
        x = float(v)
    except (TypeError, ValueError):
        return np.nan
    return x if np.isfinite(x) else np.nan


def _cell_unit(s):
    u = _norm(re.sub(r"[\[\]()]", "", str(s))).replace(" ", "").replace("^", "")
    return u if UNIT.fullmatch(u) else None


def read_rows(raw):
    """Tabla sin encabezado de un texto con líneas de distinto largo (metadatos antes de los datos). El separador es el
    que da más campos en la línea más frecuente; las filas cortas se rellenan con vacíos."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    lines = [l for l in text.splitlines() if l.strip()]
    best = None
    for sep in (",", ";", "\t"):
        counts = [len(r) for r in csv.reader(lines[:2000], delimiter=sep)]
        mode = max(set(counts), key=counts.count)
        score = (counts.count(mode) * (mode > 1), mode)
        if best is None or score > best[0]:
            best = (score, sep)
    rows = list(csv.reader(lines, delimiter=best[1]))
    width = max(len(r) for r in rows)
    df = pd.DataFrame([[(c.strip() if c.strip() else None) for c in r] + [None] * (width - len(r)) for r in rows], dtype=object)
    return df


def find_block(rdf):
    """(fila de encabezados, fila de unidades o None, fila de etiquetas o None, primera fila de datos) o None."""
    head = rdf.iloc[:300]
    isnum = head.apply(lambda c: c.map(lambda v: not np.isnan(_num(v)) if v is not None and v == v else False))
    txt = head.apply(lambda c: c.map(lambda v: v is not None and v == v and str(v).strip() != "")) & ~isnum
    nnum, ntxt = isnum.sum(axis=1).to_numpy(), txt.sum(axis=1).to_numpy()
    n = len(head)
    first = None
    for r in range(n - 2):
        win = range(r, min(r + 5, n))
        if all(nnum[i] >= 2 and ntxt[i] <= 0.2 * (nnum[i] + ntxt[i]) for i in win):
            first = r
            break
    if first is None or first == 0 or ntxt[first - 1] < 2 or nnum[first - 1] > 0:
        return None
    hdr, unit = first - 1, None
    cells = [str(v) for v in rdf.iloc[hdr] if v is not None and v == v and str(v).strip()]
    if hdr >= 1 and ntxt[hdr - 1] >= 2 and sum(_cell_unit(c) is not None for c in cells) >= 0.6 * len(cells):
        hdr, unit = hdr - 1, hdr  # la fila de arriba son los nombres y esta las unidades
    lab = hdr - 1 if hdr >= 1 and ntxt[hdr - 1] >= 1 and nnum[hdr - 1] == 0 and ntxt[hdr - 1] < ntxt[hdr] else None
    return hdr, unit, lab, first


def classify(name):
    n = _norm(re.sub(BRACKET, "", str(name)))
    for key, pat in NAMES:
        if re.search(pat, n):
            return key
    return None


def _blocks(cols):
    """Reparte las columnas reconocidas [(j, variable, directa)] en bloques de una probeta: un bloque nuevo empieza al
    repetirse la variable (salvo el desplazamiento, donde la medición directa sustituye al cabezal)."""
    out, cur = [], {}
    for j, k, direct in cols:
        if k == "d" and "d" in cur:
            if direct and not cur["d"][2]:
                cur["d"] = (j, k, direct)
            continue
        if k in cur:
            out.append(cur)
            cur = {}
        cur[k] = (j, k, direct)
    if cur:
        out.append(cur)
    return out


def _fix_signs(sub, notes, label):
    """Compresión: fuerza y desplazamiento, o tensión y deformación, con el mismo signo y positivos."""
    for a, b in (("f", "d"), ("s", "e")):
        if a in sub and b in sub:
            ma, mb = np.nanmedian(sub[a]), np.nanmedian(sub[b])
            if ma < 0 and mb < 0:
                sub[a], sub[b] = -sub[a], -sub[b]
                notes.add(f"{label}: los valores de {CANON[a][0]} y {CANON[b][0]} eran negativos (compresión); se tomó su valor absoluto.")
            elif ma * mb < 0:
                k = b if ma > 0 else a
                sub[k] = -sub[k]
                notes.add(f"{label}: {CANON[k][0]} tenía el signo contrario al de {CANON[a if k == b else b][0]}; se invirtió.")


def normalize(rdf, area=None, largo=None):
    """Convierte una tabla sin encabezado (como la da read_raw) a probetas FIME.
    Devuelve {"muestras": {M1: DataFrame}, "notas": [...], "deteccion": [...]} o {"necesita": [...]} o None."""
    blk = find_block(rdf)
    if blk is None:
        return None
    hdr, urow, lrow, first = blk
    ncol = rdf.shape[1]
    cols = []
    for j in range(ncol):
        h = rdf.iloc[hdr, j]
        if h is None or h != h or not str(h).strip():
            continue
        k = classify(h)
        if k:
            cols.append((j, k, any(w in _norm(h) for w in DIRECT)))
    if any(k in ("J", "G") for _, k, _ in cols):
        return None  # ya viene como D(t) o E(t): no es formato FIME
    blocks = [b for b in _blocks(cols) if "t" in b]
    if not blocks:
        return None
    data = rdf.iloc[first:]
    out, notes, det, need = {}, set(), [], set()
    for n, b in enumerate(blocks, 1):
        label = f"M{n}"
        j0 = min(c[0] for c in b.values())
        origen = str(rdf.iloc[lrow, j0]).strip() if lrow is not None and pd.notna(rdf.iloc[lrow, j0]) else ""
        sub, mapa = pd.DataFrame(), []
        for k in ORDER:
            if k not in b:
                continue
            j = b[k][0]
            h = str(rdf.iloc[hdr, j]).strip()
            m = BRACKET.search(h)
            unit = str(rdf.iloc[urow, j]).strip() if urow is not None and pd.notna(rdf.iloc[urow, j]) else (m.group(1).strip() if m else "")
            f = FACTOR[k].get(_norm(unit).replace(" ", "").replace("^", ""))
            if f is None:
                f = 1.0
                notes.add(f"{CANON[k][0]}: " + (f"unidad «{unit}» no reconocida; se usó como {CANON[k][1]}." if unit
                                                else f"sin unidad; se supuso {CANON[k][1]}."))
            sub[k] = pd.to_numeric(data.iloc[:, j].map(_num), errors="coerce").to_numpy(float) * f
            mapa.append({"variable": CANON[k][0], "columna": re.sub(BRACKET, "", h).strip() or h, "unidad": unit or "—"})
        _fix_signs(sub, notes, label)
        if "s" not in sub:
            if "f" not in sub:
                return None
            if not area:
                need.add("area")
            else:
                sub["s"] = sub["f"] / area
                mapa.append({"variable": "Tension", "columna": f"Fuerza / {area:g} mm²", "unidad": "calculada"})
        if "e" not in sub:
            if "d" not in sub:
                return None
            if not largo:
                need.add("largo")
            else:
                sub["e"] = sub["d"] / largo * 100
                mapa.append({"variable": "Deformacion", "columna": f"Desplazamiento / {largo:g} mm", "unidad": "calculada"})
        if need:
            continue
        sub = sub.dropna(how="all").reset_index(drop=True)
        if len(sub) < 3:
            continue
        out[label] = sub
        det.append({"probeta": label, "origen": origen, "mapa": mapa})
    if need:
        return {"necesita": sorted(need)}
    if not out:
        return None
    return {"muestras": out, "notas": sorted(notes), "deteccion": det}


def to_fime_csv(muestras):
    """Texto CSV en formato FIME de {probeta: DataFrame con columnas t, f, d, s, e}."""
    names, units, cols, labels = [], [], [], []
    for lab, sub in muestras.items():
        keys = [k for k in ORDER if k in sub]
        for i, k in enumerate(keys):
            labels.append(lab if i == 0 else "")
            names.append(CANON[k][0])
            units.append(CANON[k][1])
            cols.append(sub[k].to_numpy(float))
    n = max(len(c) for c in cols)
    body = np.full((n, len(cols)), "", dtype=object)
    for j, c in enumerate(cols):
        body[: len(c), j] = [("" if np.isnan(v) else f"{v:.10g}") for v in c]
    buf = io.StringIO()
    for row in (labels, names, units, *body.tolist()):
        buf.write(",".join(row) + "\n")
    return buf.getvalue()


def fime_frames(muestras):
    """{probeta: DataFrame} con los nombres de columna que usa fime_samples (Tiempo [seg], Tension [N/mm2]…)."""
    return {lab: sub.rename(columns={k: f"{CANON[k][0]} [{CANON[k][1]}]" for k in ORDER}) for lab, sub in muestras.items()}
