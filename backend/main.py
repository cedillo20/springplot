import codecs
import contextlib
import csv
import hashlib
import io
import json
import threading
from collections import OrderedDict
import re
import unicodedata
import zipfile
from pathlib import Path

import anyio.to_thread
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Dict, List, Optional

import tensile as tensile_d638
import hiperelastico
import modelos_doctor
import dielectrico
import fraccionario
import graficar
import interconversion
import normalizar
import engine
from engine import IMPORT_ERROR, PYRHEO, available_models, fit_settings, model_eval, predict_response, recommend, run_fit

MAX_BYTES = 10 * 1024 * 1024
MAX_POINTS = 150  # intervalos logarítmicos que se ajustan
BIG_BYTES = 1024 * 1024  # desde este tamaño, un archivo es grande
_BIG_SLOT = threading.BoundedSemaphore(1)  # los archivos grandes se leen de uno en uno, por la memoria
THREADS = 100  # peticiones simultáneas; un ajuste ocupa la suya mientras espera turno
FRONT = Path(__file__).resolve().parent.parent / "frontend"

# Columnas calculadas en archivos FIME (esfuerzo en MPa, deformación en %)
J_NAME = "D(t) = Deformación/Tensión [1/MPa]"
G_NAME = "E(t) = Tensión/Deformación [MPa]"

app = FastAPI(title="SpringPlot")


@app.exception_handler(Exception)
async def unexpected(request, exc):
    """Error no previsto: respuesta en JSON para que la página muestre un mensaje."""
    return JSONResponse({"detail": "No se pudieron procesar estos datos. Revisa el archivo y las columnas elegidas."}, 500)


@app.middleware("http")
async def revalidate(request, call_next):
    anyio.to_thread.current_default_thread_limiter().total_tokens = THREADS
    """La página y sus archivos se revalidan en cada visita, para que tras un despliegue no quede una versión vieja."""
    resp = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


def _norm(s):
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()


# Lectura de archivos
COMMA_NUM = re.compile(r"[+-]?(\d+,\d*|,\d+)([eE][+-]?\d+)?")


def _comma_decimal(df: pd.DataFrame) -> pd.DataFrame:
    """Coma decimal (p. ej. «1000,5» en un CSV separado por «;») a número."""
    def conv(v):
        if isinstance(v, str) and COMMA_NUM.fullmatch(v.strip()):
            return float(v.strip().replace(",", "."))
        return v
    return df.apply(lambda c: c.map(conv).astype(object) if not pd.api.types.is_numeric_dtype(c) else c)


def _zip_slashes(raw: bytes) -> bytes:
    """Reescribe un .xlsx cuyas rutas internas usan «\\» (así lo guarda el software del equipo).
    Python las convierte a «/» en Windows, pero no en Linux, y ahí no encuentra xl/workbook.xml."""
    try:
        zin = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile:
        return raw  # .xls u otro formato
    items = zin.infolist()
    if not any("\\" in i.orig_filename for i in items):
        return raw
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        for i in items:
            zout.writestr(i.orig_filename.replace("\\", "/"), zin.read(i))
    return out.getvalue()


def _utf8(raw: bytes) -> bytes:
    """Texto UTF-16 con BOM (el «Texto Unicode» de Excel) a UTF-8."""
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16", errors="replace").encode("utf-8")
    return raw


def _read_csv(raw: bytes, encoding: str) -> pd.DataFrame:
    """CSV sin encabezado con separador detectado. Los archivos grandes usan el lector en C, más rápido y con menos memoria."""
    if len(raw) >= BIG_BYTES:
        try:
            sep = csv.Sniffer().sniff(raw.split(b"\n", 1)[0].decode(encoding)).delimiter
        except csv.Error:
            sep = ""
        if sep and sep in ",;\t":
            return pd.read_csv(io.BytesIO(raw), sep=sep, header=None, encoding=encoding, low_memory=False)
    return pd.read_csv(io.BytesIO(raw), sep=None, engine="python", header=None, encoding=encoding)


def _finite(df: pd.DataFrame) -> pd.DataFrame:
    """Los infinitos cuentan como datos faltantes."""
    return df.replace([np.inf, -np.inf], np.nan)


def _model_list(models: str, valid) -> list:
    """Lista JSON de modelos de la solicitud, sin los que no existen ni los repetidos."""
    try:
        ms = json.loads(models)
    except ValueError:
        ms = None
    if not isinstance(ms, list):
        raise HTTPException(400, "Datos de la solicitud no válidos.")
    ms = list(dict.fromkeys(m for m in ms if isinstance(m, str) and m in valid))
    if not ms:
        raise HTTPException(400, "Elige al menos un modelo.")
    return ms


def read_raw(upload: UploadFile, raw: bytes, sheet: str = ""):
    """Lee el archivo sin encabezado. Devuelve (tabla, hojas, hoja usada)."""
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "El archivo pesa más de 10 MB.")
    name = (upload.filename or "").lower()
    try:
        if name.endswith((".xlsx", ".xls")):
            xl = pd.ExcelFile(io.BytesIO(_zip_slashes(raw) if name.endswith(".xlsx") else raw))
            sheets = [str(s) for s in xl.sheet_names]
            used = sheet if sheet in sheets else sheets[0]
            return xl.parse(used, header=None), sheets, used
        raw = _utf8(raw)
        try:
            try:
                df = _read_csv(raw, "utf-8")
            except UnicodeDecodeError:
                df = _read_csv(raw, "latin-1")
            if df.shape[1] < 2:
                raise ValueError("una sola columna")
        except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError, csv.Error):
            df = normalizar.read_rows(raw)  # líneas de distinto largo: metadatos antes de los datos
        return _comma_decimal(df), ["datos"], "datos"
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "No pude leer el archivo. Usa .xlsx, .xls, .csv o .txt.")


def generic_table(rdf: pd.DataFrame) -> pd.DataFrame:
    """Tabla normal: la primera fila son los encabezados."""
    seen, names = {}, []
    for i, v in enumerate(rdf.iloc[0]):
        n = str(v).strip() if pd.notna(v) and str(v).strip() else f"columna {i + 1}"
        seen[n] = seen.get(n, 0) + 1
        names.append(n if seen[n] == 1 else f"{n} ({seen[n]})")
    df = rdf.iloc[1:].reset_index(drop=True)
    df.columns = names
    return _finite(df.infer_objects())


def fime_meta(df: pd.DataFrame):
    """Nombres de las columnas de tiempo, esfuerzo y deformación de una muestra FIME."""
    def first(prefix):
        return next((c for c in df.columns if _norm(c).startswith(prefix)), None)
    return {"t": first("tiempo"), "s": first("tension"), "e": first("deformacion")}


def fime_samples(rdf: pd.DataFrame):
    """Separa las muestras de un archivo FIME.
    Fila 1: M1, M2, ...; fila 2: nombres; fila 3: unidades; desde la fila 4: datos.
    Devuelve {muestra: DataFrame} o None si el archivo no tiene ese formato."""
    if rdf.shape[0] < 4 or rdf.shape[1] < 2:
        return None
    r0 = [str(v).strip() if pd.notna(v) else "" for v in rdf.iloc[0]]
    starts = [i for i, v in enumerate(r0) if re.fullmatch(r"M\d+", v, re.I)]
    if not starts or not _norm(rdf.iloc[1, starts[0]]).startswith(("tiempo", "time")):
        return None
    out = {}
    for k, s in enumerate(starts):
        e = starts[k + 1] if k + 1 < len(starts) else rdf.shape[1]
        names = []
        for j in range(s, e):
            n = str(rdf.iloc[1, j]).strip() if pd.notna(rdf.iloc[1, j]) else ""
            u = str(rdf.iloc[2, j]).strip() if pd.notna(rdf.iloc[2, j]) else ""
            names.append(f"{n} [{u}]" if n and u else (n or f"columna {j + 1}"))
        sub = _finite(rdf.iloc[3:, s:e].apply(pd.to_numeric, errors="coerce"))
        sub.columns = names
        sub = sub.dropna(how="all").reset_index(drop=True)
        m = fime_meta(sub)
        if not (m["t"] and m["s"] and m["e"]):
            return None
        out[r0[s].upper()] = _with_moduli(sub)
    return out


def _with_moduli(sub):
    """Agrega D(t) y E(t) a una muestra con tensión en MPa y deformación en %."""
    m = fime_meta(sub)
    eps, sig = sub[m["e"]] / 100.0, sub[m["s"]]
    sub[J_NAME] = (eps / sig).where(sig > 0)
    sub[G_NAME] = (sig / eps).where(eps > 0)
    return _finite(sub)


# Encabezados con la probeta en el nombre (Tiempo_M1, M1 Tension, Deformacion (M2)…)
VAR_PREFIX = {"t": ("tiempo", "time"), "f": ("fuerza", "force", "carga", "load"), "d": ("desplazamiento", "displacement"),
              "s": ("tension", "esfuerzo", "stress"), "e": ("deformacion", "strain")}
VAR_CANON = {"t": ("Tiempo", "s"), "f": ("Fuerza", "N"), "d": ("Desplazamiento", "mm"), "s": ("Tension", "MPa"),
             "e": ("Deformacion", "%")}
UNIT_FACTOR = {"t": {"s": 1, "seg": 1, "sec": 1, "ms": 1e-3, "min": 60, "h": 3600},
               "f": {"n": 1, "kn": 1e3},
               "d": {"mm": 1, "m": 1e3, "cm": 10},
               "s": {"mpa": 1, "n/mm2": 1, "n/mm^2": 1, "kpa": 1e-3, "pa": 1e-6, "gpa": 1e3},
               "e": {"%": 1, "mm/mm": 100, "m/m": 100}}
SAMPLE_TAG = re.compile(r"(?<![a-z0-9])(m\d+)(?![a-z0-9])", re.I)


def _var_key(name):
    n = _norm(name).strip(" _-.:")
    if n == "t":
        return "t"
    return next((k for k, ps in VAR_PREFIX.items() if n.startswith(ps)), None)


def labeled_samples(rdf: pd.DataFrame, single=False):
    """Probetas de una tabla cuyos encabezados llevan la probeta (Tiempo_M1, Tension_M1…), con las unidades en la
    segunda fila o entre corchetes. Con single=True, una tabla con tiempo, tensión y deformación sin probeta es M1.
    Devuelve ({probeta: DataFrame}, notas de unidades) o None."""
    if rdf.shape[0] < 3 or rdf.shape[1] < 3:
        return None
    head = [str(v).strip() if pd.notna(v) else "" for v in rdf.iloc[0]]
    r1 = rdf.iloc[1]
    has_units = r1.notna().any() and pd.to_numeric(r1, errors="coerce").isna().all()  # fila 2 sin números
    cols = {}  # probeta -> {variable: (columna, unidad)}
    for j, h in enumerate(head):
        m = SAMPLE_TAG.search(h)
        label = m.group(1).upper() if m else ""
        rest = h[:m.start()] + " " + h[m.end():] if m else h
        u = re.search(r"[\[(]([^\])]*)[\])]", rest)
        key = _var_key(re.sub(r"[\[(][^\])]*[\])]", "", rest))
        if key is None:
            continue
        unit = str(r1.iloc[j]).strip() if has_units and pd.notna(r1.iloc[j]) else (u.group(1).strip() if u else "")
        cols.setdefault(label, {}).setdefault(key, (j, unit))
    shared = cols.pop("", {})
    if not cols:
        if not single:
            return None
        cols = {"M1": shared}
    elif "t" in shared:  # una sola columna de tiempo para todas las probetas
        for c in cols.values():
            c.setdefault("t", shared["t"])
    data = rdf.iloc[2 if has_units else 1:]
    out, notes = {}, set()
    for label in sorted(cols, key=lambda x: int(x[1:]) if x[1:].isdigit() else 0):
        c = cols[label]
        if not {"t", "s", "e"} <= set(c):
            continue
        sub = pd.DataFrame()
        for k in VAR_CANON:
            if k not in c:
                continue
            j, unit = c[k]
            name, canon = VAR_CANON[k]
            f = UNIT_FACTOR[k].get(_norm(unit).replace(" ", ""))
            if f is None:
                f = 1.0
                notes.add(f"{name}: " + (f"unidad «{unit}» no reconocida; se usó como {canon}." if unit else f"sin unidad; se supuso {canon}."))
            sub[f"{name} [{canon}]"] = pd.to_numeric(data.iloc[:, j], errors="coerce").to_numpy(float) * f
        sub = _finite(sub).dropna(how="all").reset_index(drop=True)
        if len(sub):
            out[label] = _with_moduli(sub)
    return (out, sorted(notes)) if out else None


def load_table(upload, raw, sheet="", sample="", single=False):
    """Tabla del archivo. Con single=True, una tabla con tiempo, tensión y deformación sin probeta se toma como M1."""
    with _BIG_SLOT if len(raw) >= BIG_BYTES else contextlib.nullcontext():
        return _load_table(upload, raw, sheet, sample, single)


def _load_table(upload, raw, sheet, sample, single):
    rdf, sheets, used = read_raw(upload, raw, sheet)
    fs, notes = fime_samples(rdf), []
    if not fs:
        fs, notes = labeled_samples(rdf, single) or (None, [])
    if not fs:  # otro equipo u otro formato: se convierte al formato FIME si trae tensión y deformación
        nz = normalizar.normalize(rdf)
        if nz and "muestras" in nz:
            fs, notes = {k: _with_moduli(v) for k, v in normalizar.fime_frames(nz["muestras"]).items()}, nz["notas"]
    if fs:
        cur = sample if sample in fs else next(iter(fs))
        return {"df": fs[cur], "sheets": sheets, "sheet": used, "samples": list(fs), "sample": cur, "fime": True, "all": fs,
                "unidades": notes}
    if rdf.shape[0] < 2:
        raise HTTPException(400, "El archivo no tiene datos.")
    return {"df": generic_table(rdf), "sheets": sheets, "sheet": used, "samples": [], "sample": "", "fime": False, "all": None}


@app.post("/api/normalizar")
def normalizar_api(file: UploadFile = File(...), sheet: str = Form(""), area: str = Form(""), largo: str = Form("")):
    """Convierte un archivo de otro equipo o formato al formato FIME. Con xlsx y sin hoja, usa la primera hoja que lo
    permita. Si solo trae fuerza y desplazamiento, pide el área [mm²] y la longitud inicial [mm]."""
    try:
        a = float(area) if area.strip() else None
        l = float(largo) if largo.strip() else None
    except ValueError:
        raise HTTPException(400, "El área y la longitud deben ser números.")
    if any(v is not None and not (v > 0 and np.isfinite(v)) for v in (a, l)):
        raise HTTPException(400, "El área y la longitud deben ser mayores que 0.")
    raw = file.file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "El archivo pesa más de 10 MB.")
    with _BIG_SLOT if len(raw) >= BIG_BYTES else contextlib.nullcontext():
        return _normalizar(file, raw, sheet, a, l)


def _normalizar(file, raw, sheet, a, l):
    name = (file.filename or "datos").lower()
    if name.endswith((".xlsx", ".xls")):
        try:
            xl = pd.ExcelFile(io.BytesIO(_zip_slashes(raw) if name.endswith(".xlsx") else raw))
        except Exception:
            raise HTTPException(400, "No pude leer el archivo. Usa .xlsx, .xls, .csv o .txt.")
        sheets = [str(s) for s in xl.sheet_names]
        cand = [sheet] if sheet in sheets else sheets
        read = lambda sh: xl.parse(sh, header=None)
    else:
        rdf0, sheets, used0 = read_raw(file, raw)
        cand, read = [used0], lambda sh: rdf0
    base = {"hojas": sheets, "hoja": cand[0], "formato": "original"}
    for sh in cand:
        rdf = read(sh)
        if fime_samples(rdf) or labeled_samples(rdf, False):
            return {**base, "hoja": sh, "formato": "fime"}
        nz = normalizar.normalize(rdf, a, l)
        if nz and "necesita" in nz:
            return {**base, "hoja": sh, "formato": "necesita", "necesita": nz["necesita"]}
        if nz:
            stem = (file.filename or "datos").rsplit(".", 1)[0]
            return {**base, "hoja": sh, "formato": "convertido", "csv": normalizar.to_fime_csv(nz["muestras"]),
                    "nombre": f"{stem}_FIME.csv", "muestras": list(nz["muestras"]), "notas": nz["notas"],
                    "deteccion": nz["deteccion"]}
    return base


# Detección del ensayo
def classify_fime(df: pd.DataFrame) -> str:
    """Clasifica la muestra como creep, relajación o tensión según la variable que se mantiene constante."""
    m = fime_meta(df)
    d = df[[m["s"], m["e"]]].dropna()
    h = len(d) // 2
    if len(d) < 20:
        return ""
    cv = lambda v: float(np.std(v) / abs(np.mean(v))) if np.mean(v) else np.inf
    cvs, cve = cv(d[m["s"]].to_numpy()[h:]), cv(d[m["e"]].to_numpy()[h:])  # segunda mitad del ensayo
    if min(cvs, cve) > 0.03:
        return "tension"
    return "relaxation" if cve < cvs else "creep"


def guess_columns(columns):
    """Adivina el ensayo y las columnas por los encabezados."""
    low = [str(c).lower() for c in columns]

    def find(pattern):
        for c, l in zip(columns, low):
            if re.search(pattern, l):
                return str(c)
        return None

    gdot, eta = find(r"shear.?rate|γ|gamma|rate|veloc"), find(r"visc|η|eta")
    w, g1, g2 = find(r"^w|ω|omega|freq|frec"), find(r"g'|g′|storage|almac|^g1|g_p"), find(r"g''|g″|loss|p[eé]rd|^g2|g_pp")
    t = find(r"^t|time|tiempo")
    j, g = find(r"^j|compl"), find(r"^g|modul|módul")
    if gdot and eta:
        return {"test": "steady", "x": gdot, "y": eta}
    if w and g1 and g2:
        return {"test": "saos", "x": w, "y": g1, "y2": g2}
    if t and j:
        return {"test": "creep", "x": t, "y": j}
    if t and g:
        return {"test": "relaxation", "x": t, "y": g}
    return {}


def guess_fime(df):
    m, kind = fime_meta(df), classify_fime(df)
    if kind == "tension":
        return {"test": "tension", "x": m["e"], "y": m["s"]}
    if kind == "creep":
        return {"test": "creep", "x": m["t"], "y": J_NAME}
    if kind == "relaxation":
        return {"test": "relaxation", "x": m["t"], "y": G_NAME}
    return {}


# Preprocesado
def fime_segment(df, test):
    """Corrige la rampa de carga.
    La rampa va del 2 % al 98 % del valor sostenido de la variable controlada (deformación en relajación,
    esfuerzo en creep). El tiempo se mide desde la mitad de la rampa y se conservan los datos desde su final.
    Devuelve (datos, datos de la rampa)."""
    m = fime_meta(df)
    ctrl = m["e"] if test == "relaxation" else m["s"]
    d = df.dropna(subset=[m["t"], m["s"], m["e"]]).reset_index(drop=True)
    if d.empty:
        raise HTTPException(400, "Alguna probeta no tiene datos válidos de tiempo, tensión y deformación.")
    v = d[ctrl].to_numpy(float)
    t = d[m["t"]].to_numpy(float)
    hold = float(np.median(v[len(v) // 2:]))
    i_a = int(np.argmax(v >= 0.02 * hold))
    i_b = int(np.argmax(v >= 0.98 * hold))
    t0 = (t[i_a] + t[i_b]) / 2
    out = d.iloc[i_b:].copy()
    out[m["t"]] = out[m["t"]] - t0
    return out, {"inicio_s": float(t[i_a]), "fin_s": float(t[i_b]), "duracion_s": float(t[i_b] - t[i_a]), "origen_s": float(t0)}


def thin(data, xcol, n=MAX_POINTS):
    """Reduce a ~n puntos espaciados logarítmicamente."""
    if len(data) <= n:
        return data
    x = data[xcol].to_numpy(float)
    targets = np.logspace(np.log10(x.min()), np.log10(x.max()), n)
    idx = np.unique(np.clip(np.searchsorted(x, targets), 0, len(x) - 1))
    return data.iloc[idx]


def log_bin(data, xcol, ycols, n=MAX_POINTS):
    """Promedia las observaciones en n intervalos de igual ancho en log10(x); x se promedia geométricamente.
    Devuelve (promedios, observaciones por intervalo)."""
    if len(data) <= n:
        return data.reset_index(drop=True), np.ones(len(data))
    x = data[xcol].to_numpy(float)
    edges = np.logspace(np.log10(x.min()), np.log10(x.max()), n + 1)
    b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, n - 1)
    g = pd.DataFrame({"b": b, "lx": np.log(x), **{c: data[c].to_numpy(float) for c in ycols}}).groupby("b")
    out = g.mean()
    res = pd.DataFrame({xcol: np.exp(out["lx"].to_numpy()), **{c: out[c].to_numpy() for c in ycols}})
    return res, g.size().to_numpy().astype(float)


def bin_uncertainty(data, xcol, ycols, n=MAX_POINTS):
    x = data[xcol].to_numpy(float)
    edges = np.logspace(np.log10(x.min()), np.log10(x.max()), n + 1)
    counts = np.bincount(np.clip(np.searchsorted(edges, x, side="right") - 1, 0, n - 1), minlength=n)
    for min_obs in (10, 3):
        if (counts >= min_obs).any():
            return _bin_uncertainty(data, xcol, ycols, n, min_obs)
    raise ValueError("no hay intervalos con 3 o más observaciones para estimar la incertidumbre")


def _bin_uncertainty(data, xcol, ycols, n, MIN_OBS_SE):
    """Error estándar relativo del promedio de cada intervalo de log_bin.
    1. Quita la tendencia lineal en ln x dentro de cada intervalo con al menos MIN_OBS_SE observaciones.
    2. sigma_rel = desviación estándar de los residuos (m - 2 grados de libertad) / promedio del intervalo.
    3. Suaviza sigma_rel con la mediana de 5 intervalos e interpola en ln x a los intervalos sin estimación.
    4. SE_rel = sigma_rel / sqrt(m_ef), con m_ef = m (1 - rho)/(1 + rho) y rho la autocorrelación de lag 1.
    Devuelve (SE_rel por intervalo, sigma_rel por intervalo, rho por columna)."""
    x = data[xcol].to_numpy(float)
    edges = np.logspace(np.log10(x.min()), np.log10(x.max()), n + 1)
    b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, n - 1)
    lx = np.log(x)
    bins = np.unique(b)
    se_all, sig_all, rho_all = [], [], []
    for c in ycols:
        y = data[c].to_numpy(float)
        num = den = 0.0
        sig = np.full(len(bins), np.nan)
        cnt = np.zeros(len(bins))
        cen = np.zeros(len(bins))
        for i, k in enumerate(bins):
            sel = b == k
            m = int(sel.sum())
            cnt[i], cen[i] = m, lx[sel].mean()
            if m >= MIN_OBS_SE:
                u = lx[sel] - lx[sel].mean()
                yy = y[sel]
                slope = float(u @ (yy - yy.mean()) / (u @ u)) if u @ u > 0 else 0.0
                r = yy - yy.mean() - slope * u
                sig[i] = float(np.sqrt(r @ r / (m - 2))) / abs(yy.mean())
                if m >= 10:  # autocorrelación de lag 1
                    num += float(r[:-1] @ r[1:])
                    den += float(r @ r)
        ok = np.isfinite(sig)
        if not ok.any():
            raise ValueError("no hay intervalos con suficientes observaciones para estimar la incertidumbre")
        sm = sig.copy()
        idx = np.flatnonzero(ok)
        for j, i in enumerate(idx):  # mediana de 5 intervalos
            sm[i] = float(np.median(sig[idx[max(0, j - 2):j + 3]]))
        sm = np.interp(cen, cen[ok], sm[ok])
        floor = max(1e-6, 0.01 * float(np.median(sm[ok])))  # piso para dispersión casi cero
        sm = np.maximum(sm, floor)
        rho = float(np.clip(num / den, 0.0, 0.99)) if den > 0 else 0.0
        m_ef = np.maximum(cnt * (1 - rho) / (1 + rho), 1.0)
        se_all.append(sm / np.sqrt(m_ef))
        sig_all.append(sm)
        rho_all.append(rho)
    return np.column_stack(se_all), np.column_stack(sig_all), rho_all


WEIGHTING = {
    "decada": "igual peso por década: cada intervalo logarítmico cuenta lo mismo, sin importar cuántas observaciones tenga",
    "todos": "todas las observaciones: cada intervalo pesa según cuántas observaciones promedia; equivale "
             "aproximadamente a ajustar cada fila con la pérdida de pyRheo",
    "incertidumbre": "incertidumbre de cada intervalo: w = 1/SE_rel^2, con SE_rel el error estándar relativo del promedio "
                     "(dispersión sin tendencia dentro del intervalo / sqrt(observaciones efectivas, corregidas por la "
                     "autocorrelación del ruido)); Singh y Ewoldt (2022). "
                     "Permite el chi^2 reducido como prueba de bondad de ajuste",
}
MAIN_FAMILY = ("SpringPot", "FractionalMaxwellGel", "FractionalKelvinVoigtS", "FractionalZenerSolidS")


def _bin_and_fit(test, data, x_col, ycols, weighting, models):
    """Promedia por intervalos, calcula los pesos y ajusta los modelos."""
    n_raw = len(data)
    x_all = data[x_col].to_numpy(float)
    ys_all = [data[c].to_numpy(float) for c in ycols]
    binned, counts = log_bin(data, x_col, ycols)
    x = binned[x_col].to_numpy(float)
    ys = [binned[c].to_numpy(float) for c in ycols]
    pond = {"metodo": weighting}
    scale = None
    if weighting == "todos":
        w = counts / counts.mean()
    elif weighting == "incertidumbre":
        if len(x) == n_raw:
            w = np.ones_like(counts)
            pond["aviso"] = ("Los datos no se promediaron (hay pocas observaciones), así que no hay dispersión por intervalo "
                             "para estimar la incertidumbre: se usó igual peso.")
        else:
            try:
                se, sig, rho = bin_uncertainty(data, x_col, ycols)
            except ValueError as e:
                raise HTTPException(400, f"No se pudo estimar la incertidumbre por intervalo: {e}.")
            w_raw = np.concatenate([1 / se[:, j] ** 2 for j in range(se.shape[1])])
            scale = float(w_raw.mean())
            w = w_raw / scale
            pond.update({"se_rel_pct": (se * 100).T.tolist(), "ruido_por_observacion_pct": (sig * 100).T.tolist(),
                         "autocorrelacion_del_ruido": rho,
                         "nota": "SE relativo del promedio de cada intervalo; los pesos se normalizan a media 1 "
                                 "(no cambia el ajuste) y el chi^2 reducido usa la escala original"})
    else:
        w = np.ones_like(counts)
    results = run_fit(test, x, ys, models, w=w, x_all=x_all, ys_all=ys_all)
    if scale is not None:
        n_fit = len(np.concatenate(ys))
        for r in results:
            if "error" not in r:
                # chi^2 reducido
                r["chi2_red"] = float(r["rss_w"] * scale / max(n_fit - len(r["params"]), 1))
    return {"n_raw": n_raw, "x_all": x_all, "ys_all": ys_all, "x": x, "ys": ys, "counts": counts, "results": results,
            "ponderacion": pond}


def _param_table(r):
    """Parámetros con IC de un ajuste: notación del doctor si existe; si no, los de pyRheo."""
    if r.get("doctor"):
        return {**r["doctor"]["parametros"], **(r["doctor"].get("derivados") or {})}
    return r.get("incertidumbre") or {}


def ramp_sensitivity(test, data, x_col, ycols, weighting, ramp, results, recommendation):
    """Repite el ajuste con los datos desde 10·t1 y compara cada parámetro con el ajuste principal.
    La diferencia es significativa si |delta| > 1.96 sqrt(SE_principal^2 + SE_10t1^2); módulos y tiempos en
    escala logarítmica."""
    t1 = float(ramp["duracion_s"])
    t_cut = 10 * t1
    sub = data[data[x_col] >= t_cut]
    info = {"t1_s": t1, "t_corte_s": t_cut,
            "criterio": "|diferencia| ≤ 1.96·√(SE_principal² + SE₁₀ₜ₁²) (módulos y tiempos en escala logarítmica)"}
    if len(sub) < 20 or np.log10(sub[x_col].max() / t_cut) < 0.7:
        info["realizado"] = False
        info["motivo"] = (f"Desde 10·t1 = {t_cut:.3g} s quedan menos de 20 observaciones o menos de 0.7 décadas: "
                          "no hay datos suficientes para la prueba.")
        return info
    ok = {r["model"]: r for r in results if "error" not in r}
    chosen = [m for m in ([recommendation["modelo"]] if recommendation else []) + list(MAIN_FAMILY) if m in ok]
    chosen = list(dict.fromkeys(chosen))[:4]
    fit2 = _bin_and_fit(test, sub, x_col, ycols, weighting, chosen)
    info.update({"realizado": True, "observaciones": fit2["n_raw"],
                 "ventana_s": [float(fit2["x_all"].min()), float(fit2["x_all"].max())], "modelos": {}})
    for r2 in fit2["results"]:
        if "error" in r2 or r2["model"] not in ok:
            continue
        a, b = _param_table(ok[r2["model"]]), _param_table(r2)
        comp, consistent, comparable = {}, True, 0
        for k, ua in a.items():
            ub = b.get(k)
            if ub is None:
                continue
            row = {"principal": ua["valor"], "desde_10t1": ub["valor"], "ic_principal": [ua.get("inf"), ua.get("sup")],
                   "ic_10t1": [ub.get("inf"), ub.get("sup")],
                   "cambio_pct": float((ub["valor"] / ua["valor"] - 1) * 100) if ua["valor"] else None}
            if ua.get("inf") is not None and ua.get("sup") is not None:
                row["dentro_ic_principal"] = bool(ua["inf"] <= ub["valor"] <= ua["sup"])
            sea, seb = ua.get("error_estandar"), ub.get("error_estandar")
            if ua.get("determinado") and ub.get("determinado") and sea and seb and ua["valor"] > 0 and ub["valor"] > 0:
                if k in ("alpha", "beta", "kappa"):
                    delta, va, vb = ub["valor"] - ua["valor"], sea, seb
                else:  # módulos y tiempos: escala logarítmica
                    delta, va, vb = np.log(ub["valor"] / ua["valor"]), sea / ua["valor"], seb / ub["valor"]
                sd = float(np.sqrt(va ** 2 + vb ** 2))
                row["z"] = float(abs(delta) / sd)
                row["consistente"] = bool(row["z"] <= 1.96)
                consistent &= row["consistente"]
                comparable += 1
            else:
                row["consistente"] = None  # no determinado en algún ajuste
            comp[k] = row
        if comparable == 0:
            concl = "Ningún parámetro está determinado en ambos ajustes: la prueba no aplica."
        elif consistent:
            concl = ("Las diferencias entre el ajuste principal y el de 10·t1 son compatibles con el ruido: la corrección de "
                     "rampa no cambia el resultado. Se reporta el ajuste principal.")
        else:
            concl = ("Algún parámetro cambia más de lo que explica el ruido al quitar los datos antes de 10·t1: el resultado "
                     "depende del tramo inicial. Reporta el ajuste desde 10·t1 (o explica por qué no) y menciona la diferencia.")
            lag = ok[r2["model"]].get("autocorrelacion_lag1")
            if lag is not None and lag > 0.5:
                concl += (f" Ojo: los residuos del ajuste principal tienen tendencia (ρ₁ = {lag:.2f}), así que el modelo no "
                          "reproduce exactamente la forma de la curva y sus IC solo reflejan el ruido. Al quitar el tramo "
                          "inicial cambia el ajuste aunque la rampa no sesgue: la diferencia mezcla el efecto de la rampa con "
                          "la falta de ajuste del modelo y con la dependencia de los parámetros de la ventana medida. "
                          "Compara el cambio relativo (%) con lo que es relevante para tu conclusión.")
        info["modelos"][r2["model"]] = {"parametros": comp, "consistente": bool(consistent) if comparable else None,
                                         "conclusion": concl, "rms_pct": (r2.get("todos") or {}).get("rms_pct")}
    return info


# Endpoints
@app.get("/api/status")
async def status():
    # Modelos de «Recomendado»: todos menos "auto" y FractionalZener en creep
    rec = {t: [m for m in available_models(t) if m != "auto" and not (t == "creep" and m == "FractionalZener")]
           for t in ("creep", "relaxation", "saos", "steady")}
    return {"pyrheo": PYRHEO, "import_error": IMPORT_ERROR, "models": {t: available_models(t) for t in ("creep", "relaxation", "saos", "steady")},
            "recommend_models": rec}


@app.post("/api/preview")
def preview(file: UploadFile = File(...), sheet: str = Form(""), sample: str = Form("")):
    tb = load_table(file, file.file.read(), sheet, sample)
    df = tb["df"]
    head = df.head(8).astype(object).where(df.head(8).notna(), None)
    guess = guess_fime(df) if tb["fime"] else guess_columns([str(c) for c in df.columns])
    return {"columns": [str(c) for c in df.columns], "rows": len(df), "head": head.values.tolist(),
            "sheets": tb["sheets"], "sheet": tb["sheet"], "samples": tb["samples"], "sample": tb["sample"],
            "format": "FIME" if tb["fime"] else "", "guess": guess}


@app.post("/api/fit")
def fit(file: UploadFile = File(...), test: str = Form(...), x_col: str = Form(...),
              y_col: str = Form(...), y2_col: str = Form(""), models: str = Form(...),
              sheet: str = Form(""), sample: str = Form(""), trim: str = Form("0"), weighting: str = Form("decada"),
              tolerancia: str = Form("1"), sensitivity: str = Form("1")):
    if test not in ("creep", "relaxation", "saos", "steady"):
        raise HTTPException(400, "Tipo de ensayo no válido.")
    if weighting not in WEIGHTING:
        raise HTTPException(400, "Ponderación no válida.")
    try:
        tol = float(tolerancia)
    except ValueError:
        tol = float("nan")
    if not (0 < tol <= 50):
        raise HTTPException(400, "La incertidumbre de medición debe estar entre 0 y 50 %.")
    ms = _model_list(models, available_models(test))
    tb = load_table(file, file.file.read(), sheet, sample)
    df = tb["df"]
    ramp = None
    if tb["fime"] and test in ("creep", "relaxation") and trim == "1":
        df, ramp = fime_segment(df, test)
    cols = [x_col, y_col] + ([y2_col] if test == "saos" else [])
    if test == "saos" and not y2_col:
        raise HTTPException(400, "SAOS necesita G′ y G″.")
    if len(set(cols)) < len(cols):
        raise HTTPException(400, "Elige columnas distintas para cada variable.")
    try:
        data = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    except KeyError:
        raise HTTPException(400, "Alguna columna elegida no existe en el archivo.")
    data = data[(data > 0).all(axis=1)].sort_values(x_col)  # solo valores positivos
    if not tb["fime"] and test == "relaxation" and trim == "1" and len(data):
        ip = int(np.argmax(data[y_col].to_numpy()))
        if ip > 0:  # hay carga antes del pico: se corta y el tiempo cuenta desde el pico
            data = data.iloc[ip:].copy()
            data[x_col] = data[x_col] - data[x_col].iloc[0]
            data = data[data[x_col] > 0]
    if len(data) < 5:
        raise HTTPException(400, "Quedaron menos de 5 puntos válidos (positivos y numéricos).")
    F = _bin_and_fit(test, data, x_col, cols[1:], weighting, ms)
    n_raw, x_all, x, ys, counts, results = F["n_raw"], F["x_all"], F["x"], F["ys"], F["counts"], F["results"]
    recommendation = recommend(results, len(np.concatenate(ys)), tol)
    sens = None
    if ramp and sensitivity == "1":
        sens = ramp_sensitivity(test, data, x_col, cols[1:], weighting, ramp, results, recommendation)

    decades = float(np.log10(x_all.max() / x_all.min())) if len(x_all) > 1 else 0.0
    reduction = (f"Se promediaron las {n_raw} observaciones en {len(x)} intervalos logarítmicos "
                 f"(~{len(x) / decades:.0f} por década); " if len(x) < n_raw else f"Se usaron las {n_raw} observaciones; ")
    resp = {"n": len(x), "n_raw": n_raw, "x": x.tolist(), "ys": [y.tolist() for y in ys], "counts": counts.tolist(),
            "results": results, "pyrheo": PYRHEO, "weighting": weighting, "recomendacion": recommendation,
            "sensibilidad_rampa": sens,
            "preprocesamiento": {
                "rampa": ramp, "origen_del_tiempo": ("mitad de la rampa, t - t1/2 (Zapas-Craft; superposición de Boltzmann)"
                                                      if ramp else "el del archivo"),
                "datos_desde": "fin de la rampa" if ramp else "inicio del archivo",
                "ventana_s": [float(x_all.min()), float(x_all.max())], "observaciones": n_raw, "intervalos": len(x),
                "filtro": "solo valores numéricos y positivos", "ponderacion": F["ponderacion"]},
            "settings": {**fit_settings(test), "intervalos_logaritmicos": len(x), "observaciones": n_raw,
                         "reduccion": "promedio de todas las observaciones dentro de cada intervalo de igual ancho en log10(x)",
                         "ponderacion": WEIGHTING[weighting], "incertidumbre_medicion_pct": tol, "filtro": "solo valores positivos",
                         "metricas_todos": "RMS relativo y percentil 95 del error relativo absoluto sobre TODAS las observaciones válidas"}}
    weight_txt = {"decada": "ponderación: igual peso por década. ",
                  "todos": "ponderación: todas las observaciones (cada intervalo pesa según cuántas promedia). ",
                  "incertidumbre": "ponderación: 1/SE² de cada intervalo (incertidumbre del promedio). "}[weighting]
    if tb["fime"] and test in ("creep", "relaxation"):
        resp["modo"] = "tension"
        resp["axes"] = ["t [s]", "D(t) [1/MPa]" if test == "creep" else "E(t) [MPa]"]
        resp["rampa"] = ramp
        resp["note"] = (f"Muestra {tb['sample']}. " +
                        (f"Rampa de carga de {ramp['duracion_s']:.3g} s: el tiempo se mide desde la mitad de la rampa "
                         "(superposición de Boltzmann) y se usan los datos desde su final. " if ramp else
                         "Sin corrección de rampa: los primeros segundos están sesgados por la carga. ") +
                        ("D(t) = Deformación/Tensión, complianza de creep en tensión, en 1/MPa. " if test == "creep" else
                         "E(t) = Tensión/Deformación, módulo de relajación en tensión, en MPa. ") +
                        "pyRheo llama G a sus parámetros de módulo; aquí son módulos de tensión. " +
                        reduction + weight_txt)
        resp["aviso_deformacion"] = ("Deformación nominal: calculada con el desplazamiento del cabezal (separación de mordazas), "
                                     "no con extensómetro. D(t) y E(t) son APARENTES: incluyen la deformación en las mordazas "
                                     "y cualquier deslizamiento. ISO 899-1 exige extensómetro para datos de diseño y acepta la "
                                     "separación de mordazas para investigación o control de calidad. Repórtalo como limitación.")
    else:
        resp["axes"] = [x_col, f"{y_col} / {y2_col}" if test == "saos" else y_col]
        resp["note"] = reduction + weight_txt
    return resp


@app.post("/api/tensile")
def tensile(file: UploadFile = File(...), sheet: str = Form(""), x_col: str = Form(""), y_col: str = Form(""),
                  secant: float = Form(1.0), strain_unit: str = Form("pct"), stress_unit: str = Form("MPa"),
                  hyper_max: str = Form("")):
    """Analiza un ensayo de tensión según ASTM D638-14, con deformación en % y esfuerzo en MPa."""
    if not (0 < secant <= 100):
        raise HTTPException(400, "La deformación designada para el módulo secante debe estar entre 0 y 100 %.")
    try:
        hmax = float(hyper_max) if str(hyper_max).strip() else None
    except ValueError:
        raise HTTPException(400, "La deformación máxima del ajuste hiperelástico debe ser un número.")
    if hmax is not None and not (0 < hmax < np.inf):
        raise HTTPException(400, "La deformación máxima del ajuste hiperelástico debe ser mayor que 0 %.")
    STRAIN = {"pct": 1.0, "frac": 100.0}
    STRESS = {"MPa": 1.0, "kPa": 1e-3, "Pa": 1e-6}
    if strain_unit not in STRAIN or stress_unit not in STRESS:
        raise HTTPException(400, "Unidades no válidas.")
    tb = load_table(file, file.file.read(), sheet, "")
    series = {}
    if tb["fime"]:
        for label, d in tb["all"].items():
            m = fime_meta(d)
            col = lambda p: next((c for c in d.columns if _norm(c).startswith(p)), None)
            fcol, xcol = col("fuerza"), col("desplazamiento")
            dd = d.dropna(subset=[m["e"], m["s"]])
            series[label] = dict(strain_pct=dd[m["e"]], stress=dd[m["s"]], time=dd[m["t"]],
                                 force=dd[fcol] if fcol else None, disp=dd[xcol] if xcol else None)
    else:
        if x_col and x_col == y_col:
            raise HTTPException(400, "Elige columnas distintas para cada variable.")
        try:
            dd = tb["df"][[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
        except KeyError:
            raise HTTPException(400, "Elige las columnas de deformación y esfuerzo.")
        series["M1"] = dict(strain_pct=dd[x_col] * STRAIN[strain_unit], stress=dd[y_col] * STRESS[stress_unit])
    out, errors = [], []
    for label, kw in series.items():
        kw = {k: (None if v is None else pd.to_numeric(v, errors="coerce").to_numpy(float)) for k, v in kw.items()}
        try:
            r = tensile_d638.analyze(secant_pct=secant, hyper_max_pct=hmax, **kw)
        except Exception as e:
            errors.append({"sample": label, "error": str(e)})
            continue
        # claves cortas para la gráfica, el CSV y el código Python
        r.update(sample=label, strain=r["deformacion"], stress=r["esfuerzo"], E=r["modulo"]["valor"],
                 sigma_max=r["resistencia_tension"], eps_break=r["ruptura"]["deformacion"])
        out.append(r)
    if not out:
        raise HTTPException(400, "No encontré datos suficientes de esfuerzo y deformación." +
                            (" " + "; ".join(f"{e['sample']}: {e['error']}" for e in errors) if errors else ""))
    checks = tensile_d638.checks(out)
    if not tb["fime"]:
        emax = max(max(r["deformacion"]) for r in out)
        checks.insert(0, {"clausula": "Unidades", "estado": "aviso" if (strain_unit == "pct" and emax < 1) else "info",
                          "texto": f"Unidades de entrada: deformación en {'%' if strain_unit == 'pct' else 'fracción (mm/mm)'}, esfuerzo en "
                                   f"{stress_unit}; los resultados se reportan en % y MPa." +
                                   (f" La deformación máxima es {emax:.3g} %: si tus datos están en mm/mm, elige «fracción»."
                                    if strain_unit == "pct" and emax < 1 else "")})
    return {"results": out, "errors": errors, "format": "FIME" if tb["fime"] else "", "norma": tensile_d638.NORMA,
            "resumen": tensile_d638.summarize(out), "verificaciones": checks,
            "hiperelastico_resumen": hiperelastico.summarize(out), "hiperelastico_alcance": hiperelastico.ALCANCE,
            "implementacion": tensile_d638.IMPLEMENTACION, "secante_designada": secant,
            "unidades_entrada": None if tb["fime"] else {"deformacion": strain_unit, "esfuerzo": stress_unit}}


class PredictIn(BaseModel):
    model: str
    params: Dict[str, float]
    target: str  # "saos", "relaxation" o "creep"
    x_min: float  # x de 10^x_min a 10^x_max
    x_max: float
    n: int = 200


@app.post("/api/predict")
def predict(q: PredictIn):
    """Evalúa un modelo ajustado en otra respuesta."""
    if q.target not in ("saos", "relaxation", "creep"):
        raise HTTPException(400, "Respuesta no válida.")
    if not (-12 <= q.x_min < q.x_max <= 12) or not (10 <= q.n <= 1000):
        raise HTTPException(400, "Revisa el rango: mínimo < máximo, entre 10^-12 y 10^12, con 10 a 1000 puntos.")
    x = np.logspace(q.x_min, q.x_max, q.n)
    try:
        ys = predict_response(q.model, q.params, q.target, x)
    except Exception as e:
        raise HTTPException(400, str(e))
    clean = lambda v: [float(a) if np.isfinite(a) and a > 0 else None for a in v]
    return {"x": x.tolist(), "ys": [clean(y) for y in ys], "target": q.target, "model": q.model}


ALPHA_MODELS = ("SpringPot", "FractionalMaxwellGel", "FractionalKelvinVoigtS", "FractionalZenerSolidS")


class AlphaIn(BaseModel):
    test: str  # "creep" o "relaxation"
    model: str
    params: Dict[str, float]  # parámetros ajustados de pyRheo
    alpha: float
    x: List[float]


@app.post("/api/alpha")
def alpha_curve(q: AlphaIn):
    """Evalúa el modelo con otro alpha y los demás parámetros del doctor fijos."""
    if not PYRHEO:
        raise HTTPException(400, "Necesita pyRheo instalado en el servidor.")
    if q.test not in ("creep", "relaxation") or q.model not in ALPHA_MODELS:
        raise HTTPException(400, "Modelo no válido.")
    if not (0.01 <= q.alpha <= 0.99):
        raise HTTPException(400, "α debe estar entre 0.01 y 0.99.")
    x = np.asarray(q.x, float)
    if not (1 <= len(x) <= 2000) or not np.all(np.isfinite(x) & (x > 0)):
        raise HTTPException(400, "Los tiempos deben ser positivos (de 1 a 2000 valores).")
    try:
        prim = {**modelos_doctor.to_doctor(q.test, q.model, q.params)[0], "alpha": q.alpha}
        y = model_eval(q.test, q.model, modelos_doctor.to_native(q.test, q.model, prim), x)
    except Exception as e:
        raise HTTPException(400, str(e))
    return {"y": [float(v) if np.isfinite(v) and v > 0 else None for v in y],
            "fijos": {k: v for k, v in prim.items() if k != "alpha"}}


# Pestaña «Orden fraccionario»: parámetros que da el usuario (sin alpha)
FRAC_KEYS = {"SpringPot": ("V",), "FractionalMaxwellGel": ("E", "tau"), "FractionalKelvinVoigtS": ("E", "tau"),
             "FractionalZenerSolidS": ("E_r", "E_u", "tau_sigma")}


class FracIn(BaseModel):
    response: str  # "relaxation", "creep" o "saos"
    model: str
    params: Dict[str, float]
    alpha: float
    x_min: float  # log10
    x_max: float
    n: int = 200


@app.post("/api/fraccionario")
def frac_curve(q: FracIn):
    """Curva del modelo con E, tau y alpha dados."""
    if not PYRHEO:
        raise HTTPException(400, "Necesita pyRheo instalado en el servidor.")
    if q.response not in ("creep", "relaxation", "saos") or q.model not in FRAC_KEYS:
        raise HTTPException(400, "Modelo o respuesta no válidos.")
    if not (0 <= q.alpha <= 1):
        raise HTTPException(400, "α debe estar entre 0 y 1.")
    p = {k: float(q.params.get(k, float("nan"))) for k in FRAC_KEYS[q.model]}
    if not all(np.isfinite(v) and v > 0 for v in p.values()):
        raise HTTPException(400, "Los parámetros deben ser números positivos.")
    if q.model == "FractionalZenerSolidS" and not p["E_u"] > p["E_r"]:
        raise HTTPException(400, "Eu debe ser mayor que Er.")
    if not (-8 <= q.x_min < q.x_max <= 8 and q.x_max - q.x_min <= 12):
        raise HTTPException(400, "Revisa el rango: el mínimo debe ser menor que el máximo (entre 10^-8 y 10^8, hasta 12 décadas).")
    if not (20 <= q.n <= 400):
        raise HTTPException(400, "Usa de 20 a 400 puntos.")
    x = np.logspace(q.x_min, q.x_max, q.n)
    if len(np.unique(x)) < q.n:
        raise HTTPException(400, "El rango es demasiado angosto para tantos puntos: amplíalo.")
    d = {**p, "alpha": q.alpha}
    ys = fraccionario.curve(q.response, q.model, p, q.alpha, x)
    try:
        der = (modelos_doctor.derived("relaxation", q.model, d) if q.model == "FractionalZenerSolidS" and q.alpha > 0
               else {"V": p["E"] * p["tau"] ** q.alpha} if "E" in p else {})
    except (OverflowError, ZeroDivisionError):
        der = {}  # tau_epsilon se va al infinito con alpha muy pequeña
    der = {k: float(v) for k, v in der.items() if np.isfinite(v)}
    # 0 es un valor físico (resorte o amortiguador ideal); None, un valor que no se pudo calcular
    return {"x": x.tolist(), "ys": [[float(v) if np.isfinite(v) and v >= 0 else None for v in c] for c in ys], "derivados": der}


# Pestaña «Graficar datos»
_PLOT_CACHE, _PLOT_LOCK = OrderedDict(), threading.Lock()  # últimos archivos leídos


def _cached_table(upload, raw, sheet):
    """load_table con caché: cada cambio de opciones vuelve a mandar el mismo archivo."""
    base = (hashlib.sha1(raw).hexdigest(), (upload.filename or "").lower().rsplit(".", 1)[-1])
    with _PLOT_LOCK:
        if base + (sheet,) in _PLOT_CACHE:
            _PLOT_CACHE.move_to_end(base + (sheet,))
            return _PLOT_CACHE[base + (sheet,)]
    tb = load_table(upload, raw, sheet, "", single=True)
    with _PLOT_LOCK:
        for k in {sheet, tb["sheet"]}:  # «» es la primera hoja
            _PLOT_CACHE[base + (k,)] = tb
        while len(_PLOT_CACHE) > 4:
            _PLOT_CACHE.popitem(last=False)
    return tb


@app.post("/api/graficar")
def plot_data(file: UploadFile = File(...), sheet: str = Form(""), var: str = Form("auto"), rampa: str = Form("1"),
              incluir: str = Form("")):
    """Curvas de cada probeta de un archivo FIME y, con dos o más probetas, su media."""
    if var not in ("auto", *graficar.VARIABLES):
        raise HTTPException(400, "Variable no válida.")
    tb = _cached_table(file, file.file.read(), sheet)
    if not tb["fime"]:
        raise HTTPException(400, "No encontré columnas de tiempo, tensión y deformación. Esta pestaña lee el formato del "
                                 "laboratorio (fila 1 con M1, M2…; fila 2 con Tiempo, Tensión y Deformación; fila 3 con las "
                                 "unidades) o encabezados con la probeta en el nombre, como Tiempo_M1, Tension_M1 y "
                                 "Deformacion_M1.")
    tipo = classify_fime(next(iter(tb["all"].values())))
    if var == "auto":
        var = {"relaxation": "E", "creep": "D"}.get(tipo, "sigma")
    try:
        sel = set(json.loads(incluir)) if incluir.strip() else set(tb["all"])
    except (ValueError, TypeError):
        raise HTTPException(400, "Lista de probetas no válida.")
    probetas, curves, notas = [], [], [f"Unidades: {n}" for n in tb.get("unidades", [])]
    for label, d in tb["all"].items():
        ramp = None
        if rampa == "1" and tipo in ("relaxation", "creep"):
            try:
                d, ramp = fime_segment(d, tipo)
            except Exception:
                notas.append(f"{label}: no se pudo identificar la rampa de carga; se usó el tiempo del archivo.")
        m = fime_meta(d)
        fcol = next((c for c in d.columns if _norm(c).startswith("fuerza")), None)
        num = lambda c: pd.to_numeric(d[c], errors="coerce").to_numpy(float) if c else np.full(len(d), np.nan)
        t, y = graficar.series(num(m["t"]), num(m["s"]), num(m["e"]), num(fcol), var)
        o = np.argsort(t, kind="stable")
        t, y = t[o], y[o]
        if len(t) < 2:
            notas.append(f"{label}: sin datos válidos de esta variable.")
            continue
        i = graficar.thin_idx(t)
        probetas.append({"nombre": label, "t": t[i].tolist(), "y": y[i].tolist(), "observaciones": len(t),
                         "incluida": label in sel, "rampa": ramp})
        if label in sel:
            curves.append((t, y))
    if not probetas:
        raise HTTPException(400, "No encontré datos válidos de esa variable en ninguna probeta.")
    media = graficar.mean_curve(curves) if len(curves) >= 2 else None
    name, unit = graficar.VARIABLES[var]
    if tipo in ("relaxation", "creep"):
        notas.insert(0, ("Tiempo desde la mitad de la rampa de carga y datos desde su final, como en «Ajuste de datos»."
                         if rampa == "1" else "Sin corrección de rampa: tiempo y datos tal como vienen en el archivo."))
    notas.append(f"Se dibujan hasta {2 * graficar.MAX_SHOW} puntos por probeta; la media usa todas las observaciones.")
    return {"tipo": tipo, "var": var, "eje_x": "t [s]", "eje_y": f"{name} [{unit}]", "probetas": probetas, "media": media,
            "nota_media": graficar.NOTA_MEDIA, "notas": notas, "hojas": tb["sheets"], "hoja": tb["sheet"],
            "variables": {k: f"{n} [{u}]" for k, (n, u) in graficar.VARIABLES.items()}}


# Pestaña experimental «Conformable»
CONF_MODELS = ("SpringPot", "ConformableMaxwell", "ConformableKelvinVoigt", "ConformableZener")
CONF_PER_DEC = 15  # intervalos logarítmicos por década


def _nums(a):
    return [float(v) if np.isfinite(v) else None for v in np.asarray(a, float)]


def conf_series(tb, test, sample, t_min):
    """E(t) o D(t) con la rampa corregida, desde t_min, promediada en CONF_PER_DEC intervalos por década.
    Con sample = "media", media y desviación estándar (n - 1) de las probetas en el tiempo que comparten."""
    labels = list(tb["all"]) if sample == "media" else [sample]
    if any(lb not in tb["all"] for lb in labels):
        raise HTTPException(400, f"No existe la probeta {sample}.")
    col = G_NAME if test == "relaxation" else J_NAME
    cur = []
    for lb in labels:
        d, _ = fime_segment(tb["all"][lb], test)
        m = fime_meta(d)
        dd = d[[m["t"], col]].apply(pd.to_numeric, errors="coerce").dropna()
        dd = dd[(dd[m["t"]] >= t_min) & (dd[col] > 0)]
        cur.append((dd[m["t"]].to_numpy(float), dd[col].to_numpy(float)))
    if any(len(t) < 5 for t, _ in cur):
        raise HTTPException(400, f"Quedan menos de 5 puntos desde {t_min:g} s en alguna probeta.")
    lo, hi = max(t.min() for t, _ in cur), min(t.max() for t, _ in cur)
    if not hi > lo:
        raise HTTPException(400, "Las probetas no comparten ningún intervalo de tiempo.")
    nb = max(int(round(np.log10(hi / lo) * CONF_PER_DEC)), 2)
    edges = np.logspace(np.log10(lo), np.log10(hi), nb + 1)
    Y, lt, cnt_all = [], np.zeros(nb), np.zeros(nb)
    for t, y in cur:
        sel = (t >= lo) & (t <= hi)
        b = np.clip(np.searchsorted(edges, t[sel], side="right") - 1, 0, nb - 1)
        cnt = np.bincount(b, minlength=nb)
        with np.errstate(all="ignore"):
            Y.append(np.bincount(b, y[sel], nb) / cnt)
        lt += np.bincount(b, np.log(t[sel]), nb)
        cnt_all += cnt
    Y = np.vstack(Y)
    keep = np.isfinite(Y).all(axis=0)
    if keep.sum() < 5:
        raise HTTPException(400, f"Quedan menos de 5 puntos desde {t_min:g} s en alguna probeta.")
    Y = Y[:, keep]
    sd = Y.std(axis=0, ddof=1) if len(labels) > 1 else np.full(Y.shape[1], np.nan)
    return np.exp(lt[keep] / cnt_all[keep]), Y.mean(axis=0), sd, labels


def _conf_test(test, t, y, sd, labels, sample):
    models = [m for m in CONF_MODELS if test in engine.CONF_TESTS[m]]
    fits = [engine.fit_conformable(test, m, t, y) for m in models]
    grid = np.logspace(np.log10(t.min()), np.log10(t.max()), 200)
    for r in fits:
        if "error" not in r:
            r["curva"] = _nums(engine.conf_eval(test, r["model"], r["params"], grid))
    ok = [r for r in fits if "error" not in r]
    for crit in ("aicc", "bic"):
        vals = [r[crit] for r in ok if r[crit] is not None]
        for r in ok:
            r["delta_" + crit] = r[crit] - min(vals) if r[crit] is not None and vals else None
    perfil = {m: engine.conf_profile(test, m, t, y) for m in models if m != "SpringPot"}
    return {"t": _nums(t), "y": _nums(y), "sd": _nums(sd), "probetas": labels, "muestra": sample, "fits": fits,
            "curva_t": _nums(grid), "perfil": {"alpha": list(engine.CONF_PROFILE), **perfil}}


@app.post("/api/conformable")
def conformable(relax: Optional[UploadFile] = File(None), creep: Optional[UploadFile] = File(None),
                relax_sheet: str = Form(""), creep_sheet: str = Form(""), relax_sample: str = Form("media"),
                creep_sample: str = Form("media"), t_min: str = Form("10")):
    """Springpot y modelos conformables en relajación y creep, predicción cruzada y producto E·D."""
    try:
        tmin = float(t_min)
    except ValueError:
        tmin = float("nan")
    if not (tmin > 0):
        raise HTTPException(400, "El tiempo mínimo debe ser mayor que 0 s.")
    if relax is None and creep is None:
        raise HTTPException(400, "Sube un archivo de relajación, uno de creep o ambos.")
    out, notas = {"t_min": tmin}, []
    for test, up, sheet, sample in (("relaxation", relax, relax_sheet, relax_sample), ("creep", creep, creep_sheet, creep_sample)):
        if up is None:
            continue
        name = "relajación" if test == "relaxation" else "creep"
        tb = _cached_table(up, up.file.read(), sheet)
        if not tb["fime"]:
            raise HTTPException(400, f"El archivo de {name} no tiene columnas de tiempo, tensión y deformación por probeta "
                                     "(formato del laboratorio o encabezados como Tiempo_M1, Tension_M1, Deformacion_M1).")
        kind = classify_fime(next(iter(tb["all"].values())))
        if kind and kind != test:
            notas.append(f"El archivo de {name} parece de {'relajación' if kind == 'relaxation' else 'creep' if kind == 'creep' else 'tensión'}.")
        if sample != "media" and sample not in tb["all"]:
            sample = "media"
        t, y, sd, labels = conf_series(tb, test, sample, tmin)
        out[test] = {**_conf_test(test, t, y, sd, labels, sample), "archivo": up.filename, "hojas": tb["sheets"],
                     "hoja": tb["sheet"], "todas": list(tb["all"])}
    R, C = out.get("relaxation"), out.get("creep")
    if R and C:
        # Cada ensayo se ajusta solo; la predicción usa los parámetros del otro
        tr, yr = np.array(R["t"], float), np.array(R["y"], float)
        tc, yc = np.array(C["t"], float), np.array(C["y"], float)
        pr = {r["model"]: r["params"] for r in R["fits"] if "error" not in r}
        pc = {r["model"]: r["params"] for r in C["fits"] if "error" not in r}
        cruz = {"creep_desde_relajacion": {}, "relajacion_desde_creep": {}, "curva_t": C["curva_t"]}
        for m in CONF_MODELS:
            if m in pr:
                pred = engine.conf_eval("creep", m, pr[m], tc)
                cruz["creep_desde_relajacion"][m] = {
                    "pred": _nums(pred), "error_pct": _nums((pred / yc - 1) * 100), **engine.conf_cross(pred, yc),
                    "curva": _nums(engine.conf_eval("creep", m, pr[m], np.array(C["curva_t"], float)))}
            if m in pc and "relaxation" in engine.CONF_TESTS[m]:
                pred = engine.conf_eval("relaxation", m, pc[m], tr)
                cruz["relajacion_desde_creep"][m] = {"pred": _nums(pred), "error_pct": _nums((pred / yr - 1) * 100),
                                                     **engine.conf_cross(pred, yr)}
        out["cruzada"] = cruz
        both = (tr >= tc.min()) & (tr <= tc.max())
        ted = tr[both]
        ed = yr[both] * np.exp(np.interp(np.log(ted), np.log(tc), np.log(yc)))  # D interpolada en log-log
        grid = np.array(R["curva_t"], float)
        out["producto"] = {"t": _nums(ted), "ed": _nums(ed), "t_modelo": _nums(grid),
                           "modelos": {m: _nums(engine.conf_product(m, pr[m], grid)) for m in CONF_MODELS if m in pr}}
    notas += [f"Tiempo desde la mitad de la rampa de carga, datos desde {tmin:g} s, promediados en {CONF_PER_DEC} intervalos "
              "logarítmicos por década; con «media», media de las probetas en el tiempo que comparten.",
              "Ajuste con residuo relativo (dato − modelo)/dato, 12 arranques (τ0 = 1, 1e2, 1e4 y 1e7 s por α0 = 0.05, 0.2 y "
              "0.5), módulos y τ en escala logarítmica, 1e-6 ≤ τ ≤ 1e12 s y 0.003 ≤ α ≤ 0.997. IC 95 % = ±1.96 EE con "
              "s²(JᵀJ)⁻¹. AICc y BIC con la suma de cuadrados relativa.",
              "El C-Kelvin-Voigt no relaja (E constante para t > 0): solo se ajusta en creep.",
              "Pestaña experimental: estos modelos y su ajuste no están normados por ASTM."]
    out["notas"] = notas
    return out


# Pestaña «Interconversión»: ajuste a la relajación y D(t) predicha con Talbot
IC_GRID = 200


def _ic_load(up, sheet, test, sample, tmin):
    name = "relajación" if test == "relaxation" else "creep"
    tb = _cached_table(up, up.file.read(), sheet)
    if not tb["fime"]:
        raise HTTPException(400, f"El archivo de {name} no tiene columnas de tiempo, tensión y deformación por probeta "
                                 "(formato del laboratorio o encabezados como Tiempo_M1, Tension_M1, Deformacion_M1).")
    nota = None
    kind = classify_fime(next(iter(tb["all"].values())))
    if kind and kind != test:
        nota = f"El archivo de {name} parece de {'relajación' if kind == 'relaxation' else 'creep' if kind == 'creep' else 'tensión'}."
    if sample != "media" and sample not in tb["all"]:
        sample = "media"
    t, y, sd, labels = conf_series(tb, test, sample, tmin)
    return {"t": _nums(t), "y": _nums(y), "sd": _nums(sd), "probetas": labels, "muestra": sample, "archivo": up.filename,
            "hojas": tb["sheets"], "hoja": tb["sheet"]}, t, y, nota


@app.post("/api/interconversion")
def interconversion_api(relax: UploadFile = File(...), creep: Optional[UploadFile] = File(None), models: str = Form("[]"),
                        relax_sheet: str = Form(""), creep_sheet: str = Form(""), relax_sample: str = Form("media"),
                        creep_sample: str = Form("media"), t_min: str = Form("10")):
    """Ajusta modelos a E(t) y predice D(t) = L^-1{1/[s^2 Ê(s)]}; con creep medido, el error de la predicción."""
    try:
        tmin = float(t_min)
    except ValueError:
        tmin = float("nan")
    if not (tmin > 0):
        raise HTTPException(400, "El tiempo mínimo debe ser mayor que 0 s.")
    ms = _model_list(models, interconversion.MODELS)
    notas = []
    R, tr, yr, n1 = _ic_load(relax, relax_sheet, "relaxation", relax_sample, tmin)
    C, tc, yc, n2 = _ic_load(creep, creep_sheet, "creep", creep_sample, tmin) if creep is not None else (None, None, None, None)
    notas += [n for n in (n1, n2) if n]
    grid_r = np.logspace(np.log10(tr.min()), np.log10(tr.max()), IC_GRID)
    span = (tc.min(), tc.max()) if C else (tr.min(), tr.max())
    grid_c = np.logspace(np.log10(span[0]), np.log10(span[1]), IC_GRID)
    fits = []
    for m in ms:
        f = interconversion.fit_relaxation(m, tr, yr)
        if "error" not in f:
            p = f["params"]
            f["curva"] = _nums(interconversion.relax_eval(m, p, grid_r))
            d, metodo = interconversion.creep_pred(m, p, grid_c)
            f["creep"] = {"curva": _nums(d), "metodo": metodo,
                          "comprobacion_pct": interconversion.check_talbot(m, p, grid_c) if metodo == "Talbot" else None}
            if C:
                pred = interconversion.creep_pred(m, p, tc)[0]
                f["creep"].update({"pred": _nums(pred), "error_pct": _nums((pred / yc - 1) * 100),
                                   **interconversion.cross_error(pred, yc)})
        fits.append(f)
    notas += [f"Tiempo desde la mitad de la rampa de carga, datos desde {tmin:g} s, promediados en {CONF_PER_DEC} intervalos "
              "logarítmicos por década; con «media», media de las probetas en el tiempo que comparten.",
              "D(t) = L⁻¹{1/[s² Ê(s)]}: el springpot usa su fórmula analítica y los demás modelos el método de Talbot fijo "
              f"(Abate y Valkó, 2004) con {interconversion.TALBOT_M} nodos. «Comprobación» es la mayor diferencia entre Talbot "
              "y la forma cerrada de D(t), cuando existe.",
              f"Prony: E∞ y E_i ≥ 0 por mínimos cuadrados no negativos, con {interconversion.PRONY_PER_DEC} tiempos de "
              "relajación por década fijos; fuera del intervalo medido su D(t) no está respaldada por los datos.",
              "La interconversión supone un material lineal e invariante en el tiempo. No está normada por ASTM."]
    return {"relaxation": {**R, "curva_t": _nums(grid_r)}, "creep": C, "creep_t": _nums(grid_c), "fits": fits,
            "t_min": tmin, "notas": notas}


# Pestaña «Dieléctrico»
@app.post("/api/dielectrico")
def dielectric(file: UploadFile = File(...), x_col: str = Form(...), y_col: str = Form(...), y2_col: str = Form(...),
               models: str = Form(...), sheet: str = Form(""), x_unit: str = Form("Hz"), domain: str = Form("permitividad"),
               conduccion: str = Form("0"), tolerancia: str = Form("1"), f_min: str = Form(""), f_max: str = Form("")):
    if x_unit not in ("Hz", "rad/s") or domain not in ("permitividad", "modulo"):
        raise HTTPException(400, "Unidad o dominio no válidos.")
    try:
        tol = float(tolerancia)
        lo = float(f_min) if f_min.strip() else 0.0
        hi = float(f_max) if f_max.strip() else np.inf
    except ValueError:
        raise HTTPException(400, "Datos del formulario no válidos.")
    if not lo < hi:
        raise HTTPException(400, "La frecuencia mínima debe ser menor que la máxima.")
    if not (0 < tol <= 50):
        raise HTTPException(400, "La incertidumbre de medición debe estar entre 0 y 50 %.")
    ms = _model_list(models, dielectrico.MODELS)
    if len({x_col, y_col, y2_col}) < 3:
        raise HTTPException(400, "Elige columnas distintas para cada variable.")
    df = load_table(file, file.file.read(), sheet, "")["df"]
    try:
        data = df[[x_col, y_col, y2_col]].apply(pd.to_numeric, errors="coerce").dropna()
    except KeyError:
        raise HTTPException(400, "Alguna columna elegida no existe en el archivo.")
    notas = []
    if len(data) and (data[y2_col] < 0).mean() > 0.5:
        data[y2_col] = -data[y2_col]  # parte imaginaria con signo negativo (ε* = ε′ − iε″)
        notas.append("La parte imaginaria venía con signo negativo; se usó su valor absoluto (convención ε* = ε′ − iε″).")
    n0 = len(data)
    data = data[(data > 0).all(axis=1)].sort_values(x_col)
    if len(data) < n0:
        notas.append(f"Se descartaron {n0 - len(data)} filas con valores no positivos.")
    if len(data) > 2000:
        raise HTTPException(400, "El archivo tiene más de 2000 frecuencias.")
    x_all = data[x_col].to_numpy(float)
    used = (x_all >= lo) & (x_all <= hi)
    if used.sum() < 8:
        raise HTTPException(400, "Quedaron menos de 8 puntos válidos (positivos y numéricos) en el rango de frecuencias.")
    if not used.all():
        notas.append(f"Se ajustaron {int(used.sum())} de {len(x_all)} frecuencias (rango elegido); las demás se muestran en gris.")
    x = x_all[used]
    w = 2 * np.pi * x if x_unit == "Hz" else x
    y1, y2 = data[y_col].to_numpy(float)[used], data[y2_col].to_numpy(float)[used]
    cond = conduccion == "1"
    results, rec = dielectrico.fit_all(w, y1, y2, ms, domain, cond, tol)
    k = 2 * np.pi if x_unit == "Hz" else 1.0
    dielectrico.curves(results, x_all.min() * k / 3, x_all.max() * k * 3, domain)
    for r in results:
        if "curve_w" in r:
            r["curve_x"] = [v / k for v in r["curve_w"]]
            del r["curve_w"]
    return {"x": x_all.tolist(), "ys": [data[y_col].tolist(), data[y2_col].tolist()], "usado": used.tolist(), "x_fit": x.tolist(),
            "rango": [lo if lo > 0 else None, hi if np.isfinite(hi) else None],
            "x_unit": x_unit, "domain": domain, "conduccion": cond,
            "results": results, "recomendacion": rec, "notas": notas,
            "alcance": "La medición de ε′, ε″ y tan δ la cubre ASTM D150. El ajuste de modelos no está normado por ASTM."}


@app.get("/")
async def index():
    return FileResponse(FRONT / "index.html")


app.mount("/static", StaticFiles(directory=FRONT), name="static")
