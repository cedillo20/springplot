"""Curvas de cada probeta de un archivo FIME y su media, sin ajustar modelos."""
import numpy as np

# variable: (nombre, unidad)
VARIABLES = {
    "E": ("E(t) = Tensión/Deformación", "MPa"),
    "D": ("D(t) = Deformación/Tensión", "1/MPa"),
    "sigma": ("Tensión", "MPa"),
    "eps": ("Deformación", "%"),
    "fuerza": ("Fuerza", "N"),
}
MAX_SHOW = 1500  # puntos por probeta en cada malla (logarítmica y lineal)
N_BINS = 200  # intervalos logarítmicos de la media

NOTA_MEDIA = ("Media: en cada intervalo de igual ancho en log10(t) se promedian las observaciones de cada probeta, y luego "
              "se calcula la media y la desviación estándar muestral (n − 1) entre probetas, como en ASTM E2586. Solo se usa "
              "el tiempo que comparten todas las probetas. Promediar curvas por intervalos de tiempo no está normado por ASTM.")


def series(t, sigma, eps, fuerza, var):
    """(t, y) de la variable pedida, sin valores no finitos. sigma en MPa, eps en %."""
    with np.errstate(all="ignore"):
        y = {"E": np.where((eps > 0) & (sigma > 0), sigma / (eps / 100), np.nan),
             "D": np.where((eps > 0) & (sigma > 0), (eps / 100) / sigma, np.nan),
             "sigma": sigma, "eps": eps, "fuerza": fuerza}[var]
    ok = np.isfinite(t) & np.isfinite(y)
    return t[ok], y[ok]


def thin_idx(t, n=MAX_SHOW):
    """Índices para dibujar: n en malla logarítmica de t (t > 0) más n en malla lineal."""
    if len(t) <= 2 * n:
        return np.arange(len(t))
    lin = np.linspace(0, len(t) - 1, n).round().astype(int)
    pos = t > 0
    if pos.sum() < 2:
        return lin
    tp = t[pos]
    lg = np.searchsorted(t, np.logspace(np.log10(tp.min()), np.log10(tp.max()), n))
    return np.unique(np.clip(np.concatenate([lin, lg]), 0, len(t) - 1))


def mean_curve(curves, n_bins=N_BINS):
    """Media entre probetas. curves: lista de (t, y) con t creciente.
    Devuelve dict con t, media, s y n, o un dict con «motivo» si no hay tiempo común."""
    pos = [(t[t > 0], y[t > 0]) for t, y in curves]
    if any(len(t) < 2 for t, _ in pos):
        return {"motivo": "Alguna probeta no tiene datos con t > 0."}
    lo, hi = max(t.min() for t, _ in pos), min(t.max() for t, _ in pos)
    if not hi > lo:
        return {"motivo": "Las probetas no comparten ningún intervalo de tiempo."}
    edges = np.logspace(np.log10(lo), np.log10(hi), n_bins + 1)
    per, lt_sum, lt_n = [], np.zeros(n_bins), np.zeros(n_bins)
    for t, y in pos:
        sel = (t >= lo) & (t <= hi)
        b = np.clip(np.searchsorted(edges, t[sel], side="right") - 1, 0, n_bins - 1)
        cnt = np.bincount(b, minlength=n_bins)
        with np.errstate(all="ignore"):
            per.append(np.bincount(b, y[sel], n_bins) / cnt)
        lt_sum += np.bincount(b, np.log(t[sel]), n_bins)
        lt_n += cnt
    Y = np.vstack(per)
    keep = np.isfinite(Y).all(axis=0)  # intervalos con datos de todas las probetas
    if keep.sum() < 2:
        return {"motivo": "No hay suficientes intervalos de tiempo con datos de todas las probetas."}
    Y = Y[:, keep]
    return {"t": np.exp(lt_sum[keep] / lt_n[keep]).tolist(), "media": Y.mean(axis=0).tolist(),
            "s": Y.std(axis=0, ddof=1).tolist(), "n": len(curves), "ventana_s": [float(lo), float(hi)],
            "intervalos": int(keep.sum())}
