"""Modelos de relajación dieléctrica y su ajuste.

Modelos tomados de pyDielectriX (Rentería-Baltiérrez, Puente-Córdova y Miranda-Valdez, Engineering with Computers
42, 100, 2026; https://github.com/FYanhira/pyDielectriX, licencia MIT, Copyright (c) 2025 FYanhira), reescritos:
ε′ y ε″ se ajustan juntos con un solo juego de parámetros y los intervalos de confianza de engine.py. El residuo de
cada parte se divide entre |ε*| medido (|M*| en módulo): error relativo en la magnitud y absoluto en la fase, como el
de un analizador de impedancia. Convención ε* = ε′ − iε″ (ε″ > 0) y M* = 1/ε* = M′ + iM″.

La medición de ε′, ε″ y tan δ la cubre ASTM D150; el ajuste de modelos no está normado por ASTM.
"""
import numpy as np
from scipy.optimize import least_squares

import engine

EPS0 = 8.8541878128e-12  # F/m

# nombre -> (nombre para mostrar, parámetros)
MODELS = {
    "Debye": ("Debye", ["eps_inf", "d_eps", "tau"]),
    "ColeCole": ("Cole-Cole", ["eps_inf", "d_eps", "tau", "alpha"]),
    "ColeDavidson": ("Cole-Davidson", ["eps_inf", "d_eps", "tau", "beta"]),
    "HavriliakNegami": ("Havriliak-Negami", ["eps_inf", "d_eps", "tau", "alpha", "beta"]),
    "Fraccional2CR": ("Fraccionario de dos elementos (2CR)", ["eps_inf", "d_eps", "tau1", "a1", "tau2", "a2"]),
    "DobleHN": ("Dos relajaciones (HN + HN)", ["eps_inf", "d_eps", "tau", "alpha", "beta", "d_eps_b", "tau_b", "alpha_b", "beta_b"]),
}
COND = ["sigma", "s"]  # término de conducción
ORDERS = ("alpha", "beta", "a1", "a2", "s", "alpha_b", "beta_b")
BOUNDED = tuple(n for n in ORDERS if n != "s")  # s = 1 es conducción de corriente directa, un valor físico
DEFAULT_TOL_PCT = 1.0  # valor inicial, no normado: ASTM no fija una tolerancia para este ajuste
SECOND = ("d_eps_b", "tau_b", "alpha_b", "beta_b")  # segunda relajación de DobleHN


def eps_star(model, p, w, cond=False):
    """ε*(ω) complejo (ε* = ε′ − iε″)."""
    w = np.asarray(w, float)
    iw = 1j * w
    if model == "Fraccional2CR":
        b = (iw * p["tau1"]) ** -p["a1"] + (iw * p["tau2"]) ** -p["a2"]
        e = p["eps_inf"] + p["d_eps"] - p["d_eps"] / (1 + b)
    else:
        a = p.get("alpha", 1.0)
        bb = p.get("beta", 1.0)
        e = p["eps_inf"] + p["d_eps"] / (1 + (iw * p["tau"]) ** a) ** bb
        if model == "DobleHN":
            e = e + p["d_eps_b"] / (1 + (iw * p["tau_b"]) ** p["alpha_b"]) ** p["beta_b"]
    if cond:
        # σ a ω = 1 rad/s; con s = 1 es conducción de corriente directa (ε″ = σ/(ε0 ω))
        e = e + (p["sigma"] / EPS0) * iw ** -p["s"]
    return e


def response(model, p, w, domain, cond=False):
    """(parte real, parte imaginaria positiva) en permitividad o módulo."""
    e = eps_star(model, p, w, cond)
    if domain == "modulo":
        m = 1 / e
        return np.real(m), np.imag(m)
    return np.real(e), -np.imag(e)


def peak_frequency(model, p, second=False):
    """Frecuencia del máximo de ε″ de una relajación [rad/s] (Havriliak-Negami y casos particulares)."""
    if model == "Fraccional2CR":
        return None
    sfx = "_b" if second else ""
    a, b = p.get("alpha" + sfx, 1.0), p.get("beta" + sfx, 1.0)
    r = np.sin(a * np.pi / (2 * (b + 1))) / np.sin(a * b * np.pi / (2 * (b + 1)))
    return float(r ** (1 / a) / p["tau" + sfx])


def _names(model, cond):
    return MODELS[model][1] + (COND if cond else [])


def _starts(model, cond, w, y1, y2, domain):
    """Valores iniciales: ε∞ y Δε de las mesetas, τ alrededor del pico de pérdida, varios órdenes."""
    if domain == "modulo":
        e = 1 / (y1 + 1j * y2)
        e1, e2 = np.real(e), -np.imag(e)
    else:
        e1, e2 = y1, y2
    hi, lo = float(np.median(e1[-3:])), float(np.median(e1[:3]))
    einf = max(min(hi, lo) * 0.9, 1e-6)
    de = max(abs(lo - hi), 0.05 * max(abs(lo), 1e-6))
    wpk = float(w[int(np.argmax(e2 * (w > 0)))]) if domain != "modulo" else float(w[int(np.argmax(y2))])
    taus = sorted({1 / wpk, *np.logspace(np.log10(1 / w.max()), np.log10(1 / w.min()), 5)})
    sig = float(max(e2[0] * w[0] * EPS0, 1e-30))
    out = []
    for tau in taus:
        base = {"eps_inf": einf, "d_eps": de, "tau": tau}
        if model == "Debye":
            cands = [base]
        elif model == "ColeCole":
            cands = [{**base, "alpha": a} for a in (0.5, 0.8, 0.99)]
        elif model == "ColeDavidson":
            cands = [{**base, "beta": b} for b in (0.4, 0.7, 0.99)]
        elif model == "HavriliakNegami":
            cands = [{**base, "alpha": a, "beta": b} for a in (0.5, 0.9) for b in (0.5, 0.9)]
        elif model == "DobleHN":
            # segunda relajación más rápida (o más lenta) que la principal
            cands = [{**base, "alpha": 0.8, "beta": 0.5, "d_eps_b": de / 3, "tau_b": tau * f, "alpha_b": 0.5, "beta_b": 0.9}
                     for f in (1e-2, 1e-3, 1e2)]
        else:
            cands = [{"eps_inf": einf, "d_eps": de, "tau1": tau, "a1": a1, "tau2": tau * f, "a2": a2}
                     for a1, a2, f in ((0.9, 0.3, 10.0), (0.5, 0.5, 100.0), (0.95, 0.6, 0.01))]
        for c in cands:
            if cond:
                out += [{**c, "sigma": sig, "s": s} for s in (0.7, 0.99)]
            else:
                out.append(c)
    return out


def _pack(names, p):
    return np.array([p[n] if n in ORDERS else np.log(p[n]) for n in names], float)


def _unpack(names, th):
    return {n: (float(v) if n in ORDERS else float(np.exp(v))) for n, v in zip(names, th)}


def _resid(model, cond, w, y1, y2, domain):
    m = np.hypot(y1, y2)  # |ε*| o |M*| medido

    def f(p):
        r1, r2 = response(model, p, w, domain, cond)
        with np.errstate(all="ignore"):
            out = np.concatenate([(y1 - r1) / m, (y2 - r2) / m])
        return np.where(np.isfinite(out), out, 1e3)
    return f


def fit_model(model, w, y1, y2, domain="permitividad", cond=False):
    """Ajusta un modelo a (y1, y2) en el dominio dado. w en rad/s."""
    names = _names(model, cond)
    res_fn = _resid(model, cond, w, y1, y2, domain)
    lb = np.array([0.0 if n in ORDERS else -np.inf for n in names])
    ub = np.array([1.0 if n in ORDERS else np.inf for n in names])
    lb[[i for i, n in enumerate(names) if n in ORDERS]] = 1e-3
    fun = lambda th: res_fn(_unpack(names, th))

    def run(th0, nfev):
        try:
            return least_squares(fun, th0, bounds=(lb, ub), x_scale="jac", max_nfev=nfev)
        except Exception:
            return None

    # pasada corta con todos los arranques; se terminan los 3 mejores
    short = [run(np.clip(_pack(names, p0), lb + 1e-9, ub - 1e-9), 60) for p0 in _starts(model, cond, w, y1, y2, domain)]
    short = sorted((r for r in short if r is not None and np.isfinite(r.cost)), key=lambda r: r.cost)[:3]
    full = [run(r.x, 3000) for r in short]
    best = min((r for r in full if r is not None), key=lambda r: r.cost, default=None)
    if best is None:
        raise RuntimeError("El ajuste no convergió.")
    p = _unpack(names, best.x)
    if model == "DobleHN" and peak_frequency(model, p, True) < peak_frequency(model, p):
        # la relajación principal es la del pico de menor frecuencia; la segunda, la del pico más alto
        for k1, k2 in (("d_eps", "d_eps_b"), ("tau", "tau_b"), ("alpha", "alpha_b"), ("beta", "beta_b")):
            p[k1], p[k2] = p[k2], p[k1]
    r = res_fn(p)
    with np.errstate(all="ignore"):
        unc, extra = engine._ci(names, [n in ORDERS for n in names], [p[n] for n in names], res_fn, bounded=BOUNDED)
        for n in names:  # los exponentes van de 0 a 1
            if n in ORDERS and unc[n]["inf"] is not None:
                unc[n]["inf"], unc[n]["sup"] = max(unc[n]["inf"], 0.0), min(unc[n]["sup"], 1.0)
        der = {"eps_s": engine._delta(lambda q: q["eps_inf"] + q["d_eps"] + q.get("d_eps_b", 0.0), extra)}
        if peak_frequency(model, p) is not None:
            der["f_pico"] = engine._delta(lambda q: peak_frequency(model, q) / (2 * np.pi), extra)
        if model == "DobleHN":
            der["f_pico_b"] = engine._delta(lambda q: peak_frequency(model, q, True) / (2 * np.pi), extra)
    n = len(y1)
    r1, r2 = response(model, p, w, domain, cond)

    def r2_of(y, yh):
        ss = float(np.sum((y - y.mean()) ** 2))
        return float(1 - np.sum((y - yh) ** 2) / ss) if ss > 0 else None

    ar = np.abs(r[np.isfinite(r)])
    return {"model": model + ("+cond" if cond else ""), "base": model, "conduccion": cond,
            "nombre": MODELS[model][0] + (" + conducción" if cond else ""),
            "params": p, "incertidumbre": unc, "derivados": der, "correlacion": engine._correlation(names, extra),
            "rss_w": float(r @ r), "todos": {"rms_pct": float(np.sqrt(np.mean(r ** 2)) * 100),
                                             "p95_pct": float(np.percentile(ar, 95) * 100)},
            "r2_real": r2_of(y1, r1), "r2_imag": r2_of(y2, r2),
            "resid": [(r[:n] * 100).tolist(), (r[n:] * 100).tolist()]}


def fit_all(w, y1, y2, models, domain="permitividad", cond=False, tol_pct=DEFAULT_TOL_PCT):
    out = []
    for m in models:
        try:
            out.append(fit_model(m, w, y1, y2, domain, cond))
        except Exception as e:
            out.append({"model": m, "nombre": MODELS[m][0], "error": str(e)})
    rec = engine.recommend(out, 2 * len(w), tol_pct)
    if rec and rec["regla"] == "bic":
        # ningún modelo llega a la incertidumbre: no se recomienda ninguno
        rec["sin_ajuste"] = True
        rec["rms_min"] = min(engine._rms_pct(r) for r in out if "error" not in r)
        rec["modelo_rms_min"] = min((r for r in out if "error" not in r), key=engine._rms_pct)["model"]
        for r in out:
            r["recomendado"] = False
    if rec:
        rec["criterio"] = (f"entre los modelos con todos sus parámetros determinados (IC 95 %: factor <= {engine.DET_FACTOR:g} "
                           f"en ε∞, Δε, τ y σ; semiancho <= {engine.DET_ORDER:g} en exponentes), el de menos parámetros "
                           f"cuyo error RMS, relativo a la magnitud |ε*| o |M*| medida, no supera la incertidumbre de medición indicada "
                           f"({tol_pct:g} %). Si ninguno "
                           "la alcanza, el de menor BIC. Criterio de interpretación, no normado por ASTM")
    return out, rec


def curves(results, w_min, w_max, domain, n=240):
    """Curvas de cada modelo en una malla logarítmica [rad/s]."""
    w = np.logspace(np.log10(w_min), np.log10(w_max), n)
    for r in results:
        if "error" in r:
            continue
        a, b = response(r["base"], r["params"], w, domain, r["conduccion"])
        r["curve_w"] = w.tolist()
        r["curve_y"] = [[float(v) if np.isfinite(v) else None for v in a], [float(v) if np.isfinite(v) else None for v in b]]
    return results
