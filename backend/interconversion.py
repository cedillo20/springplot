"""Interconversión relajación → creep para la pestaña «Interconversión».

Se ajusta un modelo a E(t) y se predice D(t) con D̂(s) = 1/[s² Ê(s)] = 1/[s Q(s)], donde Q(s) = s Ê(s).
El springpot (Scott-Blair) usa su fórmula analítica; los demás modelos invierten D̂(s) con el método de Talbot fijo
(Abate y Valkó, 2004). La interconversión supone material lineal e invariante en el tiempo.
"""
import numpy as np
from scipy.optimize import least_squares, nnls

import fraccionario

TALBOT_M = 20  # nodos del contorno de Talbot
ALPHA_LIM = (0.01, 0.99)
Z95 = 1.96
MODELS = ("SpringPot", "Maxwell", "FractionalMaxwellGel", "FractionalKelvinVoigtS", "FractionalZenerSolidS", "Prony")
LABEL = {"SpringPot": "Springpot (Scott-Blair)", "Maxwell": "Maxwell clásico", "FractionalMaxwellGel": "FMM",
         "FractionalKelvinVoigtS": "KVF", "FractionalZenerSolidS": "ZFM", "Prony": "Prony (Maxwell generalizado)"}
PARAMS = {"SpringPot": ("V", "alpha"), "Maxwell": ("E", "tau"), "FractionalMaxwellGel": ("E", "tau", "alpha"),
          "FractionalKelvinVoigtS": ("E", "tau", "alpha"), "FractionalZenerSolidS": ("E_r", "E_u", "tau_sigma", "alpha")}


def talbot(F, t, M=TALBOT_M):
    """f(t) a partir de su transformada F(s) con el contorno de Talbot fijo (Abate y Valkó, 2004)."""
    t = np.atleast_1d(np.asarray(t, float))
    th = np.arange(1, M) * np.pi / M
    cot = 1 / np.tan(th)
    sig = th + (th * cot - 1) * cot
    r = 2 * M / (5 * t)
    sk = r[:, None] * th * (cot + 1j)
    with np.errstate(all="ignore"):
        f0 = 0.5 * np.real(np.exp(r * t) * F(r + 0j))
        fk = np.sum(np.real(np.exp(sk * t[:, None]) * F(sk) * (1 + 1j * sig)), axis=1)
    return r / M * (f0 + fk)


def q_of_s(model, p, s):
    """Q(s) = s Ê(s), el módulo operacional del modelo."""
    if model == "SpringPot":
        return p["V"] * s ** p["alpha"]
    if model == "Maxwell":
        return p["E"] * s * p["tau"] / (1 + s * p["tau"])
    if model == "FractionalMaxwellGel":
        z = (s * p["tau"]) ** p["alpha"]
        return p["E"] * z / (1 + z)
    if model == "FractionalKelvinVoigtS":
        return p["E"] * (1 + (s * p["tau"]) ** p["alpha"])
    if model == "FractionalZenerSolidS":
        z = (s * p["tau_sigma"]) ** p["alpha"]
        return p["E_r"] + (p["E_u"] - p["E_r"]) * z / (1 + z)
    if model == "Prony":
        q = p["E_inf"] + 0 * s
        for Ei, ti in zip(p["E_i"], p["tau_i"]):
            q = q + Ei * s * ti / (1 + s * ti)
        return q
    raise ValueError(model)


def _frac(p, model):
    keys = {"SpringPot": ("V",), "FractionalMaxwellGel": ("E", "tau"), "FractionalKelvinVoigtS": ("E", "tau"),
            "FractionalZenerSolidS": ("E_r", "E_u", "tau_sigma")}[model]
    return {k: p[k] for k in keys}


def relax_eval(model, p, t):
    """E(t) del modelo."""
    t = np.asarray(t, float)
    if model == "Maxwell":
        return p["E"] * np.exp(-t / p["tau"])
    if model == "Prony":
        return p["E_inf"] + sum(Ei * np.exp(-t / ti) for Ei, ti in zip(p["E_i"], p["tau_i"]))
    if model in ("FractionalMaxwellGel", "FractionalZenerSolidS"):  # Talbot de Q(s)/s: más rápido que Mittag-Leffler
        return talbot(lambda s: q_of_s(model, p, s) / s, t)
    return fraccionario.curve("relaxation", model, _frac(p, model), p["alpha"], t)[0]


def creep_exact(model, p, t):
    """D(t) en forma cerrada, si la hay (sirve para comprobar Talbot)."""
    t = np.asarray(t, float)
    if model == "Maxwell":
        return (1 + t / p["tau"]) / p["E"]
    if model == "Prony":
        return None
    return fraccionario.curve("creep", model, _frac(p, model), p["alpha"], t)[0]


def creep_pred(model, p, t):
    """D(t) predicha: analítica para el springpot y Talbot de 1/[s Q(s)] para los demás. Devuelve (D, método)."""
    if model == "SpringPot":
        return creep_exact(model, p, t), "analítica"
    return talbot(lambda s: 1 / (s * q_of_s(model, p, s)), t), "Talbot"


def _rel(y, yh):
    r = (y - yh) / y
    return np.where(np.isfinite(r), r, 1e3)


def _space(model):
    """Nombres, cotas en el espacio de ajuste (log para positivos, lineal para alpha) y conversión a dict.
    En el ZFM se ajusta E_u - E_r > 0 en vez de E_u."""
    names = PARAMS[model]
    lb = [ALPHA_LIM[0] if n == "alpha" else -np.inf for n in names]
    ub = [ALPHA_LIM[1] if n == "alpha" else np.inf for n in names]

    def to_p(th):
        p = {n: (float(v) if n == "alpha" else float(np.exp(v))) for n, v in zip(names, th)}
        if model == "FractionalZenerSolidS":
            p["E_u"] = p["E_r"] + p["E_u"]
        return p
    return names, np.array(lb), np.array(ub), to_p


def _starts(model, t, y):
    """Valores iniciales en el espacio de ajuste."""
    taus = np.logspace(np.log10(t.min()), np.log10(t.max()), 3)
    out = []
    for a in ((0.1, 0.3, 0.6) if "alpha" in PARAMS[model] else (None,)):
        for tau in taus if model != "SpringPot" else (None,):
            if model == "SpringPot":
                g = {"V": y[0] * t[0] ** a / fraccionario.rgamma(1 - a), "alpha": a}
            elif model == "Maxwell":
                g = {"E": y[0], "tau": tau}
            elif model == "FractionalMaxwellGel":
                g = {"E": y[0], "tau": tau, "alpha": a}
            elif model == "FractionalKelvinVoigtS":
                g = {"E": y[-1], "tau": tau, "alpha": a}
            else:
                g = {"E_r": y[-1], "E_u": max(y[0] - y[-1], 0.1 * y[-1]), "tau_sigma": tau, "alpha": a}
            out.append([g[n] if n == "alpha" else np.log(g[n]) for n in PARAMS[model]])
    return out


def _se(names, p_th, res):
    """Error estándar en el espacio de ajuste con s^2 (J^T J)^-1; infinito en direcciones sin información."""
    th0 = np.asarray(p_th, float)
    r0 = res(th0)
    n, k = len(r0), len(th0)
    J = np.empty((n, k))
    for j in range(k):
        h = 1e-6 if names[j] == "alpha" else 1e-5
        tp, tm = th0.copy(), th0.copy()
        tp[j] += h
        tm[j] -= h
        J[:, j] = (res(tp) - res(tm)) / (2 * h)
    s2 = float(r0 @ r0) / max(n - k, 1)
    se = np.full(k, np.inf)
    with np.errstate(all="ignore"):
        if np.all(np.isfinite(J)):
            lam, vec = np.linalg.eigh(J.T @ J)
            null = lam <= 1e-12 * max(lam.max(), 1e-300)
            cov = s2 * (vec[:, ~null] / lam[~null]) @ vec[:, ~null].T
            bad = np.array([np.any(vec[j, null] ** 2 > 1e-6) for j in range(k)])
            se = np.where(bad, np.inf, np.sqrt(np.abs(np.diag(cov))))
    return se


def _finite(v):
    return float(v) if v is not None and np.isfinite(v) else None


def _metrics(y, yh, k):
    r = _rel(y, yh)
    n = len(y)
    sse = float(r @ r)
    return {"rms_pct": float(100 * np.sqrt(sse / n)), "r2": 1 - float(np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)),
            "k": k, "n": n, "residuo_pct": (r * 100).tolist()}


PRONY_PER_DEC = 2  # tiempos de relajación por década


def prony_taus(t):
    """PRONY_PER_DEC tiempos por década, de una década antes a una después de los datos."""
    lo, hi = np.floor(np.log10(t.min())) - 1, np.ceil(np.log10(t.max())) + 1
    return np.logspace(lo, hi, int(round((hi - lo) * PRONY_PER_DEC)) + 1)


def fit_relaxation(model, t, y):
    """Ajuste a E(t) con residuo relativo. Prony: E_inf y E_i >= 0 por mínimos cuadrados no negativos con
    tau_i fijos; los demás: least_squares con varios arranques, IC 95 % = ±1.96 EE."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    base = {"model": model, "nombre": LABEL[model]}
    if model == "Prony":
        taus = prony_taus(t)
        A = np.column_stack([np.ones_like(t)] + [np.exp(-t / ti) for ti in taus]) / y[:, None]
        c, _ = nnls(A, np.ones_like(t))
        keep = c[1:] > 0
        p = {"E_inf": float(c[0]), "E_i": c[1:][keep].tolist(), "tau_i": taus[keep].tolist()}
        return {**base, "params": p, "incertidumbre": {}, **_metrics(y, relax_eval(model, p, t), 1 + int(keep.sum()))}
    names, lb, ub, to_p = _space(model)
    res = lambda th: _rel(y, relax_eval(model, to_p(th), t))
    best = None
    for th in _starts(model, t, y):
        th = np.clip(th, np.where(np.isfinite(lb), lb + 1e-9, lb), np.where(np.isfinite(ub), ub - 1e-9, ub))
        try:
            with np.errstate(all="ignore"):
                r = least_squares(res, th, bounds=(lb, ub), x_scale="jac", max_nfev=2000)
        except Exception:
            continue
        if np.isfinite(r.cost) and (best is None or r.cost < best.cost):
            best = r
    if best is None:
        return {**base, "error": "El ajuste no convergió."}
    p = to_p(best.x)
    se = _se(names, best.x, res)
    unc, avisos = {}, []
    for j, n in enumerate(names):
        # EE lineal; en el ZFM el de E_u se reporta como el de E_u - E_r
        v = p[n]
        s_lin = se[j] if n == "alpha" else (v - p["E_r"] if n == "E_u" else v) * se[j]
        hw = Z95 * s_lin
        det = bool(np.isfinite(hw) and hw <= (0.1 if n == "alpha" else v))
        en_cota = n == "alpha" and (abs(v - ALPHA_LIM[0]) < 1e-4 or abs(v - ALPHA_LIM[1]) < 1e-4)
        unc[n] = {"valor": v, "inf": _finite(v - hw), "sup": _finite(v + hw), "error_estandar": _finite(s_lin),
                  "determinado": det and not en_cota, "en_cota": bool(en_cota)}
        if en_cota:
            avisos.append(f"α quedó en su cota ({v:.2g}).")
    nd = [n for n in names if not unc[n]["determinado"]]
    if nd:
        avisos.append("No determinado por los datos (IC 95 % mayor que el 100 % del valor, o que ±0.1 en α): "
                      + ", ".join(nd) + ".")
    return {**base, "params": p, "incertidumbre": unc, "avisos": avisos, **_metrics(y, relax_eval(model, p, t), len(names))}


def cross_error(pred, meas):
    """Error RMS relativo y sesgo medio (%) de la predicción."""
    q = np.asarray(pred, float) / np.asarray(meas, float) - 1
    q = q[np.isfinite(q)]
    if not len(q):
        return {"rms_pct": None, "sesgo_pct": None}
    return {"rms_pct": float(100 * np.sqrt(np.mean(q ** 2))), "sesgo_pct": float(100 * np.mean(q))}


def check_talbot(model, p, t):
    """Mayor diferencia relativa (%) entre Talbot y la forma cerrada de D(t); None si no hay forma cerrada."""
    ex = creep_exact(model, p, t)
    if ex is None:
        return None
    tb = talbot(lambda s: 1 / (s * q_of_s(model, p, s)), t)
    with np.errstate(all="ignore"):
        d = np.abs(tb / ex - 1)
    d = d[np.isfinite(d)]
    return float(100 * d.max()) if len(d) else None
