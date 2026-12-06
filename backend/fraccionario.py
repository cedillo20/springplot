"""Curvas de springpot, FMM, KVF y ZFM para la pestaña «Orden fraccionario» (notación E, tau, alpha).

Fórmulas cerradas (ver modelos_doctor.py). Con alpha = 1 y alpha = 0 se usan las formas clásicas exactas
(exponencial, 1/(1 + z)); cos(pi alpha/2) se escribe como sen(pi (1 - alpha)/2) para que valga 0 exacto en alpha = 1.
"""
import numpy as np
from scipy.special import rgamma

Z_SERIE = 0.5  # z menor: serie de potencias de E_alpha(-z)
Z_ASINT = 1e3  # z mayor: serie asintótica


def _serie(z, a, desde):
    """sum_{k >= desde} (-z)^k / Gamma(1 + a k), para z <= Z_SERIE."""
    s, term_z = np.zeros_like(z), np.ones_like(z) if desde == 0 else -z
    for k in range(desde, 60):
        if k > desde:
            term_z = term_z * -z
        s = s + term_z * rgamma(1 + a * k)
    return s


def _asint(z, a, n=8):
    """E_alpha(-z) ~ sum_{k=1}^{n} (-1)^(k+1) z^-k / Gamma(1 - a k), para z grande y 0 < alpha < 1."""
    s = np.zeros_like(z)
    for k in range(n, 0, -1):
        s = s + (-1) ** (k + 1) * z ** -k * rgamma(1 - a * k)
    return s


def _garrappa(z, a):
    from pyRheo.mittag_leffler.ml_garrappa import E_alpha_beta
    from pyRheo.mittag_leffler.ml_pade63 import R_alpha_beta_6_3
    with np.errstate(all="ignore"):
        try:
            e = np.real(np.asarray(E_alpha_beta(-z, a, 1), complex))
            if np.all(np.isfinite(e)):
                return e
        except Exception:
            pass
        return np.real(np.asarray(R_alpha_beta_6_3(-z, a, 1), complex))  # Garrappa falla con alpha casi cero


def ml(z, a, complemento=False):
    """E_alpha(-z) para z >= 0; con complemento=True, 1 - E_alpha(-z) sin perder cifras cuando z es pequeña."""
    z = np.asarray(z, float)
    if a == 1:
        return -np.expm1(-z) if complemento else np.exp(-z)
    if a == 0:
        return z / (1 + z) if complemento else 1 / (1 + z)
    out = np.empty_like(z)
    lo, hi = z <= Z_SERIE, z >= Z_ASINT
    mid = ~lo & ~hi
    with np.errstate(all="ignore"):
        out[lo] = -_serie(z[lo], a, 1) if complemento else _serie(z[lo], a, 0)
        out[hi] = _asint(z[hi], a)  # z = inf da 0
    if mid.any():
        out[mid] = _garrappa(z[mid], a)
    if complemento:
        out[~lo] = 1 - out[~lo]
    return out


def _pow(x, tau, a, saos):
    """(t/tau)^alpha, o (w tau)^alpha en oscilación, en logaritmos para no desbordar con alpha pequeña."""
    with np.errstate(all="ignore"):
        return np.exp(a * (np.log(x) + (1 if saos else -1) * np.log(tau)))


def _fmm_saos(xa, a):
    """(i w tau)^a / [1 + (i w tau)^a] con xa = (w tau)^a; partes real e imaginaria."""
    c, s = np.sin(np.pi * (1 - a) / 2), np.sin(np.pi * a / 2)
    re, im = np.empty_like(xa), np.empty_like(xa)
    with np.errstate(all="ignore"):
        small = xa <= 1
        x = xa[small]
        d = 1 + 2 * c * x + x * x
        re[small], im[small] = (x * x + c * x) / d, s * x / d
        u = 1 / xa[~small]  # misma expresión dividida entre x^2
        d = 1 + 2 * c * u + u * u
        re[~small], im[~small] = (1 + c * u) / d, s * u / d
    return re, im


def curve(response, model, p, a, x):
    """Respuesta del modelo: [E(t)], [D(t)] o [E'(w), E''(w)]. Los ceros físicos se devuelven como 0."""
    x = np.asarray(x, float)
    c, s = np.sin(np.pi * (1 - a) / 2), np.sin(np.pi * a / 2)
    with np.errstate(all="ignore"):
        if model == "SpringPot":
            V = p["V"]
            if response == "relaxation":
                return [V * x ** -a * rgamma(1 - a)]  # 1/Gamma(0) = 0: amortiguador, solo responde en t = 0
            if response == "creep":
                return [x ** a * rgamma(1 + a) / V]
            return [V * x ** a * c, V * x ** a * s]
        if model in ("FractionalMaxwellGel", "FractionalKelvinVoigtS"):
            E, tau = p["E"], p["tau"]
            z = _pow(x, tau, a, response == "saos")
            if model == "FractionalMaxwellGel":
                if response == "relaxation":
                    return [E * ml(z, a)]
                if response == "creep":
                    return [(1 + z * rgamma(1 + a)) / E]
                re, im = _fmm_saos(z, a)
                return [E * re, E * im]
            if response == "relaxation":
                return [E * (1 + rgamma(1 - a) / z)]
            if response == "creep":
                return [ml(z, a, complemento=True) / E]
            return [E * (1 + z * c), E * z * s]
        if model == "FractionalZenerSolidS":
            Er, Eu, ts = p["E_r"], p["E_u"], p["tau_sigma"]
            G = Eu - Er
            z = _pow(x, ts, a, response == "saos")
            if response == "relaxation":
                return [Er + G * ml(z, a)]
            if response == "creep":
                # (t/tau_e)^alpha = (t/tau_s)^alpha E_r/E_u, sin calcular tau_e
                return [1 / Eu + G / (Er * Eu) * ml(z * (Er / Eu), a, complemento=True)]
            re, im = _fmm_saos(z, a)
            return [Er + G * re, G * im]
    raise ValueError(model)
