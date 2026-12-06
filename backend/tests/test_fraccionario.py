"""Pruebas de las curvas de la pestaña «Orden fraccionario»: límites clásicos, ceros físicos y casos extremos."""
import itertools
import os
import sys

import numpy as np
import pytest
from scipy.special import erfcx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402

import fraccionario as fr  # noqa: E402
import main  # noqa: E402

client = TestClient(main.app)


def curva(resp, model, p, a, x0, x1, n=200):
    r = client.post("/api/fraccionario", json={"response": resp, "model": model, "params": p, "alpha": a, "x_min": x0, "x_max": x1, "n": n})
    assert r.status_code == 200, r.text
    j = r.json()
    return np.array(j["x"]), [np.array([np.nan if v is None else v for v in c]) for c in j["ys"]]


def test_mittag_leffler_un_medio():
    # E_{1/2}(-z) = exp(z^2) erfc(z), en las tres regiones (serie, Garrappa, asintótica)
    z = np.logspace(-4, 6, 300)
    assert np.allclose(fr.ml(z, 0.5), erfcx(z), rtol=1e-12, atol=0)
    assert np.allclose(fr.ml(z, 0.5, complemento=True), 1 - erfcx(z), rtol=1e-10, atol=1e-300)


def test_mittag_leffler_limites():
    z = np.logspace(-6, 3, 50)
    assert np.array_equal(fr.ml(z, 1), np.exp(-z))
    assert np.allclose(fr.ml(z, 0), 1 / (1 + z))
    assert np.allclose(fr.ml(z, 1, complemento=True), -np.expm1(-z), rtol=1e-15)


def test_maxwell_alpha_1_es_exponencial_sin_cola():
    t, (y,) = curva("relaxation", "FractionalMaxwellGel", {"E": 100.0, "tau": 10.0}, 1.0, -2, 4)
    ref = 100 * np.exp(-t / 10)
    assert not np.isnan(y).any()
    assert np.allclose(y, ref, rtol=1e-12, atol=0)
    assert np.all(np.diff(y) <= 0)


def test_maxwell_alpha_casi_1_conserva_la_cola():
    # cola fraccionaria E (t/tau)^-alpha / Gamma(1 - alpha) ~ 1.021e-6 MPa a 1000 s
    y = fr.curve("relaxation", "FractionalMaxwellGel", {"E": 100.0, "tau": 10.0}, 0.999999, np.array([1000.0]))[0]
    assert y[0] == pytest.approx(1.0206e-6, rel=1e-3)


def test_kelvin_voigt_alpha_1_almacenamiento_constante():
    _, (e1, e2) = curva("saos", "FractionalKelvinVoigtS", {"E": 100.0, "tau": 1e8}, 1.0, 6, 8)
    assert np.all(e1 == 100.0)
    w = np.logspace(6, 8, 200)
    assert np.allclose(e2, 100 * w * 1e8, rtol=1e-12)


@pytest.mark.parametrize("resp", ["relaxation", "creep"])
def test_zener_alpha_1_clasico(resp):
    Er, Eu, ts = 20.0, 100.0, 10.0
    t, (y,) = curva(resp, "FractionalZenerSolidS", {"E_r": Er, "E_u": Eu, "tau_sigma": ts}, 1.0, -2, 4)
    te = ts * Eu / Er
    ref = Er + (Eu - Er) * np.exp(-t / ts) if resp == "relaxation" else 1 / Eu + (1 / Er - 1 / Eu) * (1 - np.exp(-t / te))
    assert np.allclose(y, ref, rtol=1e-12)


@pytest.mark.parametrize("model,p,E0", [("SpringPot", {"V": 30.0}, 30.0), ("FractionalMaxwellGel", {"E": 100.0, "tau": 10.0}, 50.0),
                                        ("FractionalKelvinVoigtS", {"E": 100.0, "tau": 10.0}, 200.0),
                                        ("FractionalZenerSolidS", {"E_r": 20.0, "E_u": 100.0, "tau_sigma": 10.0}, 60.0)])
def test_alpha_0_elastico(model, p, E0):
    _, (g,) = curva("relaxation", model, p, 0.0, -2, 4)
    _, (d,) = curva("creep", model, p, 0.0, -2, 4)
    _, (e1, e2) = curva("saos", model, p, 0.0, -2, 4)
    assert np.allclose(g, E0) and np.allclose(d, 1 / E0) and np.allclose(e1, E0)
    assert np.all(e2 == 0)  # cero físico: se exporta como 0, no como hueco


def test_ceros_fisicos_del_springpot():
    _, (e1, e2) = curva("saos", "SpringPot", {"V": 30.0}, 1.0, -2, 4)
    assert np.all(e1 == 0) and not np.isnan(e2).any()
    _, (g,) = curva("relaxation", "SpringPot", {"V": 30.0}, 1.0, -2, 4)
    assert np.all(g == 0)  # amortiguador: solo responde en t = 0


def test_casos_extremos_sin_huecos_y_monotonos():
    P = {"FractionalMaxwellGel": [{"E": 1e-9, "tau": 1e8}, {"E": 1e9, "tau": 1e-8}],
         "FractionalKelvinVoigtS": [{"E": 100.0, "tau": 1e8}, {"E": 1e-9, "tau": 1e-8}],
         "FractionalZenerSolidS": [{"E_r": 1e-9, "E_u": 1e9, "tau_sigma": 10.0}, {"E_r": 1.0, "E_u": 1 + 1e-9, "tau_sigma": 1e-8},
                                   {"E_r": 1e-6, "E_u": 1e9, "tau_sigma": 1e8}]}
    for (m, ps), a, resp in itertools.product(P.items(), [1e-9, 0.01, 0.5, 0.99, 0.999999, 1 - 1e-12, 1.0], ["relaxation", "creep", "saos"]):
        for p in ps:
            _, ys = curva(resp, m, p, a, -8, 4)
            for k, y in enumerate(ys):
                assert not np.isnan(y).any(), (m, p, a, resp)
                tol = 1e-12 * np.max(np.abs(y))
                d = np.diff(y)
                if resp == "relaxation":
                    assert np.all(d <= tol), (m, p, a, resp)
                elif resp == "creep" or k == 0:
                    assert np.all(d >= -tol), (m, p, a, resp, k)


def test_rango_demasiado_angosto():
    r = client.post("/api/fraccionario", json={"response": "relaxation", "model": "FractionalMaxwellGel", "params": {"E": 1.0, "tau": 1.0},
                                               "alpha": 0.5, "x_min": 1, "x_max": 1.000000000000001, "n": 200})
    assert r.status_code == 400
