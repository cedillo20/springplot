"""Pruebas de la pestaña «Interconversión»: Talbot, ajuste a la relajación y D(t) predicha."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402

import fraccionario  # noqa: E402
import interconversion as I  # noqa: E402
import main  # noqa: E402
from test_conformable import fime_csv  # noqa: E402

client = TestClient(main.app)
T = np.logspace(-2, 5, 80)
CASOS = [("Maxwell", {"E": 100.0, "tau": 50.0}),
         ("FractionalMaxwellGel", {"E": 100.0, "tau": 50.0, "alpha": 0.3}),
         ("FractionalMaxwellGel", {"E": 100.0, "tau": 50.0, "alpha": 0.9}),
         ("FractionalKelvinVoigtS", {"E": 10.0, "tau": 50.0, "alpha": 0.07}),
         ("FractionalKelvinVoigtS", {"E": 10.0, "tau": 50.0, "alpha": 0.6}),
         ("FractionalZenerSolidS", {"E_r": 10.0, "E_u": 100.0, "tau_sigma": 50.0, "alpha": 0.5}),
         ("SpringPot", {"V": 18.0, "alpha": 0.07})]


def test_maxwell_clasico_exacto():
    """Validación: el Maxwell clásico tiene D(t) = (1 + t/tau)/E exacta."""
    p = {"E": 100.0, "tau": 50.0}
    d = I.talbot(lambda s: 1 / (s * I.q_of_s("Maxwell", p, s)), T)
    assert np.allclose(d, (1 + T / 50.0) / 100.0, rtol=1e-10, atol=0)
    assert np.allclose(I.talbot(lambda s: I.q_of_s("Maxwell", p, s) / s, T), 100 * np.exp(-T / 50), rtol=1e-8, atol=1e-10)  # error absoluto ~1e-12 de E


@pytest.mark.parametrize("model,p", CASOS)
def test_talbot_igual_a_la_forma_cerrada(model, p):
    d = I.talbot(lambda s: 1 / (s * I.q_of_s(model, p, s)), T)
    assert np.allclose(d, I.creep_exact(model, p, T), rtol=1e-9, atol=0)
    assert I.check_talbot(model, p, T) < 1e-7


@pytest.mark.parametrize("model,p", [c for c in CASOS if c[0] in ("FractionalMaxwellGel", "FractionalZenerSolidS")])
def test_relajacion_por_talbot_igual_a_mittag_leffler(model, p):
    ml = fraccionario.curve("relaxation", model, I._frac(p, model), p["alpha"], T)[0]
    assert np.allclose(I.relax_eval(model, p, T), ml, rtol=1e-9, atol=0)


def test_prony_de_un_termino_es_maxwell():
    p = {"E_inf": 0.0, "E_i": [100.0], "tau_i": [50.0]}
    assert np.allclose(I.creep_pred("Prony", p, T)[0], (1 + T / 50.0) / 100.0, rtol=1e-10)


@pytest.mark.parametrize("model,p", [c for c in CASOS if c[0] != "FractionalKelvinVoigtS" or c[1]["alpha"] > 0.1])
def test_ajuste_y_prediccion_con_ruido(model, p):
    """0.3 % de ruido en E(t): parámetros dentro de 3 EE y D(t) predicha dentro de 2 % de la verdadera."""
    t = np.logspace(1, 3, 40)
    rng = np.random.default_rng(3)
    y = I.relax_eval(model, p, t) * (1 + 0.003 * rng.standard_normal(len(t)))
    r = I.fit_relaxation(model, t, y)
    assert r["rms_pct"] < 0.5
    for k, v in p.items():
        u = r["incertidumbre"][k]
        assert abs(u["valor"] - v) < 3 * u["error_estandar"], (k, v, u)
    d = I.creep_pred(model, r["params"], t)[0]
    assert np.max(np.abs(d / I.creep_exact(model, p, t) - 1)) < 0.02
    json.dumps(r, allow_nan=False)


def test_prony_aproxima_la_relajacion():
    t = np.logspace(1, 3, 40)
    y = I.relax_eval("SpringPot", {"V": 18.0, "alpha": 0.07}, t)
    r = I.fit_relaxation("Prony", t, y)
    assert r["rms_pct"] < 0.1 and all(e > 0 for e in r["params"]["E_i"])


def test_error_de_prediccion():
    c = I.cross_error([1.1, 0.9, 1.0], [1.0, 1.0, 1.0])
    assert c["rms_pct"] == pytest.approx(100 * np.sqrt(0.02 / 3)) and c["sesgo_pct"] == pytest.approx(0.0, abs=1e-12)


def test_endpoint_con_creep_medido():
    r = client.post("/api/interconversion", files={"relax": ("r.csv", fime_csv("relaxation")), "creep": ("c.csv", fime_csv("creep"))},
                    data={"models": json.dumps(["SpringPot", "Maxwell", "Prony"])})
    assert r.status_code == 200, r.text
    d = r.json()
    sp = next(f for f in d["fits"] if f["model"] == "SpringPot")
    assert sp["creep"]["metodo"] == "analítica" and sp["creep"]["rms_pct"] < 2 and abs(sp["creep"]["sesgo_pct"]) < 2
    mx = next(f for f in d["fits"] if f["model"] == "Maxwell")
    assert mx["creep"]["metodo"] == "Talbot" and mx["creep"]["comprobacion_pct"] < 1e-6
    pr = next(f for f in d["fits"] if f["model"] == "Prony")
    assert pr["creep"]["rms_pct"] < 2 and pr["creep"]["comprobacion_pct"] is None
    assert len(sp["creep"]["curva"]) == len(d["creep_t"]) == main.IC_GRID
    assert min(d["creep_t"]) >= min(d["creep"]["t"]) * 0.999


def test_endpoint_sin_creep_y_errores():
    r = client.post("/api/interconversion", files={"relax": ("r.csv", fime_csv("relaxation", n=1))},
                    data={"models": json.dumps(["SpringPot"])})
    assert r.status_code == 200 and r.json()["creep"] is None
    assert "rms_pct" not in r.json()["fits"][0]["creep"]
    assert client.post("/api/interconversion", files={"relax": ("r.csv", fime_csv("relaxation", n=1))},
                       data={"models": "[]"}).status_code == 400
    assert client.post("/api/interconversion", files={"relax": ("x.csv", b"a,b\n1,2\n3,4\n5,6\n")},
                       data={"models": json.dumps(["SpringPot"])}).status_code == 400
