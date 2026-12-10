"""Pruebas de la pestaña experimental «Conformable»: modelos, ajuste, aviso de límite y endpoint."""
import io
import json
import os
import sys

import numpy as np
import pytest
from scipy.special import gamma

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402

import engine  # noqa: E402
import main  # noqa: E402

client = TestClient(main.app)
T = np.logspace(1, 3, 30)


def test_formulas_del_articulo():
    p = {"E": 10.0, "b": 0.2, "alpha": 0.6}
    tau = engine.conf_tau(p)
    assert np.isclose(1 / (p["alpha"] * tau ** p["alpha"]), p["b"])
    g = engine.conf_eval("relaxation", "ConformableMaxwell", p, T)
    assert np.allclose(g, 10 * np.exp(-T ** 0.6 / (0.6 * tau ** 0.6)))
    j = engine.conf_eval("creep", "ConformableMaxwell", p, T)
    assert np.allclose(j, (1 + T ** 0.6 / (tau ** 0.6 * 0.6 * gamma(1 + 1 / 0.6))) / 10)
    z = {"E1": 5.0, "E2": 10.0, "b": 0.3, "alpha": 0.5}
    jz = engine.conf_eval("creep", "ConformableZener", z, np.array([1e-12, 1e12]))
    assert np.allclose(jz, [1 / 15, 1 / 5])  # J(0) = 1/(E1 + E2), J(∞) = 1/E1


@pytest.mark.parametrize("test,model,p", [("relaxation", "ConformableZener", {"E1": 5.0, "E2": 10.0, "b": 0.3, "alpha": 0.5}),
                                          ("creep", "ConformableZener", {"E1": 5.0, "E2": 10.0, "b": 0.3, "alpha": 0.5}),
                                          ("relaxation", "ConformableMaxwell", {"E": 10.0, "b": 0.05, "alpha": 0.7}),
                                          ("creep", "ConformableMaxwell", {"E": 10.0, "b": 0.05, "alpha": 0.7}),
                                          ("relaxation", "SpringPot", {"V": 18.0, "alpha": 0.07})])
def test_recupera_parametros(test, model, p):
    r = engine.fit_conformable(test, model, T, engine.conf_eval(test, model, p, T))
    assert r["rms_pct"] < 1e-6 and not r["alpha_en_limite"]
    for k, v in p.items():
        assert r["params"][k] == pytest.approx(v, rel=1e-5)
    if "b" in p:
        assert r["derivados"]["tau"]["valor"] == pytest.approx(engine.conf_tau(p), rel=1e-4)


def test_ley_de_potencias_queda_en_el_limite():
    y = engine.conf_eval("relaxation", "SpringPot", {"V": 18.0, "alpha": 0.07}, T)
    r = engine.fit_conformable("relaxation", "ConformableMaxwell", T, y)
    assert r["alpha_en_limite"] and r["avisos"]
    assert not r["incertidumbre"]["alpha"]["determinado"] and not r["derivados"]["tau"]["determinado"]
    prof = engine.conf_profile("relaxation", "ConformableMaxwell", T, y)
    assert prof[0] == min(prof)  # el error baja hasta alpha = 0.01
    json.dumps(r, allow_nan=False)


def fime_csv(test, n=3, t_end=600.0, dt=0.5):
    """CSV FIME de relajación (deformación 1 %) o creep (tensión 0.15 MPa) de un springpot con V = 18 MPa·s^a, a = 0.07."""
    t = np.round(np.arange(0, t_end + dt / 2, dt), 4)
    ramp = np.minimum(t / 5, 1.0)
    head = [",".join(f"M{k + 1},,,," for k in range(n)),
            ",".join(["Tiempo,Fuerza,Desplazamiento,Tension,Deformacion"] * n),
            ",".join(["seg,N,mm,N/mm2,%"] * n)]
    cols = []
    for k in range(n):
        f = 1 + 0.01 * (k - 1)
        with np.errstate(all="ignore"):
            if test == "relaxation":
                eps = ramp
                sig = np.where(t > 2.5, 18 * f * np.maximum(t - 2.5, 1e-9) ** -0.07 / gamma(0.93), 0) * eps / 100
            else:
                sig = 0.15 * ramp
                eps = np.where(t > 2.5, np.maximum(t - 2.5, 1e-9) ** 0.07 / (18 * f * gamma(1.07)), 0) * sig * 100
        cols += [t, sig * 128, eps * 1.1, sig, eps]
    rows = [",".join(f"{v:.8g}" for v in r) for r in np.column_stack(cols)]
    return ("\n".join(head + rows) + "\n").encode()


@pytest.fixture(scope="module")
def ambos():
    r = client.post("/api/conformable", files={"relax": ("relax.csv", fime_csv("relaxation")), "creep": ("creep.csv", fime_csv("creep"))})
    assert r.status_code == 200, r.text
    return r.json()


def test_endpoint_ajusta_ambos_ensayos(ambos):
    for test in ("relaxation", "creep"):
        T_ = ambos[test]
        assert T_["probetas"] == ["M1", "M2", "M3"] and min(T_["t"]) >= 10
        sp = next(f for f in T_["fits"] if f["model"] == "SpringPot")
        assert sp["params"]["alpha"] == pytest.approx(0.07, abs=0.003) and sp["rms_pct"] < 0.5
        assert set(T_["perfil"]) == {"alpha", "ConformableMaxwell", "ConformableZener"}


def test_cruzada_y_producto(ambos):
    err = ambos["cruzada"]["creep_desde_relajacion"]["SpringPot"]["error_pct"]
    assert max(abs(e) for e in err) < 2  # el springpot es consistente entre relajación y creep
    a = next(f for f in ambos["relaxation"]["fits"] if f["model"] == "SpringPot")["params"]["alpha"]
    assert np.allclose(ambos["producto"]["modelos"]["SpringPot"], np.sin(np.pi * a) / (np.pi * a))
    assert np.allclose(ambos["producto"]["ed"], np.sin(0.07 * np.pi) / (0.07 * np.pi), rtol=0.02)


def test_solo_un_archivo_y_errores():
    r = client.post("/api/conformable", files={"relax": ("relax.csv", fime_csv("relaxation", n=1))})
    assert r.status_code == 200 and "cruzada" not in r.json() and r.json()["relaxation"]["probetas"] == ["M1"]
    assert client.post("/api/conformable", data={"t_min": "10"}).status_code == 400
    assert client.post("/api/conformable", files={"relax": ("x.csv", b"a,b\n1,2\n3,4\n5,6\n")}).status_code == 400
