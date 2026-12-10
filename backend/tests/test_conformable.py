"""Pruebas de la pestaña experimental «Conformable»: modelos reparametrizados, ajuste, marcas y endpoint."""
import json
import os
import sys

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.special import gamma

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402

import engine  # noqa: E402
import main  # noqa: E402

client = TestClient(main.app)
T = np.logspace(1, 3.5, 40)
CASOS = [("relaxation", "ConformableMaxwell", {"E": 100.0, "tau": 500.0, "alpha": 0.6}),
         ("creep", "ConformableMaxwell", {"E": 100.0, "tau": 500.0, "alpha": 0.6}),
         ("creep", "ConformableKelvinVoigt", {"E": 100.0, "tau": 300.0, "alpha": 0.5}),
         ("relaxation", "ConformableZener", {"E_inf": 50.0, "E1": 80.0, "tau": 200.0, "alpha": 0.5}),
         ("creep", "ConformableZener", {"E_inf": 50.0, "E1": 80.0, "tau": 200.0, "alpha": 0.5}),
         ("relaxation", "SpringPot", {"V": 18.0, "alpha": 0.07}),
         ("creep", "SpringPot", {"V": 18.0, "alpha": 0.07})]


@pytest.mark.parametrize("E,tau,a", [(3.0, 0.2, 0.07), (250.0, 1e4, 0.5), (1e3, 30.0, 0.95)])
def test_producto_maxwell_exacto(E, tau, a):
    p = {"E": E, "tau": tau, "alpha": a}
    x = (T / tau) ** a
    g = engine.conf_eval("relaxation", "ConformableMaxwell", p, T)
    d = engine.conf_eval("creep", "ConformableMaxwell", p, T)
    assert np.allclose(g * d, np.exp(-x) * (1 + x), rtol=1e-13, atol=0)
    assert np.allclose(engine.conf_product("ConformableMaxwell", p, T), np.exp(-x) * (1 + x), rtol=1e-13, atol=0)
    assert np.allclose(d, (1 + x) / E, rtol=1e-13)  # sin el factor Gamma(1 + 1/alpha)


def test_zener_sin_brazo_es_elastico():
    p = {"E_inf": 40.0, "E1": 1e-12, "tau": 50.0, "alpha": 0.3}
    assert np.allclose(engine.conf_eval("relaxation", "ConformableZener", p, T), 40.0, rtol=1e-12)
    assert np.allclose(engine.conf_eval("creep", "ConformableZener", p, T), 1 / 40.0, rtol=1e-12)


def test_kelvin_voigt_no_relaja():
    p = {"E": 10.0, "tau": 5.0, "alpha": 0.4}
    assert np.all(engine.conf_eval("relaxation", "ConformableKelvinVoigt", p, T) == 10.0)
    d = engine.conf_eval("creep", "ConformableKelvinVoigt", p, np.array([1e-12, 1e30]))
    assert np.allclose(d, [0, 0.1], atol=1e-6)
    r = engine.fit_conformable("relaxation", "ConformableKelvinVoigt", T, np.full(len(T), 10.0))
    assert "error" in r and "solo se ajusta en creep" in r["error"]


@pytest.mark.parametrize("a", [0.07, 0.4, 0.9])
def test_zener_igual_al_clasico_en_u(a):
    """En u = t^a/a el C-Zener es el Zener clásico con el mismo E_inf y E1 y tiempo tau^a/a (tau^a en t^a = a u).
    Se integra la ecuación clásica numéricamente: E_inf eps + tau_u E0 deps/du = 1 (creep) y
    sig + tau_u dsig/du = E_inf (relajación)."""
    Ei, E1, tau = 50.0, 80.0, 200.0
    E0, tau_u = Ei + E1, tau ** a / a
    u = T ** a / a
    cr = solve_ivp(lambda _, e: (1 - Ei * e) / (tau_u * E0), (0, u[-1]), [1 / E0], t_eval=u, rtol=1e-11, atol=1e-14)
    rl = solve_ivp(lambda _, s: (Ei - s) / tau_u, (0, u[-1]), [E0], t_eval=u, rtol=1e-11, atol=1e-12)
    p = {"E_inf": Ei, "E1": E1, "tau": tau, "alpha": a}
    assert np.allclose(engine.conf_eval("creep", "ConformableZener", p, T), cr.y[0], rtol=1e-7)
    assert np.allclose(engine.conf_eval("relaxation", "ConformableZener", p, T), rl.y[0], rtol=1e-7)
    assert np.isclose(engine.conf_tau_c(p), tau * (E0 / Ei) ** (1 / a))


def test_maxwell_igual_al_clasico_en_u():
    """Maxwell clásico en u: deps/du = 1/(E tau_u) con eps(0) = 1/E, y sig = E exp(-u/tau_u), con tau_u = tau^a/a."""
    p = {"E": 100.0, "tau": 500.0, "alpha": 0.3}
    tau_u, u = 500.0 ** 0.3 / 0.3, T ** 0.3 / 0.3
    cr = solve_ivp(lambda _, e: np.array([1 / (100.0 * tau_u)]), (0, u[-1]), [1 / 100.0], t_eval=u, rtol=1e-11, atol=1e-14)
    assert np.allclose(engine.conf_eval("creep", "ConformableMaxwell", p, T), cr.y[0], rtol=1e-7)
    assert np.allclose(engine.conf_eval("relaxation", "ConformableMaxwell", p, T), 100 * np.exp(-u / tau_u), rtol=1e-12)


@pytest.mark.parametrize("test,model,p", CASOS)
def test_recupera_parametros_con_ruido(test, model, p):
    """0.3 % de ruido relativo en 40 repeticiones: el IC 95 % contiene el valor verdadero en al menos 85 % de ellas
    (en 200 repeticiones da 92 a 96 %), sin marcas de cota ni de no determinado."""
    hits = {k: 0 for k in p}
    for seed in range(40):
        rng = np.random.default_rng(seed)
        y = engine.conf_eval(test, model, p, T) * (1 + 0.003 * rng.standard_normal(len(T)))
        r = engine.fit_conformable(test, model, T, y)
        assert r["rms_pct"] < 0.5 and not r["en_cota"] and not r["no_determinados"] and not r["avisos"]
        for k, v in p.items():
            u = r["incertidumbre"][k]
            hits[k] += u["inf"] <= v <= u["sup"]
            assert u["sup"] - r["params"][k] == pytest.approx(1.96 * u["error_estandar"], rel=1e-9)
            assert abs(r["params"][k] - v) < 4 * u["error_estandar"]
    assert min(hits.values()) >= 34, hits
    n, k = r["n"], r["k"]
    sse = n * (r["rms_pct"] / 100) ** 2
    assert r["aicc"] == pytest.approx(n * np.log(sse / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1), rel=1e-9)
    json.dumps(r, allow_nan=False)


def test_ley_de_potencias_queda_en_cota():
    """Con datos de springpot el C-Maxwell solo se acerca con tau -> 0: tau termina en su cota inferior."""
    y = engine.conf_eval("relaxation", "SpringPot", {"V": 18.0, "alpha": 0.07}, T)
    r = engine.fit_conformable("relaxation", "ConformableMaxwell", T, y)
    assert r["incertidumbre"]["tau"]["en_cota"] == "inferior" and "τ" in r["en_cota"] and "τ" in r["no_determinados"]
    assert any("cota inferior" in a for a in r["avisos"])
    prof = engine.conf_profile("relaxation", "ConformableMaxwell", T, y)
    assert r["rms_pct"] <= min(prof) + 1e-6  # el ajuste libre no es peor que ningún alpha fijo
    json.dumps(r, allow_nan=False)


def test_error_cruzado():
    c = engine.conf_cross([1.1, 0.9, 1.0], [1.0, 1.0, 1.0])
    assert c["rms_pct"] == pytest.approx(100 * np.sqrt(0.02 / 3)) and c["sesgo_pct"] == pytest.approx(0.0, abs=1e-12)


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
        assert all(f["aicc"] is not None and f["delta_aicc"] is not None for f in T_["fits"])
    assert [f["model"] for f in ambos["relaxation"]["fits"]] == ["SpringPot", "ConformableMaxwell", "ConformableZener"]
    assert "ConformableKelvinVoigt" in [f["model"] for f in ambos["creep"]["fits"]]
    assert set(ambos["relaxation"]["perfil"]) == {"alpha", "ConformableMaxwell", "ConformableZener"}
    assert set(ambos["creep"]["perfil"]) == {"alpha", "ConformableMaxwell", "ConformableKelvinVoigt", "ConformableZener"}


def test_cruzada_y_producto(ambos):
    cz = ambos["cruzada"]["creep_desde_relajacion"]
    assert "ConformableKelvinVoigt" not in cz
    sp = cz["SpringPot"]
    assert max(abs(e) for e in sp["error_pct"]) < 2 and sp["rms_pct"] < 2 and abs(sp["sesgo_pct"]) < 2
    assert len(sp["curva"]) == len(ambos["cruzada"]["curva_t"])
    pr = next(f for f in ambos["relaxation"]["fits"] if f["model"] == "ConformableMaxwell")["params"]
    tc = np.array(ambos["creep"]["t"])
    assert np.allclose(cz["ConformableMaxwell"]["pred"], (1 + (tc / pr["tau"]) ** pr["alpha"]) / pr["E"], rtol=1e-9)
    a = next(f for f in ambos["relaxation"]["fits"] if f["model"] == "SpringPot")["params"]["alpha"]
    assert np.allclose(ambos["producto"]["modelos"]["SpringPot"], np.sin(np.pi * a) / (np.pi * a))
    x = (np.array(ambos["producto"]["t_modelo"]) / pr["tau"]) ** pr["alpha"]
    assert np.allclose(ambos["producto"]["modelos"]["ConformableMaxwell"], np.exp(-x) * (1 + x), rtol=1e-9)
    assert np.allclose(ambos["producto"]["ed"], np.sin(0.07 * np.pi) / (0.07 * np.pi), rtol=0.02)


def test_solo_un_archivo_y_errores():
    r = client.post("/api/conformable", files={"relax": ("relax.csv", fime_csv("relaxation", n=1))})
    assert r.status_code == 200 and "cruzada" not in r.json() and r.json()["relaxation"]["probetas"] == ["M1"]
    assert client.post("/api/conformable", data={"t_min": "10"}).status_code == 400
    assert client.post("/api/conformable", files={"relax": ("x.csv", b"a,b\n1,2\n3,4\n5,6\n")}).status_code == 400
