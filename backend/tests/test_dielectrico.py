"""Pruebas de la pestaña «Dieléctrico» con datos sintéticos.

Correr desde la carpeta backend:  python -m pytest tests -v
"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402

import dielectrico as D  # noqa: E402
import main  # noqa: E402

client = TestClient(main.app)
W = 2 * np.pi * np.logspace(-1, 6, 71)
HN = {"eps_inf": 3.0, "d_eps": 7.0, "tau": 1e-3, "alpha": 0.7, "beta": 0.5}


def _csv(**cols):
    names = list(cols)
    rows = [",".join(repr(float(cols[k][i])) for k in names) for i in range(len(cols[names[0]]))]
    return (",".join(names) + "\n" + "\n".join(rows)).encode()


@pytest.mark.parametrize("domain", ["permitividad", "modulo"])
def test_havriliak_negami_recupera_parametros(domain):
    y1, y2 = D.response("HavriliakNegami", HN, W, domain)
    r = D.fit_model("HavriliakNegami", W, y1, y2, domain)
    for k, v in HN.items():
        assert r["params"][k] == pytest.approx(v, rel=1e-4)
    assert all(u["determinado"] for u in r["incertidumbre"].values())


def test_recomienda_debye_con_datos_de_debye():
    p = {"eps_inf": 2.5, "d_eps": 4.0, "tau": 1e-4}
    rng = np.random.default_rng(1)
    y1, y2 = D.response("Debye", p, W, "permitividad")
    y1, y2 = y1 * (1 + 0.002 * rng.standard_normal(W.size)), y2 * (1 + 0.002 * rng.standard_normal(W.size))
    res, rec = D.fit_all(W, y1, y2, ["Debye", "ColeCole", "ColeDavidson", "HavriliakNegami"])
    assert rec["modelo"] == "Debye"
    cc = next(r for r in res if r["model"] == "ColeCole")
    assert cc["params"]["alpha"] > 0.99


def test_recomienda_hn_con_datos_de_hn():
    y1, y2 = D.response("HavriliakNegami", HN, W, "permitividad")
    _, rec = D.fit_all(W, y1, y2, ["Debye", "ColeCole", "ColeDavidson", "HavriliakNegami"])
    assert rec["modelo"] == "HavriliakNegami"


def test_conduccion_recupera_sigma():
    p = {"eps_inf": 3.0, "d_eps": 7.0, "tau": 1e-3, "alpha": 0.8, "sigma": 1e-9, "s": 1.0}
    y1, y2 = D.response("ColeCole", p, W, "permitividad", cond=True)
    r = D.fit_model("ColeCole", W, y1, y2, "permitividad", cond=True)
    assert r["params"]["sigma"] == pytest.approx(1e-9, rel=1e-3)
    assert r["params"]["s"] == pytest.approx(1.0, abs=1e-3)
    assert r["incertidumbre"]["s"]["determinado"]  # s = 1 es un valor físico, no un límite artificial
    assert r["incertidumbre"]["s"]["sup"] <= 1


def test_conduccion_dc_con_ruido_recomienda_hn():
    rng = np.random.default_rng(3)
    p = {**HN, "sigma": 1e-10, "s": 1.0}
    y1, y2 = D.response("HavriliakNegami", p, W, "permitividad", cond=True)
    y1, y2 = y1 * (1 + rng.normal(0, 1e-3, W.size)), y2 * (1 + rng.normal(0, 1e-3, W.size))
    res, rec = D.fit_all(W, y1, y2, ["Debye", "ColeCole", "ColeDavidson", "HavriliakNegami"], cond=True)
    hn = next(r for r in res if r["base"] == "HavriliakNegami")
    assert hn["todos_determinados"]
    assert rec["modelo"] == "HavriliakNegami+cond" and rec["regla"] == "equivalencia_practica"


@pytest.mark.parametrize("seed", range(5))
def test_baja_perdida_con_ruido_en_tan_delta(seed):
    # error absoluto en tan δ, como un analizador de impedancia; tan δ de 1e-4 a 3e-3
    rng = np.random.default_rng(seed)
    p = {"eps_inf": 3.0, "d_eps": 0.05, "tau": 1e-3, "alpha": 0.6, "beta": 0.5}
    e1, e2 = D.response("HavriliakNegami", p, W, "permitividad")
    y1 = e1 * (1 + rng.normal(0, 1e-4, W.size))
    y2 = np.abs(e2 / e1 + rng.normal(0, 5e-4, W.size)) * y1
    r = D.fit_model("HavriliakNegami", W, y1, y2)
    assert r["params"]["tau"] == pytest.approx(1e-3, rel=0.3)
    assert r["params"]["beta"] == pytest.approx(0.5, abs=0.15)
    assert r["todos"]["rms_pct"] < 0.1


def test_2cr_reproduce_sus_datos():
    p = {"eps_inf": 3.0, "d_eps": 7.0, "tau1": 1e-3, "a1": 0.9, "tau2": 1e-1, "a2": 0.4}
    y1, y2 = D.response("Fraccional2CR", p, W, "permitividad")
    r = D.fit_model("Fraccional2CR", W, y1, y2)
    assert r["todos"]["rms_pct"] < 0.05


def test_dos_relajaciones_recupera_parametros_y_orden():
    p = {"eps_inf": 2.5, "d_eps": 4.0, "tau": 1e-2, "alpha": 0.8, "beta": 0.6,
         "d_eps_b": 1.0, "tau_b": 1e-6, "alpha_b": 0.5, "beta_b": 1.0}
    y1, y2 = D.response("DobleHN", p, W, "permitividad")
    r = D.fit_model("DobleHN", W, y1, y2)
    assert D.peak_frequency("DobleHN", r["params"]) < D.peak_frequency("DobleHN", r["params"], True)
    for k, v in p.items():
        assert r["params"][k] == pytest.approx(v, rel=1e-3)
    assert "f_pico_b" in r["derivados"]


def test_dos_relajaciones_se_ordenan_por_el_pico():
    # τ1 > τ2, pero el pico de la primera está a mayor frecuencia por su β pequeño
    p = {"eps_inf": 3.0, "d_eps": 5.0, "tau": 1e-3, "alpha": 0.9, "beta": 0.2,
         "d_eps_b": 2.0, "tau_b": 4e-4, "alpha_b": 0.6, "beta_b": 1.0}
    assert D.peak_frequency("DobleHN", p) > D.peak_frequency("DobleHN", p, True)
    y1, y2 = D.response("DobleHN", p, W, "permitividad")
    r = D.fit_model("DobleHN", W, y1, y2)
    q = r["params"]
    assert D.peak_frequency("DobleHN", q) < D.peak_frequency("DobleHN", q, True)
    assert r["todos"]["rms_pct"] < 0.1  # picos traslapados: otra descomposición reproduce los mismos datos


def test_sin_ajuste_no_recomienda_ninguno():
    p = {"eps_inf": 2.5, "d_eps": 4.0, "tau": 1e-2, "alpha": 0.8, "beta": 0.6,
         "d_eps_b": 1.0, "tau_b": 1e-6, "alpha_b": 0.5, "beta_b": 1.0}
    y1, y2 = D.response("DobleHN", p, W, "permitividad")
    res, rec = D.fit_all(W, y1, y2, ["Debye", "ColeCole"])
    assert rec["sin_ajuste"] is True and rec["rms_min"] > 1
    assert not any(r.get("recomendado") for r in res)


def test_api_rango_de_frecuencias_y_prn():
    f = W / (2 * np.pi)
    y1, y2 = D.response("HavriliakNegami", HN, W, "permitividad")
    y1[:3] = 9999  # filas de relleno de algunos equipos
    txt = "frequency\te'\te''\n" + "\n".join(f"{a:.6g}\t{b:.6g}\t{c:.6g}" for a, b, c in zip(f, y1, y2))
    r = client.post("/api/dielectrico", files={"file": ("d.prn", txt.encode())},
                    data={"x_col": "frequency", "y_col": "e'", "y2_col": "e''", "models": json.dumps(["HavriliakNegami"]),
                          "f_min": "0.19", "f_max": "1e5"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert sum(d["usado"]) == len(d["x_fit"]) == int(((f >= 0.19) & (f <= 1e5)).sum())
    hn = d["results"][0]
    assert len(hn["resid"][0]) == len(d["x_fit"])
    assert hn["params"]["tau"] == pytest.approx(1e-3, rel=1e-3)
    assert any("rango elegido" in n for n in d["notas"])
    bad = client.post("/api/dielectrico", files={"file": ("d.prn", txt.encode())},
                      data={"x_col": "frequency", "y_col": "e'", "y2_col": "e''", "models": json.dumps(["Debye"]),
                            "f_min": "1e5", "f_max": "10"})
    assert bad.status_code == 400


@pytest.mark.parametrize("p", [{"eps_inf": 2.0, "d_eps": 5.0, "tau": 1e-3}, HN])
def test_frecuencia_del_pico(p):
    model = "HavriliakNegami" if "alpha" in p else "Debye"
    w = np.logspace(-2, 8, 200001)
    _, e2 = D.response(model, p, w, "permitividad")
    assert D.peak_frequency(model, p) == pytest.approx(w[np.argmax(e2)], rel=1e-3)


def test_api_hz_y_signo_negativo():
    f = W / (2 * np.pi)
    y1, y2 = D.response("HavriliakNegami", HN, W, "permitividad")
    r = client.post("/api/dielectrico", files={"file": ("d.csv", _csv(frequency=f, real=y1, imag=-y2))},
                    data={"x_col": "frequency", "y_col": "real", "y2_col": "imag",
                          "models": json.dumps(["Debye", "HavriliakNegami"]), "x_unit": "Hz"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["recomendacion"]["modelo"] == "HavriliakNegami"
    assert any("signo negativo" in n for n in d["notas"])
    hn = next(x for x in d["results"] if x["model"] == "HavriliakNegami")
    assert hn["params"]["tau"] == pytest.approx(1e-3, rel=1e-4)
    assert hn["curve_x"][0] < f.min() and hn["curve_x"][-1] > f.max()
