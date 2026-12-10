"""Pruebas de la pestaña «Graficar datos»: curvas por probeta y media entre probetas."""
import io
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402

import graficar  # noqa: E402
import main  # noqa: E402

client = TestClient(main.app)
E0 = [120.0, 110.0, 130.0]


def fime_xlsx(n=3, t_end=300.0, dt=0.01):
    """Archivo FIME de relajación con n probetas: deformación con rampa hasta 1 % y E(t) = E0 (1 + 0.3 (1 + t/5)^-0.4)."""
    blocks = []
    for k in range(n):
        t = np.round(np.arange(0, t_end + dt / 2, dt), 4)
        eps = np.minimum(t / 0.5, 1.0)
        sig = E0[k] * (1 + 0.3 * (1 + t / 5) ** -0.4) * eps / 100
        head = [[f"M{k + 1}", None, None, None, None], ["Tiempo", "Fuerza", "Desplazamiento", "Tension", "Deformacion"],
                ["seg", "N", "mm", "N/mm2", "%"]]
        blocks.append(pd.DataFrame(head + np.column_stack([t, sig * 40, eps, sig, eps]).tolist()))
    buf = io.BytesIO()
    pd.concat(blocks, axis=1).to_excel(buf, header=False, index=False)
    return buf.getvalue()


def post(raw, **data):
    return client.post("/api/graficar", files={"file": ("datos.xlsx", raw)}, data=data)


@pytest.fixture(scope="module")
def tres():
    return fime_xlsx()


def test_tres_probetas_y_media(tres):
    r = post(tres)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["tipo"] == "relaxation" and j["var"] == "E"
    assert [p["nombre"] for p in j["probetas"]] == ["M1", "M2", "M3"]
    m = j["media"]
    t = np.array(m["t"]) + j["probetas"][0]["rampa"]["origen_s"]  # tiempo del archivo
    ref = np.mean(E0) * (1 + 0.3 * (1 + t / 5) ** -0.4)
    assert m["n"] == 3
    assert np.allclose(m["media"], ref, rtol=1e-6)
    s_ref = np.std(E0, ddof=1) * (1 + 0.3 * (1 + t / 5) ** -0.4)  # n − 1
    assert np.allclose(m["s"], s_ref, rtol=1e-6)


def test_excluir_probeta_de_la_media(tres):
    j = post(tres, incluir=json.dumps(["M1", "M3"])).json()
    assert j["media"]["n"] == 2
    assert [p["incluida"] for p in j["probetas"]] == [True, False, True]
    t = np.array(j["media"]["t"]) + j["probetas"][0]["rampa"]["origen_s"]
    assert np.allclose(j["media"]["media"], 125.0 * (1 + 0.3 * (1 + t / 5) ** -0.4), rtol=1e-6)


def test_una_probeta_sin_media():
    j = post(fime_xlsx(n=1)).json()
    assert len(j["probetas"]) == 1 and j["media"] is None


def test_variables_y_rampa(tres):
    j = post(tres, var="sigma", rampa="0").json()
    p = j["probetas"][0]
    assert j["eje_y"] == "Tensión [MPa]" and p["t"][0] == 0.0 and p["rampa"] is None
    j = post(tres).json()
    assert j["probetas"][0]["rampa"]["duracion_s"] > 0 and j["probetas"][0]["t"][0] > 0
    j = post(tres, var="D").json()
    assert j["eje_y"] == "D(t) = Deformación/Tensión [1/MPa]"
    assert np.allclose(1 / np.array(j["media"]["media"][-1]), np.mean(E0) * (1 + 0.3 * (1 + 300 / 5) ** -0.4), rtol=5e-3)


def test_puntos_reducidos_para_dibujar(tres):
    p = post(tres).json()["probetas"][0]
    assert p["observaciones"] > 29000 and len(p["t"]) <= 2 * graficar.MAX_SHOW
    assert np.all(np.diff(p["t"]) > 0)


def test_sin_tiempo_comun():
    a = (np.linspace(1, 10, 50), np.ones(50))
    b = (np.linspace(20, 30, 50), np.ones(50))
    assert "motivo" in graficar.mean_curve([a, b])


def test_archivo_sin_formato_fime():
    r = client.post("/api/graficar", files={"file": ("datos.csv", b"t,G\n1,2\n2,3\n")})
    assert r.status_code == 400 and "M1, M2" in r.json()["detail"]


def test_variable_no_valida(tres):
    assert post(tres, var="xyz").status_code == 400


def ancho_csv(units=True, sep="_", e_unit="%", s_unit="MPa", tiempo_comun=False):
    """CSV con encabezados Tiempo_M1, Tension_M1…, como los que exporta Origin."""
    t = np.round(np.arange(0, 300.5, 0.5), 2)
    eps = np.minimum(t / 0.5, 1.0)
    cols, head, unit = [], [], []
    for k in range(3):
        sig = E0[k] * (1 + 0.3 * (1 + t / 5) ** -0.4) * eps / 100
        fs = {"%": 1, "mm/mm": 0.01}[e_unit], {"MPa": 1, "kPa": 1e3}[s_unit]
        block = [("Tiempo", "s", t), ("Tension", s_unit, sig * fs[1]), ("Deformacion", e_unit, eps * fs[0])]
        if tiempo_comun:
            block = block[1:] if k else block
        for n, u, v in block:
            shared = tiempo_comun and n == "Tiempo"
            head.append(n if shared else f"{n}{sep}M{k + 1}")
            unit.append(u)
            cols.append(v)
    rows = [",".join(head)] + ([",".join(unit)] if units else []) + [",".join(f"{x:.10g}" for x in r) for r in np.column_stack(cols)]
    return ("\n".join(rows) + "\n").encode()


@pytest.mark.parametrize("kw", [{}, {"sep": " "}, {"units": False}, {"e_unit": "mm/mm", "s_unit": "kPa"}, {"tiempo_comun": True}])
def test_encabezados_con_la_probeta(kw):
    r = client.post("/api/graficar", files={"file": ("datos.csv", ancho_csv(**kw))})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["tipo"] == "relaxation" and [p["nombre"] for p in j["probetas"]] == ["M1", "M2", "M3"]
    t = np.array(j["media"]["t"]) + j["probetas"][0]["rampa"]["origen_s"]
    assert np.allclose(j["media"]["media"], np.mean(E0) * (1 + 0.3 * (1 + t / 5) ** -0.4), rtol=1e-6)
    if kw.get("units") is False:
        assert any("se supuso" in n for n in j["notas"])


def test_tabla_sin_probetas_es_m1():
    csv = b"Tiempo [s],Tension [MPa],Deformacion [%]\n" + b"".join(f"{t},{0.5 + 0.001 * t},{1.0}\n".encode() for t in range(1, 50))
    j = client.post("/api/graficar", files={"file": ("datos.csv", csv)}).json()
    assert [p["nombre"] for p in j["probetas"]] == ["M1"] and j["media"] is None


def test_ajuste_de_datos_ve_las_probetas_del_csv_ancho():
    j = client.post("/api/preview", files={"file": ("datos.csv", ancho_csv())}).json()
    assert j["format"] == "FIME" and j["samples"] == ["M1", "M2", "M3"]
