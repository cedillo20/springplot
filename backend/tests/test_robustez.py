"""Archivos y parámetros que antes daban error 500, y FractionalZener en creep."""
import json
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import engine
import main

client = TestClient(main.app, raise_server_exceptions=False)
HEAD = "Tiempo,Tension,Deformacion\ns,MPa,%\n"
DATOS = (HEAD + "".join(f"{i},{5 * i ** -0.1:.6f},1\n" for i in range(1, 200))).encode()


def post(url, raw, name="d.csv", **data):
    return client.post(url, files={"file": (name, raw)}, data=data)


@pytest.mark.parametrize("fila", ["{i},inf,3\n", "{i},1e308,1e-308\n", "{i},nan,-inf\n"])
def test_infinitos_y_valores_extremos(fila):
    raw = (HEAD + "".join(fila.format(i=i) for i in range(1, 60))).encode()
    for url in ("/api/preview", "/api/graficar", "/api/normalizar", "/api/tensile"):
        assert post(url, raw).status_code in (200, 400), url
    for url in ("/api/conformable", "/api/interconversion"):
        r = client.post(url, files={"relax": ("d.csv", raw)}, data={"models": '["SpringPot"]'})
        assert r.status_code == 400, url


def test_un_infinito_aislado_cuenta_como_dato_faltante():
    raw = DATOS + b"200,inf,1\n201,3,1\n"
    r = post("/api/graficar", raw, var="sigma")
    assert r.status_code == 200 and r.json()["probetas"][0]["observaciones"] == 200


@pytest.mark.parametrize("models", ["no json", "5", "null", '"SpringPot"', "[]", '["NoExiste"]', '[1, null, ["a"]]'])
def test_lista_de_modelos_no_valida(models):
    g = main.G_NAME
    assert post("/api/fit", DATOS, test="relaxation", x_col="Tiempo [s]", y_col=g, models=models).status_code == 400
    assert client.post("/api/interconversion", files={"relax": ("d.csv", DATOS)}, data={"models": models}).status_code == 400
    assert post("/api/dielectrico", b"f,a,b\n1,2,3\n", x_col="f", y_col="a", y2_col="b", models=models).status_code == 400


def test_misma_columna_en_dos_variables():
    raw = pd.DataFrame({"x": np.arange(1, 30), "y": np.arange(1, 30)}).to_csv(index=False).encode()
    for url, data in (("/api/fit", {"test": "relaxation", "models": '["SpringPot"]'}), ("/api/tensile", {})):
        r = post(url, raw, x_col="x", y_col="x", **data)
        assert r.status_code == 400 and "distintas" in r.json()["detail"]


def test_deformacion_maxima_infinita():
    assert post("/api/tensile", DATOS, hyper_max="inf").status_code == 400


def test_error_no_previsto_responde_en_json(monkeypatch):
    monkeypatch.setattr(main, "load_table", lambda *a, **k: 1 / 0)
    r = post("/api/preview", DATOS)
    assert r.status_code == 500 and "Revisa el archivo" in r.json()["detail"]


def test_csv_en_utf16_da_lo_mismo_que_en_utf8():
    for codec in ("utf-16", "utf-8-sig"):
        assert post("/api/preview", DATOS.decode().encode(codec)).json() == post("/api/preview", DATOS).json()


@pytest.mark.parametrize("sep", [b",", b";", b"\t"])
def test_lector_de_archivos_grandes_da_la_misma_tabla(monkeypatch, sep):
    raw = DATOS.replace(b",", sep)
    normal = main._read_csv(raw, "utf-8")
    monkeypatch.setattr(main, "BIG_BYTES", 1)
    pd.testing.assert_frame_equal(main._read_csv(raw, "utf-8"), normal)


def test_fz_creep_coincide_con_pyrheo():
    from pyRheo.rheo_models.creep_models import FractionalZener
    t = np.logspace(-2, 5, 8)
    for p in ((50, 400, 8, 0.7, 0.2, 0.05), (1e3, 1, 20, 0.95, 0.4, 0.3), (0.1, 5, 1e3, 0.3, 0.05, 0.9)):
        mine = engine.model_eval("creep", "FractionalZener", dict(zip(("G", "V", "K", "alpha", "beta", "kappa"), p)), t)
        np.testing.assert_allclose(mine, FractionalZener(*p, t), rtol=1e-9)


def test_fz_creep_ajusta_rapido_y_no_peor_que_los_modelos_que_contiene():
    rng = np.random.default_rng(3)
    x = np.logspace(0, 4, 100)
    y = engine._fz_creep(dict(G=50, V=400, K=8, alpha=0.7, beta=0.2, kappa=0.05), x) * (1 + 0.002 * rng.standard_normal(100))
    t0 = time.time()
    r = engine.run_fit("creep", x, [y], ["FractionalZener", "FractionalKelvinVoigt", "FractionalZenerSolidS"], x_all=x, ys_all=[y])
    assert time.time() - t0 < 60
    rms = {f["model"]: f["todos"]["rms_pct"] for f in r}
    assert rms["FractionalZener"] < 0.3
    assert rms["FractionalZener"] <= min(rms.values()) + 1e-6
    json.dumps(r, allow_nan=False)
