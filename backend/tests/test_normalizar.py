"""Conversión automática de archivos de otros equipos y formatos al formato FIME."""
import io
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402
import normalizar  # noqa: E402
from test_conformable import fime_csv  # noqa: E402

client = TestClient(main.app)
U = type("U", (), {"filename": "x.csv"})
AREA, L0 = 128.0, 110.0


def datos_mts(n=400):
    """Compresión de un material tipo ley de potencias: la fuerza sube y se sostiene; el deflectómetro va en negativo."""
    t = np.linspace(0.045, 120, n)
    f = np.minimum(t / 5, 1) * 600.0
    d = -(0.3 + 0.05 * np.maximum(t - 5, 1e-9) ** 0.07) * np.minimum(t / 5, 1)
    return t, f, d


def mts_csv(n=400):
    t, f, d = datos_mts(n)
    L = ['"File Path: C:\\MTS TestSuite\\Data Files\\prueba.csv   "', '"Test: MTS Compression relax (Deflectometer) - TPU"',
         '"Date: 9/09/2025 11:43:15 am"', '""', '""', '"Time ","Crosshead ","Load ","Deflectometer "', '"sec","mm","N","mm"']
    L += [f'"{a:.10g}","{-b * 1.1:.10g}","{c:.10g}","{b:.10g}"' for a, b, c in zip(t, d, f)]
    return ("\n".join(L) + "\n").encode()


def normalizar_api(nombre, raw, **data):
    r = client.post("/api/normalizar", files={"file": (nombre, raw)}, data=data)
    assert r.status_code == 200, r.text
    return r.json()


def test_mts_pide_la_geometria_y_convierte():
    d = normalizar_api("mts.csv", mts_csv())
    assert d["formato"] == "necesita" and d["necesita"] == ["area", "largo"]
    d = normalizar_api("mts.csv", mts_csv(), area=str(AREA), largo=str(L0))
    assert d["formato"] == "convertido" and d["muestras"] == ["M1"] and d["nombre"] == "mts_FIME.csv"
    t, f, dd = datos_mts()
    tb = main.load_table(U, d["csv"].encode())
    assert tb["fime"] and tb["samples"] == ["M1"]
    sub = tb["df"]
    assert np.allclose(sub["Tiempo [seg]"], t, rtol=1e-9)
    assert np.allclose(sub["Tension [N/mm2]"], f / AREA, rtol=1e-8)
    assert np.allclose(sub["Deformacion [%]"], -dd / L0 * 100, rtol=1e-8)  # compresión: valores positivos
    assert any("invirtió" in n for n in d["notas"])
    assert main.classify_fime(sub) == "creep"
    assert {m["variable"] for m in d["deteccion"][0]["mapa"]} == {"Tiempo", "Fuerza", "Desplazamiento", "Tension", "Deformacion"}
    assert next(m for m in d["deteccion"][0]["mapa"] if m["variable"] == "Desplazamiento")["columna"] == "Deflectometer"  # no el cabezal


def test_geometria_invalida():
    r = client.post("/api/normalizar", files={"file": ("m.csv", mts_csv())}, data={"area": "-3", "largo": "5"})
    assert r.status_code == 400
    r = client.post("/api/normalizar", files={"file": ("m.csv", mts_csv())}, data={"area": "abc"})
    assert r.status_code == 400


def test_varias_probetas_con_etiquetas_del_equipo():
    t, f, d = datos_mts(50)
    cab = ['"1 _ 1",,,"1 _ 2",,,"1 _ 3",,', '"Tiempo","Fuerza","Desplazamiento","Tiempo","Fuerza","Desplazamiento","Tiempo","Fuerza","Desplazamiento"',
           '"seg","N","mm","seg","N","mm","seg","N","mm"']
    filas = [",".join(f'"{v:.8g}"' for v in (t[i], f[i], -d[i]) * 3) for i in range(50)]
    out = normalizar_api("c.csv", ("\n".join(cab + filas) + "\n").encode(), area=str(AREA), largo=str(L0))
    assert out["muestras"] == ["M1", "M2", "M3"] and [x["origen"] for x in out["deteccion"]] == ["1 _ 1", "1 _ 2", "1 _ 3"]
    assert len(main.load_table(U, out["csv"].encode())["all"]) == 3


def test_ya_fime_no_se_toca():
    assert normalizar_api("f.csv", fime_csv("relaxation", n=2))["formato"] == "fime"
    sin_m = fime_csv("relaxation", n=1).decode().splitlines()
    cab = "Tiempo_M1,Fuerza_M1,Desplazamiento_M1,Tension_M1,Deformacion_M1"
    assert normalizar_api("g.csv", "\n".join([cab] + sin_m[1:]).encode())["formato"] == "fime"


def test_tabla_de_complianza_queda_como_estaba():
    raw = ("Time\tCreep Compliance\n" + "\n".join(f"{t:g}\t{1e-6 * t ** 0.1:g}" for t in np.linspace(0.2, 100, 60))).encode()
    assert normalizar_api("c.csv", raw)["formato"] == "original"
    p = client.post("/api/preview", files={"file": ("c.tsv", raw)}).json()
    assert p["format"] == "" and p["guess"]["test"] == "creep"


def test_encabezados_en_espanol_con_coma_decimal_y_otras_unidades():
    t, f, d = datos_mts(60)
    s_kpa, e = f / AREA * 1e3, -d / L0  # kPa y mm/mm
    L = ["Ensayo;relajación", "Tiempo (min);Tensión (kPa);Deformación (mm/mm)"]
    L += [f"{a / 60:.12f};{b:.10f};{c:.12f}".replace(".", ",") for a, b, c in zip(t, s_kpa, e)]
    out = normalizar_api("es.csv", ("\n".join(L) + "\n").encode())
    assert out["formato"] == "convertido"
    sub = main.load_table(U, out["csv"].encode())["df"]
    assert np.allclose(sub["Tiempo [seg]"], t, rtol=1e-5) and np.allclose(sub["Tension [N/mm2]"], f / AREA, rtol=1e-5)
    assert np.allclose(sub["Deformacion [%]"], e * 100, rtol=1e-5)


def test_excel_con_hoja_de_notas_primero(tmp_path):
    t, f, d = datos_mts(80)
    xl = io.BytesIO()
    with pd.ExcelWriter(xl, engine="openpyxl") as w:
        pd.DataFrame([["Informe del ensayo"], ["Operador: X"]]).to_excel(w, sheet_name="Notas", header=False, index=False)
        pd.DataFrame({"Time [s]": t, "Force [N]": f, "Stress [MPa]": f / AREA, "Strain [%]": -d / L0 * 100}).to_excel(
            w, sheet_name="Datos", index=False)
    out = normalizar_api("e.xlsx", xl.getvalue())
    assert out["formato"] == "convertido" and out["hoja"] == "Datos" and out["hojas"] == ["Notas", "Datos"]


def test_conversion_del_servidor_sin_que_el_cliente_la_pida():
    """Con tensión y deformación en el archivo, /api/preview y los demás endpoints lo leen como FIME."""
    cab = "Time (s),Force (N),Displacement (mm),Stress (MPa),Strain (%)"
    filas = fime_csv("relaxation", n=1).decode().splitlines()[3:]
    raw = "\n".join([cab] + filas).encode()
    p = client.post("/api/preview", files={"file": ("raw.csv", raw)}).json()
    assert p["format"] == "FIME" and p["guess"]["test"] == "relaxation"
    r = client.post("/api/conformable", files={"relax": ("raw.csv", raw)})
    assert r.status_code == 200, r.text
    sp = next(x for x in r.json()["relaxation"]["fits"] if x["model"] == "SpringPot")
    assert sp["params"]["alpha"] == pytest.approx(0.07, abs=0.003)


def test_un_csv_sin_datos_de_ensayo_no_se_rompe():
    assert normalizar_api("r.csv", b"a,b,c\nx,y,z\n1,2,3\n")["formato"] == "original"
    assert normalizar.normalize(pd.DataFrame([["a", "b"], ["x", "y"]], dtype=object)) is None
