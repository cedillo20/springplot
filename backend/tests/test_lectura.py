"""Pruebas de lectura de archivos: .xlsx con rutas internas escritas con «\\», como los del equipo del laboratorio."""
import io
import os
import sys
import zipfile

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402

client = TestClient(main.app)


def xlsx_backslash():
    """.xlsx normal con las rutas internas reescritas con «\\»."""
    buf = io.BytesIO()
    pd.DataFrame({"t": [1.0, 2.0, 3.0], "G": [3.0, 2.0, 1.0]}).to_excel(buf, index=False)
    zin, out = zipfile.ZipFile(buf), io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        for i in zin.infolist():
            zi = zipfile.ZipInfo("x")
            zi.filename = i.filename.replace("/", "\\")  # después del constructor, que en Windows cambia «\\» por «/»
            zi.compress_type = zipfile.ZIP_DEFLATED
            zout.writestr(zi, zin.read(i))
    return out.getvalue()


@pytest.fixture
def linux(monkeypatch):
    monkeypatch.setattr(os, "sep", "/")  # zipfile solo convierte «\\» a «/» si os.sep es «\\»


def test_el_archivo_de_prueba_falla_sin_la_correccion(linux):
    with pytest.raises(Exception):
        pd.ExcelFile(io.BytesIO(xlsx_backslash()))


def test_xlsx_con_rutas_de_windows(linux):
    raw = xlsx_backslash()
    assert all("\\" not in i.orig_filename for i in zipfile.ZipFile(io.BytesIO(main._zip_slashes(raw))).infolist())
    r = client.post("/api/preview", files={"file": ("datos.xlsx", raw)})
    assert r.status_code == 200, r.text
    assert r.json()["columns"] == ["t", "G"] and r.json()["rows"] == 3


def test_xlsx_normal_no_se_reescribe():
    buf = io.BytesIO()
    pd.DataFrame({"t": [1.0]}).to_excel(buf, index=False)
    assert main._zip_slashes(buf.getvalue()) == buf.getvalue()
    assert main._zip_slashes(b"no es zip") == b"no es zip"
