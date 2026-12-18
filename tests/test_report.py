from datetime import datetime
from pathlib import Path

import pytest

from tumorcerebral.inference import montar_resultado
from tumorcerebral.report import AVISO, gerar_relatorio, identificador_seguro


@pytest.mark.parametrize(
    "entrada, esperado",
    [("EX-001", "EX-001"), ("  exame 12 ", "exame_12"), ("../../etc/passwd", "etc_passwd"), ("ação", "a_o")],
)
def test_identificador_seguro(entrada, esperado):
    assert identificador_seguro(entrada) == esperado


@pytest.mark.parametrize("entrada", ["", "   ", "///"])
def test_identificador_vazio(entrada):
    with pytest.raises(ValueError):
        identificador_seguro(entrada)


def test_relatorio_usa_resultado_real(tmp_path):
    r = montar_resultado(Path("img.jpg"), {0: "tumor"}, [0], [0.83], [[1, 2, 3, 4]])
    quando = datetime(2026, 12, 18, 9, 30, 0)
    arquivo = gerar_relatorio("EX-001", r, "sem observações clínicas", pasta=tmp_path, quando=quando)
    texto = arquivo.read_text(encoding="utf-8")
    assert arquivo.name == "relatorio_EX-001_2026-12-18_09-30-00.txt"
    assert "DETECTADA" in texto and "83%" in texto
    assert "DETECTADO ou NÃO DETECTADO" not in texto
    assert AVISO in texto


def test_relatorio_sem_tumor(tmp_path):
    r = montar_resultado(Path("img.jpg"), {0: "tumor"}, [], [], [])
    texto = gerar_relatorio("EX-2", r, pasta=tmp_path).read_text(encoding="utf-8")
    assert "Nenhuma região de tumor detectada" in texto
    assert "(sem observações)" in texto
