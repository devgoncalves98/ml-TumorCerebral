from pathlib import Path

from tumorcerebral.inference import montar_resultado

NOMES_LEGACY = {0: "negative", 1: "positive"}
NOMES_NOVO = {0: "tumor"}


def test_filtra_por_limiar_e_ordena():
    r = montar_resultado(
        Path("x.jpg"), NOMES_LEGACY, [1, 1, 0], [0.2, 0.9, 0.5], [[0, 0, 1, 1]] * 3, limiar=0.25
    )
    assert [d.confianca for d in r.deteccoes] == [0.9, 0.5]
    assert r.tumor_detectado
    assert r.confianca_maxima == 0.9


def test_classe_negative_nao_conta_como_tumor():
    r = montar_resultado(Path("x.jpg"), NOMES_LEGACY, [0], [0.8], [[0, 0, 1, 1]])
    assert not r.tumor_detectado
    assert r.confianca_maxima is None
    assert "Nenhuma região" in r.resumo()


def test_classe_unica_tumor():
    r = montar_resultado(Path("x.jpg"), NOMES_NOVO, [0], [0.61], [[10, 20, 30, 40]])
    assert r.tumor_detectado
    assert "DETECTADA" in r.resumo() and "61%" in r.resumo()
    assert r.deteccoes[0].caixa_xyxy == (10.0, 20.0, 30.0, 40.0)


def test_sem_deteccoes():
    r = montar_resultado(Path("x.jpg"), NOMES_NOVO, [], [], [])
    assert not r.tumor_detectado and r.deteccoes == ()


def test_importar_inferencia_nao_carrega_ultralytics():
    import subprocess
    import sys

    raiz = Path(__file__).resolve().parent.parent
    codigo = "import sys, tumorcerebral.inference; print('ultralytics' in sys.modules)"
    saida = subprocess.run([sys.executable, "-c", codigo], cwd=raiz, capture_output=True, text=True, check=True)
    assert saida.stdout.strip() == "False"
