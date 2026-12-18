import pytest

from tumorcerebral.metrics import Confusao, rotulo_tem_tumor


def test_confusao_e_metricas():
    c = Confusao()
    for real, prev in [(True, True)] * 8 + [(True, False)] * 2 + [(False, False)] * 9 + [(False, True)]:
        c = c.somar(real, prev)
    assert (c.vp, c.fn, c.vn, c.fp) == (8, 2, 9, 1)
    assert c.acuracia == pytest.approx(17 / 20)
    assert c.sensibilidade == pytest.approx(0.8)
    assert c.especificidade == pytest.approx(0.9)
    assert c.precisao == pytest.approx(8 / 9)
    assert c.f1 == pytest.approx(2 * (8 / 9) * 0.8 / ((8 / 9) + 0.8))


def test_metricas_indefinidas_sem_negativos():
    c = Confusao().somar(True, True)
    assert c.especificidade is None


def test_rotulo_tem_tumor(tmp_path):
    a = tmp_path / "a.txt"
    a.write_text("0 0.5 0.5 0.1 0.1\n1 0.2 0.2 0.1 0.1")
    b = tmp_path / "b.txt"
    b.write_text("0 0.5 0.5 0.1 0.1")
    assert rotulo_tem_tumor(a, {1}) is True
    assert rotulo_tem_tumor(b, {1}) is False
    assert rotulo_tem_tumor(tmp_path / "nao_existe.txt", {1}) is None
