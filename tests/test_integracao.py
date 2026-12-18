"""Teste de ponta a ponta com o modelo do TCC (pula se o Ultralytics não estiver instalado)."""

import pytest

from tumorcerebral import config

pytest.importorskip("ultralytics")


@pytest.mark.skipif(not config.MODELO_PADRAO.exists(), reason="modelo do TCC ausente")
def test_analisa_imagem_de_exemplo(tmp_path):
    from tumorcerebral.inference import analisar, carregar_modelo

    anotada = tmp_path / "anotada.jpg"
    r = analisar(config.RAIZ / "exemplos" / "exemplo_positive.jpg", modelo=carregar_modelo(), salvar_anotada_em=anotada)
    assert anotada.exists()
    assert all(d.confianca >= r.limiar for d in r.deteccoes)
    assert isinstance(r.resumo(), str)
