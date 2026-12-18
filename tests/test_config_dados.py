from pathlib import Path

import yaml

from tumorcerebral import config
from tumorcerebral.dados import resolver_dados

LEGACY = config.RAIZ / "data" / "brain-tumor-legacy"


def test_modelo_padrao_portatil(monkeypatch):
    monkeypatch.delenv("TUMOR_MODELO", raising=False)
    assert config.caminho_modelo() == config.RAIZ / "runs" / "detect" / "train6" / "weights" / "best.pt"
    assert "\\" not in str(config.caminho_modelo())


def test_modelo_por_variavel(monkeypatch, tmp_path):
    monkeypatch.setenv("TUMOR_MODELO", str(tmp_path / "m.pt"))
    assert config.caminho_modelo() == tmp_path / "m.pt"


def test_resolver_legacy_gera_caminho_absoluto():
    conteudo = yaml.safe_load(Path(resolver_dados("legacy")).read_text(encoding="utf-8"))
    assert Path(conteudo["path"]).is_absolute()
    assert Path(conteudo["path"]) == LEGACY
    assert conteudo["names"] == {0: "negative", 1: "positive"}


def test_yaml_embutido_passa_direto():
    assert resolver_dados("ultralytics") == "brain-tumor.yaml"


def test_dataset_legacy_integro():
    for split, n_imagens in (("train", 893), ("valid", 223)):
        imagens = sorted((LEGACY / split / "images").iterdir())
        assert len(imagens) == n_imagens
        for rotulo in (LEGACY / split / "labels").glob("*.txt"):
            for linha in rotulo.read_text().splitlines():
                if not linha.strip():
                    continue
                c, *coords = linha.split()
                assert c in {"0", "1"}
                assert len(coords) == 4
                assert all(0.0 <= float(v) <= 1.0 for v in coords), rotulo
