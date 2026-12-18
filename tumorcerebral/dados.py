"""Resolve a configuração de dados para caminhos absolutos."""

from __future__ import annotations

import tempfile
from pathlib import Path

import yaml

from . import config

ATALHOS = {
    # Dataset atual da Ultralytics (classe única "tumor"), baixado automaticamente.
    "ultralytics": "brain-tumor.yaml",
    # Dataset do TCC, versionado neste repositório.
    "legacy": str(config.RAIZ / "configs" / "brain-tumor-legacy.yaml"),
}


def resolver_dados(dados: str) -> str:
    """Aceita um atalho, um yaml do repositório ou um yaml embutido da Ultralytics.

    Para yamls locais com "path" relativo, grava uma cópia temporária com o
    caminho absoluto, para que o treino funcione a partir de qualquer pasta.
    """
    dados = ATALHOS.get(dados, dados)
    caminho = Path(dados)
    if not caminho.is_file():
        return dados  # yaml embutido da Ultralytics, ex.: "brain-tumor.yaml"
    conteudo = yaml.safe_load(caminho.read_text(encoding="utf-8"))
    base = Path(conteudo.get("path", caminho.parent))
    if not base.is_absolute():
        base = (config.RAIZ / base).resolve()
    conteudo["path"] = str(base)
    temporario = Path(tempfile.gettempdir()) / f"tumorcerebral_{caminho.stem}.yaml"
    temporario.write_text(yaml.safe_dump(conteudo, allow_unicode=True), encoding="utf-8")
    return str(temporario)
