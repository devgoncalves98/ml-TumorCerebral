"""Caminhos e parâmetros do projeto, independentes de sistema operacional."""

from __future__ import annotations

import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

# Modelo usado pelo app. Pode ser trocado com a variável de ambiente TUMOR_MODELO.
MODELO_PADRAO = RAIZ / "runs" / "detect" / "train6" / "weights" / "best.pt"

# Pastas de saída do app (ignoradas pelo git).
PASTA_SAIDA = RAIZ / "saida"
PASTA_PREDICOES = PASTA_SAIDA / "predicoes"
PASTA_RELATORIOS = PASTA_SAIDA / "relatorios"
PASTA_REVISAO_CORRETA = PASTA_SAIDA / "revisao" / "correta"
PASTA_REVISAO_INCORRETA = PASTA_SAIDA / "revisao" / "incorreta"

# Limiar de confiança padrão para considerar uma detecção.
CONFIANCA_PADRAO = 0.25

# Nomes de classe tratados como "tumor".
# - "tumor": dataset atual da Ultralytics (classe única, nov/2026).
# - "positive": dataset antigo da Ultralytics, usado no TCC. O significado das
#   classes "negative"/"positive" não é documentado pela Ultralytics.
CLASSES_TUMOR = frozenset({"tumor", "positive"})


def caminho_modelo() -> Path:
    """Retorna o caminho do modelo, respeitando a variável TUMOR_MODELO."""
    valor = os.environ.get("TUMOR_MODELO")
    return Path(valor).expanduser().resolve() if valor else MODELO_PADRAO
