"""Relatório em texto do resultado de uma análise."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from .inference import Resultado

AVISO = (
    "AVISO: resultado gerado por um modelo acadêmico de aprendizado de máquina. "
    "Não é um dispositivo médico regularizado e não substitui a avaliação de um "
    "profissional de saúde."
)


def identificador_seguro(texto: str) -> str:
    """Normaliza um identificador para uso em nome de arquivo."""
    limpo = re.sub(r"[^A-Za-z0-9_-]+", "_", texto.strip())
    limpo = limpo.strip("_")
    if not limpo:
        raise ValueError("Identificador do exame vazio ou inválido.")
    return limpo[:64]


def texto_relatorio(id_exame: str, resultado: Resultado, observacoes: str, quando: datetime) -> str:
    linhas = [
        "-" * 60,
        "RELATÓRIO DE ANÁLISE AUTOMÁTICA - TUMOR CEREBRAL (RM)",
        "-" * 60,
        f"Identificador do exame: {id_exame}",
        f"Data e hora: {quando:%d/%m/%Y %H:%M:%S}",
        f"Imagem: {resultado.imagem.name}",
        "",
        f"Resultado: {resultado.resumo()}",
    ]
    for i, d in enumerate(resultado.deteccoes, start=1):
        x1, y1, x2, y2 = d.caixa_xyxy
        linhas.append(
            f"  {i}. classe={d.classe} confiança={d.confianca:.2f} "
            f"caixa=({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})"
        )
    linhas += [
        "",
        "Observações do profissional:",
        observacoes.strip() or "(sem observações)",
        "",
        AVISO,
        "",
    ]
    return "\n".join(linhas)


def gerar_relatorio(
    id_exame: str,
    resultado: Resultado,
    observacoes: str = "",
    pasta: Path | None = None,
    quando: datetime | None = None,
) -> Path:
    """Grava o relatório e retorna o caminho do arquivo."""
    from . import config

    pasta = pasta or config.PASTA_RELATORIOS
    quando = quando or datetime.now()
    pasta.mkdir(parents=True, exist_ok=True)
    seguro = identificador_seguro(id_exame)
    arquivo = pasta / f"relatorio_{seguro}_{quando:%Y-%m-%d_%H-%M-%S}.txt"
    arquivo.write_text(texto_relatorio(seguro, resultado, observacoes, quando), encoding="utf-8")
    return arquivo
