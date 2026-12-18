"""Inferência: transforma a saída do YOLO num resultado simples e testável."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

from . import config


@dataclass(frozen=True)
class Deteccao:
    classe: str
    confianca: float
    caixa_xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class Resultado:
    imagem: Path
    deteccoes: tuple[Deteccao, ...] = field(default_factory=tuple)
    limiar: float = config.CONFIANCA_PADRAO

    @property
    def deteccoes_tumor(self) -> tuple[Deteccao, ...]:
        return tuple(d for d in self.deteccoes if d.classe in config.CLASSES_TUMOR)

    @property
    def tumor_detectado(self) -> bool:
        return bool(self.deteccoes_tumor)

    @property
    def confianca_maxima(self) -> float | None:
        tumores = self.deteccoes_tumor
        return max(d.confianca for d in tumores) if tumores else None

    def resumo(self) -> str:
        if self.tumor_detectado:
            return (
                f"Região compatível com tumor DETECTADA "
                f"({len(self.deteccoes_tumor)} região(ões), confiança máxima "
                f"{self.confianca_maxima:.0%})."
            )
        return f"Nenhuma região de tumor detectada com confiança >= {self.limiar:.0%}."


def montar_resultado(
    imagem: Path,
    nomes: dict[int, str],
    classes: Iterable[float],
    confiancas: Iterable[float],
    caixas: Sequence[Sequence[float]],
    limiar: float = config.CONFIANCA_PADRAO,
) -> Resultado:
    """Monta um Resultado a partir de listas simples (facilita testes sem modelo)."""
    deteccoes = tuple(
        Deteccao(nomes[int(c)], float(s), tuple(float(v) for v in b))  # type: ignore[arg-type]
        for c, s, b in zip(classes, confiancas, caixas)
        if float(s) >= limiar
    )
    deteccoes = tuple(sorted(deteccoes, key=lambda d: d.confianca, reverse=True))
    return Resultado(imagem=Path(imagem), deteccoes=deteccoes, limiar=limiar)


@lru_cache(maxsize=2)
def carregar_modelo(caminho: str | None = None):
    """Carrega o modelo só quando for usado (não na importação do módulo)."""
    from ultralytics import YOLO

    caminho_final = Path(caminho) if caminho else config.caminho_modelo()
    if not caminho_final.exists():
        raise FileNotFoundError(f"Modelo não encontrado: {caminho_final}")
    return YOLO(str(caminho_final))


def analisar(
    imagem: str | Path,
    modelo=None,
    limiar: float = config.CONFIANCA_PADRAO,
    salvar_anotada_em: Path | None = None,
) -> Resultado:
    """Roda o modelo numa imagem e devolve o Resultado (e, opcionalmente, a imagem anotada)."""
    modelo = modelo or carregar_modelo()
    saida = modelo.predict(str(imagem), conf=limiar, verbose=False)[0]
    caixas = saida.boxes
    resultado = montar_resultado(
        Path(imagem),
        saida.names,
        caixas.cls.tolist(),
        caixas.conf.tolist(),
        caixas.xyxy.tolist(),
        limiar,
    )
    if salvar_anotada_em is not None:
        salvar_anotada_em.parent.mkdir(parents=True, exist_ok=True)
        saida.save(filename=str(salvar_anotada_em))
    return resultado
