"""Métricas por imagem (tem / não tem tumor) a partir de rótulos YOLO e predições."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Confusao:
    vp: int = 0
    fp: int = 0
    vn: int = 0
    fn: int = 0

    @property
    def n(self) -> int:
        return self.vp + self.fp + self.vn + self.fn

    @staticmethod
    def _div(a: int, b: int) -> float | None:
        return a / b if b else None

    @property
    def acuracia(self):
        return self._div(self.vp + self.vn, self.n)

    @property
    def sensibilidade(self):
        return self._div(self.vp, self.vp + self.fn)

    @property
    def especificidade(self):
        return self._div(self.vn, self.vn + self.fp)

    @property
    def precisao(self):
        return self._div(self.vp, self.vp + self.fp)

    @property
    def f1(self):
        p, s = self.precisao, self.sensibilidade
        return 2 * p * s / (p + s) if p and s else None

    def somar(self, real: bool, previsto: bool) -> "Confusao":
        return Confusao(
            self.vp + (real and previsto),
            self.fp + (not real and previsto),
            self.vn + (not real and not previsto),
            self.fn + (real and not previsto),
        )

    def como_dict(self) -> dict:
        return {
            "n": self.n, "vp": self.vp, "fp": self.fp, "vn": self.vn, "fn": self.fn,
            "acuracia": self.acuracia, "sensibilidade": self.sensibilidade,
            "especificidade": self.especificidade, "precisao": self.precisao, "f1": self.f1,
        }


def rotulo_tem_tumor(arquivo_rotulo: Path, ids_tumor: set[int]) -> bool | None:
    """True/False conforme o rótulo YOLO tem caixa de tumor; None se o arquivo não existe."""
    if not arquivo_rotulo.exists():
        return None
    for linha in arquivo_rotulo.read_text().splitlines():
        partes = linha.split()
        if partes and int(float(partes[0])) in ids_tumor:
            return True
    return False
