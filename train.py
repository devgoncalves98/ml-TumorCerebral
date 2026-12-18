"""Treina um detector YOLO de tumor cerebral de forma reproduzível.

Exemplos:
    python train.py                                   # YOLO26n no dataset atual da Ultralytics
    python train.py --dados legacy --modelo yolov8n.pt # refaz o baseline do TCC
    python train.py --epocas 3 --fracao 0.1           # teste rápido em CPU
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime
from pathlib import Path

from tumorcerebral import config
from tumorcerebral.dados import resolver_dados


def argumentos() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelo", default="yolo26n.pt", help="pesos iniciais (padrão: yolo26n.pt)")
    p.add_argument("--dados", default="ultralytics", help="'ultralytics', 'legacy' ou caminho de um yaml")
    p.add_argument("--epocas", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None, help="ex.: 0 para GPU, cpu para CPU")
    p.add_argument("--fracao", type=float, default=1.0, help="fração do treino a usar (testes rápidos)")
    p.add_argument("--paciencia", type=int, default=50)
    p.add_argument("--nome", default=None, help="nome da pasta em runs/detect/")
    return p.parse_args()


def main() -> None:
    a = argumentos()
    from ultralytics import YOLO, __version__ as versao_ultralytics
    import torch

    nome = a.nome or f"{Path(a.modelo).stem}_{a.dados if '/' not in a.dados else Path(a.dados).stem}"
    modelo = YOLO(a.modelo)
    resultados = modelo.train(
        data=resolver_dados(a.dados),
        epochs=a.epocas,
        imgsz=a.imgsz,
        batch=a.batch,
        seed=a.seed,
        deterministic=True,
        device=a.device,
        fraction=a.fracao,
        patience=a.paciencia,
        project=str(config.RAIZ / "runs" / "detect"),
        name=nome,
        exist_ok=False,
    )
    pasta = Path(resultados.save_dir) if resultados is not None else Path(modelo.trainer.save_dir)
    ambiente = {
        "data": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "ultralytics": versao_ultralytics,
        "torch": torch.__version__,
        "argumentos": vars(a),
    }
    (pasta / "ambiente.json").write_text(json.dumps(ambiente, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Treino salvo em {pasta}. Avalie com: python evaluate.py --modelo {pasta / 'weights' / 'best.pt'} --dados {a.dados}")


if __name__ == "__main__":
    main()
