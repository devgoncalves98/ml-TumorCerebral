"""Avalia um modelo: métricas de detecção (mAP) e por imagem (tem / não tem tumor).

Exemplo:
    python evaluate.py --modelo runs/detect/train6/weights/best.pt --dados legacy
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tumorcerebral import config
from tumorcerebral.dados import resolver_dados
from tumorcerebral.inference import montar_resultado
from tumorcerebral.metrics import Confusao, rotulo_tem_tumor

EXTENSOES = {".jpg", ".jpeg", ".png", ".bmp"}


def argumentos() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modelo", default=str(config.MODELO_PADRAO))
    p.add_argument("--dados", default="legacy", help="'ultralytics', 'legacy' ou caminho de um yaml")
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=config.CONFIANCA_PADRAO, help="limiar por imagem")
    p.add_argument("--device", default="cpu")
    p.add_argument("--saida", default=None, help="arquivo JSON de saída")
    return p.parse_args()


def imagens_do_split(pastas) -> list[Path]:
    pastas = pastas if isinstance(pastas, list) else [pastas]
    arquivos: list[Path] = []
    for pasta in pastas:
        arquivos += sorted(p for p in Path(pasta).rglob("*") if p.suffix.lower() in EXTENSOES)
    return arquivos


def main() -> None:
    a = argumentos()
    from ultralytics import YOLO
    from ultralytics.data.utils import check_det_dataset, img2label_paths

    dados = resolver_dados(a.dados)
    info = check_det_dataset(dados)
    modelo = YOLO(a.modelo)

    deteccao = modelo.val(data=dados, split=a.split, imgsz=a.imgsz, device=a.device, plots=False, verbose=False)

    ids_tumor_gt = {i for i, n in info["names"].items() if n in config.CLASSES_TUMOR}
    imagens = imagens_do_split(info[a.split])
    confusao = Confusao()
    sem_rotulo = 0
    for inicio in range(0, len(imagens), 32):
        lote = imagens[inicio : inicio + 32]
        saidas = modelo.predict([str(p) for p in lote], imgsz=a.imgsz, conf=a.conf, device=a.device, verbose=False)
        rotulos = img2label_paths([str(p) for p in lote])
        for imagem, saida, rotulo in zip(lote, saidas, rotulos):
            real = rotulo_tem_tumor(Path(rotulo), ids_tumor_gt)
            if real is None:
                sem_rotulo += 1
                continue
            b = saida.boxes
            r = montar_resultado(imagem, saida.names, b.cls.tolist(), b.conf.tolist(), b.xyxy.tolist(), a.conf)
            confusao = confusao.somar(real, r.tumor_detectado)

    relatorio = {
        "modelo": a.modelo,
        "dados": a.dados,
        "split": a.split,
        "imgsz": a.imgsz,
        "limiar_imagem": a.conf,
        "deteccao": {
            "mAP50": float(deteccao.box.map50),
            "mAP50_95": float(deteccao.box.map),
            "precisao": float(deteccao.box.mp),
            "recall": float(deteccao.box.mr),
        },
        "por_imagem": confusao.como_dict(),
        "imagens_sem_rotulo_ignoradas": sem_rotulo,
    }
    destino = Path(a.saida) if a.saida else config.PASTA_SAIDA / "avaliacoes" / f"{Path(a.modelo).parent.parent.name}_{a.split}.json"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(relatorio, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(relatorio, indent=2, ensure_ascii=False))
    print(f"Salvo em {destino}")


if __name__ == "__main__":
    main()
