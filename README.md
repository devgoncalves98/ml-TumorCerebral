# ml-TumorCerebral

Detecção de tumores cerebrais em imagens de ressonância magnética (RM) com
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics). Projeto de TCC
em Ciência da Computação.

> **Aviso:** projeto acadêmico. Não é um dispositivo médico regularizado
> (ver RDC Anvisa 657/2022) e não deve ser usado para diagnóstico. Não use
> imagens de pacientes reais identificados.

## O que o projeto faz hoje

- **Detecção:** o modelo desenha caixas nas regiões que ele classifica. Ainda
  não há segmentação.
- **App de demonstração (tkinter):** abre uma imagem, mostra as detecções,
  registra se a predição foi correta e gera um relatório em texto com o
  resultado real e a confiança.
- **Treino e avaliação reproduzíveis:** `train.py` e `evaluate.py`, com
  versões fixas em `requirements.txt` e seed fixa.

## Estrutura

```
tumorcerebral/            código do projeto
  config.py               caminhos (pathlib) e parâmetros
  inference.py            roda o modelo e devolve um resultado simples
  report.py               relatório em texto
  metrics.py              métricas por imagem (tem / não tem tumor)
  dados.py                resolve os arquivos de configuração de dados
  app.py                  interface gráfica
main.py                   abre o app
train.py                  treino (padrão: YOLO26n)
evaluate.py               avaliação: mAP e métricas por imagem
configs/                  configuração do dataset do TCC
data/brain-tumor-legacy/  dataset usado no TCC (893 treino, 223 validação)
runs/detect/train6/       modelo do TCC (YOLOv8n, 2025) e gráficos do treino
exemplos/                 duas imagens de validação sem anotação
tests/                    testes (pytest)
```

## Instalação

Testado com Python 3.12 em Linux, só CPU.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

No Linux, o app precisa do tkinter do sistema (ex.: `sudo apt install python3-tk`).

## Uso

Abrir o app com o modelo do TCC:

```bash
python main.py
```

Para usar outro modelo, defina a variável `TUMOR_MODELO` com o caminho do `.pt`.

Avaliar o modelo do TCC:

```bash
python evaluate.py --dados legacy --imgsz 608
```

Treinar o YOLO26n no dataset atual da Ultralytics (baixado automaticamente):

```bash
python train.py --device 0          # GPU
python train.py --epocas 3 --device cpu --fracao 0.1   # teste rápido em CPU
```

Refazer o baseline do TCC com a configuração antiga:

```bash
python train.py --dados legacy --modelo yolov8n.pt --imgsz 608
```

Em CPU (4 núcleos) uma época do YOLO26n levou cerca de 4 minutos; para 100
épocas use GPU, por exemplo no Google Colab.

Rodar os testes:

```bash
pytest
```

## Resultados do modelo do TCC (medidos em 18/12/2026)

Avaliação do `runs/detect/train6/weights/best.pt` nas 223 imagens de
validação, com `python evaluate.py --dados legacy --imgsz 608`.
"Por imagem" significa: a imagem conta como positiva se tiver ao menos uma
caixa `positive` com confiança de 0,25 ou mais.

| Métrica | Valor |
| --- | --- |
| mAP50 (detecção) | 0,518 |
| mAP50-95 (detecção) | 0,374 |
| Acurácia por imagem | 49,8% |
| Sensibilidade por imagem | 64,2% |
| Especificidade por imagem | 41,5% |
| Precisão por imagem | 38,5% |

A versão anterior deste README citava acurácia de 95,2% em 1.116 imagens.
Esse número não se reproduz: 1.116 é a soma de treino e validação, e mesmo
nessa soma a acurácia por imagem fica em 88,1%. Nas imagens de treino o
modelo acerta cerca de 97%, sinal de sobreajuste.

## Dados

- **`data/brain-tumor-legacy`:** versão antiga do dataset
  [brain-tumor da Ultralytics](https://docs.ultralytics.com/datasets/detect/brain-tumor/),
  com as classes `negative` e `positive`. A Ultralytics não documenta o
  significado dessas classes nem a origem clínica das imagens.
- **`--dados ultralytics`:** versão atual do mesmo dataset (classe única
  `tumor`, 994 treino e 121 validação). Todas as imagens têm tumor, então ela
  mede detecção, mas não especificidade.

Limitações conhecidas: não há conjunto de teste separado, e as imagens não
trazem identificação de paciente, então fatias do mesmo exame podem estar no
treino e na validação.

## Próximos passos

1. Treinar YOLO26n e YOLO26s em GPU e comparar com o baseline nas mesmas condições.
2. Migrar para um dataset com rótulos documentados e divisão por paciente
   (ver o plano do projeto).
3. Segmentação das regiões do tumor.

## Autores

- Gabriel Gonçalves da Silva
- Johnathan Araujo Nunes
- Mateus Fonseca da Silva

## Licença

O Ultralytics é distribuído sob AGPL-3.0. A licença deste repositório ainda
não foi definida pelos autores.

```bibtex
@misc{jocher2026ultralyticsyolo26unifiedrealtime,
  title = {Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models},
  author = {Glenn Jocher and Jing Qiu and Mengyu Liu and Shuai Lyu and Fatih Cagatay Akyon and Muhammet Esat Kalfaoglu},
  year = {2026},
  eprint = {2606.03748},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  doi = {10.48550/arXiv.2606.03748},
  url = {https://arxiv.org/abs/2606.03748},
}
```
