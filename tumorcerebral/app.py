"""Interface gráfica (tkinter) para analisar uma imagem de ressonância.

Uso acadêmico de demonstração. Não há autenticação: o app roda localmente
e não deve receber exames reais identificados.
"""

from __future__ import annotations

import shutil
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog

from PIL import Image, ImageTk

from . import config
from .inference import Resultado, analisar, carregar_modelo
from .report import AVISO, gerar_relatorio, identificador_seguro

TAMANHO_PREVIA = (400, 400)


class App:
    def __init__(self, raiz: tk.Tk):
        self.raiz = raiz
        self.resultado: Resultado | None = None
        self.imagem_anotada: Path | None = None
        self.id_exame: str | None = None

        raiz.title("Detecção de Tumores Cerebrais (uso acadêmico)")
        raiz.geometry("1000x720")

        tk.Label(raiz, text="Sistema de Detecção de Tumores Cerebrais", font=("Arial", 16, "bold")).pack(pady=8)
        tk.Label(raiz, text=AVISO, wraplength=900, fg="#a00").pack(pady=4)

        topo = tk.Frame(raiz)
        topo.pack(pady=4)
        tk.Label(topo, text="Identificador do exame (não use nome do paciente):").pack(side=tk.LEFT, padx=5)
        self.entrada_id = tk.Entry(topo, width=30)
        self.entrada_id.pack(side=tk.LEFT, padx=5)

        imagens = tk.Frame(raiz)
        imagens.pack()
        tk.Label(imagens, text="Imagem original", font=("Arial", 12)).grid(row=0, column=0)
        tk.Label(imagens, text="Imagem analisada", font=("Arial", 12)).grid(row=0, column=1)
        self.rotulo_original = tk.Label(imagens)
        self.rotulo_original.grid(row=1, column=0, padx=20)
        self.rotulo_analisada = tk.Label(imagens)
        self.rotulo_analisada.grid(row=1, column=1, padx=20)

        self.texto_resultado = tk.StringVar(value="Nenhuma imagem analisada.")
        tk.Label(raiz, textvariable=self.texto_resultado, font=("Arial", 12)).pack(pady=8)

        botoes = tk.Frame(raiz)
        botoes.pack(pady=10)
        acoes = [
            ("Selecionar imagem", self.selecionar_imagem),
            ("Predição correta", lambda: self.registrar_revisao(True)),
            ("Predição incorreta", lambda: self.registrar_revisao(False)),
            ("Gerar relatório", self.gerar_relatorio),
        ]
        for coluna, (texto, comando) in enumerate(acoes):
            tk.Button(botoes, text=texto, font=("Arial", 12), command=comando).grid(row=0, column=coluna, padx=8)

    def selecionar_imagem(self) -> None:
        try:
            id_exame = identificador_seguro(self.entrada_id.get())
        except ValueError:
            messagebox.showwarning("Atenção", "Digite um identificador do exame antes de selecionar a imagem.")
            return
        caminho = filedialog.askopenfilename(filetypes=[("Imagens", "*.jpg *.jpeg *.png")])
        if not caminho:
            return
        try:
            modelo = carregar_modelo()
        except FileNotFoundError as erro:
            messagebox.showerror("Modelo", str(erro))
            return
        anotada = config.PASTA_PREDICOES / f"{id_exame}_{datetime.now():%Y-%m-%d_%H-%M-%S}.jpg"
        self.resultado = analisar(caminho, modelo=modelo, salvar_anotada_em=anotada)
        self.imagem_anotada = anotada
        self.id_exame = id_exame
        self._mostrar(self.rotulo_original, Path(caminho))
        self._mostrar(self.rotulo_analisada, anotada)
        self.texto_resultado.set(self.resultado.resumo())

    @staticmethod
    def _mostrar(rotulo: tk.Label, caminho: Path) -> None:
        imagem = Image.open(caminho)
        imagem.thumbnail(TAMANHO_PREVIA)
        foto = ImageTk.PhotoImage(imagem)
        rotulo.config(image=foto)
        rotulo.image = foto  # mantém a referência

    def registrar_revisao(self, correta: bool) -> None:
        if not self.resultado or not self.imagem_anotada:
            messagebox.showwarning("Aviso", "Nenhuma imagem foi analisada ainda.")
            return
        pasta = config.PASTA_REVISAO_CORRETA if correta else config.PASTA_REVISAO_INCORRETA
        pasta.mkdir(parents=True, exist_ok=True)
        destino = pasta / self.imagem_anotada.name
        shutil.copy(self.imagem_anotada, destino)
        messagebox.showinfo("Revisão registrada", f"Imagem copiada para: {destino}")

    def gerar_relatorio(self) -> None:
        if not self.resultado or not self.id_exame:
            messagebox.showwarning("Aviso", "Nenhuma imagem foi analisada ainda.")
            return
        observacoes = simpledialog.askstring("Relatório", "Observações (opcional):") or ""
        arquivo = gerar_relatorio(self.id_exame, self.resultado, observacoes)
        messagebox.showinfo("Relatório", f"Relatório salvo em: {arquivo}")


def main() -> None:
    raiz = tk.Tk()
    App(raiz)
    raiz.mainloop()


if __name__ == "__main__":
    main()
