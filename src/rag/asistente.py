"""Asistente RAG para el recetario."""
from __future__ import annotations

from .config import get_config
from .documentos import cargar_documentos
from .embeddings import get_embedder
from .llm import get_llm
from .pipeline import PipelineRAG, indexar_fragmentos
from .vector_store import ChromaVectorStore

CATEGORIAS = {
    "desayunos": "Desayunos",
    "entradas": "Entradas",
    "platos_principales": "Platos principales",
    "postres": "Postres",
    "bebidas": "Bebidas",
}


def crear_indice(store=None, reindexar: bool = False):
    cfg = get_config()
    if store is None:
        store = ChromaVectorStore(get_embedder(), cfg.chroma_dir, cfg.coleccion)

    if reindexar:
        store.reiniciar()
    if store.contar() == 0:
        documentos = cargar_documentos(cfg.docs_dir)
        indexar_fragmentos(store, documentos, cfg.chunk_size, cfg.chunk_overlap)
    return store


class Asistente:
    def __init__(self, store, llm=None) -> None:
        cfg = get_config()
        self.pipeline = PipelineRAG(
            store,
            llm if llm is not None else get_llm(),
            k=cfg.top_k,
            umbral=cfg.umbral_similitud,
        )

    def responder(self, pregunta: str, categoria: str | None = None):
        if categoria is not None and categoria not in CATEGORIAS:
            raise ValueError(f"Categoría desconocida: {categoria!r}")
        filtro = {"categoria": categoria} if categoria else None
        return self.pipeline.responder(pregunta, filtro=filtro)
