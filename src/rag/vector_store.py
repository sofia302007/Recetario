"""Almacenes vectoriales en memoria y Chroma con búsqueda por similitud."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .embeddings import similitud_coseno


@dataclass
class Resultado:
    id: str
    texto: str
    metadata: dict = field(default_factory=dict)
    score: float = 0.0  # similitud coseno: 1 = idéntico, 0 = nada en común


class MemoryVectorStore:
    """Almacén vectorial en memoria con búsqueda exacta (NumPy)."""

    def __init__(self, embedder) -> None:
        self.embedder = embedder
        self._elementos: dict[str, tuple[str, dict, np.ndarray]] = {}

    def agregar(self, ids, textos, metadatas=None) -> None:
        ids, textos = list(ids), list(textos)
        if len(ids) != len(textos):
            raise ValueError("ids y textos deben tener la misma longitud")
        metadatas = list(metadatas) if metadatas is not None else [{} for _ in textos]
        if len(metadatas) != len(textos):
            raise ValueError("metadatas y textos deben tener la misma longitud")

        vectores = self.embedder.embed_many(textos)
        if len(vectores) != len(textos):
            raise ValueError("el embedder debe devolver un vector por cada texto")
        for identificador, texto, metadata, vector in zip(ids, textos, metadatas, vectores):
            self._elementos[str(identificador)] = (
                texto,
                dict(metadata or {}),
                np.asarray(vector, dtype=np.float32),
            )

    def contar(self) -> int:
        return len(self._elementos)

    def buscar(self, consulta: str, k: int = 4, filtro: dict | None = None) -> list[Resultado]:
        if k <= 0 or not self._elementos:
            return []

        vector_consulta = self.embedder.embed(consulta)
        resultados = []
        for identificador, (texto, metadata, vector) in self._elementos.items():
            if filtro and any(metadata.get(clave) != valor for clave, valor in filtro.items()):
                continue
            resultados.append(
                Resultado(
                    identificador,
                    texto,
                    dict(metadata),
                    similitud_coseno(vector_consulta, vector),
                )
            )
        resultados.sort(key=lambda resultado: (-resultado.score, resultado.id))
        return resultados[:k]

    def reiniciar(self) -> None:
        self._elementos.clear()


class ChromaVectorStore:
    """Almacén vectorial persistente con ChromaDB."""

    def __init__(self, embedder, ruta: str, coleccion: str = "recetario") -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError(
                "ChromaVectorStore requiere chromadb; instálalo desde requirements.txt."
            ) from exc

        self.embedder = embedder
        self._client = chromadb.PersistentClient(path=str(ruta))
        self._nombre = coleccion
        self._coleccion = self._obtener_coleccion()

    def _obtener_coleccion(self):
        return self._client.get_or_create_collection(
            name=self._nombre,
            metadata={"hnsw:space": "cosine"},
        )

    def reiniciar(self) -> None:
        nombres = {
            getattr(coleccion, "name", coleccion)
            for coleccion in self._client.list_collections()
        }
        if self._nombre in nombres:
            self._client.delete_collection(name=self._nombre)
        self._coleccion = self._obtener_coleccion()

    def agregar(self, ids, textos, metadatas=None) -> None:
        ids, textos = [str(i) for i in ids], list(textos)
        if len(ids) != len(textos):
            raise ValueError("ids y textos deben tener la misma longitud")
        if not textos:
            return

        vectores = self.embedder.embed_many(textos)
        argumentos = {
            "ids": ids,
            "documents": textos,
            "embeddings": np.asarray(vectores).tolist(),
        }
        if metadatas is not None:
            metadatas = list(metadatas)
            if len(metadatas) != len(textos):
                raise ValueError("metadatas y textos deben tener la misma longitud")
            argumentos["metadatas"] = [
                dict(metadata) if metadata else {"_empty_metadata": True}
                for metadata in metadatas
            ]
        self._coleccion.upsert(**argumentos)

    def contar(self) -> int:
        return self._coleccion.count()

    def buscar(self, consulta: str, k: int = 4, filtro: dict | None = None) -> list[Resultado]:
        total = self.contar()
        if k <= 0 or total == 0:
            return []

        argumentos = {
            "query_embeddings": [self.embedder.embed(consulta).tolist()],
            "n_results": min(k, total),
        }
        if filtro:
            condiciones = [{clave: {"$eq": valor}} for clave, valor in filtro.items()]
            argumentos["where"] = condiciones[0] if len(condiciones) == 1 else {"$and": condiciones}

        encontrados = self._coleccion.query(**argumentos)
        resultados = []
        for identificador, texto, metadata, distancia in zip(
            encontrados["ids"][0],
            encontrados["documents"][0],
            encontrados["metadatas"][0],
            encontrados["distances"][0],
        ):
            metadata = dict(metadata or {})
            metadata.pop("_empty_metadata", None)
            resultados.append(
                Resultado(
                    identificador,
                    texto,
                    metadata,
                    max(-1.0, min(1.0, 1.0 - float(distancia))),
                )
            )
        return resultados
