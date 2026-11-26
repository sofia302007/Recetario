"""Representación vectorial de texto para la búsqueda semántica.

Un *embedding* convierte un texto en un vector de números de tamaño fijo.
Textos con significado parecido quedan cerca en ese espacio, y "cerca" se
mide con la similitud coseno.

"""
from __future__ import annotations

import hashlib
import re
import unicodedata

import numpy as np

from .config import get_config

STOPWORDS: set[str] = {
    "a", "al", "algo", "como", "con", "cual", "cuando", "cuantos", "de", "del", "donde",
    "el", "ella", "ellas", "ellos", "en", "entre", "era", "es", "esa", "ese",
    "eso", "esta", "este", "esto", "fue", "ha", "hay", "la", "las", "lo", "los",
    "mas", "mi", "mis", "muy", "no", "o", "para", "pero", "por", "que", "se",
    "si", "sin", "su", "sus", "te", "tengo", "tu", "tus", "un", "una", "uno",
    "unos", "unas", "y",
}


def normalizar(texto: str) -> str:
    """Pasa a minúsculas y quita tildes: 'Puré' -> 'pure'."""
    texto = unicodedata.normalize("NFD", texto.lower())
    return "".join(caracter for caracter in texto if not unicodedata.combining(caracter))


def tokenizar(texto: str) -> list[str]:
    """Palabras normalizadas, sin stopwords, recortadas a 5 letras."""
    palabras = re.findall(r"[a-z0-9]+", normalizar(texto))
    return [palabra[:5] for palabra in palabras if palabra not in STOPWORDS]


class HashEmbedder:
    """Embedding didáctico: bolsa de palabras proyectada con hashing."""

    def __init__(self, dim: int = 512) -> None:
        if dim <= 0:
            raise ValueError("dim debe ser mayor que cero")
        self.dim = dim

    def embed(self, texto: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for token in tokenizar(texto):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            indice = int.from_bytes(digest[:4], "little") % self.dim
            vector[indice] += 1.0
        norma = np.linalg.norm(vector)
        if norma:
            vector /= norma
        return vector

    def embed_many(self, textos: list[str]) -> np.ndarray:
        if not textos:
            return np.empty((0, self.dim), dtype=np.float32)
        return np.vstack([self.embed(texto) for texto in textos])


class SentenceTransformerEmbedder:
    """Embedding neuronal con un modelo multilingüe de sentence-transformers."""

    def __init__(self, modelo: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "El backend local requiere sentence-transformers; instálalo desde requirements-modelo.txt."
            ) from exc
        self.modelo = SentenceTransformer(modelo)
        self.dim = self.modelo.get_sentence_embedding_dimension()

    def embed(self, texto: str) -> np.ndarray:
        return np.asarray(self.modelo.encode(texto), dtype=np.float32)

    def embed_many(self, textos: list[str]) -> np.ndarray:
        if not textos:
            return np.empty((0, self.dim), dtype=np.float32)
        return np.asarray(self.modelo.encode(textos), dtype=np.float32)


def get_embedder(backend: str | None = None):
    """Crea el embedder según la configuración (EMBEDDING_BACKEND)."""
    cfg = get_config()
    backend = (backend or cfg.embedding_backend).lower()
    if backend == "hash":
        return HashEmbedder()
    if backend == "local":
        return SentenceTransformerEmbedder(cfg.embedding_model)
    raise ValueError(f"EMBEDDING_BACKEND desconocido: {backend!r}")


def similitud_coseno(a: np.ndarray, b: np.ndarray) -> float:
    """cos(θ) = (a · b) / (|a| |b|)."""
    norma_a, norma_b = np.linalg.norm(a), np.linalg.norm(b)
    if norma_a == 0 or norma_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norma_a * norma_b))


def mas_similares(consulta: str, textos: list[str], embedder, k: int = 3) -> list[tuple[int, float]]:
    """Los k textos más parecidos a la consulta como (índice, similitud)."""
    if k <= 0 or not textos:
        return []
    vector_consulta = embedder.embed(consulta)
    similares = [
        (indice, similitud_coseno(vector_consulta, embedder.embed(texto)))
        for indice, texto in enumerate(textos)
    ]
    return sorted(similares, key=lambda par: (-par[1], par[0]))[:k]
