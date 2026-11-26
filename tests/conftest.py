"""Configuración común de las pruebas."""
import os
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

os.environ["EMBEDDING_BACKEND"] = "hash"
os.environ["LLM_PROVIDER"] = "ninguno"
os.environ.setdefault("UMBRAL_SIMILITUD", "0.25")


@pytest.fixture
def carpeta_docs() -> Path:
    return RAIZ / "data" / "recetario"


@pytest.fixture
def ruta_preguntas() -> Path:
    return RAIZ / "data" / "evaluacion" / "preguntas.json"


@pytest.fixture
def embedder():
    from rag.embeddings import HashEmbedder

    return HashEmbedder()
