"""Etapa 2 · Indexar fragmentos de recetas en ChromaDB y buscar por similitud.

Uso:
    python scripts/etapa2_buscar.py "¿cómo preparo una tarta de manzana?"
    python scripts/etapa2_buscar.py "receta de bacalao" --fuente 100_recetas_saludables_para_disfrutar_en_familia_fys_compr_1_1.pdf
"""
import argparse

import _ruta  # noqa: F401
from rag.config import get_config
from rag.documentos import cargar_documentos
from rag.embeddings import get_embedder
from rag.chunking import fragmentar_documentos
from rag.vector_store import ChromaVectorStore

parser = argparse.ArgumentParser()
parser.add_argument("consulta")
parser.add_argument("-k", type=int, default=3)
parser.add_argument("--fuente", default=None, help="filtra por el nombre del PDF")
args = parser.parse_args()

cfg = get_config()
store = ChromaVectorStore(get_embedder(), cfg.chroma_dir, "etapa2_recetas")

if store.contar() == 0:
    fragmentos = fragmentar_documentos(
        cargar_documentos(cfg.docs_dir), cfg.chunk_size, cfg.chunk_overlap
    )
    store.agregar(
        [fragmento.id for fragmento in fragmentos],
        [fragmento.texto for fragmento in fragmentos],
        [fragmento.metadata for fragmento in fragmentos],
    )
    print(f"Indexados {store.contar()} fragmentos de recetas en {cfg.chroma_dir}\n")

filtro = {"fuente": args.fuente} if args.fuente else None
for r in store.buscar(args.consulta, k=args.k, filtro=filtro):
    print(f"{r.score:5.2f}  [{r.metadata['fuente']}]  {r.texto[:110]}...")
