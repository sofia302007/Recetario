"""Etapa 3 · Arquitectura de recuperación aumentada."""
import pytest


class LLMFalso:
    """Doble de prueba: guarda el prompt recibido y responde algo fijo."""

    def __init__(self):
        self.prompts = []

    def generar(self, prompt):
        self.prompts.append(prompt)
        return "respuesta simulada"


@pytest.fixture
def pipeline_docs(embedder, carpeta_docs):
    from rag.documentos import cargar_documentos
    from rag.pipeline import PipelineRAG, indexar_documentos
    from rag.vector_store import MemoryVectorStore

    store = MemoryVectorStore(embedder)
    indexar_documentos(store, cargar_documentos(carpeta_docs))
    llm = LLMFalso()
    return PipelineRAG(store, llm, k=2, umbral=0.1), llm


def test_front_matter():
    from rag.documentos import separar_front_matter

    meta, texto = separar_front_matter(
        "---\ncategoria: postres\ntitulo: Tarta de manzana\n---\n# Ingredientes\ntexto"
    )
    assert meta == {"categoria": "postres", "titulo": "Tarta de manzana"}
    assert texto.startswith("# Ingredientes")


def test_carga_documentos_con_metadatos(carpeta_docs):
    from rag.documentos import cargar_documentos

    docs = cargar_documentos(carpeta_docs)
    assert len(docs) == 3
    pdf = next(d for d in docs if d.fuente == "recetario-navidad.pdf")
    recetas = next(
        d for d in docs
        if d.fuente == "100_recetas_saludables_para_disfrutar_en_familia_fys_compr_1_1.pdf"
    )
    sabor = next(d for d in docs if d.fuente == "Sabor332_cast.pdf")
    assert len(pdf.texto) > 1000
    assert pdf.metadata["fuente"] == "recetario-navidad.pdf"
    assert "Arroz con bacalao y coliflor" in recetas.texto
    assert recetas.metadata["fuente"] == recetas.fuente
    assert len(sabor.texto) > 1000


def test_prompt_contiene_instrucciones_contexto_y_pregunta():
    from rag.pipeline import RESPUESTA_SIN_CONTEXTO, construir_prompt
    from rag.vector_store import Resultado

    r = [Resultado("a", "Harina, manzana y canela", {"fuente": "tarta.pdf"}, 0.8)]
    prompt = construir_prompt("¿Qué ingredientes lleva la tarta?", r)
    assert "Harina, manzana y canela" in prompt
    assert "tarta.pdf" in prompt
    assert "¿Qué ingredientes lleva la tarta?" in prompt
    assert RESPUESTA_SIN_CONTEXTO in prompt


def test_responde_con_fuentes(pipeline_docs):
    pipeline, llm = pipeline_docs
    resp = pipeline.responder("¿Qué ingredientes llevan los buñuelos rellenos de yuca?")
    assert resp.texto == "respuesta simulada"
    assert resp.fuentes
    assert set(resp.fuentes) == {
        resultado.metadata["fuente"] for resultado in resp.resultados
    }
    assert "buñuelos" in llm.prompts[0].lower()


def test_sin_contexto_no_llama_al_modelo(embedder):
    from rag.pipeline import PipelineRAG, RESPUESTA_SIN_CONTEXTO
    from rag.vector_store import MemoryVectorStore

    llm = LLMFalso()
    pipeline = PipelineRAG(MemoryVectorStore(embedder), llm)
    resp = pipeline.responder("¿Qué ingredientes lleva el pastel de luna azul?")

    assert resp.texto == RESPUESTA_SIN_CONTEXTO
    assert llm.prompts == []


def test_modo_sin_modelo_extrae_fragmento(embedder, carpeta_docs):
    from rag.documentos import cargar_documentos
    from rag.llm import SinModeloLLM
    from rag.pipeline import PipelineRAG, indexar_fragmentos
    from rag.vector_store import MemoryVectorStore

    store = MemoryVectorStore(embedder)
    indexar_fragmentos(store, cargar_documentos(carpeta_docs))
    resp = PipelineRAG(store, SinModeloLLM(), k=2).responder(
        "¿Dónde encuentro la receta de arroz con bacalao y coliflor?"
    )
    assert "100_recetas_saludables_para_disfrutar_en_familia_fys_compr_1_1.pdf" in resp.texto
