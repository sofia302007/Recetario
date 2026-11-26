"""Etapa 5 · Asistente RAG del recetario."""
import pytest


class LLMFalso:
    def __init__(self):
        self.prompts = []

    def generar(self, prompt):
        self.prompts.append(prompt)
        return "Respuesta de prueba"


@pytest.fixture
def indice(embedder):
    from rag.asistente import crear_indice
    from rag.vector_store import MemoryVectorStore

    return crear_indice(MemoryVectorStore(embedder), reindexar=True)


def test_crear_indice_indexa_las_tres_fuentes(indice):
    from rag.config import get_config
    from rag.documentos import cargar_documentos

    assert indice.contar() > 0
    documentos = cargar_documentos(get_config().docs_dir)
    assert {documento.fuente for documento in documentos} == {
        "100_recetas_saludables_para_disfrutar_en_familia_fys_compr_1_1.pdf",
        "recetario-navidad.pdf",
        "Sabor332_cast.pdf",
    }


def test_crear_indice_no_duplica(indice):
    from rag.asistente import crear_indice

    antes = indice.contar()
    crear_indice(indice)
    assert indice.contar() == antes


def test_asistente_cita_el_pdf(indice):
    from rag.asistente import Asistente

    respuesta = Asistente(indice, llm=LLMFalso()).responder(
        "¿Qué ingredientes llevan los buñuelos rellenos?"
    )
    assert respuesta.fuentes
    assert set(respuesta.fuentes) == {
        resultado.metadata["fuente"] for resultado in respuesta.resultados
    }
    assert respuesta.resultados


def test_nueva_fuente_pdf_se_cita(indice):
    from rag.asistente import Asistente

    respuesta = Asistente(indice, llm=LLMFalso()).responder(
        "¿Dónde encuentro la receta de arroz con bacalao y coliflor?"
    )
    assert respuesta.fuentes == [
        "100_recetas_saludables_para_disfrutar_en_familia_fys_compr_1_1.pdf"
    ]
    assert respuesta.resultados


def test_pregunta_fuera_de_dominio_no_llama_al_modelo(indice):
    from rag.asistente import Asistente
    from rag.pipeline import RESPUESTA_SIN_CONTEXTO

    llm = LLMFalso()
    respuesta = Asistente(indice, llm=llm).responder(
        "¿Quién ganó el mundial de fútbol de 2022?"
    )
    assert respuesta.texto == RESPUESTA_SIN_CONTEXTO
    assert not llm.prompts


def test_categoria_desconocida(indice):
    from rag.asistente import Asistente

    with pytest.raises(ValueError):
        Asistente(indice, llm=LLMFalso()).responder("receta", categoria="sopas")
