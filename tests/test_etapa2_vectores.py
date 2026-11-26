"""Etapa 2 · Bases de datos vectoriales y búsqueda por similitud."""
import pytest

TEXTOS = [
    "Los buñuelos rellenos de yuca se preparan con yuca y queso",
    "El brownie de chocolate lleva cacao, harina y azúcar",
    "El arroz con bacalao y coliflor se prepara con pescado y verduras",
    "El aguacate con palitos de cangrejo se sirve como entrante",
]
IDS = ["bunuelos", "brownie", "arroz", "entrante"]
METAS = [
    {"categoria": "platos_principales"},
    {"categoria": "postres"},
    {"categoria": "platos_principales"},
    {"categoria": "entradas"},
]


@pytest.fixture(params=["memoria", "chroma"])
def store(request, embedder, tmp_path):
    from rag.vector_store import ChromaVectorStore, MemoryVectorStore

    if request.param == "memoria":
        s = MemoryVectorStore(embedder)
    else:
        s = ChromaVectorStore(embedder, str(tmp_path / "chroma"), "prueba")
    s.agregar(IDS, TEXTOS, METAS)
    return s


def test_cuenta_los_elementos(store):
    assert store.contar() == 4


def test_el_mas_cercano_es_el_correcto(store):
    r = store.buscar("¿qué receta combina bacalao y coliflor?", k=1)
    assert r[0].id == "arroz"
    assert r[0].texto == TEXTOS[2]


def test_resultados_ordenados_y_con_score(store):
    r = store.buscar("postre de chocolate", k=3)
    assert len(r) == 3
    assert r[0].id == "brownie"
    assert all(-1.0 <= x.score <= 1.0001 for x in r)
    assert r[0].score >= r[1].score >= r[2].score


def test_filtro_por_metadatos(store):
    r = store.buscar("aguacate con cangrejo", k=4, filtro={"categoria": "entradas"})
    assert r and all(x.metadata["categoria"] == "entradas" for x in r)


def test_chroma_persiste_en_disco(embedder, tmp_path):
    from rag.vector_store import ChromaVectorStore

    ruta = str(tmp_path / "persistente")
    ChromaVectorStore(embedder, ruta, "coleccion").agregar(IDS, TEXTOS, METAS)
    reabierta = ChromaVectorStore(embedder, ruta, "coleccion")  # como si reiniciáramos el programa
    assert reabierta.contar() == 4
    reabierta.reiniciar()
    assert reabierta.contar() == 0
