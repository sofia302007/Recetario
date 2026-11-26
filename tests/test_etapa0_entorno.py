"""Etapa 0 · El entorno está listo."""
import importlib
import sys


def test_version_de_python():
    assert sys.version_info >= (3, 10), "Se necesita Python 3.10 o superior"


def test_dependencias_instaladas():
    for paquete in ["numpy", "chromadb", "pypdf", "fontTools", "requests"]:
        importlib.import_module(paquete)


def test_fuentes_del_recetario(carpeta_docs):
    archivos = sorted(p.name for p in carpeta_docs.iterdir() if p.is_file())
    assert archivos == [
        "100_recetas_saludables_para_disfrutar_en_familia_fys_compr_1_1.pdf",
        "Sabor332_cast.pdf",
        "recetario-navidad.pdf",
    ]


def test_preguntas_de_evaluacion(ruta_preguntas):
    import json

    preguntas = json.loads(ruta_preguntas.read_text(encoding="utf-8"))
    assert len(preguntas) >= 3
    assert {"pregunta", "fuente", "clave"} <= set(preguntas[0])
