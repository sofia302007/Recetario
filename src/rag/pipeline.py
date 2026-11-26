"""Pipeline de recuperación aumentada (RAG) para documentos y fragmentos.

Flujo de una pregunta:

    pregunta ─► embedding ─► búsqueda en la base vectorial (top-k)
             ─► ¿hay contexto suficiente? ──no──► "no encuentro esa información"
             └─sí─► prompt = instrucciones + contexto + pregunta ─► LLM ─► respuesta con fuentes

"""
from __future__ import annotations

from dataclasses import dataclass, field

from .vector_store import Resultado

RESPUESTA_SIN_CONTEXTO = "No encuentro esa información en las fuentes del recetario."

PLANTILLA_PROMPT = """Eres un asistente de un recetario. Responde en español usando únicamente el contexto.
Si el contexto no contiene la respuesta, di exactamente: "{respuesta_sin_contexto}".
Responde de forma concisa y no inventes ingredientes, cantidades ni pasos.
Si la fuente solo ofrece un enlace externo, no supongas el contenido de la receta: comparte el enlace.
Resume el material; no reproduzcas una receta completa literalmente.

<contexto>
{contexto}
</contexto>

Pregunta: {pregunta}
Respuesta:"""


@dataclass
class RespuestaRAG:
    pregunta: str
    texto: str
    fuentes: list[str] = field(default_factory=list)
    resultados: list[Resultado] = field(default_factory=list)
    prompt: str = ""


def formatear_contexto(resultados: list[Resultado]) -> str:
    bloques = []
    for indice, resultado in enumerate(resultados, start=1):
        fuente = resultado.metadata.get("url") or resultado.metadata.get("fuente", "fuente desconocida")
        bloques.append(f"[{indice}] (fuente: {fuente})\n{resultado.texto}")
    return "\n".join(bloques)


def construir_prompt(pregunta: str, resultados: list[Resultado]) -> str:
    return PLANTILLA_PROMPT.format(
        respuesta_sin_contexto=RESPUESTA_SIN_CONTEXTO,
        contexto=formatear_contexto(resultados),
        pregunta=pregunta,
    )


class PipelineRAG:
    def __init__(self, store, llm, k: int = 4, umbral: float = 0.25) -> None:
        if k <= 0:
            raise ValueError("k debe ser mayor que cero")
        if not 0 <= umbral <= 1:
            raise ValueError("umbral debe estar entre cero y uno")
        self.store, self.llm, self.k, self.umbral = store, llm, k, umbral

    def recuperar(self, pregunta: str, filtro: dict | None = None) -> list[Resultado]:
        resultados = self.store.buscar(pregunta, k=self.k, filtro=filtro)
        return [resultado for resultado in resultados if resultado.score >= self.umbral]

    def responder(self, pregunta: str, filtro: dict | None = None) -> RespuestaRAG:
        resultados = self.recuperar(pregunta, filtro=filtro)
        if not resultados:
            return RespuestaRAG(pregunta=pregunta, texto=RESPUESTA_SIN_CONTEXTO)

        prompt = construir_prompt(pregunta, resultados)
        texto = self.llm.generar(prompt)
        fuentes = list(
            dict.fromkeys(
                resultado.metadata.get("url") or resultado.metadata.get("fuente")
                for resultado in resultados
                if resultado.metadata.get("url") or resultado.metadata.get("fuente")
            )
        )
        return RespuestaRAG(
            pregunta=pregunta,
            texto=texto,
            fuentes=fuentes,
            resultados=resultados,
            prompt=prompt,
        )


def indexar_documentos(store, documentos) -> int:
    documentos = list(documentos)
    if not documentos:
        return 0

    ids = [documento.fuente for documento in documentos]
    textos = []
    metadatas = []
    for documento in documentos:
        metadata = dict(documento.metadata)
        metadata["fuente"] = documento.fuente
        metadatas.append(metadata)
        titulo = metadata.get("titulo")
        texto = documento.texto
        if titulo and str(titulo).casefold() not in texto.casefold():
            texto = f"{titulo}\n\n{texto}"
        textos.append(texto)
    store.agregar(ids, textos, metadatas)
    return len(documentos)


def indexar_fragmentos(store, documentos, tamano: int = 600, solapamiento: int = 100) -> int:
    from .chunking import fragmentar_documentos

    fragmentos = fragmentar_documentos(documentos, tamano, solapamiento)
    if not fragmentos:
        return 0
    store.agregar(
        [fragmento.id for fragmento in fragmentos],
        [fragmento.texto for fragmento in fragmentos],
        [fragmento.metadata for fragmento in fragmentos],
    )
    return len(fragmentos)
