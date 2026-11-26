"""Preparación y segmentación de documentos para la búsqueda RAG."""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class Fragmento:
    id: str
    texto: str
    metadata: dict = field(default_factory=dict)


def limpiar_texto(texto: str) -> str:
    texto = texto.replace("\r\n", "\n").replace("\r", "\n")
    lineas = [re.sub(r"[ \t]+", " ", linea).strip() for linea in texto.split("\n")]
    texto = "\n".join(lineas)
    texto = re.sub(r"\n{3,}", "\n\n", texto)
    return texto.strip()


def dividir_por_secciones(texto: str) -> list[tuple[str, str]]:
    secciones: list[tuple[str, str]] = []
    titulo_actual = ""
    lineas: list[str] = []

    def guardar_seccion() -> None:
        contenido = limpiar_texto("\n".join(lineas))
        if contenido:
            secciones.append((titulo_actual, contenido))

    for linea in texto.splitlines():
        encabezado = re.match(r"^\s{0,3}(#{2,6})\s+(.+?)\s*#*\s*$", linea)
        if encabezado:
            guardar_seccion()
            titulo_actual = encabezado.group(2).strip()
            lineas = []
        elif not re.match(r"^\s{0,3}#\s+", linea):
            lineas.append(linea)

    guardar_seccion()
    return secciones


def dividir_por_caracteres(texto: str, tamano: int, solapamiento: int) -> list[str]:
    if tamano <= 0:
        raise ValueError("tamano debe ser mayor que cero")
    if solapamiento < 0 or solapamiento >= tamano:
        raise ValueError("solapamiento debe ser mayor o igual a cero y menor que tamano")

    texto = limpiar_texto(texto)
    if not texto:
        return []

    trozos: list[str] = []
    inicio = 0
    while inicio < len(texto):
        fin = min(inicio + tamano, len(texto))
        if fin < len(texto):
            espacios = list(re.finditer(r"\s", texto[inicio + 1:fin + 1]))
            if espacios:
                fin = inicio + 1 + espacios[-1].start()

        trozo = texto[inicio:fin].strip()
        if trozo:
            trozos.append(trozo)
        if fin >= len(texto):
            break

        siguiente = max(inicio + 1, fin - solapamiento)
        espacio = re.search(r"\s", texto[siguiente:fin + 1])
        inicio = siguiente + espacio.start() + 1 if espacio else fin

    return trozos


def fragmentar_documento(documento, tamano: int = 600, solapamiento: int = 100) -> list[Fragmento]:
    if tamano <= 0:
        raise ValueError("tamano debe ser mayor que cero")
    if solapamiento < 0 or solapamiento >= tamano:
        raise ValueError("solapamiento debe ser mayor o igual a cero y menor que tamano")

    texto = limpiar_texto(documento.texto)
    metadata_documento = dict(getattr(documento, "metadata", {}) or {})
    fuente = str(getattr(documento, "fuente", "documento"))
    titulo = metadata_documento.get("titulo")
    if not titulo:
        encabezado = re.search(r"(?m)^\s{0,3}#\s+(.+?)\s*#*\s*$", texto)
        titulo = encabezado.group(1).strip() if encabezado else ""

    fragmentos: list[Fragmento] = []
    numero = 0
    for seccion, contenido in dividir_por_secciones(texto):
        partes_titulo = [str(parte).strip() for parte in (titulo, seccion) if parte]
        encabezado = " > ".join(partes_titulo)
        prefijo = f"{encabezado}\n" if encabezado else ""
        if len(prefijo) >= tamano:
            prefijo = f"{encabezado[:max(0, tamano - 2)]}\n" if tamano > 1 else ""

        tamano_contenido = tamano - len(prefijo)
        if tamano_contenido <= 0:
            prefijo = ""
            tamano_contenido = tamano
        solapamiento_contenido = min(solapamiento, tamano_contenido - 1)

        for trozo in dividir_por_caracteres(
            contenido, tamano_contenido, solapamiento_contenido
        ):
            metadata = dict(metadata_documento)
            metadata["fuente"] = fuente
            metadata["seccion"] = seccion
            fragmentos.append(
                Fragmento(
                    id=f"{fuente}:{numero}",
                    texto=f"{prefijo}{trozo}",
                    metadata=metadata,
                )
            )
            numero += 1

    return fragmentos


def fragmentar_documentos(documentos, tamano: int = 600, solapamiento: int = 100) -> list[Fragmento]:
    fragmentos: list[Fragmento] = []
    for documento in documentos:
        fragmentos.extend(fragmentar_documento(documento, tamano, solapamiento))
    return fragmentos
