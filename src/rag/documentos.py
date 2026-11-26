"""Carga de las fuentes de datos del proyecto (etapas 3 y 4)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

EXTENSIONES = {".md", ".txt", ".pdf"}


@dataclass
class Documento:
    fuente: str          # nombre del archivo, se usa para citar
    texto: str           # contenido sin el front matter
    metadata: dict = field(default_factory=dict)


def separar_front_matter(contenido: str) -> tuple[dict, str]:
    """Separa el bloque '--- clave: valor ---' del resto del texto."""
    contenido_sin_bom = contenido.removeprefix("\ufeff")
    lineas = contenido_sin_bom.splitlines(keepends=True)
    if not lineas or lineas[0].strip() != "---":
        return {}, contenido

    cierre = next(
        (i for i, linea in enumerate(lineas[1:], start=1) if linea.strip() == "---"),
        None,
    )
    if cierre is None:
        raise ValueError("El front matter comienza con '---' pero no tiene cierre")

    metadata = {}
    for numero, linea in enumerate(lineas[1:cierre], start=2):
        linea = linea.strip()
        if not linea or linea.startswith("#"):
            continue
        if ":" not in linea:
            raise ValueError(f"Línea {numero} inválida en front matter: {linea!r}")

        clave, valor = linea.split(":", 1)
        clave, valor = clave.strip(), valor.strip()
        if not clave:
            raise ValueError(f"Línea {numero} del front matter sin clave")
        if len(valor) >= 2 and valor[0] == valor[-1] and valor[0] in {"'", '"'}:
            valor = valor[1:-1]
        metadata[clave] = valor

    texto = "".join(lineas[cierre + 1:]).lstrip("\r\n")
    return metadata, texto


def leer_pdf(ruta: Path) -> str:
    """Extrae el texto de un PDF página por página."""
    from pypdf import PdfReader

    lector = PdfReader(str(ruta))
    paginas = [pagina.extract_text() or "" for pagina in lector.pages]
    texto = "\n\n".join(pagina.strip() for pagina in paginas if pagina.strip())
    if not texto:
        raise ValueError(
            f"No se pudo extraer texto de {ruta.name}; comprueba que el PDF tenga texto seleccionable."
        )
    return texto


def leer_archivo(ruta: Path) -> str:
    if ruta.suffix.lower() == ".pdf":
        return leer_pdf(ruta)
    return ruta.read_text(encoding="utf-8")


def cargar_documentos(carpeta: str | Path) -> list[Documento]:
    """Lee todos los archivos soportados de la carpeta, en orden alfabético."""
    carpeta = Path(carpeta)
    if not carpeta.exists():
        raise FileNotFoundError(f"No existe la carpeta de documentos: {carpeta}")
    if not carpeta.is_dir():
        raise NotADirectoryError(f"La ruta de documentos no es una carpeta: {carpeta}")

    archivos = sorted(
        (
            ruta
            for ruta in carpeta.iterdir()
            if ruta.is_file() and ruta.suffix.lower() in EXTENSIONES
        ),
        key=lambda ruta: ruta.name.casefold(),
    )

    documentos = []
    for ruta in archivos:
        contenido = leer_archivo(ruta)
        if ruta.suffix.lower() == ".pdf":
            metadata, texto = {}, contenido
        else:
            metadata, texto = separar_front_matter(contenido)
        metadata["fuente"] = ruta.name
        documentos.append(Documento(fuente=ruta.name, texto=texto, metadata=metadata))

    return documentos
