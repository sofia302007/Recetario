"""Interfaz web del asistente RAG del recetario."""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from rag.asistente import Asistente, crear_indice


st.set_page_config(page_title="Recetario", page_icon="🍲")


@st.cache_resource
def obtener_asistente() -> Asistente:
    return Asistente(crear_indice())


st.title("Asistente del recetario")
st.caption("Pregunta sobre recetas de las fuentes PDF indexadas.")

with st.spinner("Cargando el recetario..."):
    asistente = obtener_asistente()

if "mensajes" not in st.session_state:
    st.session_state.mensajes = []

for mensaje in st.session_state.mensajes:
    with st.chat_message(mensaje["role"]):
        st.markdown(mensaje["texto"])
        if mensaje.get("fuentes"):
            st.caption("Fuentes: " + ", ".join(mensaje["fuentes"]))

if pregunta := st.chat_input("Escribe tu pregunta sobre recetas"):
    st.session_state.mensajes.append({"role": "user", "texto": pregunta})
    with st.chat_message("user"):
        st.markdown(pregunta)

    with st.chat_message("assistant"):
        with st.spinner("Buscando en las recetas..."):
            respuesta = asistente.responder(pregunta)
        st.markdown(respuesta.texto)
        if respuesta.fuentes:
            st.caption("Fuentes: " + ", ".join(respuesta.fuentes))

    st.session_state.mensajes.append(
        {
            "role": "assistant",
            "texto": respuesta.texto,
            "fuentes": respuesta.fuentes,
        }
    )
