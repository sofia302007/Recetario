# Asistente RAG para un recetario

Asistente de preguntas y respuestas sobre tres PDFs de recetas. Los documentos
se procesan e indexan si contienen texto seleccionable; los PDFs escaneados
requieren OCR antes de poder usarse como fuente.

## Etapas y ramas

| Etapa | Tema | Rama | Archivo que se completa | Prueba |
|---|---|---|---|---|
| 0 | Entorno | `main` | — | `tests/test_etapa0_entorno.py` |
| 1 | Representación vectorial de texto | `etapa-1-embeddings` | `src/rag/embeddings.py` | `tests/test_etapa1_embeddings.py` |
| 2 | Bases de datos vectoriales | `etapa-2-vectores` | `src/rag/vector_store.py` | `tests/test_etapa2_vectores.py` |
| 3 | Arquitectura RAG | `etapa-3-rag` | `src/rag/documentos.py`, `src/rag/pipeline.py` | `tests/test_etapa3_rag.py` |
| 4 | Preparación y segmentación | `etapa-4-segmentacion` | `src/rag/chunking.py` (+ PDF e índice por fragmentos) | `tests/test_etapa4_segmentacion.py` |
| 5 | Asistente del recetario | `etapa-5-caso` | `src/rag/asistente.py`, `app.py` | `tests/test_etapa5_caso.py` |

Las pruebas validan embeddings, persistencia, recuperación, lectura del PDF y
respuestas con citas.

## Puesta en marcha

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull llama3.2
python scripts/indexar.py --estrategia fragmentos
python -m streamlit run app.py
```

## Ciclo de trabajo de cada etapa

```bash
git switch main && git pull
git switch -c etapa-N-nombre
# ... escribir el código de la etapa ...
pytest tests/test_etapaN_*.py -v
git add . && git commit -m "Etapa N: descripción"
git push -u origin etapa-N-nombre
# abrir Pull Request → esperar check verde → fusionar
git switch main && git pull
git tag vN.0 && git push --tags
```

## Estructura

```
asistente-rag/
├── data/
│   ├── recetario/             # tres PDFs de recetas
│   └── evaluacion/preguntas.json
├── app.py                     # interfaz web del chat
├── scripts/                   # un script para observar cada etapa
├── src/rag/
│   ├── config.py              # configuración por variables de entorno (dada)
│   ├── llm.py                 # conexión a modelos de lenguaje (dada)
│   ├── evaluacion.py          # métricas de recuperación (dada)
│   ├── embeddings.py          # etapa 1
│   ├── vector_store.py        # etapa 2
│   ├── documentos.py          # etapas 3 y 4
│   ├── pipeline.py            # etapas 3 y 4
│   ├── chunking.py            # etapa 4
│   └── asistente.py           # etapa 5
└── tests/                     # una prueba por etapa
```

## Modelos

La configuración predeterminada usa embeddings didácticos (`EMBEDDING_BACKEND=hash`)
y Ollama para generar respuestas (`LLM_PROVIDER=ollama`, `LLM_MODEL=llama3.2`).
Instale Ollama y descargue el modelo con `ollama pull llama3.2`. Se pueden
configurar estos valores en `.env`:

- Embeddings neuronales: `pip install -r requirements-modelo.txt` y `EMBEDDING_BACKEND=local`.
- Otro modelo de Ollama: `LLM_MODEL=nombre-del-modelo`.
- OpenAI: `LLM_PROVIDER=openai` y `OPENAI_API_KEY=...`.
- Anthropic: `LLM_PROVIDER=anthropic` y `ANTHROPIC_API_KEY=...`.

Nunca suba el archivo `.env` al repositorio: ya está en `.gitignore`.
