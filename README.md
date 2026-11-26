# RAG con Evaluación: Sentence-Window vs Auto-Merging

Proyecto práctico que compara dos técnicas de recuperación para RAG (Retrieval-Augmented Generation) sobre documentos PDF en español. Usa LlamaIndex y modelos locales con Ollama, sin necesidad de API de pago.

## Técnicas comparadas

- **Sentence-window:** divide los documentos en chunks semánticos y busca por frases. Al generar la respuesta, cada frase encontrada se sustituye por el chunk completo que la contiene.
- **Auto-merging:** divide los documentos en tres niveles jerárquicos (1024, 256 y 64 tokens). Busca en las hojas más pequeñas y, si varias pertenecen al mismo padre, las fusiona en ese padre.

## Requisitos

- Python 3.10 a 3.12
- [Ollama](https://ollama.com) instalado y en ejecución
- Modelos de Ollama:

```bash
ollama pull llama3.2:3b
ollama pull embeddinggemma
```

## Instalación

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Estructura del proyecto

```
├── documentos/           # PDFs de entrada (no incluidos en el repositorio)
├── indices/              # índices guardados (se generan al ejecutar)
├── busqueda.py           # modelos LLM y embedding, plantilla y función de presentación
├── Sentence_Window.py    # pipeline sentence-window
├── Auto_merging.py       # pipeline auto-merging
├── pruebas_SW.py            # ejecuta el pipeline sentence-window con preguntas de prueba
├── pruebas_AM.py         # ejecuta el pipeline auto-merging con preguntas de prueba
├── evaluacion.py         # calcula hit rate y MRR de los dos pipelines
├── preguntas.json        # preguntas con archivo y página correctos
└── requirements.txt      # dependencias del proyecto
```

## Uso

1. Coloca los PDFs que quieras consultar en la carpeta `documentos/`.
2. Construye los índices ejecutando los scripts de prueba. La primera ejecución tarda, porque calcula los embeddings de todos los fragmentos:

```bash
python pruebas_WS.py
python pruebas_AM.py
```

3. Evalúa la recuperación de los dos pipelines:

```bash
python evaluacion.py
```

Los índices se guardan en `indices/` y se reutilizan en las siguientes ejecuciones. Si cambias los PDFs o los parámetros de chunking, borra la carpeta correspondiente y vuelve a ejecutar el script.

## Evaluación

Se mide la **recuperación**, no la calidad de la respuesta generada:

- **Hit rate:** proporción de preguntas en las que la página correcta aparece entre los fragmentos recuperados.
- **MRR (Mean Reciprocal Rank):** media de la inversa de la posición en la que aparece la página correcta. Valora también si la página sale arriba o al final.

Las preguntas, los archivos y las páginas correctas están en `preguntas.json`. Las páginas se han comprobado a mano en cada PDF.

### Resultados

| Pipeline | Hit rate | MRR |
|---|---|---|
| Sentence-window | 0.50 | 0.41 |
| Auto-merging | 0.45 | 0.34 |

Muestra: 20 preguntas sobre dos documentos (Euro 2024 y el Informe Institucional 2024 del Banco de España). Con tan pocas preguntas, una diferencia de un acierto no es estadísticamente significativa, así que estos valores son orientativos.

## Limitaciones

- Muestra pequeña de preguntas (20).
- Los dos pipelines usan troceados distintos (semántico frente a jerárquico por tokens), así que la diferencia no depende solo del método de recuperación.
- El LLM local (`llama3.2:3b`) no siempre responde fielmente al contexto. La calidad de las respuestas no está evaluada de forma sistemática.
- No se usa reranker en ninguno de los dos pipelines.

## Posibles mejoras

- Ampliar el conjunto de preguntas a 40 o 50.
- Evaluar también la respuesta generada, no solo la recuperación.
- Usar el mismo troceado en ambos pipelines para aislar el efecto del método de recuperación.
- Añadir reranking en los dos pipelines en igualdad de condiciones.

## Tecnologías

- [LlamaIndex](https://www.llamaindex.ai/)
- [Ollama](https://ollama.com/)
- pypdf
- Sentence Transformers (para el reranker, si se usa)
