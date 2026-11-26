RAG con Evaluación: Sentence-Window vs Auto-Merging

Proyecto de práctica que compara dos técnicas de recuperación en RAG (Retrieval-Augmented Generation) sobre documentos PDF en español, usando LlamaIndex y modelos locales con Ollama.

Qué compara
Sentence-window: chunking semántico para dividir los documentos y recuperación por frases. Al generar la respuesta, cada frase se sustituye por el chunk completo que la contiene.
Auto-merging: chunking jerárquico en tres niveles (1024, 256 y 64 tokens). Se recuperan las hojas más pequeñas y, si varias pertenecen al mismo padre, se fusionan en el padre.
Requisitos
Python 3.10 a 3.12
Ollama en ejecución
Modelos descargados:
bash
ollama pull llama3.2:3b
ollama pull embeddinggemma
Instalación
bash
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell
pip install -r requirements.txt
Estructura
├── documentos/           # PDFs de entrada
├── indices/              # índices guardados (se generan al ejecutar)
├── busqueda.py           # modelos LLM y embedding, plantilla y función de presentación
├── Sentence_Window.py    # pipeline sentence-window
├── Auto_merging.py       # pipeline auto-merging
├── pruebas.py            # ejecuta el pipeline sentence-window con preguntas de prueba
├── pruebas_am.py         # ejecuta el pipeline auto-merging con preguntas de prueba
├── evaluacion.py         # calcula hit rate y MRR de los dos pipelines
├── preguntas.json        # preguntas con archivo y página correctos
└── requirements.txt
Uso
Coloca los PDFs en documentos/.
Ejecuta los scripts de prueba para construir los índices. La primera vez tarda, porque calcula los embeddings:
bash
python pruebas.py
python pruebas_am.py
Evalúa la recuperación:
bash
python evaluacion.py

Los índices se guardan en indices/. Si cambias los PDFs o los parámetros de chunking, borra la carpeta correspondiente y vuelve a ejecutar el script.

Evaluación

Se mide la recuperación, no la respuesta del LLM:

Hit rate: proporción de preguntas en las que la página correcta aparece entre las fuentes recuperadas.
MRR (Mean Reciprocal Rank): media de la inversa de la posición en la que aparece la página correcta.

Las preguntas y las páginas correctas están en preguntas.json. Las páginas se comprobaron a mano en los PDF.

Resultados
Pipeline	Hit rate	MRR
Sentence-window	0.50	0.41
Auto-merging	0.45	0.34

Muestra: 20 preguntas sobre dos documentos (Euro 2024 y el Informe Institucional 2024 del Banco de España). Con esta cantidad, una diferencia de un acierto no es estadísticamente significativa. Los resultados son orientativos.

Limitaciones
Muestra pequeña (20 preguntas).
Los dos pipelines usan troceados distintos (semántico frente a jerárquico por tokens), así que la diferencia no depende solo del método de recuperación.
El LLM local (llama3.2:3b) no siempre responde con fidelidad al contexto, y no se ha evaluado la calidad de las respuestas generadas.
No se usa reranker en ninguno de los dos pipelines.
Posibles mejoras
Ampliar el conjunto de preguntas a 40 o 50.
Evaluar también la respuesta generada, no solo la recuperación.
Probar el mismo troceado en ambos pipelines para aislar el efecto del método de recuperación.
Añadir reranking en los dos pipelines en igualdad de condiciones.
Tecnologías

LlamaIndex · Ollama · pypdf · sentence-transformers (embeddings)

Nota: antes de subirlo, revisa los resultados de la tabla si cambias preguntas.json o los PDFs, y genera requirements.txt con pip freeze > requirements.txt.
