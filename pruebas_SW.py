import os
import logging
logging.getLogger("httpx").setLevel(logging.WARNING)

from pathlib import Path # crear rutas de carpetas
from llama_index.readers.file import PDFReader
from llama_index.core import SimpleDirectoryReader # cargar los archivos de una carpeta

# importar funciones del Sentence Window.py
from Sentence_Window import crear_semantic_window_nodes, crear_sentence_window_index, crear_query_engine, guardar_indice, cargar_indice, carpeta_indice
from busqueda import mostrar_resultado

# Cargar los PDF de la carpeta(documentos), una entrada * pagina
RUTA_DOCS = Path(__file__).resolve().parent / "documentos"
docs = SimpleDirectoryReader(
    input_dir=str(RUTA_DOCS),
    required_exts=[".pdf"],
    file_extractor={".pdf": PDFReader()}, # Usa el lector de pdf, importado arriba
).load_data()

print("Documentos (páginas):", len(docs))

ruta_docstore = os.path.join(carpeta_indice, "docstore.json")

if os.path.exists(ruta_docstore):
    # Si el índice ya está guardado, lo carga
    print("Cargando índice guardado...")
    index = cargar_indice()
else:
    # si no, trocea, construye y guarda
    print("Construyendo índice (puede tardar)...")
    nodos = crear_semantic_window_nodes(docs)
    print("Frases:", len(nodos))
    index = crear_sentence_window_index(nodos)
    guardar_indice(index)

engine = crear_query_engine(index)

# Preguntas de prueba
preguntas = [
    "¿Qué equipo ganó la final de la eurocopa 2024?",
    "¿Quién fue el mejor jugador de la eurocopa 2024?",
    "¿Cuales son los objetivos derivados del Plan Estratégico 2024?",
]

# Lanza cada pregunta y muestra la respuesta con las fuentes
for p in preguntas:
    r = engine.query(p)
    mostrar_resultado(p, str(r), r.source_nodes)