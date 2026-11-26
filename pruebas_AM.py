import os
import logging
logging.getLogger("httpx").setLevel(logging.WARNING)

from pathlib import Path # crear rutas de carpetas
from llama_index.core import SimpleDirectoryReader # cargar los archivos de una carpeta
from llama_index.readers.file import PDFReader

# importar funciones del Auto_merging.py
from Auto_merging import crear_jerarquia, crear_auto_merging_index, crear_query_engine, guardar_indice, cargar_indice, carpeta_indice
from busqueda import mostrar_resultado

# Cargar los PDF de la carpeta(documentos), una entrada * pagina
RUTA_DOCS = Path(__file__).resolve().parent / "documentos"
docs = SimpleDirectoryReader(
    input_dir=str(RUTA_DOCS),
    required_exts=[".pdf"],
    file_extractor={".pdf": PDFReader()}, # Usa el lector de pdf, importado arriba
).load_data()

print("Documentos (páginas):", len(docs))
# crear la jerarquia solo si hace falta
todos, hojas = crear_jerarquia(docs)
print("Nodos totales:", len(todos))
print("Hojas:", len(hojas))

# Si el índice ya está guardado, lo carga sin embeddings; 
if os.path.exists(carpeta_indice):
    print("Cargando índice guardado...")
    index = cargar_indice()
else:
    #si no, lo construye y guarda
    print("Construyendo índice (puede tardar)...")
    index = crear_auto_merging_index(todos, hojas)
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