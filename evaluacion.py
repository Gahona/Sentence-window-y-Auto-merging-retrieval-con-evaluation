# Evaluación de recuperación: hit rate y MRR para los dos pipelines
import json  # para leer preguntas.json
import logging
logging.getLogger("httpx").setLevel(logging.WARNING)  # silencia logs HTTP de Ollama
from pathlib import Path  # para construir rutas

import Auto_merging as am  # pipeline auto-merging (módulo completo)
import Sentence_Window as sw  # pipeline sentence-window

# Carga las preguntas con la página correcta, escritas a mano en preguntas.json
RUTA_PREGUNTAS = Path(__file__).resolve().parent / "preguntas.json"
preguntas = json.loads(RUTA_PREGUNTAS.read_text(encoding="utf-8"))


def paginas_unicas(nodos):
    # Devuelve la lista de (archivo, página) en orden de recuperación, sin repetir
    vistas = []
    for n in nodos:
        clave = (n.node.metadata.get("file_name"), str(n.node.metadata.get("page_label")))
        if clave not in vistas:
            vistas.append(clave)
    return vistas


def evaluar(nombre, retriever):
    # Para cada pregunta, comprueba si la página correcta aparece y en qué posición
    aciertos = 0
    suma_rr = 0.0
    for item in preguntas:
        nodos = retriever.retrieve(item["pregunta"])  # solo recuperación, sin LLM
        paginas = paginas_unicas(nodos)
        objetivo = (item["archivo"], str(item["pagina"]))
        if objetivo in paginas:
            aciertos += 1
            suma_rr += 1 / (paginas.index(objetivo) + 1)  # RR: 1 si es la primera, 0.5 si la segunda...

    total = len(preguntas)
    print(f"{nombre}: hit rate = {aciertos / total:.2f} | MRR = {suma_rr / total:.2f} | preguntas = {total}")


# Carga los índices guardados (ejecuta antes pruebas.py y pruebas_am.py)
indice_am = am.cargar_indice()
indice_sw = sw.cargar_indice()

# Evalúa el retriever de cada pipeline
evaluar("Auto-merging", am.crear_query_engine(indice_am).retriever)
evaluar("Sentence-window", sw.crear_query_engine(indice_sw).retriever)