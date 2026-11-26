# Archivo con modelos (LLM + embeddings) + funcion de consulta con citas
from collections import defaultdict  # para agrupar páginas por archivo
from llama_index.llms.ollama import Ollama 
from llama_index.core import PromptTemplate
from llama_index.embeddings.ollama import OllamaEmbedding

# Modelos compartidos por los dos metodos
LLM = Ollama(model="llama3.2:3b", request_timeout=600, additional_kwargs={"options": {"num_ctx": 4096}})
EMBED = OllamaEmbedding(model_name="embeddinggemma")

# Instrucciones como responder LLM
PROMPT_RAG = PromptTemplate(
    "Contexto:\n"
    "{context_str}\n\n"
    "Pregunta: {query_str}\n"
    "Responde en español, usando el contexto anterior. "
    "Si el contexto está en inglés, tradúcelo.\n"
    "Respuesta:"
)

# Muestra la pregunta, la respuesta y las páginas usadas, sin repetir
def mostrar_resultado(pregunta, respuesta, fuentes):
    # Agrupa las páginas por archivo; el set elimina duplicados
    paginas_por_archivo = defaultdict(set)
    for n in fuentes:
        archivo = n.node.metadata.get("file_name", "desconocido")
        pagina = str(n.node.metadata.get("page_label", "?"))
        paginas_por_archivo[archivo].add(pagina)

    print("\n" + "-" * 70)
    print(f"PREGUNTA: {pregunta}")
    print("-" * 70)
    print(respuesta.strip())
    print("\nFUENTES:")
    # ordena los archivos por nombre
    for archivo in sorted(paginas_por_archivo): 
    # ordena paginas numericamente
        paginas = sorted(
            paginas_por_archivo[archivo],
            key=lambda x: int(x) if x.isdigit() else 0,
        )
        print(f"  - {archivo}: págs. {', '.join(paginas)}")
    print()
# mirar si los dos modelos responden
if __name__ == "__main__":
    print("LLM:", LLM.complete("Responde solo: OK").text)
    print("Dimensiones del embedding:", len(EMBED.get_text_embedding("prueba")))