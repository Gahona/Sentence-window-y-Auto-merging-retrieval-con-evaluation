#Chunking jerarquico + auto-merging
import os
from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import AutoMergingRetriever
from llama_index.core.storage.docstore import SimpleDocumentStore

# importar modelos y platillas de busquedas.py
from busqueda import EMBED, LLM, PROMPT_RAG

# Carpeta donde se guarda el indice
carpeta_indice = "indices/Auto-Merging"


def crear_jerarquia(docs):
    # trozea los docs en tres niveles: 1024, 256, 64
    parser = HierarchicalNodeParser.from_defaults(chunk_sizes=[1024, 256, 64])
    todos_los_nodos = parser.get_nodes_from_documents(docs) # con todos los niveles
    hojas = get_leaf_nodes(todos_los_nodos) # solo mira los pequeños
    return todos_los_nodos, hojas

def crear_auto_merging_index(todos_los_nodos, hojas):
    # Guardar todo en el docstore para pillar los padres
    docstore = SimpleDocumentStore()
    docstore.add_documents(todos_los_nodos)
    storage_context = StorageContext.from_defaults(docstore=docstore)

    # indexar los embeddings, pero usa el storage de todos los niveles
    index = VectorStoreIndex(hojas, storage_context=storage_context, embed_model=EMBED)
    return index

def guardar_indice (index):
    # Crea la carpeta (si no existe) y guarda el indice
    os.makedirs(carpeta_indice, exist_ok=True)
    index.storage_context.persist(persist_dir = carpeta_indice)
    
def cargar_indice():
    # lee el indice sin volver a crear el embedding
    almacenado = StorageContext.from_defaults(persist_dir= carpeta_indice)
    return load_index_from_storage(almacenado, embed_model = EMBED)

def crear_query_engine(index):
    # Retriever vectorial de 6 hojas; 
    retriever_vectorial = index.as_retriever(similarity_top_k=6)
    # AutoMergingRetriever las fusiona en padres si corresponde
    retriever = AutoMergingRetriever(
        retriever_vectorial,
        index.storage_context,
        verbose=True, # imprime cuando todo esta juntado
    )
    # Recibe los frags y genera las respuestas con el LLM y la plantilla
    return RetrieverQueryEngine.from_args(
        retriever,
        llm=LLM,
        text_qa_template=PROMPT_RAG,
    )