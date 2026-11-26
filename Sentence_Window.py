# Chunking semántico + sentence-window
import os  # para crear carpetas y comprobar archivos

from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage  # piezas de LlamaIndex
from llama_index.core.node_parser import SemanticSplitterNodeParser  # divide en chunks por cambio de tema
from llama_index.core.postprocessor import MetadataReplacementPostProcessor  # cambia la frase por su ventana
from llama_index.core.schema import TextNode  # nodo de texto (frase con metadata)
import re  # para dividir cada chunk en frases

from busqueda import EMBED, LLM, PROMPT_RAG  # modelos y plantilla compartidos

# Carpeta donde se guarda el índice en disco
carpeta_indice = "indices/Sentence-Window"


def crear_semantic_window_nodes(docs):
    # Detecta cambios de tema con el embedding y devuelve los chunks semánticos
    splitter = SemanticSplitterNodeParser(
        buffer_size=1,  # frases vecinas que se miran al medir similitud
        breakpoint_percentile_threshold=95,  # cuánto tiene que cambiar el tema para cortar
        embed_model=EMBED,
    )
    chunks = splitter.get_nodes_from_documents(docs)

    # Trocea cada chunk en frases: cada frase es un nodo que se busca
    nodos = []
    for chunk in chunks:
        frases = [f.strip() for f in re.split(r"(?<=[.!?])\s+", chunk.text) if f.strip()]
        for frase in frases:
            nodos.append(TextNode(
                text=frase,  # esto es lo que se embebe y se compara con la pregunta
                metadata={
                    "file_name": chunk.metadata.get("file_name"),
                    "page_label": chunk.metadata.get("page_label"),
                    "window": chunk.text,  # chunk completo; lo que recibirá el LLM
                },
                excluded_embed_metadata_keys=["window"],  # la ventana no entra en el embedding
                excluded_llm_metadata_keys=["window"],  # ni aparece como metadata en el prompt
            ))
    return nodos


def crear_sentence_window_index(nodos):
    # Crea el índice vectorial con las frases
    return VectorStoreIndex(nodos, embed_model=EMBED)


def guardar_indice(index):
    # Crea la carpeta si no existe y guarda el índice 
    os.makedirs(carpeta_indice, exist_ok=True)
    index.storage_context.persist(persist_dir=carpeta_indice)


def cargar_indice():
    # Lee el índice guardado
    almacenado = StorageContext.from_defaults(persist_dir=carpeta_indice)
    return load_index_from_storage(almacenado, embed_model=EMBED)


def crear_query_engine(index):
    # Recupera 5 frases y sustituye cada una por su chunk completo antes del LLM
    return index.as_query_engine(
        llm=LLM,
        similarity_top_k=5,
        node_postprocessors=[
            MetadataReplacementPostProcessor(target_metadata_key="window")
        ],
        text_qa_template=PROMPT_RAG,  # misma plantilla que auto-merging, para comparar de forma justa
    )