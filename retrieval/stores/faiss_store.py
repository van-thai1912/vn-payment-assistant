"""LlamaIndex VectorStoreIndex on a FAISS inner-product index.

Vectors are normalized, so inner product = cosine similarity. FAISS keeps only the vectors; the
LlamaIndex docstore keeps the nodes (text and metadata) and the index struct maps each FAISS
position to its node id. persist() writes docstore.json, index_store.json and
default__vector_store.json (the FAISS index, in FAISS's binary format despite the name).
"""

from __future__ import annotations

from pathlib import Path

import faiss
from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import TextNode
from llama_index.vector_stores.faiss import FaissVectorStore


def build_vector_index(
    nodes: list[TextNode], dim: int, embed_model: BaseEmbedding, persist_dir: Path
) -> VectorStoreIndex:
    """Index nodes whose `embedding` is already set, and persist the index to persist_dir."""
    if any(node.embedding is None for node in nodes):
        raise ValueError("every node needs its embedding before indexing")
    vector_store = FaissVectorStore(faiss_index=faiss.IndexFlatIP(dim))
    storage = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex(nodes, storage_context=storage, embed_model=embed_model)
    index.storage_context.persist(persist_dir=str(persist_dir))
    return index


def load_vector_index(persist_dir: Path, embed_model: BaseEmbedding) -> VectorStoreIndex:
    vector_store = FaissVectorStore.from_persist_dir(str(persist_dir))
    storage = StorageContext.from_defaults(vector_store=vector_store, persist_dir=str(persist_dir))
    index = load_index_from_storage(storage, embed_model=embed_model)
    if not isinstance(index, VectorStoreIndex):
        raise TypeError(f"{persist_dir} does not hold a VectorStoreIndex")
    return index
