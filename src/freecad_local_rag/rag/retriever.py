"""Öffnet die persistente Chroma-Collection und liefert einen Retriever."""

from __future__ import annotations

from langchain_chroma import Chroma
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_huggingface import HuggingFaceEmbeddings

from config import Config


def build_embeddings(cfg: Config) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=cfg.embeddings.model,
        model_kwargs={"device": cfg.embeddings.device},
        encode_kwargs={"normalize_embeddings": cfg.embeddings.normalize},
    )


def open_store(cfg: Config, embeddings: HuggingFaceEmbeddings | None = None) -> Chroma:
    persist = cfg.chroma_dir
    if not persist.exists():
        raise FileNotFoundError(
            f"Keine Chroma-Datenbank unter {persist}. "
            f"Bitte zuerst `python -m ingest.ingest` ausführen."
        )
    return Chroma(
        collection_name=cfg.vector_store.collection,
        embedding_function=embeddings or build_embeddings(cfg),
        persist_directory=str(persist),
    )


def build_retriever(cfg: Config, store: Chroma) -> VectorStoreRetriever:
    return store.as_retriever(
        search_type=cfg.retrieval.search_type,
        search_kwargs={
            "k": cfg.retrieval.k,
            "lambda_mult": cfg.retrieval.mmr_lambda,
        },
    )