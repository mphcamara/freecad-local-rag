"""RAG-Kette: Retriever → ChatOllama → Citation-Footer."""

from __future__ import annotations

import time
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from config import Config, load_config

from .citations import Source, format_context, render_with_sources
from .prompt import SYSTEM_PROMPT, USER_PROMPT
from .retriever import build_embeddings, build_retriever, open_store


@dataclass
class RAGAnswer:
    text: str
    sources: list[Source]
    latency_s: float


class RAGPipeline:
    def __init__(self, cfg: Config | None = None) -> None:
        self.cfg = cfg or load_config()
        self.embeddings = build_embeddings(self.cfg)
        self.store = open_store(self.cfg, self.embeddings)
        self.retriever = build_retriever(self.cfg, self.store)
        self.llm = ChatOllama(
            model=self.cfg.llm.model,
            base_url=self.cfg.llm.base_url,
            temperature=self.cfg.llm.temperature,
            num_ctx=self.cfg.llm.num_ctx,
        )

    def answer(self, question: str, context_block: str = "") -> RAGAnswer:
        start = time.perf_counter()
        docs = self.retriever.invoke(question)
        context, sources = format_context(docs)

        system = SystemMessage(content=SYSTEM_PROMPT.format(context_block=context_block))
        user = HumanMessage(content=USER_PROMPT.format(context=context, question=question))
        response = self.llm.invoke([system, user])
        raw = getattr(response, "content", str(response))

        return RAGAnswer(
            text=render_with_sources(raw, sources),
            sources=sources,
            latency_s=time.perf_counter() - start,
        )