"""Konfigurationslader für die LinuxLLMGuidance-Pipeline.

Lädt config.yaml relativ zu system/ in ein typisiertes Pydantic-Modell.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field


ROOT_DIR = Path(__file__).resolve().parents[2]


class LLMConfig(BaseModel):
    provider: str
    model: str
    base_url: str
    temperature: float = 0.2
    num_ctx: int = 4096


class EmbeddingsConfig(BaseModel):
    provider: str
    model: str
    device: str = "cpu"
    normalize: bool = True


class VectorStoreConfig(BaseModel):
    type: str
    collection: str
    persist_dir: Path


class ChunkingConfig(BaseModel):
    size: int = 800
    overlap: int = 120


class RetrievalConfig(BaseModel):
    k: int = 4
    search_type: str = "mmr"
    mmr_lambda: float = 0.5


class EvalConfig(BaseModel):
    dataset: Path
    judge_model: str
    output_dir: Path
    judge_temperature: float = 0.0

class FreeCADContextConfig(BaseModel):
    max_objects: int = 30
    include_errors: bool = True

class FreeCADConfig(BaseModel):
    target_version: str = "26.3"
    context: FreeCADContextConfig = Field(default_factory=FreeCADContextConfig)


class Config(BaseModel):
    llm: LLMConfig
    embeddings: EmbeddingsConfig
    vector_store: VectorStoreConfig
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    sources_dir: Path
    eval: EvalConfig
    freecad: FreeCADConfig = Field(default_factory=FreeCADConfig)

    @property
    def chroma_dir(self) -> Path:
        return _abs(self.vector_store.persist_dir)

    @property
    def sources_path(self) -> Path:
        return _abs(self.sources_dir)

    @property
    def eval_dataset_path(self) -> Path:
        return _abs(self.eval.dataset)

    @property
    def eval_output_dir(self) -> Path:
        return _abs(self.eval.output_dir)


def _abs(p: Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (ROOT_DIR / p).resolve()


@lru_cache(maxsize=1)
def load_config(path: Path | None = None) -> Config:
    cfg_path = path or (ROOT_DIR / "config.yaml")
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Config.model_validate(raw)