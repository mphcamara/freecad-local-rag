"""Baut die persistente Chroma-Vektordatenbank aus ingest/sources/.

Pro Quelle:
  * Lädt MANIFEST.yaml (source_id, source_title, source_url, license, ...).
  * Liest alle *.md unterhalb der Quelle.
  * Splittet zuerst nach Markdown-Headern (h1/h2/h3), dann nach Größe — so
    bleibt die Sektions-Hierarchie als Metadatum am Chunk erhalten.
  * Hängt vollständige Citation-Metadaten an jeden Chunk und schreibt
    alles in eine persistente Chroma-Collection.

Aufruf:
    python -m ingest.ingest              # baut neu (löscht alte Collection)
    python -m ingest.ingest --append     # fügt nur neue Quellen hinzu
"""

from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

# Erlaube das Skript per `python ingest/ingest.py` und per `python -m ingest.ingest`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from freecad_local_rag.config import load_config  # noqa: E402


HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


@dataclass
class SourceManifest:
    source_id: str
    source_title: str
    source_url: str
    license: str
    language: str
    retrieved_at: str
    notes: str | None = None

    @classmethod
    def load(cls, manifest_path: Path) -> "SourceManifest":
        with open(manifest_path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        return cls(
            source_id=raw["source_id"],
            source_title=raw["source_title"],
            source_url=raw.get("source_url", ""),
            license=raw.get("license", "unbekannt"),
            language=raw.get("language", "unknown"),
            retrieved_at=str(raw.get("retrieved_at", "")),
            notes=raw.get("notes"),
        )


def iter_sources(sources_dir: Path) -> Iterable[tuple[SourceManifest, Path]]:
    for manifest_path in sorted(sources_dir.rglob("MANIFEST.yaml")):
        yield SourceManifest.load(manifest_path), manifest_path.parent


def chunk_document(
    text: str, doc_path: str, manifest: SourceManifest, splitter_size, splitter_recursive
) -> list[Document]:
    sections = splitter_size.split_text(text)
    out: list[Document] = []
    for section_idx, section in enumerate(sections):
        # Re-splitten, falls eine Sektion größer ist als chunk_size.
        sub_chunks = splitter_recursive.split_text(section.page_content)
        for sub_idx, content in enumerate(sub_chunks):
            md = dict(section.metadata)
            md.update(
                {
                    "source_id": manifest.source_id,
                    "source_title": manifest.source_title,
                    "source_url": manifest.source_url,
                    "license": manifest.license,
                    "language": manifest.language,
                    "retrieved_at": manifest.retrieved_at,
                    "doc_path": doc_path,
                    "chunk_id": f"{manifest.source_id}::{doc_path}::{section_idx}.{sub_idx}",
                }
            )
            out.append(Document(page_content=content, metadata=md))
    return out


def build(append: bool) -> int:
    cfg = load_config()
    sources_dir = cfg.sources_path
    persist_dir = cfg.chroma_dir

    if not sources_dir.exists():
        print(f"Keine Quellen unter {sources_dir}.")
        return 1

    if not append and persist_dir.exists():
        print(f"Lösche bestehende Collection in {persist_dir} …")
        shutil.rmtree(persist_dir)

    print(f"Lade Embedding-Modell {cfg.embeddings.model} …")
    embeddings = HuggingFaceEmbeddings(
        model_name=cfg.embeddings.model,
        model_kwargs={"device": cfg.embeddings.device},
        encode_kwargs={"normalize_embeddings": cfg.embeddings.normalize},
    )

    persist_dir.mkdir(parents=True, exist_ok=True)
    store = Chroma(
        collection_name=cfg.vector_store.collection,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS, strip_headers=False
    )
    size_splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg.chunking.size, chunk_overlap=cfg.chunking.overlap
    )

    total_chunks = 0
    per_source: dict[str, int] = {}
    seen_sources: set[str] = (
        {m["source_id"] for m in store.get().get("metadatas", []) if m}
        if append
        else set()
    )

    for manifest, src_dir in iter_sources(sources_dir):
        if append and manifest.source_id in seen_sources:
            print(f"[übersprungen, schon im Index] {manifest.source_id}")
            continue

        md_files = sorted(src_dir.rglob("*.md"))
        if not md_files:
            print(f"[leer] {manifest.source_id}: keine .md gefunden")
            continue

        print(f"[ingest] {manifest.source_id} ({len(md_files)} Dateien) …")
        chunks: list[Document] = []
        for md_file in md_files:
            text = md_file.read_text(encoding="utf-8")
            rel = str(md_file.relative_to(src_dir))
            chunks.extend(chunk_document(text, rel, manifest, header_splitter, size_splitter))

        if not chunks:
            print(f"  -> keine Chunks erzeugt")
            continue

        # In Batches einfügen — bge-m3 + Chroma reagieren empfindlich auf
        # sehr große Add-Calls.
        BATCH = 256
        for i in range(0, len(chunks), BATCH):
            store.add_documents(chunks[i : i + BATCH])
        per_source[manifest.source_id] = len(chunks)
        total_chunks += len(chunks)
        print(f"  -> {len(chunks):,} Chunks")

    print()
    print("=== Ingestion abgeschlossen ===")
    for sid, count in sorted(per_source.items()):
        print(f"  {sid:30s}  {count:>6,} Chunks")
    print(f"  {'GESAMT':30s}  {total_chunks:>6,} Chunks")
    print(f"  Persist-Verzeichnis: {persist_dir}")
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Baut die Chroma-Vektordatenbank.")
    parser.add_argument(
        "--append",
        action="store_true",
        help="Nur Quellen ergänzen, die noch nicht im Index sind.",
    )
    args = parser.parse_args(argv[1:])
    return build(append=args.append)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))