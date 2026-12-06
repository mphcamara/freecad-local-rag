"""Citation-Helfer: formatiert Kontext-Blöcke und rendert Quellen-Footer.

Im Prompt erscheinen die abgerufenen Chunks als nummerierte Blöcke:

    [Quelle 1: Linux For Dummies — Chapter 5 > Installing Software]
    <Chunk-Text>

Das Sprachmodell wird angewiesen, die Marker ``[Quelle N]`` direkt im
Text zu setzen. Nach der Generation hängt :func:`render_with_sources`
einen lesbaren ``Quellen:``-Footer mit Titel, Sektion und URL der
*tatsächlich zitierten* Quellen an.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_core.documents import Document


_CITE_RE = re.compile(r"\[Quelle\s+(\d+)\]")


@dataclass
class Source:
    n: int
    source_id: str
    source_title: str
    doc_path: str
    section: str
    url: str

    @classmethod
    def from_doc(cls, n: int, doc: Document) -> "Source":
        md = doc.metadata
        section_parts = [md.get(h) for h in ("h1", "h2", "h3") if md.get(h)]
        section = " > ".join(section_parts) if section_parts else md.get("doc_path", "")
        return cls(
            n=n,
            source_id=md.get("source_id", "unbekannt"),
            source_title=md.get("source_title", "unbekannte Quelle"),
            doc_path=md.get("doc_path", ""),
            section=section,
            url=md.get("source_url", ""),
        )


def format_context(docs: list[Document]) -> tuple[str, list[Source]]:
    """Baut den nummerierten Kontextblock für den Prompt."""
    sources = [Source.from_doc(i + 1, d) for i, d in enumerate(docs)]
    blocks: list[str] = []
    for src, doc in zip(sources, docs):
        header = f"[Quelle {src.n}: {src.source_title} — {src.section}]"
        blocks.append(f"{header}\n{doc.page_content.strip()}")
    return "\n\n".join(blocks), sources


def cited_numbers(answer: str) -> list[int]:
    """Liest alle [Quelle N]-Marker, die das Modell tatsächlich verwendet hat."""
    seen: list[int] = []
    for match in _CITE_RE.finditer(answer):
        n = int(match.group(1))
        if n not in seen:
            seen.append(n)
    return seen


def render_with_sources(answer: str, sources: list[Source]) -> str:
    """Hängt einen lesbaren ``Quellen:``-Footer an die Modellantwort."""
    used = cited_numbers(answer)
    if not used:
        return answer.strip()

    by_n = {s.n: s for s in sources}
    lines = ["", "Quellen:"]
    for n in used:
        src = by_n.get(n)
        if not src:
            continue
        suffix = f" ({src.url})" if src.url else ""
        section = f" — {src.section}" if src.section else ""
        lines.append(f"  [{n}] {src.source_title}{section}{suffix}")
    return f"{answer.strip()}\n" + "\n".join(lines)