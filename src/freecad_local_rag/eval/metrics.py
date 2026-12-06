"""Fünf Metriken für die Auswertung der LinuxLLMGuidance-Antworten.

Alle Metriken sind so geschrieben, dass sie pro Frage einzeln und ohne
Seiteneffekte aufgerufen werden — das macht den Lauf reproduzierbar
und Teil-Auswertungen möglich.

  1. embedding_similarity     Cosinus-Ähnlichkeit (bge-m3) Modell ↔ Referenz
  2. keyword_coverage         Anteil der must_mention-Substrings (0..1)
  3. forbidden_violations     Anzahl der must_not_mention-Substrings (Soll: 0)
  4. citation_check           (has_citation, sources_overlap_expected)
  5. llm_judge                lokales LLM-as-Judge → 1..5 je Kriterium
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


# ----- 1. Embedding-basierte Ähnlichkeit --------------------------------


def embedding_similarity(answer: str, reference: str, embeddings: Any) -> float:
    """Cosinus zwischen Modellantwort und Referenz, normalisiert auf [0, 1]."""
    import numpy as np

    a = np.asarray(embeddings.embed_query(answer))
    b = np.asarray(embeddings.embed_query(reference))
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1.0
    cos = float((a @ b) / denom)
    # Cosinus liegt theoretisch in [-1, 1]; normalisieren wir auf [0, 1]
    # für einheitliche Anzeige neben den anderen Metriken.
    return (cos + 1.0) / 2.0


# ----- 2. + 3. Substring-Gates -------------------------------------------


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower())


def keyword_coverage(answer: str, must_mention: list[str]) -> float:
    if not must_mention:
        return 1.0
    a = _normalize(answer)
    hits = sum(1 for kw in must_mention if _normalize(kw) in a)
    return hits / len(must_mention)


def forbidden_violations(answer: str, must_not_mention: list[str]) -> int:
    if not must_not_mention:
        return 0
    a = _normalize(answer)
    return sum(1 for kw in must_not_mention if _normalize(kw) in a)


# ----- 4. Citation-Check -------------------------------------------------


_CITE_RE = re.compile(r"\[Quelle\s+(\d+)\]")


@dataclass
class CitationResult:
    has_citation: bool
    cited_numbers: list[int]
    cited_source_ids: list[str]
    expected_match: bool


def citation_check(
    answer: str,
    sources: list[Any],            # rag.citations.Source-Instanzen
    expected_source_ids: list[str],
) -> CitationResult:
    nums = [int(m.group(1)) for m in _CITE_RE.finditer(answer)]
    cited = []
    seen: set[int] = set()
    for n in nums:
        if n in seen:
            continue
        seen.add(n)
        for s in sources:
            if getattr(s, "n", None) == n:
                cited.append(s.source_id)
                break
    expected_match = (
        bool(expected_source_ids) and any(sid in expected_source_ids for sid in cited)
    ) or (not expected_source_ids and bool(cited))
    return CitationResult(
        has_citation=bool(cited),
        cited_numbers=sorted(seen),
        cited_source_ids=cited,
        expected_match=expected_match,
    )


# ----- 5. LLM-as-Judge ---------------------------------------------------


@dataclass
class JudgeResult:
    relevanz: int
    korrektheit: int
    verstaendlichkeit: int
    begruendung: str

    @property
    def avg(self) -> float:
        return (self.relevanz + self.korrektheit + self.verstaendlichkeit) / 3.0

    @classmethod
    def parse(cls, raw: str) -> "JudgeResult":
        # JSON aus dem Modell-Text extrahieren (das Modell darf mal
        # zusätzlichen Text liefern, wir greifen das erste {...} ab).
        match = re.search(r"\{.*\}", raw, re.S)
        if not match:
            raise ValueError(f"Kein JSON im Judge-Output: {raw!r}")
        data = json.loads(match.group(0))
        return cls(
            relevanz=int(data.get("relevanz", 0)),
            korrektheit=int(data.get("korrektheit", 0)),
            verstaendlichkeit=int(data.get("verstaendlichkeit", 0)),
            begruendung=str(data.get("begruendung", "")).strip(),
        )


def llm_judge(
    question: str,
    answer: str,
    reference: str,
    judge_llm: Any,
    prompt_template: Any,
) -> JudgeResult:
    prompt_value = prompt_template.format(
        question=question, answer=answer, reference=reference
    )
    raw = judge_llm.invoke(prompt_value)
    text = getattr(raw, "content", str(raw))
    return JudgeResult.parse(text)