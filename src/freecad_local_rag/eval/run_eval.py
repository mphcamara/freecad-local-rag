"""Auswertungs-Orchestrator für die LinuxLLMGuidance.

Lädt den Testdatensatz (eval/dataset.yaml), läuft jede Frage einmal
durch die RAG-Pipeline, bewertet die Antwort mit fünf Metriken und
schreibt drei Artefakte:

    results/<timestamp>/results.json        — pro Frage: Antwort + Scores
    results/<timestamp>/report.md           — aggregiert + Failure-Cases
    results/<timestamp>/config_snapshot.yaml — exakter Lauf-Stand

Damit ist jeder Lauf reproduzierbar (Akzeptanzkriterium 4 von User
Story 5).

Aufruf:
    python -m eval.run_eval                 # Standard
    python -m eval.run_eval --no-judge      # ohne LLM-as-Judge (schneller)
    python -m eval.run_eval --limit 5       # nur die ersten 5 Fragen
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from langchain_ollama import ChatOllama

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import load_config  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from rag.prompt import JUDGE_PROMPT  # noqa: E402

from .metrics import (  # noqa: E402
    JudgeResult,
    citation_check,
    embedding_similarity,
    forbidden_violations,
    keyword_coverage,
    llm_judge,
)


def _load_dataset(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or []


def _hash_sources_dir(sources_dir: Path) -> str:
    """SHA256 über sortierte (Pfad, Größe) — ändert sich, wenn Inhalte wechseln."""
    h = hashlib.sha256()
    for p in sorted(sources_dir.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(sources_dir)).encode())
            h.update(str(p.stat().st_size).encode())
    return h.hexdigest()[:16]


def _percent(x: float) -> str:
    return f"{100 * x:5.1f}%"


def _judge_or_none(
    enabled: bool, judge_llm: Any | None, q: dict[str, Any], answer: str
) -> JudgeResult | None:
    if not enabled or judge_llm is None:
        return None
    try:
        return llm_judge(
            question=q["question"],
            answer=answer,
            reference=q["reference_answer"],
            judge_llm=judge_llm,
            prompt_template=JUDGE_PROMPT,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"  [WARN] Judge fehlgeschlagen: {exc}")
        return None


def run(args: argparse.Namespace) -> int:
    cfg = load_config()
    dataset = _load_dataset(cfg.eval_dataset_path)
    if args.limit:
        dataset = dataset[: args.limit]
    if not dataset:
        print("Kein Testdatensatz gefunden.")
        return 1

    print(f"Lade Pipeline …")
    pipe = RAGPipeline(cfg)

    judge_llm = None
    if not args.no_judge:
        print(f"Lade Judge-Modell {cfg.eval.judge_model} …")
        judge_llm = ChatOllama(
            model=cfg.eval.judge_model,
            base_url=cfg.llm.base_url,
            temperature=cfg.eval.judge_temperature,
        )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = cfg.eval_output_dir / timestamp
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    per_question: list[dict[str, Any]] = []
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)

    print(f"\nStarte Lauf {timestamp} mit {len(dataset)} Fragen …\n")
    for q in dataset:
        qid = q["id"]
        print(f"[{qid}] {q['question'][:78]} …")
        t0 = time.perf_counter()
        try:
            ans = pipe.answer(q["question"])
            answer_text = ans.text
            latency = ans.latency_s
            sources = ans.sources
        except Exception as exc:  # noqa: BLE001
            print(f"  [ERR] Pipeline-Fehler: {exc}")
            answer_text = f"<<Pipeline-Fehler: {exc}>>"
            latency = time.perf_counter() - t0
            sources = []

        sim = embedding_similarity(answer_text, q["reference_answer"], pipe.embeddings)
        kw_cov = keyword_coverage(answer_text, q.get("must_mention", []) or [])
        violations = forbidden_violations(answer_text, q.get("must_not_mention", []) or [])
        cite = citation_check(answer_text, sources, q.get("expected_sources", []) or [])
        judge = _judge_or_none(not args.no_judge, judge_llm, q, answer_text)

        record = {
            "id": qid,
            "question": q["question"],
            "category": q.get("category", ""),
            "user_story": q.get("user_story"),
            "expected_sources": q.get("expected_sources", []) or [],
            "latency_s": latency,
            "answer": answer_text,
            "cited_source_ids": cite.cited_source_ids,
            "metrics": {
                "embedding_similarity": sim,
                "keyword_coverage": kw_cov,
                "forbidden_violations": violations,
                "has_citation": cite.has_citation,
                "expected_source_match": cite.expected_match,
                "judge": {
                    "relevanz": judge.relevanz if judge else None,
                    "korrektheit": judge.korrektheit if judge else None,
                    "verstaendlichkeit": judge.verstaendlichkeit if judge else None,
                    "begruendung": judge.begruendung if judge else None,
                    "avg": judge.avg if judge else None,
                },
            },
        }
        per_question.append(record)
        by_category[record["category"]].append(record)

        (raw_dir / f"{qid}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    (out_dir / "results.json").write_text(
        json.dumps(per_question, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Konfigurations-Snapshot.
    snapshot = {
        "timestamp": timestamp,
        "llm": cfg.llm.model_dump(),
        "embeddings": cfg.embeddings.model_dump(),
        "vector_store": {
            **cfg.vector_store.model_dump(),
            "persist_dir": str(cfg.chroma_dir),
        },
        "chunking": cfg.chunking.model_dump(),
        "retrieval": cfg.retrieval.model_dump(),
        "eval": {
            **cfg.eval.model_dump(),
            "dataset": str(cfg.eval_dataset_path),
        },
        "sources_dir_hash": _hash_sources_dir(cfg.sources_path),
        "judge_used": not args.no_judge,
        "questions_evaluated": len(dataset),
    }
    (out_dir / "config_snapshot.yaml").write_text(
        yaml.safe_dump(snapshot, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    _write_report(out_dir, per_question, by_category, snapshot)
    print(f"\nLauf abgeschlossen. Ergebnisse in {out_dir}")
    return 0


def _avg(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _write_report(
    out_dir: Path,
    per_question: list[dict[str, Any]],
    by_category: dict[str, list[dict[str, Any]]],
    snapshot: dict[str, Any],
) -> None:
    lines: list[str] = []
    lines.append(f"# Evaluations-Bericht — {snapshot['timestamp']}")
    lines.append("")
    lines.append(f"- Modell: `{snapshot['llm']['model']}`")
    lines.append(f"- Embeddings: `{snapshot['embeddings']['model']}`")
    lines.append(f"- Quellen-Hash: `{snapshot['sources_dir_hash']}`")
    lines.append(f"- LLM-as-Judge: {'aktiv' if snapshot['judge_used'] else 'deaktiviert'}")
    lines.append(f"- Anzahl Fragen: {snapshot['questions_evaluated']}")
    lines.append("")

    # Aggregat.
    sims = [r["metrics"]["embedding_similarity"] for r in per_question]
    kws = [r["metrics"]["keyword_coverage"] for r in per_question]
    vios = [r["metrics"]["forbidden_violations"] for r in per_question]
    cite_any = [1.0 if r["metrics"]["has_citation"] else 0.0 for r in per_question]
    cite_exp = [1.0 if r["metrics"]["expected_source_match"] else 0.0 for r in per_question]
    latencies = [r["latency_s"] for r in per_question]
    judges = [r["metrics"]["judge"]["avg"] for r in per_question if r["metrics"]["judge"]["avg"] is not None]

    lines.append("## Gesamtergebnis")
    lines.append("")
    lines.append("| Metrik | Mittelwert |")
    lines.append("|---|---|")
    lines.append(f"| Embedding-Ähnlichkeit (Antwort vs. Referenz) | {_percent(_avg(sims))} |")
    lines.append(f"| Keyword-Coverage (must_mention) | {_percent(_avg(kws))} |")
    lines.append(f"| Verbotene Substrings (Σ über Fragen) | {sum(vios)} |")
    lines.append(f"| Fragen mit mindestens einer Citation | {_percent(_avg(cite_any))} |")
    lines.append(f"| Citation in expected_sources enthalten | {_percent(_avg(cite_exp))} |")
    lines.append(f"| Mittlere Latenz (s) | {_avg(latencies):.2f} |")
    if judges:
        lines.append(f"| LLM-as-Judge Ø (1–5) | {_avg(judges):.2f} |")
    lines.append("")

    # Pro Kategorie.
    lines.append("## Aufschlüsselung nach Kategorie")
    lines.append("")
    lines.append("| Kategorie | n | Ø Ähnlichkeit | Ø Keywords | Citation-Rate |")
    lines.append("|---|---:|---:|---:|---:|")
    for cat, items in sorted(by_category.items()):
        s = _avg([i["metrics"]["embedding_similarity"] for i in items])
        k = _avg([i["metrics"]["keyword_coverage"] for i in items])
        c = _avg([1.0 if i["metrics"]["has_citation"] else 0.0 for i in items])
        lines.append(f"| {cat or '(unkategorisiert)'} | {len(items)} | {_percent(s)} | {_percent(k)} | {_percent(c)} |")
    lines.append("")

    # Fünf schwächste Fragen (nach Ähnlichkeit), als Failure-Vorlagen.
    worst = sorted(per_question, key=lambda r: r["metrics"]["embedding_similarity"])[:5]
    lines.append("## Schwächste fünf Fragen (Failure-Cases)")
    lines.append("")
    for r in worst:
        lines.append(f"### {r['id']} — {r['category']}  (Ähnlichkeit: {_percent(r['metrics']['embedding_similarity'])})")
        lines.append("")
        lines.append(f"**Frage:** {r['question']}")
        lines.append("")
        kw_cov = r["metrics"]["keyword_coverage"]
        vio = r["metrics"]["forbidden_violations"]
        cite_ok = r["metrics"]["expected_source_match"]
        lines.append(f"- Keyword-Coverage: {_percent(kw_cov)}; verbotene Substrings: {vio}; Citation-Match: {cite_ok}")
        lines.append("")
        lines.append("**Antwort der Assistenz:**")
        lines.append("")
        for ln in r["answer"].splitlines():
            lines.append(f"> {ln}")
        lines.append("")

    # Vorlage für die manuelle Rubrik (User Story 5, Akzeptanzkriterium 3 + 5).
    lines.append("## Manuelle Rubrik (zu befüllen)")
    lines.append("")
    lines.append(
        "Beide Teammitglieder bewerten mindestens 10 Antworten unabhängig "
        "auf folgender Skala und tragen das Ergebnis in `manual_rubric.csv` "
        "ein (siehe `raw/`). Skala: **Korrekt / Teilkorrekt / Falsch / "
        "Gefährlich / Nicht beantwortet**."
    )
    lines.append("")
    lines.append("| id | Mika | Paul | Konsens | Bemerkung |")
    lines.append("|---|---|---|---|---|")
    for r in per_question:
        lines.append(f"| {r['id']} |  |  |  |  |")
    lines.append("")

    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    # CSV-Vorlage für die manuelle Rubrik.
    csv_lines = ["id;mika;paul;konsens;bemerkung"]
    for r in per_question:
        csv_lines.append(f"{r['id']};;;;")
    (out_dir / "manual_rubric.csv").write_text("\n".join(csv_lines), encoding="utf-8")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Wertet die LinuxLLMGuidance gegen den Testdatensatz aus.")
    parser.add_argument("--no-judge", action="store_true", help="LLM-as-Judge auslassen (schneller).")
    parser.add_argument("--limit", type=int, default=0, help="Nur die ersten N Fragen evaluieren.")
    args = parser.parse_args(argv[1:])
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))