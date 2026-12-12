"""Interaktive Kommandozeilen-REPL für die FreeCAD-Guidance.

Lädt einmalig die Pipeline (Embeddings-Modell + Chroma + ChatOllama)
und beantwortet danach Fragen in einer Schleife. Strg+C oder Strg+D
beendet.
"""

from __future__ import annotations

import sys

from freecad_local_rag.rag.pipeline import RAGPipeline


BANNER = """FreeCAD-Guidance — lokale KI-Assistenz
Quellen werden mit [Quelle N] zitiert. Strg+C oder Strg+D zum Beenden.
"""


def main() -> int:
    print("Initialisiere Pipeline (Embeddings, Vektorstore, Ollama) …")
    pipe = RAGPipeline()
    print(BANNER)
    print()

    try:
        while True:
            try:
                q = input("Frage> ").strip()
            except EOFError:
                print()
                break
            if not q:
                continue
            if q.lower() in {"quit", "exit", ":q"}:
                break
            try:
                ans = pipe.answer(q)
            except Exception as exc:  # noqa: BLE001
                print(f"Fehler bei der Beantwortung: {exc}")
                continue
            print()
            print(ans.text)
            print()
            print(
                f"[Latenz: {ans.latency_s:.2f}s | Chunks: {len(ans.sources)}"
            )
            print()
    except KeyboardInterrupt:
        print()

    print("Tschüss.")
    return 0


if __name__ == "__main__":
    sys.exit(main())