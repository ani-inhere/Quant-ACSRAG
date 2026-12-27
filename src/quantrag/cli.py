from __future__ import annotations

import argparse
import json
from pathlib import Path

from quantrag.settings import Settings


def _system(args: argparse.Namespace):
    from quantrag.llm.clients import ScriptedLLM
    from quantrag.service import QuantRAG

    if getattr(args, "test_stack", False):
        from quantrag.evaluation.reference import reference_answer

        settings = Settings.for_testing(Path(args.storage or "storage/test-stack"))
        return QuantRAG(settings, llm=ScriptedLLM(reference_answer))
    return QuantRAG(Settings())


def _table(rows: list[dict]) -> str:
    if not rows:
        return "(no rows)"
    columns = list(rows[0])
    cells = [[_cell(row.get(c)) for c in columns] for row in rows]
    widths = [max(len(c), *(len(r[i]) for r in cells)) for i, c in enumerate(columns)]
    line = "  ".join(c.ljust(w) for c, w in zip(columns, widths))
    return "\n".join(
        [line, "  ".join("-" * w for w in widths)] + ["  ".join(v.ljust(w) for v, w in zip(r, widths)) for r in cells]
    )


def _cell(value) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return "-" if value is None else str(value)


def ingest(args: argparse.Namespace) -> None:
    system = _system(args)
    print(_table([r.as_dict() for r in system.ingest(Path(args.path), force=args.force)]))


def ask(args: argparse.Namespace) -> None:
    system = _system(args)
    if args.test_stack:
        system.ingest(Path("data/papers"))
    for event in system.stream(args.question, intent=args.intent, interface=args.interface):
        if event["type"] == "step":
            details = {k: v for k, v in event.items() if k not in ("type", "step", "ms")}
            print(f"[{event['step']:>13}] {event['ms']:>7.1f} ms  {json.dumps(details, default=str)[:140]}")
        else:
            print(f"\nstatus: {event['status']}\n\n{event['answer']}\n")
            for source in event["sources"]:
                print(f"  {source['citation']}")


def evaluate(args: argparse.Namespace) -> None:
    from quantrag.evaluation.generation import evaluate_generation
    from quantrag.evaluation.retrieval import evaluate_retrieval

    system = _system(args)
    system.ingest(Path(args.data))
    if args.suite in ("retrieval", "all"):
        print("Retrieval ablation (golden questions)\n")
        print(_table(evaluate_retrieval(system.retriever)))
    if args.suite in ("generation", "all"):
        print("\nGeneration (paper -> verified backtest)\n")
        print(_table(evaluate_generation(system)))


def serve(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("quantrag.api.app:app_from_env", factory=True, host=args.host, port=args.port)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="quantrag", description="Offline corrective RAG for quant research papers.")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, handler, help_text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help_text)
        sub.set_defaults(handler=handler)
        sub.add_argument("--test-stack", action="store_true", help="use lightweight stand-in models")
        sub.add_argument("--storage", help="storage folder for --test-stack")
        return sub

    sub = add("ingest", ingest, "index a file or folder")
    sub.add_argument("path")
    sub.add_argument("--force", action="store_true")

    sub = add("ask", ask, "ask a question and stream the pipeline")
    sub.add_argument("question")
    sub.add_argument("--intent", choices=["explain", "implement"])
    sub.add_argument("--interface", choices=["single", "portfolio"])

    sub = add("eval", evaluate, "run the evaluation suites")
    sub.add_argument("suite", choices=["retrieval", "generation", "all"], nargs="?", default="all")
    sub.add_argument("--data", default="data/papers")

    sub = commands.add_parser("serve", help="run the API and web UI")
    sub.set_defaults(handler=serve)
    sub.add_argument("--host", default="127.0.0.1")
    sub.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
