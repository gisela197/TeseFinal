import argparse
import logging
import sys

from config import config
from db_loader import DBLoader
from pipeline import RAGPipeline


# ── Logging ───────────────────────────────────────────────────────────────────

def setup_logging(debug: bool = False) -> None:
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("sentence_transformers", "transformers", "torch", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ── REPL ──────────────────────────────────────────────────────────────────────

BANNER = """

"""

EXEMPLOS = [
  
]


def run_repl(pipeline: RAGPipeline) -> None:

    for q in EXEMPLOS:
        print(f"  → {q}")
    print()

    while True:
        try:
            query = input("Pergunta > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nA sair...")
            break

        if not query:
            continue

        cmd = query.lower()

        if cmd in ("sair", "exit", "quit", "q"):
            print("Até logo!")
            break
        elif cmd == "reload":
            print("A reconstruir índice...")
            pipeline.reload()
            print("Índice reconstruído.")
        elif cmd == "stats":
            import json
            print(json.dumps(pipeline.stats(), indent=2, default=str))
        elif cmd == "debug":
            raw = input("Pergunta para debug > ").strip()
            retrieval = pipeline.retrieve_only(raw)
            print(f"\n{len(retrieval.chunks)} chunks recuperados:\n")
            for chunk, score in zip(retrieval.chunks, retrieval.scores):
                print(f"  [{score:.3f}] {chunk.chunk_id}")
                print(f"  {chunk.text[:200]}...")
                print()
        else:
            response = pipeline.ask(query)
            print(response)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RAG sobre DW de Transportes Públicos")
    parser.add_argument("--reload", action="store_true", help="Reconstrói o índice vetorial")
    parser.add_argument("--stats", action="store_true", help="Mostra estatísticas e termina")
    parser.add_argument("--query", type=str, default=None, help="Pergunta única e termina")
    parser.add_argument("--debug", action="store_true", help="Logging detalhado")
    return parser.parse_args()


def main() -> None: 
    args = parse_args()
    setup_logging(debug=args.debug)

    db_loader = DBLoader(
        host=config.db.host,
        port=config.db.port,
        dbname=config.db.database,
        user=config.db.user,
        password=config.db.password,
        schema=config.db.schema,
        sslmode=config.db.sslmode,
    )

    pipeline = RAGPipeline(db_loader=db_loader, cfg=config)

    try:
        pipeline.setup(force_reload=args.reload)
    except Exception as e:
        logging.getLogger(__name__).error("Falha no setup do pipeline: %s", e)
        sys.exit(1)

    if args.stats:
        import json
        print(json.dumps(pipeline.stats(), indent=2, default=str))
        sys.exit(0)

    if args.query:
        response = pipeline.ask(args.query)
        print(response)
        sys.exit(0)

    run_repl(pipeline)


if __name__ == "__main__":
    main()