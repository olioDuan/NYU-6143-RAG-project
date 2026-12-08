"""Command-line entry point: ``citedeck {index,serve,eval,viz}``."""

from __future__ import annotations

import argparse
import sys

from citedeck import __version__
from citedeck.logging_utils import setup_logging


def _cmd_index(_args: argparse.Namespace) -> int:
    from citedeck.ingestion import build

    return build.main()


def _cmd_serve(args: argparse.Namespace) -> int:
    from citedeck.ui import gradio_app

    return gradio_app.main(host=args.host, port=args.port, share=args.share)


def _cmd_eval(args: argparse.Namespace) -> int:
    from citedeck.evaluation import retrieval_eval

    return retrieval_eval.main(ks=args.k)


def _cmd_viz(_args: argparse.Namespace) -> int:
    from citedeck.evaluation import visualize

    return visualize.main()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="citedeck",
        description="Local, citation-grounded QA and self-quizzing over PDF slide decks.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--log-level", default="INFO", help="DEBUG, INFO, WARNING or ERROR (default: INFO)"
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    p = sub.add_parser("index", help="Parse PDFs in the slides dir and build the FAISS index")
    p.set_defaults(func=_cmd_index)

    p = sub.add_parser("serve", help="Launch the Gradio web UI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=None, help="default: first free port from 7860")
    p.add_argument("--share", action="store_true", help="create a public Gradio share link")
    p.set_defaults(func=_cmd_serve)

    p = sub.add_parser("eval", help="Run lecture-level Recall@K on the benchmark questions")
    p.add_argument(
        "-k", type=int, nargs="+", default=None, metavar="K", help="K values (default: 1 3 5 10)"
    )
    p.set_defaults(func=_cmd_eval)

    p = sub.add_parser("viz", help="Render 2D PCA maps of the slide embeddings")
    p.set_defaults(func=_cmd_viz)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
