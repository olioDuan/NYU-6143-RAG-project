"""Command-line entry point: ``citedeck {index,serve,eval,viz}``."""

from __future__ import annotations

import argparse
import sys

from citedeck import __version__
from citedeck.errors import CiteDeckError
from citedeck.logging_utils import setup_logging

# Subcommands import their modules lazily: torch and gradio take seconds to load
# and `citedeck --help` should not wait for them.


def _cmd_index(_args: argparse.Namespace) -> None:
    from citedeck.ingestion import build

    build.main()


def _cmd_serve(args: argparse.Namespace) -> None:
    from citedeck.ui import gradio_app

    gradio_app.main(host=args.host, port=args.port, share=args.share)


def _cmd_eval(args: argparse.Namespace) -> None:
    from citedeck.evaluation import retrieval

    retrieval.main(ks=args.k)


def _cmd_viz(_args: argparse.Namespace) -> None:
    from citedeck.evaluation import plots

    plots.main()


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="citedeck",
        description="Ask questions about PDF slide decks and get answers with slide citations.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--log-level",
        type=str.upper,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="default: INFO",
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    p = sub.add_parser("index", help="index every PDF in the slides folder")
    p.set_defaults(func=_cmd_index)

    p = sub.add_parser("serve", help="start the web UI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=None, help="default: first free port from 7860")
    p.add_argument("--share", action="store_true", help="create a public Gradio link")
    p.set_defaults(func=_cmd_serve)

    p = sub.add_parser("eval", help="score retrieval on a labeled question set")
    p.add_argument(
        "-k", type=_positive_int, nargs="+", metavar="K", help="cut-offs (default: 1 3 5 10)"
    )
    p.set_defaults(func=_cmd_eval)

    p = sub.add_parser("viz", help="plot a 2D map of the slide embeddings")
    p.set_defaults(func=_cmd_viz)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    try:
        args.func(args)
    except CiteDeckError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
