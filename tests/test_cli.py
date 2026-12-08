import importlib

import pytest

from citedeck import __version__
from citedeck.cli import build_parser, main


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


@pytest.mark.parametrize("command", ["index", "serve", "eval", "viz"])
def test_subcommands_parse(command):
    args = build_parser().parse_args([command])
    assert callable(args.func)


def test_eval_k_values():
    args = build_parser().parse_args(["eval", "-k", "1", "5"])
    assert args.k == [1, 5]


@pytest.mark.parametrize(
    "module",
    [
        "citedeck.ingestion.build",
        "citedeck.ingestion.indexer",
        "citedeck.evaluation.retrieval_eval",
        "citedeck.evaluation.visualize",
        "citedeck.ui.gradio_app",
    ],
)
def test_modules_import(module):
    importlib.import_module(module)


def test_serve_without_index_fails_cleanly(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CITEDECK_INDEX_DIR", str(tmp_path / "nowhere"))
    import citedeck.config as config
    import citedeck.ui.gradio_app as app

    monkeypatch.setattr(app, "settings", config.load_settings())
    assert app.main() == 1
