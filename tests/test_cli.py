from dataclasses import replace

import pytest

from citedeck import __version__
from citedeck.cli import build_parser, main
from citedeck.ingestion import build, index


def test_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


@pytest.mark.parametrize("command", ["index", "serve", "eval", "viz"])
def test_subcommands_parse(command):
    assert callable(build_parser().parse_args([command]).func)


@pytest.mark.parametrize("argv", [["eval", "-k", "0"], ["--log-level", "loud", "index"]])
def test_bad_arguments_are_rejected(argv):
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(argv)
    assert exc.value.code == 2


@pytest.mark.parametrize("command", ["serve", "eval", "viz"])
def test_missing_index_is_a_one_line_error(command, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(index, "settings", replace(index.settings, index_dir=tmp_path))
    assert main([command]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: No index at")
    assert "Traceback" not in err


def test_index_without_pdfs(monkeypatch, tmp_path, capsys):
    from citedeck.ingestion import loader

    empty = replace(build.settings, slides_dir=tmp_path)
    monkeypatch.setattr(build, "settings", empty)
    monkeypatch.setattr(loader, "settings", empty)
    assert main(["index"]) == 1
    assert "No readable slides" in capsys.readouterr().err
