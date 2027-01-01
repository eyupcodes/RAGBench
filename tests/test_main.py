"""``python -m ragbench`` runs the same CLI as the ``ragbench`` script."""

import runpy

import pytest

from ragbench import __version__


def test_python_dash_m_runs_cli(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["ragbench", "--version"])

    with pytest.raises(SystemExit) as excinfo:
        runpy.run_module("ragbench", run_name="__main__")

    assert excinfo.value.code == 0
    assert f"ragbench {__version__}" in capsys.readouterr().out
