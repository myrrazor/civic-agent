"""Help and --version name the program the way it was invoked."""

import sys

import pytest

from civic_agent.__main__ import main


def test_module_help_uses_the_console_script_name(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["/tmp/civic_agent/__main__.py", "--help"])
    with pytest.raises(SystemExit) as caught:
        main(["--help"])
    assert caught.value.code == 0
    text = capsys.readouterr().out
    assert "usage: civic-agent" in text
    assert "__main__.py" not in text


def test_console_script_help_keeps_the_invoked_name(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["/usr/local/bin/civic-agent", "--help"])
    with pytest.raises(SystemExit) as caught:
        main(["--help"])
    assert caught.value.code == 0
    assert "usage: civic-agent" in capsys.readouterr().out


def test_version_for_a_module_run(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["__main__.py"])
    with pytest.raises(SystemExit) as caught:
        main(["--version"])
    assert caught.value.code == 0
    assert capsys.readouterr().out.strip() == "civic-agent 0.1.0"


def test_version_for_the_console_script(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["/opt/bin/civic-agent"])
    with pytest.raises(SystemExit) as caught:
        main(["--version"])
    assert caught.value.code == 0
    assert capsys.readouterr().out.strip() == "civic-agent 0.1.0"
