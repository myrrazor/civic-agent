"""The command line runs the demo without a provider."""

import pytest

from civic_agent.__main__ import main


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.setattr("civic_agent.settings.load_dotenv", lambda *_args, **_kwargs: False)


def test_help_exits_0(capsys):
    with pytest.raises(SystemExit) as caught:
        main(["--help"])
    assert caught.value.code == 0
    assert "--question" in capsys.readouterr().out


def test_viewer_question(capsys):
    code = main(["--role", "viewer", "--question", "What is the Pier 3 training window?"])
    text = capsys.readouterr().out
    assert code == 0
    assert "role=viewer" in text
    assert "DOC-PIER-14" in text


def test_default_demo_pauses_before_saving(capsys):
    code = main([])
    text = capsys.readouterr().out
    assert code == 0
    assert "1. Question as analyst" in text
    assert "Thread now holds 2 user turns." in text
    assert "Task log entries: 0" in text


def test_approve_saves_one_note(capsys):
    code = main(["--role", "operator", "--approve"])
    text = capsys.readouterr().out
    assert code == 0
    assert "Task log entries: 1" in text


def test_reject_saves_nothing(capsys):
    code = main(["--reject"])
    text = capsys.readouterr().out
    assert code == 0
    assert "Task log entries: 0" in text
