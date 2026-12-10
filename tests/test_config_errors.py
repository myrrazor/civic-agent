"""Bad --live configuration exits 2 with a short message and no traceback."""

import os

from civic_agent.__main__ import main


def _block_dotenv(monkeypatch, key: str | None = None) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)

    def load_dotenv(*_args, **_kwargs):
        if key is not None:
            os.environ["OPENAI_API_KEY"] = key
        return False

    monkeypatch.setattr("civic_agent.settings.load_dotenv", load_dotenv)


def _assert_exit_2(capsys, code: int, needle: str, *, stdout_empty: bool = True) -> None:
    captured = capsys.readouterr()
    assert code == 2
    assert needle in captured.err
    assert "Traceback" not in captured.err
    assert "Traceback" not in captured.out
    if stdout_empty:
        assert captured.out == ""


def test_live_missing_key_exits_2(monkeypatch, capsys):
    _block_dotenv(monkeypatch)
    code = main(["--live", "--question", "What is the Pier 3 training window?"])
    _assert_exit_2(capsys, code, "OPENAI_API_KEY")


def test_live_blank_key_exits_2(monkeypatch, capsys):
    _block_dotenv(monkeypatch, key="   ")
    code = main(["--live", "--question", "What is the Pier 3 training window?"])
    _assert_exit_2(capsys, code, "OPENAI_API_KEY")


def test_live_bad_operator_id_exits_2(monkeypatch, capsys):
    _block_dotenv(monkeypatch, key="present")
    code = main(["--live", "--operator-id", "bad id", "--question", "Pier 3"])
    _assert_exit_2(capsys, code, "operator_id")


def test_live_rejected_key_exits_2(monkeypatch, capsys):
    _block_dotenv(monkeypatch, key="present")

    class AuthenticationError(Exception):
        status_code = 401

    def reject(*_args, **_kwargs):
        raise AuthenticationError("invalid api key")

    monkeypatch.setattr("civic_agent.__main__.run_turn", reject)
    code = main(["--live", "--question", "What is the Pier 3 training window?"])
    _assert_exit_2(capsys, code, "OpenAI rejected the API key.", stdout_empty=False)


def test_wrapped_auth_failure_exits_2(monkeypatch, capsys):
    _block_dotenv(monkeypatch, key="present")

    class AuthenticationError(Exception):
        status_code = 401

    def reject(*_args, **_kwargs):
        try:
            raise AuthenticationError("invalid api key")
        except AuthenticationError as exc:
            raise RuntimeError("request failed") from exc

    monkeypatch.setattr("civic_agent.__main__.run_turn", reject)
    code = main(["--live", "--question", "What is the Pier 3 training window?"])
    _assert_exit_2(capsys, code, "OpenAI rejected the API key.", stdout_empty=False)


def test_other_failures_still_raise(monkeypatch):
    _block_dotenv(monkeypatch, key="present")

    def boom(*_args, **_kwargs):
        raise RuntimeError("study model broke")

    monkeypatch.setattr("civic_agent.__main__.run_turn", boom)
    try:
        main(["--live", "--question", "What is the Pier 3 training window?"])
    except RuntimeError as exc:
        assert str(exc) == "study model broke"
    else:
        raise AssertionError("expected the original error")
