"""Secrets stay in the environment. Settings may say whether a key exists."""

import pytest

from civic_agent.settings import load_settings


def test_settings_do_not_echo_the_api_key():
    settings = load_settings(environ={"OPENAI_API_KEY": "sk-testsecret", "OPENAI_MODEL": "gpt-4.1-mini"})
    text = f"{settings!r} {settings.describe()}"
    assert "sk-testsecret" not in text
    assert settings.key_is_set is True
    assert settings.live is False


def test_live_mode_refuses_to_start_without_a_key():
    with pytest.raises(RuntimeError):
        load_settings(live=True, environ={})


def test_unknown_role_is_rejected():
    with pytest.raises(ValueError, match="role"):
        load_settings(role="superuser", environ={})


def test_bad_operator_id_is_rejected():
    with pytest.raises(ValueError, match="operator_id"):
        load_settings(operator_id="bad id", environ={})


def test_live_mode_rejects_a_blank_key():
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        load_settings(live=True, environ={"OPENAI_API_KEY": "   "})
