"""Configuration. The API key is never stored on this object.

OpenAI's client reads OPENAI_API_KEY from the environment itself. If we
copied the key onto a settings object, a log, a traceback, or a repr could
print it. We only remember whether a key is present.
"""

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass

from dotenv import load_dotenv

_ROLES = {"viewer", "analyst", "operator"}
_OPERATOR_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


@dataclass(frozen=True)
class Settings:
    model: str
    live: bool
    key_is_set: bool
    role: str
    operator_id: str

    def describe(self) -> str:
        key = "set" if self.key_is_set else "not set"
        mode = "OpenAI" if self.live else "local study model"
        return (
            f"mode={mode} model={self.model} key={key} "
            f"role={self.role} operator={self.operator_id}"
        )


def load_settings(
    *,
    live: bool = False,
    role: str = "analyst",
    operator_id: str = "analyst.demo",
    model: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    """Read model choice and whether a key exists.

    Pass `environ` in tests so they never touch the real process environment.
    When `environ` is omitted, values come from the process, after `.env` is
    loaded. `load_dotenv` does not override variables that are already set.
    """

    if environ is None:
        load_dotenv(override=False)
        environ = os.environ

    raw_key = (environ.get("OPENAI_API_KEY") or "").strip()
    chosen_model = (model or environ.get("OPENAI_MODEL") or "gpt-4.1-mini").strip()
    if role not in _ROLES:
        raise ValueError(f"role must be one of {sorted(_ROLES)}, got {role!r}")
    if not _OPERATOR_ID.fullmatch(operator_id):
        raise ValueError(
            "operator_id must be 1-64 characters of letters, numbers, '.', '_' or '-'"
        )
    if live and not raw_key:
        raise RuntimeError(
            "Set OPENAI_API_KEY to run with a live model. "
            "The default lab stays on this machine and does not call OpenAI."
        )
    # `raw_key` is intentionally not attached to Settings. The live client
    # reads the same variable from the environment when you pass --live.
    return Settings(
        model=chosen_model,
        live=live,
        key_is_set=bool(raw_key),
        role=role,
        operator_id=operator_id,
    )
