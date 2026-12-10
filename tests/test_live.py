"""The live branch selects an OpenAI model string. No network and no key."""

from civic_agent.harness import build_study_agent
from civic_agent.settings import Settings


def test_live_branch_passes_an_openai_model_string(monkeypatch):
    captured = {}

    def fake_create_agent(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr("civic_agent.harness.create_agent", fake_create_agent)
    settings = Settings(
        model="gpt-4.1-mini",
        live=True,
        key_is_set=True,
        role="analyst",
        operator_id="analyst.demo",
    )
    bundle = build_study_agent(settings)
    assert captured["model"] == "openai:gpt-4.1-mini"
    assert bundle.graph is not None
    assert bundle.audit == []
