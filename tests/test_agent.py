"""The agent loop, with a scripted model standing in for OpenAI.

Nothing in this file calls a provider. The scripted model returns tool
calls, LangChain runs the tools, and the middleware decides what is
allowed.
"""

import json
from types import SimpleNamespace

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from civic_agent.harness import (
    OperatorContext,
    build_study_agent,
    resume_turn,
    run_turn,
)
from civic_agent.retrieval import TRAINING_DOCUMENTS, InputRejected, MissionIndex
from civic_agent.settings import Settings
from civic_agent.tools import build_tools

PIER_QUESTION = "What is the Pier 3 training window, and is there camera follow-up?"


def _bundle():
    settings = Settings(
        model="gpt-4.1-mini",
        live=False,
        key_is_set=False,
        role="analyst",
        operator_id="analyst.demo",
    )
    return build_study_agent(settings)


def _brief(messages):
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            if call["name"] == "submit_mission_brief":
                return call["args"]
    raise AssertionError("model never called submit_mission_brief")


def test_analyst_answer_cites_both_sources_and_hides_the_email():
    bundle = _bundle()
    context = OperatorContext(operator_id="analyst.demo", role="analyst", task_log=[])
    turn = run_turn(bundle, PIER_QUESTION, context, thread_id="analyst")

    assert turn.paused is False
    brief = _brief(turn.messages)
    assert "DOC-PIER-14" in brief["citations"]
    assert "TASK-441" in brief["citations"]
    assert "06:00" in brief["answer"]
    assert "example.test" not in json.dumps(brief)
    assert all("example.test" not in str(message.content) for message in turn.messages)

    tools = [event["tool"] for event in bundle.audit]
    assert tools.count("search_training_reports") == 1
    assert tools.count("search_task_log") == 1
    assert all(event["status"] == "ok" for event in bundle.audit)


def test_viewer_cannot_read_the_task_log():
    bundle = _bundle()
    context = OperatorContext(operator_id="viewer.demo", role="viewer", task_log=[])
    turn = run_turn(
        bundle,
        "What is the Pier 3 training window, and is the camera task still open?",
        context,
        thread_id="viewer",
    )
    brief = _brief(turn.messages)
    assert "DOC-PIER-14" in brief["citations"]
    assert "TASK-441" not in brief["citations"]
    assert "task log" in brief["gaps"].lower()
    assert "search_task_log" not in [event["tool"] for event in bundle.audit]


def test_writing_a_note_pauses_until_a_person_approves():
    bundle = _bundle()
    log: list = []
    context = OperatorContext(operator_id="op.7", role="operator", task_log=log)
    paused = run_turn(
        bundle,
        "Record a note on TASK-441 that the camera recheck is scheduled.",
        context,
        thread_id="approve",
    )

    assert paused.paused is True
    assert paused.pending[0]["name"] == "file_task_note"
    assert log == []

    finished = resume_turn(bundle, context, "approve", [{"type": "approve"}])
    assert finished.paused is False
    assert log == [
        {
            "task_id": "TASK-441",
            "note": "Record a note on TASK-441 that the camera recheck is scheduled.",
            "operator_id": "op.7",
        }
    ]
    recorded = json.dumps(bundle.audit)
    assert "camera recheck is scheduled" not in recorded
    assert any(event["tool"] == "file_task_note" and event["arg_keys"] == ["note", "task_id"] for event in bundle.audit)


def test_rejected_note_is_not_saved():
    bundle = _bundle()
    log: list = []
    context = OperatorContext(operator_id="op.7", role="operator", task_log=log)
    run_turn(
        bundle,
        "Record a note on TASK-441 that the camera recheck is scheduled.",
        context,
        thread_id="reject",
    )
    finished = resume_turn(
        bundle,
        context,
        "reject",
        [{"type": "reject", "message": "Leave the task log unchanged."}],
    )
    assert log == []
    brief = _brief(finished.messages)
    assert "not recorded" in brief["answer"].lower()
    rejected = [event for event in bundle.audit if event["status"] == "rejected"]
    assert rejected == [
        {
            "tool": "file_task_note",
            "status": "rejected",
            "arg_keys": ["note", "task_id"],
            "operator_id": "op.7",
        }
    ]
    assert "camera recheck is scheduled" not in json.dumps(bundle.audit)


@pytest.mark.parametrize("task_id", ["TASK-NOPE", "task-nope", "TASK-999"])
def test_unknown_task_id_is_rejected_and_nothing_is_saved(task_id):
    bundle = _bundle()
    log: list = []
    context = OperatorContext(operator_id="op.7", role="operator", task_log=log)
    thread_id = f"unknown-{task_id}"
    paused = run_turn(
        bundle,
        f"Record a note on {task_id} that the camera recheck is scheduled.",
        context,
        thread_id=thread_id,
    )

    assert paused.paused is True
    assert paused.pending[0]["name"] == "file_task_note"
    assert paused.pending[0]["args"]["task_id"] == task_id
    assert log == []

    finished = resume_turn(bundle, context, thread_id, [{"type": "approve"}])
    assert log == []
    tool_text = " ".join(str(message.content) for message in finished.messages if message.type == "tool")
    assert f"Unknown task_id {task_id!r}" in tool_text
    assert "No note was saved." in tool_text
    assert "Recorded a note" not in tool_text
    brief = _brief(finished.messages)
    assert "not recorded" in brief["answer"].lower()
    assert task_id in brief["gaps"]
    assert "reviewer did not approve" not in brief["gaps"].lower()


def test_file_task_note_rejects_an_unknown_task_id_without_appending():
    tool = next(item for item in build_tools(MissionIndex(TRAINING_DOCUMENTS)) if item.name == "file_task_note")
    log: list = []
    runtime = SimpleNamespace(context=OperatorContext(operator_id="op.7", role="operator", task_log=log))

    for task_id in ("TASK-NOPE", "TASK-999"):
        with pytest.raises(InputRejected, match=f"Unknown task_id {task_id!r}"):
            tool.func(task_id=task_id, note="Camera recheck is scheduled.", runtime=runtime)
        assert log == []

    tool.func(task_id="TASK-441", note="Camera recheck is scheduled.", runtime=runtime)
    assert log == [
        {
            "task_id": "TASK-441",
            "note": "Camera recheck is scheduled.",
            "operator_id": "op.7",
        }
    ]


def test_same_thread_keeps_the_earlier_user_turn():
    bundle = _bundle()
    context = OperatorContext(operator_id="analyst.demo", role="analyst", task_log=[])
    run_turn(bundle, PIER_QUESTION, context, thread_id="memory")
    run_turn(bundle, "What time does that window end?", context, thread_id="memory")

    state = bundle.graph.get_state({"configurable": {"thread_id": "memory"}})
    human = [message.content for message in state.values["messages"] if message.type == "human"]
    assert human == [PIER_QUESTION, "What time does that window end?"]


def test_user_email_is_redacted_before_it_is_stored_on_the_turn():
    bundle = _bundle()
    context = OperatorContext(operator_id="analyst.demo", role="analyst", task_log=[])
    turn = run_turn(
        bundle,
        "What is the Pier 3 training window? Email me at trainee@example.test",
        context,
        thread_id="pii",
    )
    assert all("trainee@example.test" not in str(message.content) for message in turn.messages)
    assert any("[REDACTED_EMAIL]" in str(message.content) for message in turn.messages)


class EmptyQueryModel(BaseChatModel):
    """Asks for a search with an empty query, then stops. Used to test the error middleware."""

    tool_names: list[str] = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        names = [getattr(tool, "name", None) or tool["name"] for tool in tools]
        return self.model_copy(update={"tool_names": names})

    @property
    def _llm_type(self) -> str:
        return "empty-query"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        called = [
            call["name"]
            for message in messages
            for call in (getattr(message, "tool_calls", None) or [])
        ]
        if "search_training_reports" not in called:
            message = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_training_reports",
                        "args": {"query": "   "},
                        "id": "empty-1",
                        "type": "tool_call",
                    }
                ],
            )
        else:
            message = AIMessage(content="stopped after the tool error")
        return ChatResult(generations=[ChatGeneration(message=message)])


def test_a_bad_tool_argument_becomes_a_tool_message():
    bundle = build_study_agent(model=EmptyQueryModel())
    context = OperatorContext(operator_id="analyst.demo", role="analyst", task_log=[])
    turn = run_turn(bundle, "search", context, thread_id="bad-args")
    tool_text = " ".join(str(message.content) for message in turn.messages if message.type == "tool")
    assert "Tool error" in tool_text
    assert any(event["tool"] == "search_training_reports" and event["status"] == "error" for event in bundle.audit)
