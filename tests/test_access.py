"""Role policy is ordinary Python.

A viewer can read the training reports, an analyst can also read the task
log, and only an operator can write a note. The middleware hides the other
tools from the model. Each tool also refuses a call outside that set,
including a call the model was not shown and a write someone approved.
"""

from types import SimpleNamespace

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from civic_agent.harness import (
    OperatorContext,
    build_study_agent,
    resume_turn,
    run_turn,
    tools_for_role,
)
from civic_agent.retrieval import TRAINING_DOCUMENTS, InputRejected, MissionIndex
from civic_agent.tools import adapt_callable, build_tools


def test_roles_grow_by_least_privilege():
    viewer = tools_for_role("viewer")
    analyst = tools_for_role("analyst")
    operator = tools_for_role("operator")

    assert "search_training_reports" in viewer
    assert "file_task_note" not in viewer
    assert "search_task_log" not in viewer

    assert "search_task_log" in analyst
    assert "file_task_note" not in analyst

    assert viewer < analyst < operator
    assert "file_task_note" in operator


def test_unknown_role_gets_viewer_tools():
    assert tools_for_role("superuser") == tools_for_role("viewer")


class ForcedToolModel(BaseChatModel):
    """Calls one tool by name even when the role was not shown that tool.

    A brief may cite only ids a search already returned, so the brief case
    searches the training reports before it submits DOC-PIER-14.
    """

    forced_name: str
    forced_args: dict

    @property
    def _llm_type(self) -> str:
        return "forced-tool"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        called = [
            call["name"]
            for message in messages
            for call in (getattr(message, "tool_calls", None) or [])
        ]
        if self.forced_name == "submit_mission_brief" and "search_training_reports" not in called:
            message = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_training_reports",
                        "args": {"query": "Pier 3 training window"},
                        "id": "forced-search",
                        "type": "tool_call",
                    }
                ],
            )
        elif self.forced_name not in called:
            message = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": self.forced_name,
                        "args": dict(self.forced_args),
                        "id": "forced-1",
                        "type": "tool_call",
                    }
                ],
            )
        else:
            message = AIMessage(content="stopped")
        return ChatResult(generations=[ChatGeneration(message=message)])


_REPORTS = {"query": "Pier 3 training window"}
_TASKS = {"query": "recheck Pier 3 cameras"}
_NOTE = {"task_id": "TASK-441", "note": "Camera recheck is scheduled."}
_BRIEF = {
    "answer": "Pier 3 is closed from 06:00 to 10:00.",
    "citations": ["DOC-PIER-14"],
    "confidence": "high",
    "gaps": "",
}

# role, tool, args, allowed
_ROLE_CALLS = [
    ("viewer", "search_training_reports", _REPORTS, True),
    ("viewer", "search_task_log", _TASKS, False),
    ("viewer", "submit_mission_brief", _BRIEF, True),
    ("viewer", "file_task_note", _NOTE, False),
    ("analyst", "search_training_reports", _REPORTS, True),
    ("analyst", "search_task_log", _TASKS, True),
    ("analyst", "submit_mission_brief", _BRIEF, True),
    ("analyst", "file_task_note", _NOTE, False),
    ("operator", "search_training_reports", _REPORTS, True),
    ("operator", "search_task_log", _TASKS, True),
    ("operator", "submit_mission_brief", _BRIEF, True),
    ("operator", "file_task_note", _NOTE, True),
    # Unknown roles use the viewer set. The name is not a fourth role.
    ("superuser", "search_training_reports", _REPORTS, True),
    ("superuser", "search_task_log", _TASKS, False),
    ("superuser", "file_task_note", _NOTE, False),
]


def _tool_text(turn) -> str:
    return "\n".join(str(message.content) for message in turn.messages if message.type == "tool")


@pytest.mark.parametrize(
    ("role", "tool_name", "args", "allowed"),
    _ROLE_CALLS,
    ids=[f"{role}-{name}-{'allow' if allowed else 'refuse'}" for role, name, _, allowed in _ROLE_CALLS],
)
def test_role_is_enforced_when_the_tool_runs(role, tool_name, args, allowed):
    bundle = build_study_agent(model=ForcedToolModel(forced_name=tool_name, forced_args=args))
    log: list = []
    context = OperatorContext(operator_id=f"{role}.demo", role=role, task_log=log)
    thread_id = f"{role}-{tool_name}"
    turn = run_turn(bundle, "Run the tool.", context, thread_id)
    if tool_name == "file_task_note" and turn.paused:
        assert log == []
        turn = resume_turn(bundle, context, thread_id, [{"type": "approve"}])

    text = _tool_text(turn)
    if tool_name == "file_task_note":
        if allowed:
            assert log == [
                {
                    "task_id": "TASK-441",
                    "note": "Camera recheck is scheduled.",
                    "operator_id": f"{role}.demo",
                }
            ]
            assert "Recorded a note" in text
        else:
            assert log == []
            assert f"Role {role!r} cannot call file_task_note." in text
            assert "Recorded a note" not in text
        return

    if allowed:
        assert f"Role {role!r} cannot call" not in text
        if tool_name == "search_training_reports":
            assert "source_id: DOC-PIER-14" in text
        elif tool_name == "search_task_log":
            assert "source_id: TASK-441" in text
        else:
            assert "DOC-PIER-14" in text
            assert "06:00" in text
        return

    assert f"Role {role!r} cannot call {tool_name}." in text
    assert "source_id: TASK-441" not in text
    assert "Task 441 is open" not in text


def test_a_direct_call_outside_the_graph_obeys_the_role():
    tools = {item.name: item for item in build_tools(MissionIndex(TRAINING_DOCUMENTS))}
    viewer_log: list = []
    viewer = SimpleNamespace(
        context=OperatorContext(operator_id="viewer.demo", role="viewer", task_log=viewer_log)
    )
    with pytest.raises(InputRejected, match="Role 'viewer' cannot call search_task_log"):
        tools["search_task_log"].func(query="recheck Pier 3 cameras", runtime=viewer)
    with pytest.raises(InputRejected, match="Role 'viewer' cannot call file_task_note"):
        tools["file_task_note"].func(task_id="TASK-441", note="Camera recheck is scheduled.", runtime=viewer)
    assert viewer_log == []

    analyst_log: list = []
    analyst = SimpleNamespace(
        context=OperatorContext(operator_id="analyst.demo", role="analyst", task_log=analyst_log)
    )
    task_text = tools["search_task_log"].func(query="recheck Pier 3 cameras", runtime=analyst)
    assert "source_id: TASK-441" in task_text
    with pytest.raises(InputRejected, match="Role 'analyst' cannot call file_task_note"):
        tools["file_task_note"].func(task_id="TASK-441", note="Camera recheck is scheduled.", runtime=analyst)
    assert analyst_log == []

    operator_log: list = []
    operator = SimpleNamespace(
        context=OperatorContext(operator_id="operator.demo", role="operator", task_log=operator_log)
    )
    report_text = tools["search_training_reports"].func(query="Pier 3 training window", runtime=operator)
    assert "source_id: DOC-PIER-14" in report_text
    saved = tools["file_task_note"].func(task_id="TASK-441", note="Camera recheck is scheduled.", runtime=operator)
    assert saved.startswith("Recorded a note on TASK-441")
    assert operator_log == [
        {
            "task_id": "TASK-441",
            "note": "Camera recheck is scheduled.",
            "operator_id": "operator.demo",
        }
    ]


def test_role_is_not_an_argument_the_model_can_supply():
    for item in build_tools(MissionIndex(TRAINING_DOCUMENTS)):
        assert "runtime" not in item.args
        assert "role" not in item.args


def test_adapt_callable_is_the_shape_of_an_mcp_tool():
    def ping(name: str) -> str:
        """Say hello."""
        return f"hello {name}"

    wrapped = adapt_callable("ping", "Say hello to one person.", ping)
    assert wrapped.name == "ping"
    assert wrapped.invoke({"name": "Ada"}) == "hello Ada"
