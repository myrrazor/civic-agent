"""Who is asking, passed into every tool call.

LangChain keeps two different kinds of "memory" and it helps to separate them:

- The checkpointer plus a thread id stores the conversation. That is how a
  follow-up question can see the earlier turns.
- Runtime context is data you pass on a single invoke and that tools can
  read. It is the right place for the operator's identity and role, because
  those are facts about this call, not lines in the chat.

The role on this object decides which tools a call may use. The harness hides
the rest from the model, and each tool refuses a call outside that set.
"""

from dataclasses import dataclass, field

_VIEWER = frozenset({"search_training_reports", "submit_mission_brief"})
_ANALYST = _VIEWER | frozenset({"search_task_log"})
_OPERATOR = _ANALYST | frozenset({"file_task_note"})


def tools_for_role(role: str) -> frozenset[str]:
    """Tools a role may be shown and may call. Unknown roles get the smallest set."""

    return {"viewer": _VIEWER, "analyst": _ANALYST, "operator": _OPERATOR}.get(role, _VIEWER)


@dataclass(frozen=True)
class OperatorContext:
    """Identity for one invoke.

    Frozen so a tool cannot quietly swap the role. The task log is a list,
    and lists can still be appended to; that list is the tiny stand-in for
    a system of record.
    """

    operator_id: str
    role: str
    task_log: list = field(default_factory=list)
