"""Shared data contracts between the Main Agent and the three Advisors.

Defining these upfront means every component (MainAgent, ExitAdvisor,
SchedulingAdvisor, InfoAdvisor) can return a well-typed object instead of
free text -- which is what makes it possible to score the bot's decisions
against the labeled actions in sms_conversations.json (Accuracy / Confusion
Matrix) without brittle text parsing.
"""

from datetime import date, time
from enum import Enum
from typing import Optional

from pydantic import BaseModel


class Action(str, Enum):
    """The three actions the Main Agent can take on any turn."""

    CONTINUE = "continue"
    END = "end"
    SCHEDULE = "schedule"


class AgentDecision(BaseModel):
    """What MainAgent.handle_turn() returns -- the final result of one turn."""

    action: Action
    reply_text: str
    reasoning: Optional[str] = None


class AdvisorResult(BaseModel):
    """Base result returned by every Advisor's method."""

    reply_text: str


class ExitAdvisorResult(AdvisorResult):
    """Result of ExitAdvisor.evaluate().

    should_end is the Advisor's actual yes/no verdict -- the fact that it was
    consulted doesn't by itself mean it decided to end the conversation.
    """

    should_end: bool


class SchedulingAdvisorResult(AdvisorResult):
    """Result of SchedulingAdvisor.propose_slots().

    confirmed is True once a specific slot has been locked in (maps to
    Action.END -- the scheduling task, and usually the conversation, is
    done), and False while still proposing/negotiating times (maps to
    Action.SCHEDULE). Per sms_conversations.json, these are genuinely
    different turns, not the same outcome.

    confirmed_date/confirmed_time are set only when confirmed is True --
    MainAgent.handle_turn needs them to actually book the slot in the SQL DB.
    """

    confirmed: bool
    confirmed_date: Optional[date] = None
    confirmed_time: Optional[time] = None


class InfoAdvisorResult(AdvisorResult):
    """Result of InfoAdvisor.answer(). No extra field -- consulting the Info
    Advisor always maps to Action.CONTINUE."""
