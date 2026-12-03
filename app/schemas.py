"""Shared data contracts between the Main Agent and the three Advisors.

Defining these upfront means every component (MainAgent, ExitAdvisor,
SchedulingAdvisor, InfoAdvisor) can return a well-typed object instead of
free text -- which is what makes it possible to score the bot's decisions
against the labeled actions in sms_conversations.json (Accuracy / Confusion
Matrix) without brittle text parsing.
"""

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
    needs_human: bool = False           # a recruiter should take over this conversation
    booked_slot: Optional[str] = None   # "YYYY-MM-DD HH:MM" when this turn booked an interview
    consulted: list[str] = []           # the advisors the Main Agent asked in this turn


class AdvisorResult(BaseModel):
    """Base result returned by every Advisor's method."""

    reply_text: str


class ExitAdvisorResult(AdvisorResult):
    """Result of ExitAdvisor.evaluate(). reply_text = the answer of the local model (End / Stay).

    should_end is the Advisor's actual yes/no verdict -- the fact that it was
    consulted doesn't by itself mean it decided to end the conversation.
    """

    should_end: bool


class SchedulingAdvisorResult(AdvisorResult):
    """Result of SchedulingAdvisor.propose_slots(). reply_text = the proposed slots as text.

    confirmed is True once a specific slot has been locked in (maps to
    Action.END -- the scheduling task, and usually the conversation, is
    done), and False while still proposing/negotiating times (maps to
    Action.SCHEDULE). Per sms_conversations.json, these are genuinely
    different turns, not the same outcome.
    The candidate agreed to a free slot when status is "agreed"; the Main Agent books it.
    """

    reply_text: str = ""
    confirmed: bool = False
    decision: str = "No answer"          # Sched / Don't Sched. "No answer" = the advisor failed
    status: Optional[str] = None         # offer, not available, agreed, no free slots / too early, open question, wants to stop
    reason: Optional[str] = None
    proposed_slots: list[str] = []
    question: bool = False               # the candidate's message also asks something: answer it before confirming


class InfoAdvisorResult(AdvisorResult):
    """Result of InfoAdvisor.answer(). reply_text = the suggested next SMS.
    Consulting the Info Advisor maps to Action.CONTINUE; the fields below let the Main Agent
    see whether the candidate asked something (an open question is never the end)."""

    decision: str = "info_not_needed"   # info_needed / info_not_needed
    found: bool = False                 # the answer was in the retrieved context
    answer: str = ""
    sources: list[str] = []             # the chunks Chroma returned
