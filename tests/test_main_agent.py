"""Tests of the Main Agent's decision after the model's turn: the action, the booking and the reply.
The model's turn is played back (no API key, no internet, no SQL Server).
Run:  python -m pytest -q"""
from datetime import datetime
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool

from app.main_agent import main_agent as main_agent_module
from app.main_agent.main_agent import EXIT_TOOL, SCHEDULING_TOOL, MainAgent
from app.schemas import Action
from app.scheduling_advisor.scheduling_advisor import SchedulingAdvisorResult

NOW = datetime(2024, 4, 3, 15, 12)


class FakeAdvisor:
    """Stands for an Advisor: as_tool for the Main Agent, and the result it stashed in this turn."""

    def __init__(self, *results):
        self.results = list(results)   # one per consultation; the last one stays
        self.last = None

    def as_tool(self, name, description, get_session_id=None, get_timestamp=None):
        return StructuredTool.from_function(func=lambda question: "", name=name, description=description)

    def ask(self, question, session_id="default"):
        self.last = self.results.pop(0) if len(self.results) > 1 else self.results[0]

    def get_last_result(self, session_id):
        return self.last

    def new_turn(self, session_id):
        self.last = None


def offer(*slots):
    return SchedulingAdvisorResult(decision="Sched", status="offer", proposed_slots=list(slots),
                                   reply_text="Thursday, April 4 at 10 AM")


def agreed(slot):
    d = datetime.strptime(slot, "%Y-%m-%d %H:%M")
    return SchedulingAdvisorResult(decision="Sched", status="agreed", proposed_slots=[slot], confirmed=True,
                                   confirmed_date=d.date(), confirmed_time=d.time(), reply_text="Thursday, April 4 at 10 AM")


@pytest.fixture
def calendar(monkeypatch):
    """book_slot and release_slot of the Main Agent, recorded. taken: the slots someone else already booked."""
    calls = SimpleNamespace(booked=[], released=[], taken=set())

    def book(d, t):
        slot = f"{d} {t:%H:%M}"
        if slot in calls.taken:
            return False
        calls.booked.append(slot)
        return True

    monkeypatch.setattr(main_agent_module, "book_slot", book)
    monkeypatch.setattr(main_agent_module, "release_slot", lambda d, t: calls.released.append(f"{d} {t:%H:%M}"))
    return calls


class FakeModel:
    """The Main Agent's model when it writes an SMS again: keeps what it was asked, answers `reply`."""

    def __init__(self, reply):
        self.reply, self.asked = reply, []

    def invoke(self, messages):
        self.asked.append(messages)
        return AIMessage(content=self.reply)


def make_agent(monkeypatch, scheduling=None, exit_verdict=None, booked=None):
    monkeypatch.setenv("OPENAI_API_KEY", "test")   # ChatOpenAI is built, never called
    sched, exit_ = FakeAdvisor(scheduling), FakeAdvisor(exit_verdict)
    agent = MainAgent(exit_, sched, FakeAdvisor(None), booked=booked)
    return agent


def save_turn(agent, text, reply):
    """What RunnableWithMessageHistory saves after the model's turn."""
    agent._get_history("s").add_messages([HumanMessage(content=text), AIMessage(content=reply)])


def play(agent, tools, output="Here is my answer."):
    """The model's turn: it consulted `tools` in this order and wrote `output`."""
    for name in tools:
        {SCHEDULING_TOOL: agent.scheduling_advisor, EXIT_TOOL: agent.exit_advisor}[name].ask("q", "s")
    steps = [(SimpleNamespace(tool=name), "") for name in tools]
    agent.runnable = SimpleNamespace(invoke=lambda *a, **k: {"output": output, "intermediate_steps": steps})
    return agent.handle_turn("s", "hi", NOW)


def test_the_action_comes_from_every_advisor_consulted_not_only_the_first(monkeypatch, calendar):
    exit_stay = SimpleNamespace(should_end=False, reply_text="Stay")
    agent = make_agent(monkeypatch, scheduling=offer("2024-04-04 10:00"), exit_verdict=exit_stay)
    assert play(agent, [EXIT_TOOL, SCHEDULING_TOOL]).action == Action.SCHEDULE


def test_agreed_slot_is_booked_and_ends(monkeypatch, calendar):
    booked = {}
    agent = make_agent(monkeypatch, scheduling=agreed("2024-04-04 10:00"), booked=booked)
    decision = play(agent, [SCHEDULING_TOOL])
    assert decision.action == Action.END and calendar.booked == ["2024-04-04 10:00"]
    assert booked == {"s": "2024-04-04 10:00"} and "booked 2024-04-04 10:00" in decision.reasoning


def test_thanks_after_the_booking_does_not_book_again(monkeypatch, calendar):
    agent = make_agent(monkeypatch, scheduling=agreed("2024-04-04 10:00"), booked={"s": "2024-04-04 10:00"})
    assert play(agent, [SCHEDULING_TOOL]).action == Action.END and calendar.booked == []


def test_moving_the_interview_releases_the_old_slot(monkeypatch, calendar):
    booked = {"s": "2024-04-04 10:00"}
    agent = make_agent(monkeypatch, scheduling=agreed("2024-04-05 14:00"), booked=booked)
    assert play(agent, [SCHEDULING_TOOL]).action == Action.END
    assert calendar.booked == ["2024-04-05 14:00"] and calendar.released == ["2024-04-04 10:00"]
    assert booked == {"s": "2024-04-05 14:00"}


def test_slot_taken_meanwhile_offers_other_times_written_by_the_model(monkeypatch, calendar):
    calendar.taken.add("2024-04-04 10:00")
    agent = make_agent(monkeypatch)
    agent.scheduling_advisor = FakeAdvisor(agreed("2024-04-04 10:00"), offer("2024-04-04 11:00"))
    agent.llm = FakeModel("מצטערים, השעה נתפסה. מה לגבי 11:00?")
    save_turn(agent, "יום חמישי ב-10 מתאים", "Great, see you Thursday at 10!")
    decision = play(agent, [SCHEDULING_TOOL], output="Great, see you Thursday at 10!")
    assert decision.action == Action.SCHEDULE and calendar.booked == []
    assert decision.reply_text == "מצטערים, השעה נתפסה. מה לגבי 11:00?"   # no reply text in the code
    asked = agent.llm.asked[0][-1].content
    assert "just taken" in asked and "2024-04-04 11:00" in asked
    # the history keeps the SMS that was sent, not the confirmation that was replaced
    assert agent._get_history("s").messages[-1].content == decision.reply_text


def test_an_advisor_without_a_result_does_not_stop_the_turn(monkeypatch, calendar):
    agent = make_agent(monkeypatch, scheduling=None, exit_verdict=None)
    assert play(agent, [EXIT_TOOL, SCHEDULING_TOOL]).action == Action.CONTINUE


def test_exit_advisor_ends_when_nothing_was_offered(monkeypatch, calendar):
    exit_end = SimpleNamespace(should_end=True, reply_text="End")
    dont = SchedulingAdvisorResult(decision="Don't Sched", status="wants to stop")
    agent = make_agent(monkeypatch, scheduling=dont, exit_verdict=exit_end)
    assert play(agent, [SCHEDULING_TOOL, EXIT_TOOL]).action == Action.END


def test_not_qualified_ends_without_booking(monkeypatch, calendar):
    exit_stay = SimpleNamespace(should_end=False, reply_text="Stay")
    no = SchedulingAdvisorResult(decision="Don't Sched", status="not qualified")
    agent = make_agent(monkeypatch, scheduling=no, exit_verdict=exit_stay)
    decision = play(agent, [SCHEDULING_TOOL, EXIT_TOOL])
    assert decision.action == Action.END and calendar.booked == []


def test_langchain_stop_message_never_reaches_the_candidate(monkeypatch, calendar):
    agent = make_agent(monkeypatch, scheduling=offer("2024-04-04 10:00"))
    agent.llm = FakeModel("Could you meet on Thursday at 10 AM?")
    decision = play(agent, [SCHEDULING_TOOL], output="Agent stopped due to max iterations.")
    assert decision.reply_text == "Could you meet on Thursday at 10 AM?" and decision.action == Action.SCHEDULE
    assert "2024-04-04 10:00" in agent.llm.asked[0][-1].content   # written from the Scheduling Advisor's answer


def test_user_message_comes_before_the_tool_calls_of_the_turn(monkeypatch):
    agent = make_agent(monkeypatch)
    names = [getattr(m, "variable_name", None) or type(m).__name__ for m in agent.prompt.messages]
    assert names.index("agent_scratchpad") == len(names) - 1
    assert agent.llm.reasoning_effort == "none"   # gpt-6-luna calls tools only with it
    assert "language the candidate writes in" in agent.prompt.messages[0].prompt.template
