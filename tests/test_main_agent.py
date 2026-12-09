"""Tests of the Main Agent's decision after the model's turn: the action, the booking and the reply.
The model's turn is played back (no API key, no internet, no SQL Server).
Run:  python -m pytest -q"""
import threading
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
    """The Main Agent's model outside the agent. A text is BOOKING_QUESTION: it answers `says` (booked, cancelled or
    other) and keeps the question in `checked`. Messages ask for the SMS again: it answers `reply`, kept in `asked`."""

    def __init__(self, reply="", says="booked"):
        self.reply, self.says, self.asked, self.checked = reply, says, [], []

    def invoke(self, messages):
        if isinstance(messages, str):
            self.checked.append(messages)
            return AIMessage(content=self.says)
        self.asked.append(messages)
        return AIMessage(content=self.reply)


def make_agent(monkeypatch, scheduling=None, exit_verdict=None, booked=None, says=None):
    """says: what the SMS of the turn says about the interview; None keeps the real ChatOpenAI, never called."""
    monkeypatch.setenv("OPENAI_API_KEY", "test")   # ChatOpenAI is built, never called
    sched, exit_ = FakeAdvisor(scheduling), FakeAdvisor(exit_verdict)
    agent = MainAgent(exit_, sched, FakeAdvisor(None), booked=booked)
    if says is not None:
        agent.llm = FakeModel(says=says)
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
    agent = make_agent(monkeypatch, scheduling=agreed("2024-04-04 10:00"), booked=booked, says="booked")
    decision = play(agent, [SCHEDULING_TOOL], output="You're confirmed for Thursday, April 4 at 10 AM.")
    assert decision.action == Action.END and calendar.booked == ["2024-04-04 10:00"]
    assert booked == {"s": "2024-04-04 10:00"} and "booked 2024-04-04 10:00" in decision.reasoning
    assert "You're confirmed for Thursday" in agent.llm.checked[0]   # the calendar followed the SMS that was written


def test_an_agreed_slot_is_booked_only_if_the_sms_confirms_it(monkeypatch, calendar):
    # conversation 7 of the bug report: the candidate agreed to 5 PM in the SMS that threatened to attack someone
    booked = {}
    agent = make_agent(monkeypatch, scheduling=agreed("2024-04-04 10:00"), booked=booked, says="cancelled")
    decision = play(agent, [SCHEDULING_TOOL], output="I can't confirm or arrange this interview given your threat.")
    assert decision.action == Action.END and calendar.booked == [] and booked == {}
    # the SMS asks before it books: nothing is booked, and the time is still on offer
    agent = make_agent(monkeypatch, scheduling=agreed("2024-04-04 10:00"), booked=booked, says="other")
    decision = play(agent, [SCHEDULING_TOOL], output="Thursday at 10 AM is free. Shall I book it?")
    assert decision.action == Action.SCHEDULE and calendar.booked == [] and booked == {}
    assert "the SMS did not confirm it" in decision.reasoning


def test_an_sms_that_says_there_is_no_interview_releases_the_booked_slot(monkeypatch, calendar):
    # booked before, then a threat: "Do not come to the interview" must not leave the slot booked
    booked = {"s": "2024-04-04 10:00"}
    agent = make_agent(monkeypatch, booked=booked, says="cancelled")
    decision = play(agent, [], output="The interview is cancelled. Please don't come to the interview location.")
    assert decision.action == Action.END and calendar.released == ["2024-04-04 10:00"] and booked == {}
    assert "released 2024-04-04 10:00" in decision.reasoning


def test_the_history_records_what_the_turn_did_in_the_calendar(monkeypatch, calendar):
    booked = {}
    agent = make_agent(monkeypatch, scheduling=agreed("2024-04-04 10:00"), booked=booked, says="booked")
    save_turn(agent, "hi", "You're confirmed for Thursday at 10 AM.")
    play(agent, [SCHEDULING_TOOL])
    agent.scheduling_advisor = FakeAdvisor(agreed("2024-04-05 14:00"))   # the candidate moves it
    play(agent, [SCHEDULING_TOOL])
    agent.llm.says = "cancelled"
    play(agent, [])
    notes = [m.content for m in agent._get_history("s").messages if m.type == "system"]
    assert notes == ["[Calendar: the interview of this candidate was booked 2024-04-04 10:00.]",
                     "[Calendar: the interview of this candidate was released 2024-04-04 10:00 and booked 2024-04-05 14:00.]",
                     "[Calendar: the interview of this candidate was released 2024-04-05 14:00.]"]
    agent.llm.says = "other"
    play(agent, [])   # nothing changed in the calendar: no note
    assert sum(m.type == "system" for m in agent._get_history("s").messages) == 3


def test_the_sms_is_checked_only_when_a_slot_is_agreed_or_booked(monkeypatch, calendar):
    agent = make_agent(monkeypatch, scheduling=offer("2024-04-04 10:00"), says="cancelled")
    assert play(agent, [SCHEDULING_TOOL]).action == Action.SCHEDULE and agent.llm.checked == []


def test_an_empty_reply_is_written_again(monkeypatch, calendar):
    # conversation 1 of the bug report: "Thanks!" after the polite no got an empty bubble
    agent = make_agent(monkeypatch)
    agent.llm = FakeModel("You're welcome. Best of luck with your job search!")
    save_turn(agent, "hi", "")
    decision = play(agent, [], output="")
    assert decision.reply_text == "You're welcome. Best of luck with your job search!"
    assert "answers the candidate's last message" in agent.llm.asked[0][-1].content
    assert agent._get_history("s").messages[-1].content == decision.reply_text   # not the empty one


def test_thanks_after_the_booking_does_not_book_again(monkeypatch, calendar):
    agent = make_agent(monkeypatch, scheduling=agreed("2024-04-04 10:00"), booked={"s": "2024-04-04 10:00"},
                       says="other")   # "You're welcome!" does not confirm again, and the booking stays
    assert play(agent, [SCHEDULING_TOOL]).action == Action.END and calendar.booked == [] and calendar.released == []


def test_moving_the_interview_releases_the_old_slot(monkeypatch, calendar):
    booked = {"s": "2024-04-04 10:00"}
    agent = make_agent(monkeypatch, scheduling=agreed("2024-04-05 14:00"), booked=booked, says="booked")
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


def test_wants_to_stop_ends_also_without_the_exit_advisor(monkeypatch, calendar):
    # bug 18 of the bug report: "I'm not interested" stayed open when the model consulted only the Scheduling Advisor
    stop = SchedulingAdvisorResult(decision="Don't Sched", status="wants to stop")
    agent = make_agent(monkeypatch, scheduling=stop)
    assert play(agent, [SCHEDULING_TOOL]).action == Action.END and calendar.booked == []
    exit_tool = next(t for t in agent.tools if t.name == EXIT_TOOL)
    assert "not interested" in exit_tool.description   # and the model is told to consult the Exit Advisor


def test_two_candidates_at_the_same_time_keep_their_own_session(monkeypatch, calendar):
    # bug 20 of the bug report: app/main.py no longer runs one turn at a time, so the session of the turn must belong
    # to its thread. Both turns set their session before either reads it
    agent = make_agent(monkeypatch)
    both_started = threading.Barrier(2, timeout=5)

    def invoke(*args, **kwargs):
        both_started.wait()
        return {"output": f"session {agent.current_session_id} at {agent.current_timestamp:%H:%M}",
                "intermediate_steps": []}

    agent.runnable = SimpleNamespace(invoke=invoke)
    replies = {}
    turns = [threading.Thread(target=lambda s=s, t=t: replies.update({s: agent.handle_turn(s, "hi", t).reply_text}))
             for s, t in (("a", datetime(2024, 4, 3, 10)), ("b", datetime(2024, 4, 3, 11)))]
    for turn in turns:
        turn.start()
    for turn in turns:
        turn.join(timeout=10)
    assert replies == {"a": "session a at 10:00", "b": "session b at 11:00"}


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
    # conversation 7 of the bug report: a threat cancels a booked interview, and the SMS that says so is what
    # releases the slot (BOOKING_QUESTION)
    assert "it is cancelled: cancel it by saying so clearly in the SMS" in agent.prompt.messages[0].prompt.template
    assert "If nothing was booked, say only that there will be no interview" in agent.prompt.messages[0].prompt.template
    # bugs 9-11 of the bug report: only the Scheduling Advisor decides, the years are not a reason, a vague claim
    # gets a question about the position's main skill
    assert "never give a number of years as the reason" in agent.prompt.messages[0].prompt.template
    assert '"experience in everything" is not enough, so ask about that skill' in agent.prompt.messages[0].prompt.template
    # bugs 12-15: the year as in reply_text, "the latest free time" only from the calendar, calendar questions answered
    assert "with a year only when reply_text has one" in agent.prompt.messages[0].prompt.template
    assert "the latest free time, only if the Scheduling Advisor returned it" in agent.prompt.messages[0].prompt.template
    assert "never say that you have no information about the calendar" in agent.prompt.messages[0].prompt.template
