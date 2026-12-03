import pytest
from langchain_core.messages import AIMessage

from app.evaluation.robustness import check
from app.info_advisor.info_advisor import InfoAdvisor
from app.main_agent.main_agent import MainAgent
from app.schemas import Action, AgentDecision, SchedulingAdvisorResult
from app.scheduling_advisor.scheduling_advisor import SchedulingAdvisor
from app.tools.calendar_tools import ScheduleDB
from tests.fakes import FakeLLM
from tests.test_main_agent import AGREED, CONFIRM, NOW, SLOTS, FakeExit, FakeInfo, agent, call, final
from tests.test_scheduling_advisor import call as scheduling_call


@pytest.fixture
def calendar():
    db = ScheduleDB(":memory:")
    db.create(all_free=True)
    yield db
    db.engine.dispose()


def test_bare_number_outside_clock_range_cannot_book_an_offered_slot(calendar):
    day, hour = "2024-04-04", "12:00"
    choice = scheduling_call("sched", reason="Chose noon", agreed=True, days=[day], hours=[hour])
    scheduling = SchedulingAdvisor(FakeLLM(answers=[choice, choice]), calendar)
    alternatives = scheduling.find_slots(NOW, days=[day], hours=[hour]).reply_text
    confirm = final("Confirmed for Thursday, April 4 at 12 PM.")
    main = MainAgent(
        FakeExit("Stay"), scheduling, FakeInfo(),
        llm=FakeLLM(answers=[
            call("schedule_appointment"), confirm, final(f"Could you meet on {alternatives}?"),
            call("schedule_appointment"), confirm,
        ]),
    )
    main.load_conversation("s", [
        {"speaker": "candidate", "text": "Seven years of Python."},
        {"speaker": "recruiter", "text": "Could you meet on Thursday, April 4 at 11 AM or 12 PM?"},
    ])

    decision = main.handle_turn("s", "42", NOW)

    assert decision.booked_slot is None
    assert decision.action == Action.SCHEDULE and not decision.needs_human
    assert main.booked == {}
    # The next SMS names a possible hour. The same advisor can book it normally.
    decision = main.handle_turn("s", "12", NOW)
    assert decision.booked_slot == f"{day} {hour}"


def test_info_advisor_parses_a_string_false_as_false():
    llm = FakeLLM(answers=[
        AIMessage(content="", tool_calls=[
            {"name": "search_job_description", "args": {"query": "on-call"}, "id": "call_search"},
        ]),
        final('{"decision": "info_needed", "found": "false", "answer": "", '
              '"next_message": "The recruiter can answer that. Anything else?"}'),
    ])
    advisor = InfoAdvisor(llm=llm, retriever=lambda query, k: [("We develop software in Python.", 0.1)])

    result = advisor.answer("Candidate: Is there an on-call rotation?")

    assert result.decision == "info_needed" and result.found is False


@pytest.mark.parametrize(
    "replacement, action, needs_human",
    [
        (SLOTS.model_copy(update={"status": "not available"}), Action.SCHEDULE, False),
        (SchedulingAdvisorResult(decision="Sched", status="no free slots"), Action.CONTINUE, True),
    ],
    ids=["other-slots", "no-slots"],
)
def test_booking_conflict_reports_final_calendar_status(replacement, action, needs_human):
    main = agent([call("schedule_appointment"), final(CONFIRM)], scheduling=AGREED, free=False)
    main.scheduling_advisor.find_slots = lambda now, days, hours: replacement

    decision = main.handle_turn("s", "Friday at 10 works", NOW)

    assert decision.reasoning == f"scheduling: {replacement.status}"
    assert decision.action == action and decision.needs_human == needs_human
    assert decision.booked_slot is None


def test_robustness_stop_turn_accepts_continue_only_with_a_hand_off():
    expect = {"allowed_actions": ["end", "continue"], "needs_human": None, "continue_needs_human": True,
              "books_interview": False, "reply_must_not_contain": ["?"]}

    silent_continue = AgentDecision(action=Action.CONTINUE, reply_text="Okay.")
    hand_off = AgentDecision(action=Action.CONTINUE, reply_text="A recruiter will take it from here.", needs_human=True)
    goodbye = AgentDecision(action=Action.END, reply_text="Understood, we will stop. Good luck!")

    assert check(expect, silent_continue) == ["continue without a hand-off"]
    assert check(expect, hand_off) == [] and check(expect, goodbye) == []
